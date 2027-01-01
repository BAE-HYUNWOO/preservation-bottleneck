"""Audited Transformers 4.57.3 block-output partial forward.
Right padding, same teacher-forcing convention as provail_acquisition.run_batch.
"""
import gc, time
import numpy as np

class ScopeGPU:
    def __init__(self, model, tok, layer):
        import torch
        self.t=torch; self.model=model; self.tok=tok; self.layer=layer
        self.backbone=model.model; self.blocks=self.backbone.layers
        self.device=next(model.parameters()).device
        self.dtype=next(model.parameters()).dtype
        if not 0<=layer<len(self.blocks): raise ValueError("Invalid zero-based layer")
        self.cache={}

    def seq(self,r):
        return r["prompt_ids"]+r["gold_ids"][:-1]

    def seq_length(self,r):
        return len(r["prompt_ids"])+len(r["gold_ids"])-1

    def batch(self,recs):
        t=self.t
        lens=[self.seq_length(r) for r in recs]; n=max(lens)
        ids=t.full((len(recs),n),self.tok.pad_token_id,dtype=t.long)
        mask=t.zeros_like(ids)
        for i,r in enumerate(recs):
            ids[i,:lens[i]]=t.tensor(self.seq(r));mask[i,:lens[i]]=1
        return ids.to(self.device),mask.to(self.device),lens

    def context(self,h,mask):
        # Exact audited backbone setup, with use_cache=False.
        from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask
        t=self.t; q=self.backbone
        cp=t.arange(h.shape[1],device=h.device); pos=cp.unsqueeze(0)
        kw=dict(config=q.config,input_embeds=h,attention_mask=mask,cache_position=cp,past_key_values=None,position_ids=pos)
        masks={"full_attention":create_causal_mask(**kw)}
        if getattr(q,"has_sliding_layers",False):
            masks["sliding_attention"]=create_sliding_window_causal_mask(**kw)
        rope=q.rotary_emb(h,pos)
        return masks,cp,pos,rope

    def block(self,i,h,ctx):
        masks,cp,pos,rope=ctx
        b=self.blocks[i]
        return b(h,attention_mask=masks[getattr(b,"attention_type","full_attention")],
                 position_ids=pos,past_key_values=None,use_cache=False,cache_position=cp,
                 position_embeddings=rope)

    def prefix(self,ids,mask):
        h=self.backbone.embed_tokens(ids)
        ctx=self.context(h,mask)
        for i in range(self.layer+1):h=self.block(i,h,ctx)
        return h

    def suffix(self,h,mask):
        ctx=self.context(h,mask)
        for i in range(self.layer+1,len(self.blocks)):h=self.block(i,h,ctx)
        return self.backbone.norm(h)

    def edit(self,h,recs,edits):
        # Legacy 100A hook: float32 addition then cast back to model dtype.
        t=self.t
        ii=[]; pp=[]; delta=[]
        for i,(r,e) in enumerate(zip(recs,edits)):
            if e is None:continue
            pos,d=e
            assert len(pos)==len(d)
            ii.extend([i]*len(pos))
            pp.extend([len(r["prompt_ids"])+j for j in pos])
            delta.append(d)
        if not ii:return h
        i=t.tensor(ii,device=h.device);p=t.tensor(pp,device=h.device)
        d=t.from_numpy(np.concatenate(delta)).to(h.device)
        h[i,p]=(h[i,p].float()+d).to(h.dtype)
        return h

    def mll(self,h,recs):
        # Only gold prediction positions; head split at <=512 token rows.
        t=self.t
        bi=[];pi=[];yy=[];sizes=[]
        for i,r in enumerate(recs):
            n=len(r["gold_ids"]);sizes.append(n)
            bi.extend([i]*n);pi.extend(range(len(r["prompt_ids"])-1,len(r["prompt_ids"])-1+n))
            yy.extend(r["gold_ids"])
        selected=h[bi,pi]
        target=t.tensor(yy,device=h.device)
        out=[]
        for off in range(0,len(yy),512):
            logits=self.model.lm_head(selected[off:off+512]).float()
            gold=target[off:off+512]
            out.append(logits.gather(-1,gold[:,None]).squeeze(1)-logits.logsumexp(-1))
        vals=t.cat(out).cpu().numpy()
        means=[float(np.mean(z,dtype=np.float64)) for z in np.split(vals,np.cumsum(sizes)[:-1])]
        if not np.isfinite(means).all():raise FloatingPointError("Nonfinite MLL")
        return means

    def make_prefix(self,recs):
        t=self.t
        with t.inference_mode():
            ids,mask,lens=self.batch(recs)
            h=self.prefix(ids,mask)
            # Preserve exact bf16 bit patterns, no fp16 conversion or quantization.
            return [h[i,:n].cpu().clone() for i,n in enumerate(lens)]

    def cached_batch(self,recs):
        t=self.t
        # Repeated questions share one actual prefix transfer per GPU batch.
        unique=list(dict.fromkeys(r["id"] for r in recs))
        lens=[self.seq_length(r) for r in recs]; n=max(lens)
        dim=self.cache[unique[0]].shape[-1]
        cpu=t.zeros((len(unique),n,dim),dtype=self.dtype)
        for i,rid in enumerate(unique):
            v=self.cache[rid];cpu[i,:len(v)]=v
        lookup={rid:i for i,rid in enumerate(unique)}
        h=cpu.to(self.device).index_select(0,t.tensor([lookup[r["id"]] for r in recs],device=self.device))
        mask=(t.arange(n,device=self.device)[None,:]<t.tensor(lens,device=self.device)[:,None]).long()
        return h,mask

    def score(self,recs,edits,mode="partial"):
        t=self.t
        with t.inference_mode():
            if mode=="partial":
                h,mask=self.cached_batch(recs)
                h=self.suffix(self.edit(h,recs,edits),mask)
            elif mode=="full":
                ids,mask,_=self.batch(recs)
                hook=self.blocks[self.layer].register_forward_hook(lambda m,a,h:self.edit(h.clone(),recs,edits))
                try:
                    h=self.backbone(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
                finally:hook.remove()
            else:raise ValueError(mode)
            return self.mll(h,recs)

    def parity_probe(self,recs,edits):
        """Compare cached partial path vs actual HF full backbone with legacy hook."""
        a=np.asarray(self.score(recs,edits,"partial"))
        b=np.asarray(self.score(recs,edits,"full"))
        return a,b

def length_batches(pending,length,controller):
    """A sorted queue with the same max 25% spread as acquisition."""
    if not pending:return []
    low=length(pending[0]); cap=controller.cap
    end=1
    while end<min(cap,len(pending)) and length(pending[end])<=low*1.25:end+=1
    return pending[:end]

def run_adaptive(pending,length,fn,commit,label,controller,initial=0,total=None,log_every=100):
    """Exact baseline AdaptiveBatch reused by caller; retry same queue after OOM."""
    import torch
    pending=sorted(pending,key=length)
    total=total if total is not None else len(pending)+initial
    done=initial;start=time.monotonic(); last=done;last_time=start
    print(f"{label} START | resumed={done}/{total} | pending={len(pending)}",flush=True)
    while pending:
        batch=length_batches(pending,length,controller);n=len(batch);oom=False
        try:
            result=fn(batch)
        except torch.OutOfMemoryError:
            oom=True
        if oom:
            gc.collect();torch.cuda.empty_cache()
            cap=controller.oom(n)
            print(f"{label} OOM batch={n} -> {cap} (retry same rows)",flush=True)
            continue
        commit(batch,result)
        del result
        del pending[:n];done+=n
        cap=controller.success(n)
        now=time.monotonic()
        if done-last>=log_every or now-last_time>=15 or done==total or last==initial:
            rate=(done-initial)/max(now-start,1e-9)
            peak=torch.cuda.max_memory_allocated()/2**30
            print(f"{label} {done}/{total} ({100*done/total:.1f}%) | {rate:.2f}/s | ETA {(total-done)/max(rate,1e-9)/60:.1f} min | batch={n}->{cap} | peak={peak:.2f} GiB",flush=True)
            last=done;last_time=now
