"""Question-local causal-prefix KV reuse; audited full reference fallback.
Edits are injected at block output, prompt positions only, float32 then BF16.
"""
import copy,math
import numpy as np

class Engine:
    def __init__(self,model,tok):
        import torch
        from transformers import GenerationConfig
        from .provail_common import MAX_NEW
        self.t=torch;self.model=model;self.tok=tok;self.b=model.model
        self.device=next(model.parameters()).device;self.max_new=MAX_NEW
        eos=model.generation_config.eos_token_id
        if eos is None:eos=tok.eos_token_id
        self.eos=set(eos if isinstance(eos,(tuple,list)) else [eos])
        self.cfg=GenerationConfig(do_sample=False,max_new_tokens=MAX_NEW,use_cache=True,
                    eos_token_id=eos,pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id)
        self.rid=None;self.prefix=None;self.baselines={};self.block_cache=None
    def clear(self):
        self.rid=None;self.prefix=None;self.baselines.clear();self.block_cache=None
    def prepare(self,r,cut):
        from transformers import DynamicCache
        key=(r["id"],cut)
        if self.rid==key:return
        self.clear()
        ids=self.t.tensor([r["prompt_ids"][:cut]],device=self.device)
        if cut<=0:raise ValueError("Empty causal prefix")
        c=DynamicCache(config=self.b.config)
        self.b(input_ids=ids,attention_mask=self.t.ones_like(ids),past_key_values=c,use_cache=True,return_dict=True)
        self.prefix=c;self.rid=key
    def cache(self,n):
        # A separate mutable cache for every batch; the immutable original is never edited.
        c=copy.deepcopy(self.prefix)
        for l in c.layers:
            if l.keys is not None:
                l.keys=l.keys.expand(n,-1,-1,-1);l.values=l.values.expand(n,-1,-1,-1)
        return c
    def hook(self,layer,edits,prompt_len,cut):
        t=self.t;fired=False
        coordinates=[(i,p+prompt_len-cut,d[j]) for i,e in enumerate(edits) if e is not None for positions,d in [e] for j,p in enumerate(positions)]
        if not coordinates:return None
        ii=t.tensor([a for a,b,c in coordinates],device=self.device);pp=t.tensor([b for a,b,c in coordinates],device=self.device)
        ds=t.from_numpy(np.stack([c for a,b,c in coordinates])).to(self.device)
        def fn(m,args,out):
            nonlocal fired
            if fired:return out
            fired=True
            h=out[0] if isinstance(out,tuple) else out
            if h.shape[1]<prompt_len-cut:raise RuntimeError("Steer hook not on prefill")
            h=h.clone();h[ii,pp]=(h[ii,pp].float()+ds).to(h.dtype)
            return (h,*out[1:]) if isinstance(out,tuple) else h
        return self.b.layers[layer].register_forward_hook(fn)
    def gen(self,r,layer,edits,cut,mode):
        t=self.t;n=len(edits);p=len(r["prompt_ids"])
        if mode=="full":
            ids=t.tensor([r["prompt_ids"]],device=self.device).expand(n,-1).contiguous()
            hook=self.hook(layer,edits,p,0)
            try:seq=self.model.generate(input_ids=ids,attention_mask=t.ones_like(ids),generation_config=self.cfg,do_sample=False,logits_to_keep=1)[:,p:].cpu().tolist()
            finally:
                if hook:hook.remove()
            from .provail_acquisition import trim_generated
            return [trim_generated(s,self.eos) for s in seq]
        self.prepare(r,cut);cache=self.cache(n)
        ids=t.tensor([r["prompt_ids"][cut:]],device=self.device).expand(n,-1).contiguous()
        mask=t.ones((n,p),device=self.device,dtype=t.long)
        hook=self.hook(layer,edits,p,cut)
        try:o=self.model(input_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True)
        finally:
            if hook:hook.remove()
        seq=[];alive=t.ones(n,device=self.device,dtype=t.bool)
        for step in range(self.max_new):
            token=o.logits[:,-1].argmax(-1)
            token=t.where(alive,token,self.tok.pad_token_id);seq.append(token)
            for e in self.eos:alive &= token.ne(e)
            if not bool(alive.any()) or step+1==self.max_new:break
            mask=t.cat([mask,t.ones((n,1),device=self.device,dtype=mask.dtype)],dim=1)
            o=self.model(input_ids=token[:,None],attention_mask=mask,past_key_values=o.past_key_values,use_cache=True,logits_to_keep=1,return_dict=True)
        from .provail_acquisition import trim_generated
        return [trim_generated(s,self.eos) for s in t.stack(seq,dim=1).cpu().tolist()]
    def score(self,r,layer,edits,cut,modes):
        with self.t.inference_mode():
            seq=self.gen(r,layer,edits,cut,modes[0])
            return [dict(generation_ids=x,response=self.tok.decode(x,skip_special_tokens=True,clean_up_tokenization_spaces=False),gen_mode=modes[0]) for x in seq]
    def parity(self,r,layer,edits,cut):
        with self.t.inference_mode():
            self.clear()
            ref=self.gen(r,layer,edits,cut,"full")
            report=dict(gen_exact=False,reference_noop_matches_acquisition=ref[0]==r["generation_ids"])
            try:
                self.clear();val=self.gen(r,layer,edits,cut,"kv")
                report["gen_exact"]=ref==val
            except (RuntimeError,ValueError,TypeError,AttributeError) as e:
                report["kv_error"]=str(e)[:200]
            finally:
                self.clear();self.t.cuda.empty_cache()
            return report
