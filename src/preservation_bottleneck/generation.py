"""Recorded GPU generation primitives, extracted without the historical run orchestration.
A caller supplies the model, tokenizer, prepared prompts and frozen edits.
"""
import copy
import numpy as np
MAX_NEW = 64
INSTRUCTION = ("Answer the question based only on the provided context.\n"
               "If the question cannot be answered from the context, respond with ABSTAIN.\n"
               "Provide only a concise answer without explanation.")

def user_content(r):
    return INSTRUCTION + "\n\nContext:\n" + r["context"] + "\n\nQuestion:\n" + r["question"].strip()


def prepare_one(tok, r, key, suffix_n, max_positions):
    messages = [{"role":"user","content":user_content(r)}]
    kw = {"enable_thinking":False} if key=="qwen" else {}
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    content = messages[0]["content"]
    start = rendered.rfind(content)
    if start < 0: raise ValueError("Cannot locate exact user content in rendered template")
    qend = start+len(content)
    qstart = qend-len(r["question"].strip())
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    native = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw)
    assert ids == list(native), "Rendered vs native tokenization mismatch"
    qpos = [i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<qend and b>qstart and b>a]
    assert len(qpos)>=3 and qpos[-3:]==list(range(qpos[-1]-2,qpos[-1]+1))
    suffix = list(range(qpos[-1]+1,len(ids)))
    assert len(suffix)==suffix_n, f"Unexpected suffix length {len(suffix)} for {r['id']}"
    # End of question must not consume template characters.
    assert enc["offset_mapping"][qpos[-1]][1] == qend
    pos = qpos[-3:]+suffix
    gold = list(tok(r["gold_answer"],add_special_tokens=False)["input_ids"])
    assert 1<=len(gold)<=10, f"Gold token length: {r['id']}"
    joined = list(tok(rendered+r["gold_answer"],add_special_tokens=False)["input_ids"])
    assert joined==ids+gold, f"Gold boundary mismatch: {r['id']}"
    assert len(ids)+max(MAX_NEW,len(gold))<=max_positions, f"Context overflow: {r['id']}"
    return dict(prompt_ids=ids, positions=pos, position_tokens=tok.convert_ids_to_tokens([ids[i] for i in pos]),
                gold_ids=gold, gold_tokens=tok.convert_ids_to_tokens(gold))

def pad(seqs, pad_id, left, torch):
    n=max(map(len,seqs))
    ids=torch.full((len(seqs),n),pad_id,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,s in enumerate(seqs):
        off=n-len(s) if left else 0
        ids[i,off:off+len(s)]=torch.tensor(s)
        mask[i,off:off+len(s)]=1
    return ids.cuda(), mask.cuda()

def trim_generated(seq, eos_ids):
    out=[]
    for t in seq:
        out.append(int(t))
        if t in eos_ids: break
    return out

def logical_flops(cfg, p, t):
    l,h,f,v=cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.vocab_size
    d=getattr(cfg,"head_dim",None) or h//cfg.num_attention_heads
    q,k=cfg.num_attention_heads*d,cfg.num_key_value_heads*d
    w=l*(2*h*(q+k)+3*h*f)
    n=p+t-1
    return 2*w*n+2*l*q*n*(n+1)+2*h*v*t


class Engine:
    def __init__(self,model,tok):
        import torch
        from transformers import GenerationConfig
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

def heterogeneous(engine,items,recs,edits):
    t=engine.t;seq=[recs[r['id']]['prompt_ids'] for r in items];ids,mask=pad(seq,engine.tok.pad_token_id,True,t);width=ids.shape[1]; hooks=[]
    try:
        for l in sorted({int(r['layer']) for r in items}):
            coords=[(i,width+p,d[j]) for i,(r,(pos,d)) in enumerate(zip(items,edits)) if int(r['layer'])==l for j,p in enumerate(pos)]
            ii=t.tensor([a for a,b,c in coords],device=engine.device);pp=t.tensor([b for a,b,c in coords],device=engine.device);ds=t.from_numpy(np.stack([c for a,b,c in coords])).to(engine.device)
            def make(ii,pp,ds):
                fired=False
                def hook(mod,args,out):
                    nonlocal fired
                    if fired:return out
                    fired=True;h=out[0] if isinstance(out,tuple) else out
                    assert h.shape[1]==width
                    h=h.clone();h[ii,pp]=(h[ii,pp].float()+ds).to(h.dtype)
                    return (h,*out[1:]) if isinstance(out,tuple) else h
                return hook
            hooks.append(engine.b.layers[l].register_forward_hook(make(ii,pp,ds)))
        with t.inference_mode():result=engine.model.generate(input_ids=ids,attention_mask=mask,generation_config=engine.cfg,do_sample=False,logits_to_keep=1)[:,width:].cpu().tolist()
        return [trim_generated(s,engine.eos) for s in result]
    finally:
        for hook in hooks:hook.remove()

