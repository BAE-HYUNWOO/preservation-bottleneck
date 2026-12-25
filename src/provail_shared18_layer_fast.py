"""Question-local KV reuse for teacher-forced mean log likelihood."""
import gc,json,time,os
from .provail_pilot_acquisition import PilotBatch
from collections import defaultdict
import numpy as np

class SuffixEngine:
    def __init__(self,e,r):
        self.e=e; self.r=r; self.t=e.t
        t=self.t; captured=[]
        ids=t.tensor([e.seq(r)],device=e.device)
        hook=e.blocks[e.layer].register_forward_hook(lambda m,a,o: captured.append(o[0] if isinstance(o,tuple) else o))
        try:
            o=e.backbone(input_ids=ids,use_cache=True,return_dict=True)
        finally: hook.remove()
        self.h=captured[0]; self.cache=o.past_key_values
        self.base=e.mll(o.last_hidden_state,[r])[0]
        assert all(not getattr(c,'is_sliding',False) for c in self.cache.layers)
    def score(self,edits):
        from transformers.cache_utils import DynamicCache
        e=self.e;t=self.t;r=self.r;n=len(edits);p=len(r['prompt_ids']);end=e.seq_length(r)
        cut=min([p-1]+[p+j for pos,d in edits for j in pos]); assert 0<=cut<end
        h=self.h[:,cut:].expand(n,-1,-1).clone()
        for i,(pos,d) in enumerate(edits):
            ix=t.tensor([p+j-cut for j in pos],device=e.device)
            h[i,ix]=(h[i,ix].float()+t.from_numpy(d).to(e.device)).to(h.dtype)
        cp=t.arange(cut,end,device=e.device);pi=cp[None,:];rope=e.backbone.rotary_emb(h,pi)
        mask=t.zeros((1,1,end-cut,end),device=e.device,dtype=h.dtype)
        mask.masked_fill_(t.arange(end,device=e.device)[None,None,None,:]>cp[None,None,:,None],t.finfo(h.dtype).min)
        cache=DynamicCache(config=e.model.config)
        for j in range(e.layer+1,len(e.blocks)):
            c=self.cache.layers[j]
            cache.update(c.keys[...,:cut,:].expand(n,-1,-1,-1),c.values[...,:cut,:].expand(n,-1,-1,-1),j)
            h=e.blocks[j](h,attention_mask=mask,position_ids=pi,past_key_values=cache,use_cache=True,cache_position=cp,position_embeddings=rope)
            if isinstance(h,tuple):h=h[0]
            # No later block reads this layer's cache.
            cache.layers[j].keys=None;cache.layers[j].values=None
        h=e.backbone.norm(h)
        # ScopeGPU.mll expects absolute positions; score suffix directly instead.
        gold=t.tensor(r['gold_ids'],device=e.device);g=len(r['gold_ids']); x=h[:,p-1-cut:p-1-cut+g].reshape(-1,h.shape[-1]); y=gold.repeat(n);out=[]
        for off in range(0,len(y),128):
            logits=e.model.lm_head(x[off:off+128]).float(); yy=y[off:off+128]
            out.append(logits.gather(-1,yy[:,None]).squeeze(1)-logits.logsumexp(-1))
        return t.cat(out).cpu().numpy().reshape(n,g).mean(axis=1,dtype=np.float64).tolist()

def acquire(e,recs,unique,edits,out,m,l,maximum):
    t=e.t; groups=defaultdict(list)
    for key,rid in unique.items():groups[rid].append(key)
    journal=out/f'{m}_L{l:02d}_fast.jsonl';base={};values={};modes={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:z=json.loads(line)
            except json.JSONDecodeError:continue
            rid=z['id']; v=z['values']
            if rid in groups and set(v)==set(groups[rid]):base[rid]=z['base'];values.update(v);modes[rid]=z['mode']
    start=time.monotonic();initial=len(values);total=len(unique);fallback=0
    with journal.open('a') as f,t.inference_mode():
        for rid,keys in sorted(groups.items(),key=lambda z:e.seq_length(recs[z[0]])):
            if rid in base:continue
            r=recs[rid];es=[edits[k] for k in keys]; fast=None; mode='kv_suffix'; vals=[]
            try:
                fast=SuffixEngine(e,r)
                # Compare two distinct edits and baseline against original full path.
                ix=sorted(set([0,len(es)-1])); ref=e.score([r]*(len(ix)+1),[None]+[es[i] for i in ix],'full')
                got=[fast.base]+fast.score([es[i] for i in ix]); err=max(abs(a-b) for a,b in zip(ref,got))
                if not np.isfinite(err) or err>.02:raise ValueError(f'parity {err:.4f}')
                b=fast.base;ctl=PilotBatch(initial=4,maximum=maximum);i=0
                while i<len(es):
                    n=min(ctl.cap,len(es)-i); oom=False
                    try:v=fast.score(es[i:i+n])
                    except t.OutOfMemoryError:oom=True
                    if oom:
                        gc.collect();t.cuda.empty_cache()
                        if n==1:raise RuntimeError('suffix OOM at 1')
                        ctl.oom(n);continue
                    vals.extend(v);i+=n;ctl.success(n)
            except (RuntimeError,ValueError,TypeError,AttributeError,AssertionError,IndexError) as exc:
                print(f'{m} L{l} {rid} fallback: {str(exc)[:160]}',flush=True);mode='full_fallback';fallback+=1;fast=None;vals=[];gc.collect();t.cuda.empty_cache()
                b=e.score([r],[None],'full')[0];i=0;ctl=PilotBatch(initial=4,maximum=maximum)
                while i<len(es):
                    n=min(ctl.cap,len(es)-i);oom=False
                    try:v=e.score([r]*n,es[i:i+n],'full')
                    except t.OutOfMemoryError:oom=True
                    if oom:
                        gc.collect();t.cuda.empty_cache()
                        if n==1:raise RuntimeError('full OOM at 1')
                        ctl.oom(n);continue
                    vals.extend(v);i+=n;ctl.success(n)
            assert len(vals)==len(keys) and np.isfinite(vals).all() and np.isfinite(b)
            v=dict(zip(keys,vals));f.write(json.dumps(dict(id=rid,base=b,values=v,mode=mode))+'\n');f.flush();os.fsync(f.fileno());base[rid]=b;values.update(v);modes[rid]=mode;fast=None
            rate=(len(values)-initial)/max(time.monotonic()-start,1e-9)
            print(f'{m} L{l} {len(values)}/{total} ({100*len(values)/total:.1f}%) | {rate:.2f}/s | ETA {(total-len(values))/max(rate,1e-9)/60:.1f} min | {mode} | fallback={fallback}',flush=True)
    return base,values,modes
