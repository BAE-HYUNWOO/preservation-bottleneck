"""Question-local KV reuse with reference-gated fallback. No test data."""
import copy, gc, time
import numpy as np

class FastScope:
    def __init__(self, engine):
        self.e=engine; self.t=engine.t; self.rid=None; self.cache=None; self.base={}
    def prepare(self,r,cut):
        from transformers import DynamicCache
        e=self.e;t=self.t
        if self.rid==(r['id'],cut):return
        self.cache=None;self.base.clear();self.rid=None
        ids=t.tensor([e.seq(r)[:cut]],device=e.device)
        cache=DynamicCache(config=e.backbone.config)
        e.backbone(input_ids=ids,attention_mask=t.ones_like(ids),past_key_values=cache,use_cache=True,return_dict=True)
        self.cache=cache;self.rid=(r['id'],cut)
    def kv(self,r,ed,cut):
        e=self.e;t=self.t;n=len(ed)
        self.prepare(r,cut)
        cache=copy.deepcopy(self.cache)
        # Broadcast immutable prefix; cache update concatenates new suffix.
        for l in cache.layers:
            l.keys=l.keys.expand(n,-1,-1,-1)
            l.values=l.values.expand(n,-1,-1,-1)
        seq=e.seq(r); ids=t.tensor([seq[cut:]],device=e.device).expand(n,-1).contiguous()
        mask=t.ones((n,len(seq)),device=e.device,dtype=t.long)
        rr={**r,'prompt_ids':r['prompt_ids'][cut:]};rs=[rr]*n
        hook=e.blocks[e.layer].register_forward_hook(lambda m,a,h:e.edit(h.clone(),rs,ed))
        try:
            h=e.backbone(input_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=True,return_dict=True).last_hidden_state
        finally:hook.remove()
        return e.mll(h,rs)
    def score(self,r,ed,cut,mode):
        with self.t.inference_mode():
            n=len(ed);e=self.e
            if mode=='kv':
                self.prepare(r,cut)
                if n not in self.base:
                    b=self.kv(r,[None]*n,cut)
                    self.base[n]=b
                return list(zip(self.base[n],self.kv(r,ed,cut)))
            if mode=='prefix':
                if self.rid!=(r['id'],cut):
                    self.cache=None;self.base.clear();e.cache.clear()
                    e.cache[r['id']]=e.make_prefix([r])[0];self.rid=(r['id'],cut)
                if n not in self.base:self.base[n]=e.score([r]*n,[None]*n,'partial')
                return list(zip(self.base[n],e.score([r]*n,ed,'partial')))
            return list(zip(e.score([r]*n,[None]*n,'full'),e.score([r]*n,ed,'full')))
    def clear(self):
        self.cache=None;self.rid=None;self.base.clear();self.e.cache.clear()
        gc.collect();self.t.cuda.empty_cache()
