"""Singleton cache-aware reference engine for transformers 4.57.3, full attention."""
import copy
import numpy as np
from .provail_pilot_gpu import Engine
from .provail_acquisition import logical_flops

class CacheEngine(Engine):
    def prefill(self,r,layer):
        t=self.t; ids=t.tensor([r['prompt_ids']],device=self.device); captured=[]
        def hook(m,a,o):captured.append((o[0] if isinstance(o,tuple) else o).detach())
        handle=self.b.layers[layer].register_forward_hook(hook)
        try:o=self.model(input_ids=ids,use_cache=True,logits_to_keep=1,return_dict=True)
        finally:handle.remove()
        assert len(captured)==1
        return ids,o,captured[0]
    def partial(self,ids,o,h,layer,edit):
        t=self.t; p=ids.shape[1]; positions,d=edit; cut=min(p+i for i in positions); assert 0<=cut<p
        cache=copy.deepcopy(o.past_key_values)
        assert all(not c.is_sliding and c.keys.shape[-2]==p for c in cache.layers)
        x=h[:,cut:].clone(); ix=t.tensor([p+i-cut for i in positions],device=self.device)
        x[0,ix]=(x[0,ix].float()+t.from_numpy(d).to(self.device)).to(x.dtype)
        cp=t.arange(cut,p,device=self.device); pi=cp[None,:]; rope=self.b.rotary_emb(x,pi)
        mask=t.zeros((1,1,p-cut,p),dtype=x.dtype,device=self.device)
        mask.masked_fill_(t.arange(p,device=self.device)[None,None,None,:]>cp[None,None,:,None],t.finfo(x.dtype).min)
        for j in range(layer+1,len(self.b.layers)):
            c=cache.layers[j];c.keys=c.keys[...,:cut,:].contiguous();c.values=c.values[...,:cut,:].contiguous()
            x=self.b.layers[j](x,attention_mask=mask,position_ids=pi,past_key_values=cache,use_cache=True,cache_position=cp,position_embeddings=rope)
            if isinstance(x,tuple):x=x[0]
        return self.model.lm_head(self.b.norm(x[:,-1:])),cache,cut
    def reference(self,ids,layer,edit):
        handle=self.hook(layer,[edit],ids.shape[1],0)
        try:o=self.model(input_ids=ids,use_cache=True,logits_to_keep=1,return_dict=True)
        finally:handle.remove()
        return o.logits,o.past_key_values
    def decode(self,logits,cache):
        seq=[]
        for j in range(self.max_new):
            token=logits[:,-1].argmax(-1);v=int(token.item());seq.append(v)
            if v in self.eos or j+1==self.max_new:break
            o=self.model(input_ids=token[:,None],past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True);logits=o.logits;cache=o.past_key_values
        return seq
    def recompute_cost(self,p,cut,layer):
        c=self.model.config;h=c.hidden_size;f=c.intermediate_size;d=c.head_dim if getattr(c,'head_dim',None) else h//c.num_attention_heads;q=c.num_attention_heads*d;k=c.num_key_value_heads*d
        return (c.num_hidden_layers-layer-1)*(2*(2*h*(q+k)+3*h*f)*(p-cut)+2*q*(p*(p+1)-cut*(cut+1)))+2*h*c.vocab_size
    def execute(self,r,layer,edit,check=False,force_full=False):
        t=self.t
        with t.inference_mode():
            ids,o,h=self.prefill(r,layer);p=ids.shape[1]; mode='partial';reason=''; parity=None
            try:
                if force_full:raise ValueError('model parity gate failed')
                logits,cache,cut=self.partial(ids,o,h,layer,edit)
                if check:
                    ref,rc=self.reference(ids,layer,edit)
                    diff=float((logits.float()-ref.float()).abs().max());same=bool(t.equal(logits.argmax(-1),ref.argmax(-1)))
                    a=self.decode(logits,copy.deepcopy(cache));b=self.decode(ref,rc)
                    parity=dict(max_logit_diff=diff,first_token_equal=same,greedy_equal=a==b,passed=same and a==b and diff<=0.25)
                    if not parity['passed']:return None,parity
                    return None,parity
            except (RuntimeError,ValueError,TypeError,AttributeError,AssertionError) as e:
                if check:return None,dict(passed=False,error=str(e)[:300])
                mode='full_fallback';reason=str(e)[:300];logits,cache=self.reference(ids,layer,edit);cut=0
            seq=self.decode(logits,cache);c=self.model.config;initial=logical_flops(c,p,1);decode=logical_flops(c,p,len(seq))-initial
            recompute=self.recompute_cost(p,cut,layer) if mode=='partial' else initial
            return dict(generation_ids=seq,response=self.tok.decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False),gen_mode=mode,prompt_tokens=p,generated_tokens=len(seq),generation_flops=recompute+decode,initial_prefill_flops=initial,recompute_flops=recompute,decode_flops=decode,cut=cut,fallback_reason=reason),parity
