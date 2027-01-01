from pathlib import Path
import json,zipfile,sqlite3
import pandas as pd
import numpy as np

from functools import lru_cache

@lru_cache(maxsize=1)
def _gemma_vocab_size():
 from transformers import AutoConfig
 cfg = AutoConfig.from_pretrained(
  '/root/autodl-tmp/preservation-bottleneck/models/Gemma-3-12B-it',
  local_files_only=True
 )
 v = getattr(cfg.text_config, 'vocab_size', None)
 if v is None:
  v = getattr(cfg, 'vocab_size', None)
 assert v is not None
 return int(v)

def cost(c,p,g):
 c = dict(c)
 if 'vocab_size' not in c:
  c['vocab_size'] = _gemma_vocab_size()

 d=c['hidden_size']; f=c['intermediate_size']; l=c['num_hidden_layers']; q=c['num_attention_heads']*c.get('head_dim',d//c['num_attention_heads']); k=c['num_key_value_heads']*c.get('head_dim',d//c['num_attention_heads']); v=c['vocab_size']
 t=p+max(g-1,0); n=max(g-1,0)
 return l*(2*t*(2*d*q+2*d*k+3*d*f)+4*q*(p*(p+1)/2+n*p+n*(n+1)/2))+2*d*v*max(g,1)

def run(root):
 root=Path(root); out=root/'results/flops58_v1';out.mkdir(parents=True,exist_ok=True)
 a=pd.read_csv(root/'results/main57_v1/Item_Results.csv',keep_default_na=False); assert len(a)==19200 and not a.duplicated(['model','heldout','protocol','id','method']).any()
 rows=[]
 for m,name in [('llama','Llama-3.2-3B-Instruct'),('qwen','Qwen3-4B')]:
  c=json.loads((Path('/root/rlads_models')/name/'config.json').read_text()); b=pd.read_csv(root/'results/baseline_v1'/m/'baseline_review.csv',keep_default_na=False).set_index('id');assert b.index.is_unique
  for h,group in a[a.model.eq(m)].groupby('heldout'):
   dest=root/'results/main57_v1'/m/h; plan=pd.read_csv(dest/'Policy_Plan.csv').set_index('id'); cache={}
   with sqlite3.connect((dest/'generation.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
    cache={k:json.loads(v) for k,v in db.execute('select key,result from edits')}
   for r in group.itertuples(index=False):
    base=b.loc[r.id];p=int(r.prompt_tokens);assert p==int(base.prompt_length); bg=int(base.generation_length); assert bg>=1
    g=bg; source='baseline actual'; extra=0; full=cost(c,p,bg)
    if r.method=='Detector + HA':
     extra=2*c['hidden_size']*64+2*64*2
     if r.alert: g=0
    elif r.method=='Utility-opt. fixed' and r.strength:
     extra=c['hidden_size']*(2 if m=='llama' else 1)
     if r.protocol=='IID_Test' and plan.loc[r.id,'edit_key'] in cache:
      rec=cache[plan.loc[r.id,'edit_key']]; assert rec['response']==r.response;g=len(rec['generation_ids']);source='IID cached ids'
     else:g=min(64,int(r.response_tokens)+1);source='retokenized + assumed EOS'
    if g==0:source='early exit'; est=cost(c,p,0)+extra
    else:est=cost(c,p,g)+extra
    # Alternative HA implementation: generate first, then replace.
    replay=full+extra if r.method=='Detector + HA' else est
    rows.append(dict(model=m,heldout=h,protocol=r.protocol,id=r.id,method=r.method,prompt_tokens=p,decode_tokens=g,token_source=source,flops=est,flops_posthoc_HA=replay,direct_flops=full))
 x=pd.DataFrame(rows);x.to_csv(out/'Items.csv',index=False)
 f=x.groupby(['model','heldout','protocol','method'],as_index=False)[['flops','flops_posthoc_HA','direct_flops']].sum();f['relative_flops']=f.flops/f.direct_flops;f['relative_flops_posthoc_HA']=f.flops_posthoc_HA/f.direct_flops;f.to_csv(out/'Fold.csv',index=False)
 s=f.groupby(['model','protocol','method'],as_index=False)[['relative_flops','relative_flops_posthoc_HA']].mean();s.to_csv(out/'MainTable_FLOPs.csv',index=False)
 x.groupby(['model','protocol','method','token_source']).size().rename('n').to_csv(out/'Token_Coverage.csv')
 (out/'Manifest.json').write_text(json.dumps(dict(metric='estimated unpadded per-item inference FLOPs; equal fold mean of ratios of sums',ha='full prefill then early exit; alternative posthoc column',attention='causal triangular, KV cached',lm_head='last position only',excluded='norm, activation, softmax, RoPE, memory movement, offline costs, padding',ood_steer='retokenized response + assumed EOS capped at 64'),indent=2))
 target=root.parent/'ProVAIL_58_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():z.write(p,p.name)
 print(s.to_string(index=False));print('SAVED',target)
