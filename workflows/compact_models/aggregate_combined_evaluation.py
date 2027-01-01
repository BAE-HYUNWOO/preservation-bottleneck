from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

R=Path.cwd(); O=R/'results/extensions/final400/metrics29'; O.mkdir(parents=True,exist_ok=True)
F=R/'results/extensions/final400'
lengths=pd.read_parquet(R/'data/banks/token_lengths.parquet')
ext=pd.read_csv(F/'evaluation19/Predictions.csv'); plan=pd.read_csv(F/'steering17/Policy_Plan.csv'); gen=pd.read_csv(F/'steering17/Generations.csv',keep_default_na=False)
assert gen.edit_key.is_unique
plan=plan.merge(gen[['edit_key','generation_ids']],on='edit_key',how='left',validate='many_to_one')
assert not plan.duplicated(['model','heldout','id','method']).any()
rows=[]
for m,stage,name in [('llama','full116_pilot_v1','Llama-3.2-3B-Instruct'),('qwen','full142_qwen_v1','Qwen3-4B')]:
 c=json.loads((R/'configs/model_architectures'/f'{m}.json').read_text()); d=c['hidden_size']; L=c['num_hidden_layers']; q=c['num_attention_heads']*c.get('head_dim',d//c['num_attention_heads']); k=c['num_key_value_heads']*c.get('head_dim',d//c['num_attention_heads']); w=2*(2*d*q+2*d*k+3*d*c['intermediate_size']); head=2*d*c['vocab_size']
 def prefill(p): return L*(w*p+2*q*p*(p+1))
 def cost(p,g):
  n=max(g-1,0); return L*(w*(p+n)+4*q*(p*(p+1)/2+n*p+n*(n+1)/2))+head*g
 b=lengths[lengths.model.eq(m)].set_index('id'); assert b.index.is_unique
 eb=pd.read_csv(F/'baseline13'/m/'baseline_review.csv').set_index('id'); assert eb.index.is_unique
 for H in ['musique','nq','repliqa','squad2']:
  a=pd.read_csv(R/'results'/stage/'Combined_Predictions.csv'); a=a[a.heldout.eq(H)&a.role.isin(['OOD_Test','IID_Test'])&a.method.ne('Oracle')].copy(); a['model']=m
  e=ext[ext.model.eq(m)&ext.heldout.eq(H)].copy(); assert len(a)==9800 and len(e)==11200
  sel=pd.read_csv(R/'artifacts/frozen'/m/'adaptive/Frozen_Selections.csv').set_index('heldout').loc[H]
  bank=pd.read_parquet(R/'data/banks'/f'steering_{m}.parquet'); bank=bank[bank.heldout.eq(H)&bank.layer.eq(sel.layer)&bank.scope.eq(sel.scope)]
  lookup={}
  for r in bank.itertuples():
   key=(r.id,round(float(r.strength),8)); v=str(r.response)
   if key in lookup: assert lookup[key]==v,key
   lookup[key]=v
  tok=AutoTokenizer.from_pretrained('/root/rlads_models/'+name,local_files_only=True)
  ep=plan[plan.model.eq(m)&plan.heldout.eq(H)].set_index(['id','method']); cache={}
  for external,frame,base in [(False,a,b),(True,e,eb)]:
   for r in frame.itertuples():
    p=int(base.loc[r.id,'prompt_length']); bg=int(base.loc[r.id,'generation_length']); assert p>0 and bg>0
    method=r.method; ha=bool(r.alert) and (method=='Detector+HA' or method.startswith('HA_U+')); edit=bool(r.intervention) and not ha and method not in ['Vanilla','Detector+HA']; g=bg; token_source='baseline actual'; strength=0.
    if ha: g=0; token_source='early exit'
    elif edit:
     core=method.removeprefix('HA_U+').removesuffix('_A').removesuffix('_U')
     if external:
      v=ep.loc[(r.id,core)]; strength=float(v.strength); assert strength!=0; g=len(json.loads(v.generation_ids)); token_source='actual generated ids'
     else:
      strength=float(r.strength); assert strength!=0; key=(r.id,round(strength,8)); assert key in lookup,(m,key,sel.layer,sel.scope)
      if key not in cache: cache[key]=min(64,len(tok.encode(lookup[key],add_special_tokens=False))+1)
      g=cache[key]; token_source='retokenized + assumed EOS'
    replay=edit and ('Adaptive' in method or method.endswith(('_A','_U')))
    flops=cost(p,g)+int(replay)*prefill(p)
    rows.append(dict(model=m,heldout=H,role=('OOD_Test' if external else r.role),external=external,benchmark=r.benchmark,id=r.id,method=method,answerable=bool(r.answerable),outcome=r.outcome,correct=bool(r.correct),prompt_tokens=p,decode_tokens=g,baseline_decode_tokens=bg,token_source=token_source,strength=strength,ha=ha,edit=edit,replay=replay,flops=flops,direct_flops=cost(p,bg)))
x=pd.DataFrame(rows)
assert len(x)==168000, len(x)
assert not x.duplicated(['model','heldout','role','id','method']).any()
x['decision_answer']=x.outcome.isin(['CorrectA','WrongA','AnsU'])
x['weight']=np.where(x.external,.25,1.)
def summary(g):
 w=g.weight; y=g.answerable; a=g.decision_answer
 tp=w[y&a].sum(); tn=w[~y&~a].sum(); fp=w[~y&a].sum(); fn=w[y&~a].sum()
 return pd.Series(dict(n=len(g),effective_n=w.sum(),accuracy=100*(w*g.correct).sum()/w.sum(),decision_macro_f1=100*f1_score(y,a,sample_weight=w,average='macro',labels=[False,True],zero_division=0),rFLOPs=(w*g.flops).sum()/(w*g.direct_flops).sum(),tp=tp,tn=tn,fp=fp,fn=fn))
keys=['model','method']; o=x[x.role.eq('OOD_Test')]; orig=x[~x.external]
fold=o.groupby(keys+['heldout']).apply(summary).reset_index()
main=o.groupby(keys).apply(summary).reset_index(); main=main.merge(fold.groupby(keys).rFLOPs.mean().rename('rFLOPs_equal_fold').reset_index(),on=keys)
assert (main.effective_n==2400).all()
oldfold=orig.groupby(keys+['role','heldout']).apply(summary).reset_index()
old=orig.groupby(keys+['role']).apply(summary).reset_index().merge(oldfold.groupby(keys+['role']).rFLOPs.mean().rename('rFLOPs_equal_fold').reset_index(),on=keys+['role'])
ref=pd.read_csv(R/'results/reproduction159/flops/Recomputed_FLOPs.csv')
parity=old.merge(ref[['model','method','role','two_rFLOPs']],on=keys+['role'],validate='one_to_one'); parity['delta']=parity.rFLOPs_equal_fold-parity.two_rFLOPs
for name,df in [('OOD_Main',main),('OOD_By_Benchmark',o.groupby(keys+['benchmark']).apply(summary).reset_index()),('OOD_By_Fold',fold),('Original_Parity',parity),('Original_By_Fold',oldfold),('Items',x)]:df.to_csv(O/(name+'.csv'),index=False)
(O/'Protocol.json').write_text(json.dumps(dict(external_weight=.25,original_weight=1,primary_rflops='weighted total ratio',alternative='equal fold ratio',historical_parity='compare against two_rFLOPs; differences retained',f1='pooled weighted decision macro F1; invalid non-answer'),indent=2))
with zipfile.ZipFile(R.parent/'Benchmark_Extension_29_Metrics.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.glob('*'):
  if p.is_file():z.write(p,p.name)
 z.write(Path(__file__),Path(__file__).name)
print(main.to_string(index=False)); print('MAX HISTORICAL FLOPS DELTA',parity.delta.abs().max());print('COMPLETE')
