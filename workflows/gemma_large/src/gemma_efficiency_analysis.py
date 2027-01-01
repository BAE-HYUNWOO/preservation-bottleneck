from tqdm.auto import tqdm
from pathlib import Path
import json, zipfile, ast
import pandas as pd
from .core_token_costs import cost
from .gemma_runtime import load_tokenizer
R=Path('/root/autodl-tmp/preservation-bottleneck')
def run():
 o=R/'results/gemma12b_stage18a';o.mkdir(parents=True,exist_ok=True)
 c=json.loads((R/'models/Gemma-3-12B-it/config.json').read_text())['text_config'];tok=load_tokenizer()
 b=pd.concat([pd.read_parquet(R/f'data/activations/gemma12b_stage10/{s}_generations.parquet') for s in ['core','external']]).set_index('id');assert b.index.is_unique
 eos={1,106};pad=tok.pad_token_id
 def length(ids):
  if isinstance(ids,str):ids=ast.literal_eval(ids)
  ids=list(ids)
  for i,v in enumerate(ids):
   if v in eos:return i+1
  while ids and ids[-1]==pad:ids.pop()
  return len(ids)
 bg={i:length(r.generated_ids) for i,r in b.iterrows()};assert min(bg.values())>=1
 g=pd.read_csv(R/'results/gemma12b_stage16/Generations.csv',keep_default_na=False);g['strength']=g.strength.round(6);assert not g.duplicated(['heldout','id','strength']).any()
 cache={(r.heldout,r.id,r.strength):min(64,len(tok.encode(r.response,add_special_tokens=False))+1) for r in g.itertuples()}
 d=pd.read_csv(R/'results/gemma12b_stage16_metrics/Predictions.csv');rows=[]
 for r in tqdm(d.itertuples(), total=len(d), desc='FLOPs', unit='row'):
  p=int(b.loc[r.id,'prompt_tokens']);n=bg[r.id];a=round(r.strength,6);source='actual baseline IDs'
  if r.hard_abstain:n=0;source='early exit'
  elif a:n=cache[r.heldout,r.id,a];source='retokenized + EOS estimate'
  extra=0
  if r.method.startswith(('Detector+','Hybrid+')):extra=2*c['hidden_size']*64+2*64*2
  rows.append(dict(heldout=r.heldout,id=r.id,role=r.role,method=r.method,weight=r.weight,prompt_tokens=p,decode_tokens=n,token_source=source,flops=cost(c,p,n)+extra,direct_flops=cost(c,p,bg[r.id])))
 x=pd.DataFrame(rows);e=pd.read_csv(R/'results/gemma12b_stage17/Predictions.csv');e['token_source']='stage17 legacy estimate';x=pd.concat([x,e[x.columns]],ignore_index=True);x.to_csv(o/'Items.csv',index=False)
 folds=[]
 for label,t in [('IID',x[x.role=='IID_Test']),('Core OOD',x[x.role=='OOD_Test']),('External OOD',x[x.role=='External_OOD']),('Combined OOD',x[x.role!='IID_Test'])]:
  for (h,m),v in t.groupby(['heldout','method']):
   f=(v.flops*v.weight).sum();base=(v.direct_flops*v.weight).sum();folds.append(dict(evaluation=label,heldout=h,method=m,flops=f,direct_flops=base,relative_flops=f/base))
 f=pd.DataFrame(folds);f.to_csv(o/'Fold.csv',index=False);s=f.groupby(['evaluation','method'],as_index=False).relative_flops.mean();s.to_csv(o/'Figure4_FLOPs.csv',index=False)
 x.groupby(['method','role','token_source']).size().rename('n').to_csv(o/'Token_Coverage.csv');(o/'Manifest.json').write_text(json.dumps({'formula':'legacy full causal attention, unpadded, equal fold mean of weighted ratios','stage17':'reused estimates; denominator not recomputed','excluded':'adaptive head cost, sliding window correction, padding, offline fitting','oracle':'diagnostic only, not deployable'},indent=2));(o/'Model_Text_Config.json').write_text(json.dumps(c,indent=2))
 target=R.parent/'Gemma12B_18A_FLOPs_Audit.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.is_file():z.write(p,p.name)
 print(s.to_string(index=False));print('AUDIT:',target)
