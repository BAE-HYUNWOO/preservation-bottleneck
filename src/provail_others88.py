import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from . import provail_acquisition as A
from .provail_new87 import keys

def split(root=A.ROOT):
 root=Path(root); src=root/'data/steering87/Dataset.parquet'; out=root/'data/others88'; out.mkdir(parents=True,exist_ok=True)
 d=pd.read_parquet(src).sort_values('id').reset_index(drop=True)
 old=pd.read_parquet(root/'data/splits/Final_Dataset.parquet')
 assert len(d)==2000 and d.id.is_unique and len(old)==2000
 assert set(d.id).isdisjoint(old.id)
 oldkeys=set().union(*(keys(r) for r in old.to_dict('records')))
 assert not any(keys(r)&oldkeys for r in d.to_dict('records'))
 strata=[(b,a) for b in A.BENCHMARKS for a in (False,True)]
 assert Counter(zip(d.benchmark,d.answerable))==Counter({s:250 for s in strata})
 # Excluded rows are never used in any experiment. Preserve group IDs for later splitting.
 assert d.group_id.notna().all()
 rng=np.random.default_rng(88)
 d['split']='Excluded'
 for b,a in strata:
  ix=d.index[(d.benchmark==b)&(d.answerable==a)].to_numpy()
  d.loc[rng.choice(ix,size=200,replace=False),'split']='Others'
 assert Counter(zip(d.benchmark,d.answerable,d.split))==Counter({(b,a,s):v for b,a in strata for s,v in [('Others',200),('Excluded',50)]})
 d['cv_fold']=d.split.map({'Others':0,'Excluded':-1})
 active=d[d.split!='Excluded'].copy(); excluded=d[d.split=='Excluded'].copy()
 active.to_parquet(out/'Dataset.parquet',index=False); excluded.to_parquet(out/'Excluded.parquet',index=False)
 active.to_csv(out/'Review.csv',index=False)
 print(d.groupby(['benchmark','answerable','split']).size().to_string(),flush=True)
 (out/'Audit.json').write_text(json.dumps({'active':len(active),'excluded':len(excluded),'old_overlap':0,'seed':88,'selection':'stratified_without_replacement','excluded_used':False,'shared_excluded_groups':int(len(set(active.group_id)&set(excluded.group_id)))},indent=2))
 return active

def run(root=A.ROOT):
 root=Path(root); path=root/'data/others88/Dataset.parquet'; out=root/'results/others88_hidden_only'
 if path.exists():
  d=pd.read_parquet(path)
 else: d=split(root)
 assert len(d)==1600 and d.id.is_unique
 assert d.groupby('group_id').split.nunique().max()==1
 assert Counter(zip(d.benchmark,d.answerable,d.split))==Counter({(b,a,s):v for b in A.BENCHMARKS for a in (False,True) for s,v in [('Others',200)]})
 rows=[]
 required={"id","benchmark","context","question","answerable","gold_answer","original_gold_answers","split","cv_fold","context_id","group_id"}
 assert required <= set(d), required-set(d)
 for raw in d.sort_values('id').to_dict('records'):
  r={k:raw[k] for k in required}
  assert str(r['answerable']).lower() in ('true','false','0','1')
  r['answerable']=str(r['answerable']).lower() in ('true','1')
  r['cv_fold']=int(r['cv_fold'])
  r['original_gold_answers']=list(dict.fromkeys(str(x) for x in A.list_value(r['original_gold_answers']) if str(x).strip()))
  for k in required-{'answerable','cv_fold','original_gold_answers'}:
   assert isinstance(r[k],str) and r[k].strip(), k
  assert (r['gold_answer']=='ABSTAIN') == (not r['answerable'])
  rows.append(r)
 print('Dataset SHA256:', A.digest(rows), flush=True)
 from . import provail_hidden88 as mod
 mod.load_rows=lambda *args,**kwargs: rows
 mod.run_acquisition(root=root,dataset_path=path,output_dir=out,models=('llama','qwen'))
