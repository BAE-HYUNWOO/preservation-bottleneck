from pathlib import Path
import json, sqlite3, zipfile, fcntl
import numpy as np,pandas as pd,h5py
from concurrent.futures import ThreadPoolExecutor,as_completed
from sklearn.metrics import f1_score
from . import qwen_large_core_baselines as X
X.ThreadPoolExecutor=ThreadPoolExecutor; X.as_completed=as_completed
E,D,C=X.E,X.D,X.C

def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root); out=root/'results/qwen8/external27';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)

def execute(root,out,maximum,workers):
 src=root/'results/qwen8/external20'; md=src/'full/qwen8'; act=root/'data/activations/qwen8_external'
 dp=root/'data/external/Dataset.parquet'; bp=root/'data/banks/qwen8_external/baseline.parquet'
 d=pd.read_parquet(dp);base=pd.read_parquet(bp).set_index('id');meta=json.loads((act/'complete.json').read_text())
 assert len(d)==len(base)==800 and d.id.is_unique and base.index.is_unique and set(d.id)==set(base.index)
 assert D.filehash(dp)==meta['dataset_sha256'] and base.baseline_signature.eq(meta['signature']).all()
 d['original_gold_answers']=d.gold_answers.map(C.list_value);d['gold_answer']=[a[0] if y else 'ABSTAIN' for a,y in zip(d.original_gold_answers,d.answerable)]
 rows={r['id']:dict(r,answerable=bool(r['answerable'])) for r in d.to_dict('records')};ids=sorted(rows)
 assert set(d.benchmark.str.lower())=={'newsqa','qasper'} and (d.groupby(['benchmark','answerable']).size()==200).all()
 folds=sorted(p.name for p in md.iterdir() if p.is_dir() and (p/'CAA/Frozen.json').exists());assert len(folds)==4
 assert len(list(md.glob('*/*/Test_Results.csv')))==20
 prompts={p.stem:p.read_text().rstrip() for p in (root/'prompts/external_baselines').glob('*.txt')}
 frozen_paths=[p for f in folds for p in (md/f).rglob('*') if p.name in {'Frozen.json','CAA_Vector.npy','Lavi_Vector.npy'}]
 for f in folds:
  for rel in ['CAA/CAA_Vector.npy','CAA/Frozen.json','P(True)/Frozen.json','Lavi_shared/Lavi_Vector.npy','Lavi_shared/Frozen.json','Ans._steer./Frozen.json']:
   assert (md/f/rel).is_file(),md/f/rel
 stamp=D.sha([D.filehash(p) for p in [dp,bp,act/'complete.json',Path(__file__),Path(X.__file__),Path(E.__file__),*sorted(frozen_paths)]]+[prompts,maximum])
 mp=out/'Manifest.json'
 if mp.exists():assert json.loads(mp.read_text())['stamp']==stamp
 else:D.atomic_json(mp,dict(stamp=stamp,protocol='Frozen external transfer only',frozen={str(p.relative_to(md)):D.filehash(p) for p in frozen_paths}))
 with h5py.File(act/'hidden_states.h5','r') as h:
  hid=h['id'].asstr()[:].tolist();assert set(hid)==set(ids) and h['done'][:].all() and h.attrs['signature']==meta['signature']
  recs={i:json.loads(r) for i,r in zip(hid,h['records'].asstr()[:])};assert all(recs[i]['response']==base.loc[i,'response'] and recs[i]['prompt_ids'][-9:]==X.SUFFIX for i in ids)
  flags={}
  for f in folds:
   cfg=json.loads((md/f/'Lavi_shared/Frozen.json').read_text());v=np.load(md/f/'Lavi_shared/Lavi_Vector.npy');l=int(cfg['layer']);pos=int(cfg['position']);x=np.asarray(h['hidden_states'][:,l,pos,:],np.float32);flags[f]=dict(zip(hid,x@(v/np.linalg.norm(v))>=cfg['threshold']))
 db=D.DB(out/'cache.sqlite',stamp);jd=sqlite3.connect(out/'judge.sqlite');jd.execute('create table if not exists judge(k text primary key,v text)')
 try:
  g=X.GPU(root,'qwen8',recs,maximum,prompts,db)
  for i in ids:
   assert g.prompt(prompts['lavi_abstention'].format(context=rows[i]['context'],question=rows[i]['question'].strip()))==g.base(i)
  for method in X.METHODS:
   for f in folds:
    name=method.replace(' ','_').replace('+','plus');dest=out/f/name;dest.mkdir(parents=True,exist_ok=True);final=dest/'Test_Results.csv'
    if final.exists():
     a=pd.read_csv(final);assert len(a)==800 and set(a.id)==set(ids) and a.id.is_unique;continue
    print('START EXTERNAL',f,method,flush=True);p=md/f/name
    cfg=json.loads((p/'Frozen.json').read_text()) if (p/'Frozen.json').exists() else {}
    if method=='CoT':result=g.cot(ids,rows)
    elif method=='P(True)':
     pt=g.ptrue(ids,rows);t=cfg['threshold'];result={i:E.hard(g,i,i in pt and pt[i]['score']<t,pt.get(i,{}).get('extra',0)) for i in ids}
    elif method=='CAA':result=g.edited('caa',f,ids,cfg['layer'],np.load(p/'CAA_Vector.npy'),cfg['strength'])
    elif method=='Ans. steer.':result=g.edited('lavi',f,ids,cfg['layer'],np.load(md/f/'Lavi_shared/Lavi_Vector.npy'),cfg['strength'],pos=cfg['position'])
    elif method=='Lavi + HA':
     result={}
     for i in ids:
      flag=bool(flags[f][i]);z=E.hard(g,i,flag,2*g.config['hidden_size'])
      if flag:z.update(flops=E.F.cost(g.config,len(g.base(i)),0)+2*g.config['hidden_size'],decode_tokens=0,generation_ids=[])
      result[i]=z
    else:raise ValueError(method)
    j=X.judge(root,dest/'Test','qwen8',{'test':result},rows,base,jd,workers)['test'];records=[]
    for i in ids:
     v=result[i];records.append(dict(model='qwen8',heldout=f,protocol='External',method=method,id=i,benchmark=rows[i]['benchmark'],gold_a=rows[i]['answerable'],before=base.loc[i,'outcome'],after=j[i],response=v['response'],flops=v['flops'],direct_flops=g.baseline(i)['flops'],prompt_tokens=v['prompt_tokens'],decode_tokens=v['decode_tokens']))
    D.atomic_csv(final,pd.DataFrame(records));D.atomic_json(dest/'Frozen.json',cfg);print('COMPLETE EXTERNAL',f,method,flush=True);summarize(root,out,src)
 finally:jd.close();db.close()
 summarize(root,out,src)
 assert len(list(out.glob('*/*/Test_Results.csv')))==20

def summarize(root,out,src):
 a=pd.concat([pd.read_csv(p,keep_default_na=False) for p in out.glob('*/*/Test_Results.csv')],ignore_index=True);assert not a.duplicated(['heldout','method','id']).any();D.atomic_csv(out/'Item_Results.csv',a)
 core=pd.read_csv(src/'Item_Results.csv',keep_default_na=False);core=core[core.protocol=='OOD_Test'].copy();core['weight']=1.;a['weight']=.25
 def metric(g):
  w=g.weight.to_numpy();b=g.before.isin(X.GOOD);v=g.after.isin(X.GOOD)
  return dict(effective_n=w.sum(),accuracy=100*np.average(v,weights=w),macro_f1=100*f1_score(~g.gold_a.astype(bool),g.after.isin(E.ABS),average='macro',sample_weight=w,zero_division=0),repair=w[~b&v].sum(),harm=w[b&~v].sum(),relative_flops=np.sum(w*g.flops)/np.sum(w*g.direct_flops))
 report=[]
 for method,g in a.groupby('method'):
  if g.heldout.nunique()!=4:continue
  assert len(g)==3200
  for label,z in [('External',g),*list(g.groupby('benchmark')),('Combined_OOD',pd.concat([core[core.method==method],g],ignore_index=True))]:report.append(dict(method=method,scope=label,**metric(z)))
 D.atomic_csv(out/'Metrics.csv',pd.DataFrame(report))
 target=root.parent/'Qwen3_8B_27_External_Transfer_Audit.zip';tmp=target.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in {'.csv','.json'}:z.write(p,p.relative_to(out))
  z.write(__file__,'src/qwen_large_external_baselines.py')
 tmp.replace(target);print('COMPLETE METHOD-FOLDS',len(list(out.glob('*/*/Test_Results.csv'))),'/20',target,flush=True)
