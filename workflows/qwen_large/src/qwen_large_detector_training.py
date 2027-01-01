import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import json,time,zipfile,hashlib,fcntl
from pathlib import Path
import numpy as np,pandas as pd,h5py,joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,f1_score,log_loss,roc_curve
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1]; SCOPES={**{f'T{k}':list(range(12-k,12)) for k in range(1,9)},'T':list(range(3,12)),**{f'Q{k}+T':list(range(3-k,12)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def metrics(y,s,t=.5):
 return dict(auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),ba=balanced_accuracy_score(y,s>=t),macro_f1=f1_score(y,s>=t,average='macro'),log_loss=log_loss(y,s,labels=[0,1]))
def run(root=ROOT,workers=12):
 root=Path(root); out=root/'results/qwen8/detector';out.mkdir(parents=True,exist_ok=True)
 with open(out/'.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  execute(root,out,workers)
def execute(root,out,workers):
 jp=root/'data/banks/qwen8/baseline.parquet'; rp=root/'data/activations/qwen8/complete.json'; mp0=root/'data/splits98/LODO_Split_Manifest.csv'; bp=root/'data/splits98/Base_Split.csv'
 d=pd.read_parquet(jp);assert set(d.model)=={'qwen8'};d=d.sort_values('id').reset_index(drop=True)
 assert len(d)==3600 and d.id.is_unique
 assert sha(root/'data/splits98/Dataset.parquet')=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
 assert sha(mp0)=='29299ac6af39d1c292377cba17168edf034f29bedd8875998a6fb04dd83b0c6e'
 assert sha(bp)=='07b57bffbafea4183c3af043eab84d2fd7b873ede32f9cfe1acf4fc9fee5cd9b'
 for c in ['answerable','correct']:
  assert d[c].astype(str).str.lower().isin(['true','false','0','1']).all();d[c]=d[c].astype(str).str.lower().isin(['true','1'])
 y=(~d.answerable).astype(int).to_numpy();domains=sorted(d.benchmark.unique());assert len(domains)==4
 reg=d[['id','row_index']].rename(columns={'row_index':'row'}).copy();reg['path']=str(root/'data/activations/qwen8/hidden_states.h5');assert reg.id.is_unique and set(reg.id)==set(d.id)
 base=pd.read_csv(bp);assert base.id.is_unique and set(base.id)==set(d.id)
 assert d[['benchmark','answerable']].equals(base.set_index('id').loc[d.id,['benchmark','answerable']].reset_index(drop=True))
 assert base.groupby(['benchmark','base_role','answerable']).size().to_dict()=={(t,r,a):n for t in domains for r,n in [('Train',200),('Validation',100),('Calibration',100),('Test',50)] for a in (True,False)}
 m=pd.read_csv(mp0);assert len(m)==14400 and not m.duplicated(['heldout','id']).any()
 lookup=pd.Series(d.index,index=d.id);plans={}; manifests=[]
 for t in domains:
  f=m[m.heldout==t].copy();assert set(f.id)==set(d.id)
  f=f.drop(columns=['benchmark','answerable','group_id','context_id','question_hash','component','base_role','ood_extra','ood_selected'],errors='ignore').merge(base,on='id',validate='one_to_one')
  expected=np.where(f.benchmark==t,np.where(f.ood_selected,'OOD_Test','Unused'),np.where(f.base_role=='Test','IID_Test',f.base_role))
  assert np.array_equal(f.role,expected),(t,f.role.unique())
  for key in ['component','group_id','context_id','question_hash']:
   # Heldout unused can share a component only if the original split permits it; active roles cannot.
   assert f[f.role!='Unused'].groupby(key).role.nunique().max()==1,(t,key)
  p={}
  for role,n in [('Train',1200),('Validation',600),('Calibration',600),('IID_Test',300),('OOD_Test',400),('Unused',500)]:
   ix=lookup.loc[f.loc[f.role==role,'id']].to_numpy();assert len(ix)==n and y[ix].sum()==n//2,(t,role)
   if role!='Unused':p['Selection' if role=='Validation' else role]=ix
  plans[t]=p;manifests.append(f)
 manifest=pd.concat(manifests);manifest.to_csv(out/'Split_Manifest.csv',index=False);manifest.groupby(['heldout','role','benchmark','answerable']).size().rename('n').reset_index().to_csv(out/'Split_Balance.csv',index=False)
 stamp=dict(scopes=SCOPES,judge=sha(jp),registry=sha(rp),split=sha(mp0),base=sha(bp),code=sha(__file__),inputs=[])
 files=[];pairs=[];pre=[]
 for path,g in reg.groupby('path'):
  path=Path(path);h=h5py.File(path,'r');files.append(h);ids=h['id'].asstr()[:];ix=g.row.to_numpy(dtype=int);assert len(set(ix))==len(ix) and min(ix)>=0 and max(ix)<len(ids)
  assert h['hidden_states'].shape==(len(ids),36,12,4096) and h['hidden_states'].dtype==np.float16
  assert np.array_equal(ids[ix],g.id.to_numpy()) and h['done'][:][ix].all()
  assert set(d.baseline_signature)=={str(h.attrs['signature'])}
  pairs.append(sorted(zip(ix,lookup.loc[g.id].to_numpy())))
  stamp['inputs'].append(dict(path=str(path),signature=str(h.attrs['signature']),size=path.stat().st_size,mtime=path.stat().st_mtime_ns));pre.append(dict(path=str(path),shape=str(h['hidden_states'].shape),active=len(g),done=True))
 pd.DataFrame(pre).to_csv(out/'Hidden_Preflight.csv',index=False)
 mp=out/'manifest.json'
 if mp.exists():assert json.loads(mp.read_text())==stamp,'Input/code changed; use fresh output directory'
 else:mp.write_text(json.dumps(stamp,indent=2))
 # Stream one layer at a time, no multi-GB persistent feature cache.
 print('PREFLIGHT PASS',flush=True)
 cache=np.empty((len(d),36,12,4096),dtype=np.float16)
 for h,pp in zip(files,pairs):
  for k in range(0,len(pp),32):
   ix,di=zip(*pp[k:k+32]);v=h['hidden_states'][list(ix)];assert np.isfinite(v).all();cache[list(di)]=v
   if k%320==0:print(f'[H5 LOAD] {k}/{len(pp)}',flush=True)
 def pool(l,mode='mean',scopes=SCOPES):
  arrays={s:np.empty((len(d),4096),np.float32) for s in scopes}
  for k in range(0,len(d),128):
   x=cache[k:k+128,l].astype(np.float32)
   for s,pos in scopes.items():
    v=x[:,pos,:];arrays[s][k:k+len(x)]=v.mean(1) if mode=='mean' else v.max(1) if mode=='max' else v[:,-1,:]
  return arrays
 def subset(idx,n):
  cells=[idx[(d.benchmark.to_numpy()[idx]==b)&(y[idx]==a)] for b in sorted(set(d.benchmark.iloc[idx])) for a in (0,1)]
  assert n%len(cells)==0
  return np.concatenate([np.random.default_rng(42).permutation(c)[:n//len(cells)] for c in cells])
 def transform(a,mode):
  if mode=='scalar':
   mu=a.mean(0);sd=float(np.sqrt(np.mean((a-mu)**2)));assert sd>0;return mu,sd,None
  if mode=='standard':return 0,1,StandardScaler().fit(a)
  if mode=='l2':return 0,1,Normalizer().fit(a)
  return 0,1,None
 def apply(x,pack):
  z=(x-pack['mu'])/pack['sd'];return pack['transformer'].transform(z) if pack['transformer'] is not None else z
 def fit(t,l,s,x,cfg,stage,nt,nv):
  if stage==4:
   dest=out/t/f'{l}_{s}.joblib'
   if dest.exists():return joblib.load(dest)['row']
  kind,width,param,pm,nm=cfg;p=plans[t];tr=subset(p['Train'],nt);se=subset(p['Selection'],nv);a=x[tr];mu,sd,tf=transform(a,nm)
  assert (kind,width,param)==('MLP',64,.01)
  clf=MLPClassifier(hidden_layer_sizes=(64,),activation='relu',solver='adam',alpha=.01,max_iter=100,random_state=42,early_stopping=False)
  pack=dict(clf=clf,mu=mu,sd=sd,transformer=tf);clf.fit(apply(a,pack),y[tr]);row=dict(heldout=t,layer=l,scope=s,kind=kind,width=width,param=param,pooling=pm,normalization=nm,config=json.dumps(cfg),n_train=nt,n_valid=nv)
  for name,idx in [('train',tr),('selection',se)]:row.update({name+'_'+k:v for k,v in metrics(y[idx],clf.predict_proba(apply(x[idx],pack))[:,1]).items()})
  if stage==4:
   dest=out/t/f'{l}_{s}.joblib';dest.parent.mkdir(exist_ok=True);tmp=dest.with_suffix('.tmp');joblib.dump(dict(pack,row=row),tmp);tmp.replace(dest)
  return row
 def screen(stage,cfgs,layers,ss,nt,nv):
  dest=out/f'Stage{stage}_Metrics.csv';total=len(cfgs)*len(layers)*len(ss)*4;rows=[];start=time.monotonic()
  if dest.exists():
   r=pd.read_csv(dest);assert len(r)==total;return r
  print(f'[STAGE {stage}] {total} fits | train={nt} valid={nv}',flush=True)
  with threadpool_limits(1),ThreadPoolExecutor(max_workers=workers) as ex:
   for l in layers:
    for pm in sorted(set(c[3] for c in cfgs)):
     arrays=pool(l,pm,ss);jobs=[ex.submit(fit,t,l,s,arrays[s],c,stage,nt,nv) for t in domains for s in ss for c in cfgs if c[3]==pm]
     for f in as_completed(jobs):
      rows.append(f.result());n=len(rows)
      if n%10==0 or n==total:print(f'[TRAIN {stage}] {n}/{total} ({n/total:.1%}) ETA {(time.monotonic()-start)/n*(total-n)/60:.1f}m',flush=True)
  r=pd.DataFrame(rows);tmp=dest.with_suffix('.tmp');r.to_csv(tmp,index=False);tmp.replace(dest);return r
 ss={s:SCOPES[s] for s in ['T1','T','Q3+T']};layers=[8,18,28]
 configs=[('MLP',64,.01,p,n) for p in ['mean','last','max'] for n in ['scalar','standard','l2','none']]
 r1=screen(1,configs,layers,ss,300,150)
 choices={}
 for t in domains:
  q=r1[r1.heldout==t].groupby('config').selection_auroc.max().reset_index().sort_values(['selection_auroc','config'],ascending=[False,True]);choices[t]=tuple(json.loads(q.iloc[0].config))
 (out/'Stage_Selections.json').write_text(json.dumps(choices,indent=2));print('FROZEN PROCESSING',choices,flush=True)
 rows=[];start=time.monotonic();total=4*36*len(SCOPES)
 with threadpool_limits(1),ThreadPoolExecutor(max_workers=workers) as ex:
  for l in range(36):
   for pm in sorted({c[3] for c in choices.values()}):
    arrays=pool(l,pm);jobs=[ex.submit(fit,t,l,s,arrays[s],choices[t],4,1200,600) for t in domains if choices[t][3]==pm for s in SCOPES]
    for f in as_completed(jobs):
     rows.append(f.result());n=len(rows)
     if n%10==0 or n==total:print(f'[TRAIN 2] {n}/{total} ({n/total:.1%}) ETA {(time.monotonic()-start)/n*(total-n)/60:.1f}m',flush=True)
 r=pd.DataFrame(rows);r['auroc_gap']=r.train_auroc-r.selection_auroc;r.to_csv(out/'Candidate_Metrics.csv',index=False)
 frozen=[];pred=[];reports=[]
 for t,p in plans.items():
  win=r[r.heldout==t].sort_values(['selection_auroc','layer','scope'],ascending=[False,True,True]).iloc[0];l=int(win.layer);s=win.scope;pack=joblib.load(out/t/f'{l}_{s}.joblib');x=pool(l,choices[t][3],{s:SCOPES[s]})[s];score=lambda idx:pack['clf'].predict_proba(apply(x[idx],pack))[:,1];ca=p['Calibration'];fpr,tpr,th=roc_curve(y[ca],score(ca));threshold=float(th[np.argmax(tpr-fpr)]);pack['threshold']=threshold;pack['pooling']=choices[t][3];pack['normalization']=choices[t][4];pack['scope_positions']=SCOPES[s];joblib.dump(pack,out/t/'Frozen_Probe.joblib');frozen.append(dict(heldout=t,layer=l,scope=s,threshold=threshold,pooling=choices[t][3],normalization=choices[t][4],classifier=choices[t][0],sha256=sha(out/t/'Frozen_Probe.joblib')))
 pd.DataFrame(frozen).to_csv(out/'Frozen_Selections.csv',index=False)
 for f in frozen:
  t=f['heldout'];pack=joblib.load(out/t/'Frozen_Probe.joblib');x=pool(f['layer'],choices[t][3],{f['scope']:SCOPES[f['scope']]})[f['scope']];threshold=f['threshold']
  for role,idx in plans[t].items():
   sc=pack['clf'].predict_proba(apply(x[idx],pack))[:,1];alert=sc>=threshold;b=d.correct.to_numpy()[idx];after=np.where(alert,y[idx].astype(bool),b);repair=~b&after;harm=b&~after
   pred.append(d.iloc[idx][['id','benchmark','answerable','outcome','correct']].assign(heldout=t,role=role,score=sc,threshold=threshold,alert=alert,ha_correct=after,repair=repair,harm=harm));reports.append(dict(heldout=t,role=role,n=len(idx),**metrics(y[idx],sc,threshold),direct=b.mean(),ha=after.mean(),repair=repair.sum(),harm=harm.sum(),net=repair.mean()-harm.mean()))
 for h in files:h.close()
 pd.concat(pred).to_csv(out/'Predictions.csv',index=False);pd.DataFrame(reports).to_csv(out/'Metrics.csv',index=False);(out/'complete.json').write_text(json.dumps(dict(fits=len(rows),folds=len(frozen),status='complete')))
 import shutil
 frozen_root=root/'artifacts/frozen/qwen8/detector';frozen_root.mkdir(parents=True,exist_ok=True)
 shutil.copy2(out/'Frozen_Selections.csv',frozen_root/'Frozen_Selections.csv')
 for t in domains:
  (frozen_root/t).mkdir(exist_ok=True);shutil.copy2(out/t/'Frozen_Probe.joblib',frozen_root/t/'Frozen_Probe.joblib')
 archive=root.parent/'Qwen3_8B_05_Detector_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file() and (p.suffix in ['.csv','.json'] or p.name=='Frozen_Probe.joblib'):z.write(p,p.relative_to(out))
  z.write(__file__,'src/qwen_large_detector_training.py')
 print('COMPLETE',archive,flush=True)


import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
