import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import json,time,zipfile,hashlib,fcntl
from pathlib import Path
import numpy as np,pandas as pd,h5py,joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,f1_score,log_loss,roc_curve
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1]; SCOPES={**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8)),**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def metrics(y,s,t=.5):
 return dict(auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),ba=balanced_accuracy_score(y,s>=t),macro_f1=f1_score(y,s>=t,average='macro'),log_loss=log_loss(y,s,labels=[0,1]))
def split(d):
 # Six approximately equal group-disjoint strata folds; four train, one each selection/calibration.
 strata=d.benchmark.astype(str)+'|'+d.answerable.astype(str)+'|'+d.origin
 best=None
 for seed in range(42,74):
  parts=[v for _,v in StratifiedGroupKFold(6,shuffle=True,random_state=seed).split(d,strata,d.group_id)]
  for a in range(6):
   for b in range(a+1,6):
    tr=np.concatenate([v for i,v in enumerate(parts) if i not in (a,b)])
    p=[tr,parts[a],parts[b]]
    if any(d.iloc[v].answerable.nunique()!=2 for v in p):continue
    cost=sum(abs(len(v)-n) for v,n in zip(p,[1600,400,400]))+sum(abs(d.iloc[v].answerable.sum()-len(v)/2) for v in p)
    if best is None or cost<best[0]:best=(cost,p)
  if best is not None and best[0]==0:break
 assert best is not None
 return [d.index.to_numpy()[v] for v in best[1]]
def run(root=ROOT,workers=12):
 root=Path(root); out=root/'results/detector91_v2_11scopes';out.mkdir(parents=True,exist_ok=True)
 with open(out/'.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  execute(root,out,workers)
def execute(root,out,workers):
 jp=root/'results/restart90_v1/Baseline_Judgments.csv'; d=pd.read_csv(jp,keep_default_na=False);d=d[d.model=='llama'].sort_values('id').reset_index(drop=True)
 assert len(d)==3600 and d.id.is_unique
 for c in ['answerable','correct']:
  assert d[c].astype(str).str.lower().isin(['true','false','0','1']).all();d[c]=d[c].astype(str).str.lower().isin(['true','1'])
 d['origin']=np.where(d.split=='Others','new','old'); y=(~d.answerable).astype(int).to_numpy(); domains=sorted(d.benchmark.unique());assert len(domains)==4
 paths=[root/'results'/p/'llama/hidden_states.h5' for p in ['baseline_v1','others88_hidden_only']]
 stamp=dict(scopes=SCOPES,judge=sha(jp),code=sha(__file__),inputs=[])
 loc={}; files=[]
 for p in paths:
  h=h5py.File(p,'r');files.append(h);ids=h['id'].asstr()[:];assert h['done'][:].all() and h['hidden_states'].shape==(len(ids),28,8,3072)
  assert len(set(ids))==len(ids) and not set(ids)&set(loc)
  loc.update({k:(len(files)-1,i) for i,k in enumerate(ids)});stamp['inputs'].append(dict(path=str(p),signature=str(h.attrs['signature']),size=p.stat().st_size,mtime=p.stat().st_mtime_ns))
 assert set(loc)==set(d.id)
 mp=out/'manifest.json'
 if mp.exists():assert json.loads(mp.read_text())==stamp,'Input/code changed; use fresh output directory'
 else:mp.write_text(json.dumps(stamp,indent=2))
 plans={}; manifests=[]
 for target in domains:
  source=d[d.benchmark!=target]; pool=source[source.split!='Test'];assert len(pool)==2400
  tr,se,ca=split(pool);iid=source[source.split=='Test'].index.to_numpy();ood=d[(d.benchmark==target)&(d.origin=='new')].index.to_numpy();assert len(iid)==300 and len(ood)==400
  p=dict(Train=tr,Selection=se,Calibration=ca,IID_Test=iid,OOD_Test=ood);plans[target]=p
  for a,idx in p.items():
   for b,j in p.items():
    if a!=b:
     for key in ['id','group_id','context_id','question']:assert not set(d.iloc[idx][key])&set(d.iloc[j][key]),(target,a,b,key)
   manifests.append(d.iloc[idx][['id','benchmark','answerable','origin','split','group_id','context_id']].assign(heldout=target,role=a))
  print(target,{k:len(v) for k,v in p.items()},flush=True)
 pd.concat(manifests).to_csv(out/'Split_Manifest.csv',index=False)
 # Pool one layer at a time; cache only pooled float32 arrays on disk.
 cache=out/'features';cache.mkdir(exist_ok=True)
 for l in range(28):
  if all((cache/f'{l}_{s}.npy').exists() for s in SCOPES):continue
  arrays={s:np.empty((len(d),3072),np.float32) for s in SCOPES}
  for fi,h in enumerate(files):
   pairs=sorted((loc[k][1],i) for i,k in enumerate(d.id) if loc[k][0]==fi)
   for start in range(0,len(pairs),128):
    chunk=pairs[start:start+128];ix,di=zip(*chunk);x=h['hidden_states'][list(ix),l,:,:].astype(np.float32);assert np.isfinite(x).all()
    for s,pos in SCOPES.items():arrays[s][list(di)]=x[:,pos,:].mean(1)
  for s,x in arrays.items():
   tmp=cache/f'{l}_{s}.tmp.npy';np.save(tmp,x);tmp.replace(cache/f'{l}_{s}.npy')
  print('Pooling',l+1,'/28',flush=True)
 for h in files:h.close()
 def fit(t,l,s):
  dest=out/t/f'{l}_{s}.joblib';dest.parent.mkdir(exist_ok=True)
  if dest.exists():return joblib.load(dest)['row']
  p=plans[t];x=np.load(cache/f'{l}_{s}.npy',mmap_mode='r');tr=p['Train'];se=p['Selection'];a=x[tr];mu=a.mean(0);sd=float(np.sqrt(np.mean((a-mu)**2)));assert sd>0
  clf=MLPClassifier(hidden_layer_sizes=(64,),activation='relu',solver='adam',alpha=.01,max_iter=100,random_state=42,early_stopping=False);clf.fit((a-mu)/sd,y[tr]);row=dict(heldout=t,layer=l,scope=s,iterations=clf.n_iter_,loss=clf.loss_)
  for name,idx in [('train',tr),('selection',se)]:row.update({name+'_'+k:v for k,v in metrics(y[idx],clf.predict_proba((x[idx]-mu)/sd)[:,1]).items()})
  tmp=dest.with_suffix('.tmp');joblib.dump(dict(clf=clf,mu=mu,sd=sd,row=row,loss_curve=clf.loss_curve_),tmp);tmp.replace(dest);return row
 jobs=[(t,l,s) for t in domains for l in range(28) for s in SCOPES];rows=[];start=time.monotonic()
 with threadpool_limits(1),ThreadPoolExecutor(max_workers=workers) as ex:
  for f in as_completed([ex.submit(fit,*j) for j in jobs]):
   rows.append(f.result());n=len(rows);print(f'{n}/{len(jobs)} ({n/len(jobs):.1%}) ETA {(time.monotonic()-start)/n*(len(jobs)-n)/60:.1f} min',flush=True)
 r=pd.DataFrame(rows);r['auroc_gap']=r.train_auroc-r.selection_auroc;r.to_csv(out/'Candidate_Metrics.csv',index=False)
 frozen=[];pred=[];reports=[]
 for t,p in plans.items():
  win=r[r.heldout==t].sort_values(['selection_auroc','layer','scope'],ascending=[False,True,True]).iloc[0];l=int(win.layer);s=win.scope;pack=joblib.load(out/t/f'{l}_{s}.joblib');x=np.load(cache/f'{l}_{s}.npy',mmap_mode='r');score=lambda idx:pack['clf'].predict_proba((x[idx]-pack['mu'])/pack['sd'])[:,1];ca=p['Calibration'];fpr,tpr,th=roc_curve(y[ca],score(ca));threshold=float(th[np.argmax(tpr-fpr)]);pack['threshold']=threshold;joblib.dump(pack,out/t/'Frozen_Probe.joblib');frozen.append(dict(heldout=t,layer=l,scope=s,threshold=threshold,sha256=sha(out/t/'Frozen_Probe.joblib')))
 pd.DataFrame(frozen).to_csv(out/'Frozen_Selections.csv',index=False)
 for f in frozen:
  t=f['heldout'];pack=joblib.load(out/t/'Frozen_Probe.joblib');x=np.load(cache/f"{f['layer']}_{f['scope']}.npy",mmap_mode='r');threshold=f['threshold']
  for role,idx in plans[t].items():
   sc=pack['clf'].predict_proba((x[idx]-pack['mu'])/pack['sd'])[:,1];alert=sc>=threshold;b=d.correct.to_numpy()[idx];after=np.where(alert,y[idx].astype(bool),b);repair=~b&after;harm=b&~after
   pred.append(d.iloc[idx][['id','benchmark','answerable','outcome','correct']].assign(heldout=t,role=role,score=sc,threshold=threshold,alert=alert,ha_correct=after,repair=repair,harm=harm));reports.append(dict(heldout=t,role=role,n=len(idx),**metrics(y[idx],sc,threshold),direct=b.mean(),ha=after.mean(),repair=repair.sum(),harm=harm.sum(),net=repair.mean()-harm.mean()))
 pd.concat(pred).to_csv(out/'Predictions.csv',index=False);pd.DataFrame(reports).to_csv(out/'Metrics.csv',index=False);(out/'complete.json').write_text(json.dumps(dict(fits=len(rows),folds=len(frozen),status='complete')))
 archive=root.parent/'ProVAIL_91_Detector_11Scopes_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file() and (p.suffix in ['.csv','.json'] or p.name=='Frozen_Probe.joblib'):z.write(p,p.relative_to(out))
  z.write(__file__,'src/provail_detector91.py')
 print('COMPLETE',archive,flush=True)
