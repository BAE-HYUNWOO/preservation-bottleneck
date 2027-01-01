import hashlib,json,zipfile,time,os
from pathlib import Path
import numpy as np,pandas as pd,h5py,joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,f1_score,roc_curve,confusion_matrix
from threadpoolctl import threadpool_limits
ROOT=Path('/root/autodl-tmp/preservation-bottleneck'); BASE=ROOT/'data/activations/gemma12b_stage10'; OUT=ROOT/'results/gemma12b_stage12'; AUDIT=ROOT.parent/'Gemma12B_12_Detector_Audit.zip'
SCOPES={**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)},**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8))}
FOLDS=['musique','nq','repliqa','squad2']
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pool(h,l):
 a=h['hidden_states'][:,l,:,:]; return (a.astype(np.uint32)<<16).view(np.float32)
def metrics(d):
 y=d.gold_u.to_numpy(); p=d.score.to_numpy(); f=d.flagged.to_numpy(); w=d.weight.to_numpy(); tn,fp,fn,tp=confusion_matrix(y,f,labels=[0,1],sample_weight=w).ravel(); b=d.baseline_correct.to_numpy(); c=d.ha_correct.to_numpy(); r=np.sum(w*(~b&c)); harm=np.sum(w*(b&~c)); n=w.sum()
 return dict(n=len(d),effective_n=n,auroc=roc_auc_score(y,p,sample_weight=w),ap=average_precision_score(y,p,sample_weight=w),balanced_accuracy=balanced_accuracy_score(y,f,sample_weight=w),macro_f1=f1_score(y,f,average='macro',sample_weight=w),tp=tp,fp=fp,tn=tn,fn=fn,baseline_accuracy=np.sum(w*b)/n,ha_accuracy=np.sum(w*c)/n,repair=r,harm=harm,net_repair=r-harm,repair_rate=r/n,harm_rate=harm/n,net_rate=(r-harm)/n)
def run():
 OUT.mkdir(parents=True,exist_ok=True); summary={'status':'FAIL'}
 try:
  from src.gemma_direct_judging import SPECS
  j=pd.read_csv(ROOT/'results/gemma12b_stage11/Baseline_Judgments.csv',keep_default_na=False).set_index('id',verify_integrity=True)
  ds=[]; pre=[]
  for tag,rel,n,digest in SPECS:
   assert sha(ROOT/rel)==digest
   d=pd.read_parquet(ROOT/rel).sort_values('id').reset_index(drop=True); assert len(d)==n and d.id.is_unique
   with h5py.File(BASE/(tag+'.h5'),'r') as h:
    assert h['done'][:].all() and h['id'].asstr()[:].tolist()==d.id.tolist(); assert h['hidden_states'].shape==(n,48,8,3840) and h['hidden_states'].dtype==np.uint16
    assert json.loads(h.attrs['contract'])['dataset_sha256']==digest
   pre.append(dict(dataset=tag,n=n,shape=str((n,48,8,3840)),dtype='bf16_uint16',sha256=digest)); ds.append(d)
  pd.DataFrame(pre).to_csv(OUT/'Hidden_Preflight.csv',index=False)
  d=pd.concat(ds,ignore_index=True); assert d.id.is_unique and set(d.id)==set(j.index); j=j.loc[d.id]; assert np.array_equal(d.answerable.to_numpy(),j.answerable.to_numpy()); y=(~d.answerable.astype(bool)).to_numpy().astype(int); b=j.outcome.isin(['CorrectA','AbsU']).to_numpy(); assert np.array_equal(b,j.correct.to_numpy())
  mp=ROOT/'data/splits98/LODO_Split_Manifest.csv'; m=pd.read_csv(mp); assert len(m)==14400 and not m.duplicated(['heldout','id']).any(); summary['manifest_sha256']=sha(mp)
  roles={}; manifests=[]
  for f in FOLDS:
   a=m[m.heldout==f].set_index('id'); assert set(a.index)==set(ds[0].id); a=a.loc[ds[0].id]; assert np.array_equal(a.benchmark.to_numpy(),ds[0].benchmark.to_numpy()); role=np.r_[a.role.to_numpy(),np.repeat('External_OOD',800)]; roles[f]=role
   for r,n in [('Train',1200),('Validation',600),('Calibration',600),('IID_Test',300),('OOD_Test',400),('Unused',500),('External_OOD',800)]:
    ix=role==r; assert ix.sum()==n and y[ix].sum()==n//2,(f,r); assert not np.any((d.benchmark==f)&ix) if r in ['Train','Validation','Calibration','IID_Test'] else True
    if r=='OOD_Test':assert (d.benchmark[ix]==f).all()
   for col in ['component','context_id','question_hash','group_id']:
    if col in a:
     active=a[a.role.isin(['Train','Validation','Calibration','IID_Test','OOD_Test'])]; assert active.groupby(['benchmark',col]).role.nunique().max()==1,(f,col)
   manifests.append(pd.DataFrame(dict(heldout=f,id=d.id,benchmark=d.benchmark,role=role,gold_u=y)))
  manifest=pd.concat(manifests); manifest.to_csv(OUT/'Split_Manifest.csv',index=False); manifest.groupby(['heldout','benchmark','role','gold_u']).size().rename('n').reset_index().to_csv(OUT/'Split_Balance.csv',index=False)
  candidates=[]; best={}; start=time.monotonic()
  with threadpool_limits(limits=2),h5py.File(BASE/'core.h5','r') as hc,h5py.File(BASE/'external.h5','r') as he:
   for l in range(48):
    h=np.concatenate([pool(hc,l),pool(he,l)]); assert np.isfinite(h).all()
    for s,pos in sorted(SCOPES.items()):
     x=h[:,pos,:].mean(axis=1,dtype=np.float32)
     for f in FOLDS:
      tr=roles[f]=='Train'; va=roles[f]=='Validation'; mu=x[tr].mean(axis=0); sigma=float(np.sqrt(np.mean((x[tr]-mu)**2))); assert sigma>0 and np.isfinite(sigma)
      clf=MLPClassifier(hidden_layer_sizes=(64,),activation='relu',solver='adam',alpha=.01,max_iter=100,random_state=42,early_stopping=False); clf.fit((x[tr]-mu)/sigma,y[tr]); p=clf.predict_proba((x[va]-mu)/sigma)[:,1]; auc=roc_auc_score(y[va],p)
      rec=dict(heldout=f,layer=l,scope=s,val_auroc=auc,n_iter=clf.n_iter_,rms=sigma); candidates.append(rec)
      if f not in best or auc>best[f][0]:best[f]=(auc,l,s,mu,sigma,clf)
    print(f'[LAYER {l+1}/48] {len(candidates)}/2112 | {time.monotonic()-start:.1f}s',flush=True)
    pd.DataFrame(candidates).to_csv(OUT/'Candidate_Metrics.csv',index=False)
   selections=[]; predictions=[]
   for f,(auc,l,s,mu,sigma,clf) in best.items():
    x=np.concatenate([pool(hc,l),pool(he,l)])[:,SCOPES[s],:].mean(axis=1,dtype=np.float32); p=clf.predict_proba((x-mu)/sigma)[:,1]; ca=roles[f]=='Calibration'; fp,tp,ts=roc_curve(y[ca],p[ca]); tau=float(ts[np.argmax(tp-fp)]); flag=p>=tau
    rec=dict(heldout=f,layer=l,scope=s,val_auroc=auc,threshold=tau,cal_auroc=roc_auc_score(y[ca],p[ca]),cal_youden=float(max(tp-fp)),normalization='scalar_rms',pooling='mean'); selections.append(rec)
    folder=OUT/f; folder.mkdir(exist_ok=True); joblib.dump(dict(**rec,probe=clf,mean=mu,scale=sigma,positions=SCOPES[s]),folder/'Frozen_Probe.joblib')
    q=pd.DataFrame(dict(heldout=f,id=d.id,benchmark=d.benchmark,role=roles[f],gold_u=y,score=p,flagged=flag,baseline_correct=b,ha_correct=np.where(flag,y==1,b),outcome=j.outcome.to_numpy(),weight=np.where(roles[f]=='External_OOD',.25,1.)))
    predictions.append(q[q.role!='Unused'])
  assert len(candidates)==2112; pd.DataFrame(selections).to_csv(OUT/'Frozen_Selections.csv',index=False); pred=pd.concat(predictions); pred.to_csv(OUT/'Predictions.csv',index=False)
  rows=[]
  for f in FOLDS:
   q=pred[pred.heldout==f]; groups={'IID_Test':q[q.role=='IID_Test'],'OOD_Test':q[q.role=='OOD_Test'],'External_OOD':q[q.role=='External_OOD'],'NewsQA':q[(q.role=='External_OOD')&(q.benchmark=='newsqa')],'Qasper':q[(q.role=='External_OOD')&(q.benchmark=='qasper')],'Combined_OOD':q[q.role.isin(['OOD_Test','External_OOD'])]}
   for name,g in groups.items():rows.append(dict(heldout=f,evaluation=name,**metrics(g)))
  met=pd.DataFrame(rows); met.to_csv(OUT/'Metrics.csv',index=False); met.groupby('evaluation').mean(numeric_only=True).to_csv(OUT/'Fold_Mean_Metrics.csv'); met[['heldout','evaluation','n','effective_n','baseline_accuracy','ha_accuracy','repair','harm','net_repair','repair_rate','harm_rate','net_rate']].to_csv(OUT/'Detector_HA_Utility.csv',index=False)
  summary.update(status='PASS',candidates=len(candidates),folds=4,scopes=SCOPES,seconds=time.monotonic()-start)
 except BaseException as e:
  summary['error']=repr(e); raise
 finally:
  with zipfile.ZipFile(AUDIT,'w',zipfile.ZIP_DEFLATED) as z:
   z.writestr('Summary.json',json.dumps(summary,indent=2));
   for p in OUT.rglob('*'):
    if p.is_file() and p.suffix in ['.csv','.joblib']:z.write(p,str(p.relative_to(OUT)))
  print('[AUDIT]',AUDIT,flush=True)
