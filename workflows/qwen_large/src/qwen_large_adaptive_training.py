import json
import numpy as np,pandas as pd,h5py,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier

def evaluate(out,q,reg,df,settings,actions,S):
 metrics=[];details=[];selections=[];fits=0
 models=out/'models';models.mkdir(exist_ok=True)
 for f,aa in actions.items():
  l,scope,peak=settings[f];sub=q[q.heldout==f].reset_index(drop=True);ids=sub.id.tolist();ix={v:i for i,v in enumerate(ids)};X=np.empty((len(ids),4096),np.float32)
  for p,g in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(p,'r') as h:
    for start in range(0,len(g),32):
     chunk=g.sort_values('row').iloc[start:start+32]; rr=chunk.row.to_numpy(); assert np.array_equal(h['id'].asstr()[rr],chunk.id.to_numpy()) and h['done'][rr].all()
     values=h['hidden_states'][rr,l,:,:].astype(np.float32)[:,list(S[scope]),:].mean(1)
     X[[ix[v] for v in chunk.id]]=values
  assert np.isfinite(X).all();base=sub.outcome.isin(['CorrectA','AbsU']).to_numpy();Y=np.column_stack([base]+[df[(df.heldout==f)&(df.strength==a)].set_index('id').loc[ids,'correct'].to_numpy(dtype=bool) for a in aa[1:]])
  tr=np.flatnonzero(sub.role.eq('Train'));va=np.flatnonzero(sub.role.eq('Validation'));cal=np.flatnonzero(sub.role.eq('Calibration'))
  def choose(score,acts):return np.array([min(np.flatnonzero(row==row.max()),key=lambda j:acts[j]) for row in score])
  def stat(idx,chosen):
   b=base[idx];y=Y[idx,chosen[idx]];r=int((~b&y).sum());h=int((b&~y).sum());return r-h,h,r,float(y.mean())
  candidates=[]; sc=StandardScaler().fit(X[tr]); xt=sc.transform(X[tr]); xx=sc.transform(X); heads=[]; scores=[]
  for k in range(2,len(aa)+1):
   acts=np.array(aa[:k])
   for j in range(len(heads),k):
    y=Y[tr,j].astype(int)
    if len(np.unique(y))==1:heads.append(int(y[0]));scores.append(np.full(len(ids),y[0],float))
    else:
     est=ExtraTreesClassifier(n_estimators=200,max_depth=3,min_samples_leaf=5,n_jobs=4,random_state=42);est.fit(xt,y);heads.append(est);scores.append(est.predict_proba(xx)[:,1])
   score=np.column_stack(scores);chosen=choose(score,acts);net,h,r,acc=stat(va,chosen);candidates.append((net,h,k,score,chosen));joblib.dump(dict(scaler=sc,heads=list(heads),actions=acts,layer=l,scope=scope),models/f'{f}_K{k}.joblib',compress=3);fits+=1
   metrics.append(dict(heldout=f,role='Validation',method=f'Adaptive_K{k}',K=k,weight=0,n=len(va),net=net,harm=h,repair=r,accuracy=acc,interventions=int((chosen[va]!=0).sum())))
   print('FIT',fits,'/20',f,'K',k,flush=True)
  net,h,k,score,chosen=min(candidates,key=lambda v:(-v[0],v[1],v[2]));acts=np.array(aa[:k]);weights=[]
  for w in (0,.01,.025,.05,.075,.1,.125,.15,.2,.25,.3):
   ch=choose(score-w*acts/peak,acts);n,h,r,acc=stat(cal,ch);weights.append((n,h,w,ch));metrics.append(dict(heldout=f,role='Calibration',method='PenaltySweep',K=k,weight=w,n=len(cal),net=n,harm=h,repair=r,accuracy=acc,interventions=int((ch[cal]!=0).sum())))
  _,_,w,pen=min(weights,key=lambda v:(-v[0],v[1],v[2]));selections.append(dict(heldout=f,K=k,actions=json.dumps(aa[:k]),weight=w,layer=l,scope=scope,peak=peak));print('FROZEN',f,'K',k,'weight',w,flush=True)
  # Oracle uses the full screened action set, not only the selected K.
  methods={'Vanilla':np.zeros(len(ids),int),'Fixed':np.ones(len(ids),int),'Adaptive':chosen,'AdaptivePenalty':pen,'Oracle':choose(Y.astype(float),np.array(aa))}
  for role in ('Validation','Calibration','IID_Test','OOD_Test'):
   idx=np.flatnonzero(sub.role.eq(role))
   for name,ch in methods.items():
    n,h,r,acc=stat(idx,ch);metrics.append(dict(heldout=f,role=role,method=name,K=k,weight=w if name=='AdaptivePenalty' else 0,n=len(idx),net=n,harm=h,repair=r,accuracy=acc,interventions=int((ch[idx]!=0).sum())))
    for i in idx:details.append(dict(heldout=f,id=ids[i],role=role,method=name,strength=aa[ch[i]],baseline_correct=bool(base[i]),correct=bool(Y[i,ch[i]]),baseline_outcome=sub.outcome.iloc[i]))
  pd.DataFrame(score,columns=[str(a) for a in acts]).assign(id=ids,role=sub.role).to_csv(out/f'Scores_{f}.csv',index=False)
 pd.DataFrame(metrics).to_csv(out/'Metrics.csv',index=False);pd.DataFrame(details).to_csv(out/'Predictions.csv',index=False);pd.DataFrame(selections).to_csv(out/'Frozen_Selections.csv',index=False)
 print(pd.DataFrame(metrics).query("role in ['IID_Test','OOD_Test']").to_string(index=False),flush=True)


def run(root=None):
 from pathlib import Path
 import hashlib,zipfile,time
 from .provail_scope_core import scopes
 from .preservation_bottleneck.data import load_dataset,load_manifest
 root=Path(root or Path(__file__).resolve().parents[1]); src=root/'results/qwen8/full11'; out=root/'results/qwen8/adaptive12'; out.mkdir(parents=True,exist_ok=True)
 d=load_dataset(); m=load_manifest(d); j=pd.read_parquet(root/'data/banks/qwen8/baseline.parquet'); bank=pd.read_parquet(src/'Action_Bank.parquet'); q=pd.read_csv(src/'Samples.csv'); sel=pd.read_csv(src/'Selected_Candidates.csv'); a=pd.read_csv(src/'Complementary_Selections.csv').query('K==6'); hp=root/'data/activations/qwen8/hidden_states.h5'
 assert len(bank)==74400 and not bank.duplicated(['heldout','id','strength']).any() and bank.groupby(['heldout','id']).size().eq(6).all()
 assert len(q)==12400 and not q.duplicated(['heldout','id']).any()
 expected=m[m.role!='Unused'][['heldout','id','role']]; assert set(map(tuple,q[['heldout','id','role']].values))==set(map(tuple,expected.values))
 assert q.merge(j[['id','outcome']],on='id').eval('outcome_x == outcome_y').all()
 assert bank.correct.eq(bank.final_outcome.isin(['CorrectA','AbsU'])).all()
 with h5py.File(hp,'r') as h:
  ids=h['id'].asstr()[:]; assert len(set(ids))==3600 and set(ids)==set(d.id) and h['done'][:].all() and h['hidden_states'].shape==(3600,36,12,4096)
 reg=pd.DataFrame({'id':ids,'row':np.arange(len(ids)),'path':str(hp)})
 settings={r.heldout:(int(r.layer),r.scope,float(r.strength)) for r in sel.itertuples()}; actions={r.heldout:json.loads(r.actions) for r in a.itertuples()}; assert len(settings)==len(actions)==4
 for f,aa in actions.items():
  assert len(set(aa))==6 and aa[0]==0 and aa[1]==settings[f][2]
  assert set(bank.loc[bank.heldout==f,'strength'])==set(aa)
  b=bank[(bank.heldout==f)&(bank.strength==0)].set_index('id'); sub=q[q.heldout==f]; assert np.array_equal(b.loc[sub.id,'final_outcome'],sub.outcome)
 print('PREFLIGHT PASS',flush=True); t=time.monotonic()
 evaluate(out,q,reg,bank[bank.strength!=0],settings,actions,scopes(9))
 frozen=pd.read_csv(out/'Frozen_Selections.csv'); pred=pd.read_csv(out/'Predictions.csv'); assert len(frozen)==4 and len(pred)==38000 and not pred.duplicated(['heldout','id','method']).any()
 import shutil
 for r in frozen.itertuples():
  target=out/r.heldout; target.mkdir(exist_ok=True); shutil.copy2(out/'models'/f'{r.heldout}_K{r.K}.joblib',target/'Frozen_Predictor.joblib')
 def sha(p):
  h=hashlib.sha256()
  with open(p,'rb') as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  return h.hexdigest()
 (out/'Audit.json').write_text(json.dumps({'status':'PASS','elapsed_seconds':time.monotonic()-t,'bank_sha256':sha(src/'Action_Bank.parquet'),'fits_K':20,'unique_action_heads':24,'predictions':len(pred),'frozen':{r.heldout:sha(out/r.heldout/'Frozen_Predictor.joblib') for r in frozen.itertuples()}},indent=2))
 archive=root.parent/'Qwen3_8B_12_Adaptive_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file() and (p.suffix in ('.csv','.json') or p.name=='Frozen_Predictor.joblib'):z.write(p,str(p.relative_to(out)))
  z.write(__file__,'src/qwen_large_adaptive_training.py')
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print('COMPLETE',archive,flush=True)
