import json
import numpy as np,pandas as pd,h5py,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier

def evaluate(out,q,reg,df,settings,actions,S):
 metrics=[];details=[];selections=[];fits=0
 models=out/'models';models.mkdir(exist_ok=True)
 for f,aa in actions.items():
  l,scope,peak=settings[f];sub=q[q.heldout==f].reset_index(drop=True);ids=sub.id.tolist();ix={v:i for i,v in enumerate(ids)};X=np.empty((len(ids),3072),np.float32)
  for p,g in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(p,'r') as h:
    for r in g.itertuples():
     assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]
     X[ix[r.id]]=h['hidden_states'][r.row,l,:,:].astype(np.float32)[list(S[scope])].mean(0)
  assert np.isfinite(X).all();base=sub.outcome.isin(['CorrectA','AbsU']).to_numpy();Y=np.column_stack([base]+[df[(df.heldout==f)&(df.strength==a)].set_index('id').loc[ids,'correct'].to_numpy(dtype=bool) for a in aa[1:]])
  tr=np.flatnonzero(sub.role.eq('Train'));va=np.flatnonzero(sub.role.eq('Validation'));cal=np.flatnonzero(sub.role.eq('Calibration'))
  def choose(score,acts):return np.array([min(np.flatnonzero(row==row.max()),key=lambda j:acts[j]) for row in score])
  def stat(idx,chosen):
   b=base[idx];y=Y[idx,chosen[idx]];r=int((~b&y).sum());h=int((b&~y).sum());return r-h,h,r,float(y.mean())
  candidates=[]
  for k in range(2,len(aa)+1):
   acts=np.array(aa[:k]);sc=StandardScaler().fit(X[tr]);xt=sc.transform(X[tr]);xx=sc.transform(X);heads=[];scores=[]
   for j in range(k):
    y=Y[tr,j].astype(int)
    if len(np.unique(y))==1:heads.append(int(y[0]));scores.append(np.full(len(ids),y[0],float))
    else:
     est=ExtraTreesClassifier(n_estimators=200,max_depth=3,min_samples_leaf=5,n_jobs=4,random_state=42);est.fit(xt,y);heads.append(est);scores.append(est.predict_proba(xx)[:,1])
   score=np.column_stack(scores);chosen=choose(score,acts);net,h,r,acc=stat(va,chosen);candidates.append((net,h,k,score,chosen));joblib.dump(dict(scaler=sc,heads=heads,actions=acts,layer=l,scope=scope),models/f'{f}_K{k}.joblib',compress=3);fits+=1
   metrics.append(dict(heldout=f,role='Validation',method=f'Adaptive_K{k}',K=k,weight=0,n=len(va),net=net,harm=h,repair=r,accuracy=acc,interventions=int((chosen[va]!=0).sum())))
   if fits%10==0:print('FIT',fits,flush=True)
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
