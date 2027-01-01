import json,time
import numpy as np,pandas as pd,h5py,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

def factories():
 from xgboost import XGBClassifier
 from catboost import CatBoostClassifier
 for a in (10,100,1000):yield 'Ridge',{'alpha':a},lambda a=a:Ridge(alpha=a)
 for c in (.01,.1,1):yield 'Logistic',{'C':c},lambda c=c:LogisticRegression(C=c,max_iter=500,random_state=42)
 for depth in (3,5,8):yield 'ExtraTrees',{'depth':depth},lambda depth=depth:ExtraTreesClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=5,n_jobs=4,random_state=42)
 for depth in (2,3,4):yield 'XGBoost',{'depth':depth},lambda depth=depth:XGBClassifier(n_estimators=100,max_depth=depth,learning_rate=.05,n_jobs=4,random_state=42)
 for depth in (2,3,4):yield 'CatBoost',{'depth':depth},lambda depth=depth:CatBoostClassifier(iterations=100,depth=depth,learning_rate=.05,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)
 for width in (16,32,64):yield 'MLP',{'width':width},lambda width=width:MLPClassifier(hidden_layer_sizes=(width,),alpha=.01,max_iter=100,random_state=42,early_stopping=False)

def train_models(root,out,d,reg,q,df,choices,actions,S):
 from importlib.metadata import version
 (out/'Training_Environment.json').write_text(json.dumps({p:version(p) for p in ('scikit-learn','xgboost','catboost','numpy')},indent=2))
 models=out/'models';models.mkdir(exist_ok=True);metrics=[];preds=[];oracle=[];features=[]
 with threadpool_limits(4):
  for f,aa in actions.items():
   c=next(choices[f].itertuples());l=int(c.layer);s=c.scope
   sub=q[q.heldout==f].reset_index(drop=True);ids=sub.id.tolist();ix={v:i for i,v in enumerate(ids)};X=np.empty((len(ids),3072),np.float32)
   for p,g in reg[reg.id.isin(ids)].groupby('path'):
    with h5py.File(p,'r') as h:
     for r in g.itertuples():
      assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]
      X[ix[r.id]]=h['hidden_states'][r.row,l,:,:].astype(np.float32)[list(S[s]),:].mean(0)
   assert np.isfinite(X).all()
   tr=np.flatnonzero(sub.role.eq('Train'));va=np.flatnonzero(sub.role.eq('Validation'));assert len(tr)==200 and len(va)==150
   base=sub.outcome.isin(['CorrectA','AbsU']).to_numpy(dtype=int)
   Y=np.column_stack([base]+[df[(df.heldout==f)&(df.strength==a)].set_index('id').loc[ids,'correct'].to_numpy(dtype=int) for a in aa[1:]])
   np.savez_compressed(out/f'Features_{f}.npz',X=X,Y=Y,ids=np.array(ids,dtype=str),roles=sub.role.to_numpy(dtype=str),actions=aa)
   for k in range(2,7):
    acts=np.array(aa[:k]); y=Y[:,:k]; b=base[va]; fixed=int(np.argmax(y[va].sum(0))); oracle.append(dict(heldout=f,K=k,oracle_net=int((y[va].max(1)-b).sum()),fixed_net=int((y[va, fixed]-b).sum()),fixed_strength=acts[fixed]))
    for name,params,make in factories():
     t=time.monotonic();sc=StandardScaler().fit(X[tr]);xt=sc.transform(X[tr]);xv=sc.transform(X[va]);fit=[];scores=[]
     # Independent action heads, refit for each K. No baseline correctness input.
     for j in range(k):
      target=y[tr,j]
      if len(np.unique(target))==1:fit.append(int(target[0]));scores.append(np.full(len(va),target[0],float));continue
      est=make();est.fit(xt,target);fit.append(est);scores.append(np.clip(est.predict(xv),0,1) if name=='Ridge' else est.predict_proba(xv)[:,1])
     score=np.column_stack(scores); chosen=np.array([min(np.flatnonzero(row==row.max()),key=lambda j:acts[j]) for row in score]);after=y[va,chosen];repair=int(((b==0)&(after==1)).sum());harm=int(((b==1)&(after==0)).sum());mid=f'{f}_{k}_{name}_{len(metrics)}'
     joblib.dump(dict(scaler=sc,heads=fit,actions=acts,layer=l,scope=s,model=name,params=params),models/(mid+'.joblib'),compress=3)
     metrics.append(dict(model_id=mid,heldout=f,K=k,model=name,params=json.dumps(params),repair=repair,harm=harm,net=repair-harm,accuracy=after.mean(),seconds=time.monotonic()-t))
     for i,r in enumerate(va):preds.append(dict(model_id=mid,heldout=f,K=k,id=ids[r],strength=acts[chosen[i]],baseline=int(b[i]),correct=int(after[i]),scores=json.dumps(score[i].tolist())))
     print('FIT',len(metrics),'/360',mid,'NET',repair-harm,flush=True)
     pd.DataFrame(metrics).to_csv(out/'Adaptive_Metrics.csv',index=False)
 pd.DataFrame(preds).to_csv(out/'Adaptive_Predictions.csv',index=False);pd.DataFrame(oracle).to_csv(out/'Oracle_Fixed.csv',index=False)
 m=pd.DataFrame(metrics);assert len(m)==360
 m.sort_values(['heldout','net','harm','K'],ascending=[True,False,True,True]).groupby('heldout').head(1).to_csv(out/'Provisional_Selections.csv',index=False)
