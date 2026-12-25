from pathlib import Path
import json,time,zipfile
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

def run(root=str(__import__("pathlib").Path(__file__).resolve().parents[1])):
 root=Path(root); old=root/'results/adaptive106_v1'; out=root/'results/depth107_v1';out.mkdir(parents=True,exist_ok=True); models=out/'models';models.mkdir(exist_ok=True)
 m=pd.read_csv(old/'Adaptive_Metrics.csv'); m=m[m.model.eq('ExtraTrees')].copy();assert len(m)==60
 m['depth']=m.params.map(lambda x:json.loads(x)['depth']);assert set(m.depth)=={3,5,8}
 p=pd.read_csv(old/'Adaptive_Predictions.csv');p=p[p.model_id.isin(m.model_id)];assert len(p)==9000
 rows=[];pred=[]; choices=pd.read_csv(old/'Selected_Candidates.csv')
 with threadpool_limits(4):
  for f in sorted(m.heldout.unique()):
   with np.load(old/f'Features_{f}.npz',allow_pickle=False) as z:X,Y,ids,roles,aa=[z[k] for k in ('X','Y','ids','roles','actions')]
   tr=np.flatnonzero(roles=='Train');va=np.flatnonzero(roles=='Validation');assert len(tr)==200 and len(va)==150 and Y.shape==(350,6)
   c=choices[choices.heldout.eq(f)].iloc[0]; b=Y[va,0]
   for k in range(2,7):
    acts=aa[:k];y=Y[:,:k]
    for depth in (2,4,6):
     t=time.monotonic();sc=StandardScaler().fit(X[tr]);xt=sc.transform(X[tr]);xv=sc.transform(X[va]);heads=[];scores=[]
     for j in range(k):
      target=y[tr,j]
      if len(np.unique(target))==1:heads.append(int(target[0]));scores.append(np.full(len(va),target[0],float));continue
      est=ExtraTreesClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=5,n_jobs=4,random_state=42);est.fit(xt,target);heads.append(est);scores.append(est.predict_proba(xv)[:,1])
     score=np.column_stack(scores);chosen=np.array([min(np.flatnonzero(r==r.max()),key=lambda j:acts[j]) for r in score]);after=y[va,chosen];repair=int(((b==0)&(after==1)).sum());harm=int(((b==1)&(after==0)).sum());mid=f'107_{f}_K{k}_D{depth}'
     joblib.dump(dict(scaler=sc,heads=heads,actions=acts,layer=int(c.layer),scope=c.scope,model='ExtraTrees',params={'depth':depth}),models/(mid+'.joblib'),compress=3)
     rows.append(dict(model_id=mid,heldout=f,K=k,model='ExtraTrees',params=json.dumps({'depth':depth}),depth=depth,repair=repair,harm=harm,net=repair-harm,accuracy=after.mean(),seconds=time.monotonic()-t))
     for i,r in enumerate(va):pred.append(dict(model_id=mid,heldout=f,K=k,id=ids[r],strength=acts[chosen[i]],baseline=int(b[i]),correct=int(after[i]),scores=json.dumps(score[i].tolist())))
     print(f'FIT {len(rows)}/60 {mid} NET {repair-harm}',flush=True)
     pd.DataFrame(rows).to_csv(out/'New_Metrics.csv',index=False)
 new=pd.DataFrame(rows);assert len(new)==60;allm=pd.concat([m,new],ignore_index=True);assert not allm.duplicated(['heldout','K','depth']).any();allm.to_csv(out/'Adaptive_Metrics.csv',index=False)
 pd.concat([p,pd.DataFrame(pred)],ignore_index=True).to_csv(out/'Adaptive_Predictions.csv',index=False)
 allm.sort_values(['heldout','net','harm','K','depth'],ascending=[True,False,True,True,True]).groupby('heldout').head(1).to_csv(out/'Provisional_Selections.csv',index=False)
 allm.pivot(index=['heldout','depth'],columns='K',values='net').to_csv(out/'Depth_K_Net.csv')
 audit=root.parent/'ProVAIL_107_Depth_Audit.zip'
 with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
  for path in out.glob('*.csv'):z.write(path,path.name)
  for name in ('Oracle_Fixed.csv','Selected_Candidates.csv','Action_Grids.json','Training_Environment.json'):z.write(old/name,name)
  z.write(__file__,'src/provail_depth107.py')
 print('AUDIT:',audit,flush=True)
