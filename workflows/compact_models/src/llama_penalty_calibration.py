from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd,h5py,joblib
from .provail_scope_core import scopes
from .provail_common import ROOT
from .llama_action_calibration import sha

def run(root=ROOT):
 root=Path(root); old=root/'results/calibration112_v1'; prev=root/'results/adaptive106_v1'; out=root/'results/penalty113_v1';out.mkdir(parents=True,exist_ok=True)
 weights=[0,.01,.025,.05,.075,.10,.125,.15,.20,.25,.30]; samples=pd.read_csv(old/'Samples.csv');jud=pd.read_csv(old/'Judgments.csv'); frozen=pd.read_csv(old/'Frozen_K.csv'); prior=pd.read_csv(old/'Metrics.csv'); reg=pd.read_csv(root/'results/update99/Hidden_Registry.csv');reg=reg[reg.model=='llama'];sel=pd.read_csv(prev/'Selected_Candidates.csv'); manifest=json.loads((old/'Manifest.json').read_text()); rows=[];details=[];scores=[];wins=[]
 for r in frozen.itertuples():
  f=r.heldout; q=samples[samples.heldout==f].reset_index(drop=True);ids=q.id.tolist();assert q.id.is_unique and q.role.value_counts().to_dict()=={'Calibration':600,'OOD_Pilot':20}
  c=sel[sel.heldout==f].iloc[0];p=prev/'models'/(r.model_id+'.joblib');assert sha(p)==manifest['models'][r.model_id];obj=joblib.load(p);acts=np.array(obj['actions']);assert len(acts)==r.K and acts[0]==0
  X=np.full((len(ids),3072),np.nan,np.float32);ix={rid:i for i,rid in enumerate(ids)}
  for path,g in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(path,'r') as h:
    for rr in g.itertuples():
     assert h['id'].asstr()[rr.row]==rr.id and h['done'][rr.row];X[ix[rr.id]]=h['hidden_states'][rr.row,int(c.layer),:,:].astype(np.float32)[list(scopes(5)[c.scope]),:].mean(0)
  assert np.isfinite(X).all();xt=obj['scaler'].transform(X);score=np.column_stack([np.full(len(ids),h,float) if isinstance(h,(int,np.integer)) else h.predict_proba(xt)[:,1] for h in obj['heads']]);base=q.outcome.isin(['CorrectA','AbsU']).to_numpy();Y=np.column_stack([base if a==0 else jud[(jud.heldout==f)&np.isclose(jud.strength,a)].set_index('id').loc[ids].correct.to_numpy(dtype=bool) for a in acts]);assert Y.shape==score.shape
  for i,rid in enumerate(ids):
   for k,a in enumerate(acts):scores.append(dict(heldout=f,id=rid,role=q.role[i],strength=a,score=score[i,k],correct=Y[i,k],baseline_correct=base[i]))
  def evaluate(name,w,chosen,role):
   mask=q.role.to_numpy()==role;after=Y[np.arange(len(ids)),chosen];repair=int((~base&after&mask).sum());harm=int((base&~after&mask).sum());return dict(heldout=f,method=name,weight=w,role=role,K=len(acts),n=int(mask.sum()),repair=repair,harm=harm,net=repair-harm,accuracy=float(after[mask].mean()),interventions=int(((chosen!=0)&mask).sum()))
  def choose(w):
   v=score-w*acts/acts[1];return np.array([min(np.flatnonzero(x==x.max()),key=lambda j:acts[j]) for x in v])
  candidates=[]
  for w in weights:
   row=evaluate('StrengthPenalty',w,choose(w),'Calibration');candidates.append(row);rows.append(row)
   if w in [0,.01,.025,.05,.10]:
    ref=prior[(prior.heldout==f)&(prior.method=='StrengthPenalty')&(prior.role=='Calibration')&np.isclose(prior.weight,w)].iloc[0];assert all(row[k]==ref[k] for k in ['repair','harm','net','interventions']), (f,w,row,ref)
  win=min(candidates,key=lambda r:(-r['net'],r['harm'],r['weight']));wins.append(win);w=win['weight'];oldw=float(pd.read_csv(old/'Frozen_Weights.csv').query('heldout==@f and method=="StrengthPenalty"').weight.iloc[0]);methods=[('Vanilla',0,np.zeros(len(ids),int)),('Fixed',0,np.ones(len(ids),int)),('Adaptive',0,choose(0)),('Penalty112',oldw,choose(oldw)),('Penalty113',w,choose(w))]
  for name,w,chosen in methods:
   for role in ['Calibration','OOD_Pilot']:rows.append(evaluate(name,w,chosen,role))
   for i,rid in enumerate(ids):details.append(dict(heldout=f,id=rid,role=q.role[i],method=name,weight=w,strength=acts[chosen[i]],correct=Y[i,chosen[i]],baseline_correct=base[i]))
  print(f,'K',len(acts),'selected',win['weight'],'cal net',win['net'],'OOD',rows[-1],flush=True)
 for name,data in [('Metrics',rows),('Frozen_Weights',wins),('Predictions',details),('Action_Scores',scores)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
 m=pd.DataFrame(rows);m=m[m.method!='StrengthPenalty'];m.groupby(['method','role'])[['n','repair','harm','net','interventions']].sum().assign(accuracy=lambda x:(x.net+x.n*0)/x.n).drop(columns='accuracy').to_csv(out/'Overall_Metrics.csv');print(m.to_string(index=False))
 archive=root.parent/'ProVAIL_113_Penalty_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.glob('*.csv'):z.write(p,p.name)
  z.write(__file__,'src/llama_penalty_calibration.py')
 print('AUDIT',archive)
