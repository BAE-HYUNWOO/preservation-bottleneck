import json
import numpy as np,pandas as pd,h5py,joblib
from pathlib import Path

def evaluate(out,q,reg,df,settings,actions,S):
 root=out.parent.parent; prev=out.parent/'full115_v1'; det=pd.read_csv(out.parent/'detector100_v1/Predictions.csv'); frozen=pd.read_csv(prev/'Frozen_Selections.csv'); rows=[]
 for f,aa in actions.items():
  sub=q[q.heldout==f].reset_index(drop=True); ids=sub.id.tolist(); ix={v:i for i,v in enumerate(ids)}; l,scope,peak=settings[f]; sel=frozen[frozen.heldout==f].iloc[0]; acts=np.array(json.loads(sel.actions)); assert list(acts)==aa[:int(sel.K)]
  obj=joblib.load(prev/'models'/f'{f}_K{sel.K}.joblib'); assert list(obj['actions'])==list(acts) and obj['layer']==l and obj['scope']==scope
  X=np.empty((len(ids),3072),np.float32); seen=set()
  for p,g in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(p,'r') as h:
    for r in g.itertuples():
     assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]; X[ix[r.id]]=h['hidden_states'][r.row,l,:,:].astype(np.float32)[list(S[scope])].mean(0); seen.add(r.id)
  assert seen==set(ids) and np.isfinite(X).all()
  xx=obj['scaler'].transform(X); score=np.column_stack([np.full(len(ids),h,float) if isinstance(h,(int,np.integer)) else h.predict_proba(xx)[:,1] for h in obj['heads']]); base=sub.outcome.isin(['CorrectA','AbsU']).to_numpy(); Y=np.column_stack([base]+[df[(df.heldout==f)&(df.strength==a)].set_index('id').loc[ids,'correct'].to_numpy(dtype=bool) for a in aa[1:]])
  def choose(v,a):return np.array([min(np.flatnonzero(r==r.max()),key=lambda j:a[j]) for r in v])
  methods={'Vanilla':np.zeros(len(ids),int),'Fixed':np.ones(len(ids),int),'Adaptive':choose(score,acts),'AdaptivePenalty':choose(score-sel.weight*acts/peak,acts),'Oracle':choose(Y.astype(float),np.array(aa))}
  for name,ch in methods.items():
   for i in range(len(ids)):rows.append(dict(heldout=f,id=ids[i],role='OOD_Test',method=name,strength=aa[ch[i]],baseline_correct=bool(base[i]),correct=bool(Y[i,ch[i]]),baseline_outcome=sub.outcome.iloc[i]))
 pilot=pd.DataFrame(rows); pilot.to_csv(out/'Pilot_Predictions.csv',index=False); old=pd.read_csv(prev/'Predictions.csv'); old=old[old.role.isin(['IID_Test','OOD_Test'])]; pred=pd.concat([old,pilot],ignore_index=True); keys=['heldout','id','role']; assert not pred.duplicated(keys+['method']).any()
 det=det[det.role.isin(['IID_Test','OOD_Test'])]; assert not det.duplicated(keys).any(); assert len(det)==2800
 for name,g in pred.groupby('method'):
  assert len(g)==2800 and set(map(tuple,g[keys].values))==set(map(tuple,det[keys].values)),name
 x=pred.merge(det[keys+['benchmark','answerable','outcome','correct','score','threshold','alert','ha_correct']].rename(columns={'correct':'det_base'}),on=keys,validate='many_to_one'); assert x.baseline_correct.eq(x.det_base).all() and x.baseline_outcome.eq(x.outcome).all()
 parts=[]
 def add(g,name,y,intervene):
  a=g.copy(); a['method']=name; a['correct']=y; a['intervention']=intervene; parts.append(a)
 v=x[x.method=='Vanilla']; add(v,'Vanilla',v.baseline_correct,False); add(v,'Detector+HA',v.ha_correct,v.alert)
 for name in ['Fixed','Adaptive','AdaptivePenalty','Oracle']:
  g=x[x.method==name]; add(g,name,g.correct,g.strength.ne(0))
  if name=='Oracle':continue
  for label,mask in [('U',g.alert),('A',~g.alert)]:add(g,name+'_'+label,np.where(mask,g.correct,g.baseline_correct),mask&g.strength.ne(0))
  add(g,'HA_U+'+name+'_A',np.where(g.alert,g.ha_correct,g.correct),g.alert|g.strength.ne(0))
 a=pd.concat(parts,ignore_index=True); a['repair']=~a.baseline_correct&a.correct; a['harm']=a.baseline_correct&~a.correct; a.to_csv(out/'Combined_Predictions.csv',index=False)
 def summary(cols):
  b=a.groupby(cols).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum'),interventions=('intervention','sum')).reset_index(); b['net']=b.repair-b.harm; return b
 summary(['role','heldout','method']).to_csv(out/'Metrics_By_Fold.csv',index=False); b=summary(['role','method']); b.to_csv(out/'Metrics.csv',index=False); print(b.to_string(index=False),flush=True); frozen.to_csv(out/'Frozen_Selections.csv',index=False)
