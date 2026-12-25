import numpy as np,pandas as pd

def combine(out):
 det=pd.read_csv(out.parent/'detector_qwen123_v1/Predictions.csv');pred=pd.read_csv(out/'Predictions.csv');pred=pred[pred.role.isin(['IID_Test','OOD_Test'])];keys=['heldout','id','role'];frozen=pd.read_csv(out/'Frozen_Selections.csv')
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
 summary(['role','heldout','method']).to_csv(out/'Metrics_By_Fold.csv',index=False); b=summary(['role','method']); b.to_csv(out/'Combined_Metrics.csv',index=False); print(b.to_string(index=False),flush=True); frozen.to_csv(out/'Frozen_Selections.csv',index=False)
