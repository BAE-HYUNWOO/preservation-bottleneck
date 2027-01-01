from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from .preservation_bottleneck.policies import combine
from .preservation_bottleneck.evaluation import summarize

def evaluate(det,pred,bank,frozen):
 keys=['heldout','id','role']; roles=['IID_Test','OOD_Test']; bank=bank[bank.role.isin(roles)].copy()
 assert len(bank)==16800 and not bank.duplicated(keys+['strength']).any() and bank.groupby(keys).size().eq(6).all()
 a=combine(pred,det); assert len(a)==2800*15
 b=bank.pivot(index=keys,columns='strength',values='correct')
 # Fold-specific action sets; other folds' strengths are NaN.
 oracle=[]
 for r in frozen.itertuples():
  g=b.loc[b.index.get_level_values('heldout')==r.heldout]; acts=json.loads(r.actions); assert len(acts)==r.K and acts[0]==0
  assert g[acts].notna().all().all() and g.notna().sum(axis=1).eq(6).all()
  o=g.index.to_frame(index=False); o['matched']=g[acts].astype(bool).any(axis=1).to_numpy(); o['full']=g.fillna(False).astype(bool).any(axis=1).to_numpy(); oracle.append(o)
 o=pd.concat(oracle,ignore_index=True); a=a.merge(o,on=keys,validate='many_to_one'); assert len(a)==42000
 assert a.loc[a.method=='Oracle','correct'].eq(a.loc[a.method=='Oracle','full']).all()
 # Oracle decomposition applies to standalone adaptive policies, whose actions are in the retained set.
 d=a[a.method.isin(['Adaptive','AdaptivePenalty'])].copy(); assert (d.matched|~d.correct).all() and (d.matched|~d.baseline_correct).all() and (d.full|~d.matched).all()
 d['H']=d.baseline_correct&~d.correct; d['M']=~d.baseline_correct&~d.correct&d.matched; d['S']=d.full&~d.matched
 assert (d.H.astype(int)+d.M.astype(int)+d.S.astype(int)).eq(d.full.astype(int)-d.correct.astype(int)).all()
 def decomp(cols):
  t=d.groupby(cols).agg(n=('id','size'),H=('H','sum'),M=('M','sum'),S=('S','sum'),accuracy=('correct','mean'),matched_accuracy=('matched','mean'),full_accuracy=('full','mean')).reset_index(); t['HDR']=t.H/(t.H+t.M).replace(0,np.nan); return t
 # Add matched oracle as a separate retrospective result; no intervention count inferred.
 matched=a[a.method=='Vanilla'].copy(); matched['method']='MatchedOracle'; matched['correct']=matched.matched; matched['repair']=~matched.baseline_correct&matched.correct; matched['harm']=matched.baseline_correct&~matched.correct; matched['intervention']=np.nan; matched['strength']=np.nan
 a=pd.concat([a,matched],ignore_index=True)
 # The legacy combine retains proposed strength even when routing suppresses it. Explicit action label avoids ambiguity.
 a['executed_action']=np.where(a.intervention.fillna(False),'Steer','Direct'); ha=a.method.eq('Detector+HA')|a.method.str.startswith('HA_U+'); a.loc[ha&a.alert,'executed_action']='HA'; a.loc[a.method.isin(['Oracle','MatchedOracle']),'executed_action']='Retrospective'; a.loc[a.method.eq('MatchedOracle'),'executed_action']='Retrospective'
 return a,decomp(['role','method']),decomp(['role','heldout','method'])

def run(root=None):
 root=Path(root or Path(__file__).resolve().parents[1]); r=root/'results/qwen8'; out=r/'hybrid13'; out.mkdir(parents=True,exist_ok=True)
 det=pd.read_csv(r/'detector/Predictions.csv'); pred=pd.read_csv(r/'adaptive12/Predictions.csv'); frozen=pd.read_csv(r/'adaptive12/Frozen_Selections.csv'); bank=pd.read_parquet(r/'full11/Action_Bank.parquet',columns=['heldout','id','role','strength','correct'])
 a,d,f=evaluate(det,pred,bank,frozen)
 a.to_csv(out/'Combined_Predictions.csv',index=False); d.to_csv(out/'Oracle_Decomposition.csv',index=False); f.to_csv(out/'Oracle_Decomposition_By_Fold.csv',index=False)
 for cols,name in [(['role','method'],'Combined_Metrics'),(['role','heldout','method'],'Metrics_By_Fold'),(['role','method','answerable'],'Metrics_By_Answerability')]:
  t=summarize(a,cols); t.loc[t.method.eq('MatchedOracle'),'interventions']=np.nan; t.to_csv(out/(name+'.csv'),index=False)
 (out/'Audit.json').write_text(json.dumps({'status':'PASS','rows':len(a),'methods':sorted(a.method.unique()),'gpu_generations':0,'api_calls':0},indent=2))
 archive=root.parent/'Qwen3_8B_13_Hybrid_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.glob('*'):
   if p.is_file():z.write(p,p.name)
  z.write(__file__,'src/qwen_large_core_policy.py')
 print(pd.read_csv(out/'Combined_Metrics.csv').to_string(index=False)); print(d.to_string(index=False)); print('COMPLETE',archive)
