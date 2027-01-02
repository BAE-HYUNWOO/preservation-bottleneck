from pathlib import Path
import json,zipfile,hashlib
import numpy as np,pandas as pd,h5py,joblib
from .gemma_final_adaptive_selection import S
R=Path('/root/autodl-tmp/preservation-bottleneck')
def run():
 g=R/'results/gemma12b_protocol_rerun/stage15';j=R/'results/gemma12b_protocol_rerun/stage15_judging';frozen=R/'results/gemma12b_protocol_rerun/adaptive';o=R/'results/gemma12b_protocol_rerun/stage15_penalty';o.mkdir(exist_ok=True)
 manifest=json.loads((g/'Manifest.json').read_text())
 for p,sha in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha,p
 sel=pd.read_csv(frozen/'Provisional_Selections.csv');q=pd.read_csv(g/'Screening_Samples.csv');jud=pd.read_csv(j/'Judgments.csv');assert len(jud)==8400 and jud.correct.isin([True,False]).all()
 det=pd.read_csv(R/'results/gemma12b_stage12/Predictions.csv');det=det[det.role=='Calibration'];assert len(det)==2400 and det.flagged.isin([True,False]).all()
 q=q.merge(det[['heldout','id','flagged','gold_u','baseline_correct']],on=['heldout','id'],validate='one_to_one');assert len(q)==2400 and q.role.eq('Calibration').all()
 weights=[0,.01,.025,.05,.075,.10,.125,.15,.20,.25,.30];rows=[];wins=[];details=[];scores=[]
 with h5py.File(R/'data/activations/gemma12b_stage10/core.h5','r') as h:
  assert h['hidden_states'].shape==(3600,48,8,3840) and h['hidden_states'].dtype==np.uint16 and h['done'][:].all()
  ix={v:i for i,v in enumerate(h['id'].asstr()[:])};assert len(ix)==3600
  for r in sel.itertuples():
   f=r.heldout;t=q[q.heldout==f].reset_index(drop=True);ids=t.id.tolist();assert len(ids)==600 and len(set(ids))==600
   obj=joblib.load(frozen/'models'/(r.model_id+'.joblib'));acts=np.asarray(obj['actions']);assert len(acts)==r.K and acts[0]==0 and acts[1]>0 and obj['model']=='ExtraTrees'
   X=np.stack([(h['hidden_states'][ix[i],obj['layer']].astype(np.uint32)<<16).view(np.float32)[S[obj['scope']]].mean(0) for i in ids]);assert X.shape==(600,3840) and np.isfinite(X).all()
   xt=obj['scaler'].transform(X);score=np.column_stack([np.full(600,v,float) if isinstance(v,(int,np.integer)) else v.predict_proba(xt)[:,1] for v in obj['heads']]);base=t.baseline_correct.to_numpy(dtype=bool);alert=t.flagged.to_numpy(dtype=bool);u=t.gold_u.to_numpy(dtype=bool)
   Y=np.column_stack([base]+[jud[(jud.heldout==f)&np.isclose(jud.strength,a)].set_index('id').loc[ids,'correct'].to_numpy(dtype=bool) for a in acts[1:]]);assert Y.shape==score.shape
   for i,rid in enumerate(ids):
    for k,a in enumerate(acts):scores.append(dict(heldout=f,id=rid,strength=a,score=score[i,k],correct=Y[i,k],baseline_correct=base[i],flagged=alert[i]))
   def choose(w):
    v=score-w*acts/acts[1];return np.array([min(np.flatnonzero(x==x.max()),key=lambda k:acts[k]) for x in v])
   def evaluate(name,w,chosen,after):
    repair=int((~base&after).sum());harm=int((base&~after).sum());return dict(heldout=f,method=name,weight=w,K=len(acts),n=600,repair=repair,harm=harm,net=repair-harm,accuracy=after.mean(),interventions=int((chosen!=0).sum()))
   candidates=[]
   for w in weights:
    chosen=choose(w);row=evaluate('StrengthPenalty',w,chosen,Y[np.arange(600),chosen]);rows.append(row);candidates.append(row)
   win=min(candidates,key=lambda v:(-v['net'],v['harm'],v['weight']));wins.append(dict(**win,model_id=r.model_id,peak=float(acts[1])));w=win['weight']
   for name,weight,chosen in [('Direct',0,np.zeros(600,int)),('PeakFixed',0,np.ones(600,int)),('Adaptive',0,choose(0)),('Adaptive+P',w,choose(w)),('Hybrid+P',w,choose(w)),('Detector+HA',0,np.zeros(600,int))]:
    after=Y[np.arange(600),chosen].copy();chosen=chosen.copy()
    if name in ('Hybrid+P','Detector+HA'):after[alert]=u[alert];chosen[alert]=0
    rows.append(evaluate(name,weight,chosen,after))
    for i,rid in enumerate(ids):details.append(dict(heldout=f,id=rid,method=name,weight=weight,strength=acts[chosen[i]],hard_abstain=bool(alert[i] and name in ('Hybrid+P','Detector+HA')),correct=after[i],baseline_correct=base[i]))
   print(f,'K',len(acts),'penalty',w,'net',win['net'],flush=True)
 for name,data in [('Metrics',rows),('Frozen_Weights',wins),('Predictions',details),('Action_Scores',scores)]:pd.DataFrame(data).to_csv(o/(name+'.csv'),index=False)
 (o/'Summary.json').write_text(json.dumps(dict(status='PASS',calibration_instances=2400,nonzero_actions=8400,selection='standalone net, harm, weight',test_access=False),indent=2))
 with zipfile.ZipFile(R.parent/'Gemma12B_Protocol_15_Penalty_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json'):z.write(p,p.name)
 print('AUDIT',R.parent/'Gemma12B_Protocol_15_Penalty_Audit.zip')
