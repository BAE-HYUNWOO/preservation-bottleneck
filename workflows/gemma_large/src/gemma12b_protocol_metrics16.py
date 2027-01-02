from pathlib import Path
import json,zipfile,hashlib
import numpy as np,pandas as pd,h5py,joblib
from .gemma_final_adaptive_selection import S
R=Path('/root/autodl-tmp/preservation-bottleneck')
def run():
 g=R/'results/gemma12b_protocol_rerun/stage16';j=R/'results/gemma12b_protocol_rerun/stage16_judging';frozen=R/'results/gemma12b_protocol_rerun/adaptive';o=R/'results/gemma12b_protocol_rerun/stage16_metrics';o.mkdir(exist_ok=True)
 for p,sha in json.loads((g/'Manifest.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha,p
 sel=pd.read_csv(frozen/'Provisional_Selections.csv'); weights=pd.read_csv(R/'results/gemma12b_protocol_rerun/stage15_penalty/Frozen_Weights.csv').set_index('heldout');jud=pd.read_csv(j/'Judgments.csv',keep_default_na=False);assert len(jud)==21000
 det=pd.read_csv(R/'results/gemma12b_stage12/Predictions.csv');q=det[det.role.isin(['IID_Test','OOD_Test','External_OOD'])].copy();assert len(q)==6000
 details=[];scores=[]
 for r in sel.itertuples():
  f=r.heldout;obj=joblib.load(frozen/'models'/(r.model_id+'.joblib'));acts=np.asarray(obj['actions']);w=float(weights.loc[f,'weight']);assert weights.loc[f,'model_id']==r.model_id and len(acts)==r.K
  fixed={'squad2':.23,'repliqa':.26,'nq':.17,'musique':.56}[f]
  for role,t in q[q.heldout==f].groupby('role'):
   t=t.reset_index(drop=True);ids=t.id.tolist();n=len(t);tag='external' if role=='External_OOD' else 'core'
   with h5py.File(R/f'data/activations/gemma12b_stage10/{tag}.h5','r') as h:
    ix={v:i for i,v in enumerate(h['id'].asstr()[:])};assert h['done'][:].all()
    X=np.stack([(h['hidden_states'][ix[i],obj['layer']].astype(np.uint32)<<16).view(np.float32)[S[obj['scope']]].mean(0) for i in ids])
   xt=obj['scaler'].transform(X);score=np.column_stack([np.full(n,v,float) if isinstance(v,(int,np.integer)) else v.predict_proba(xt)[:,1] for v in obj['heads']]);assert np.isfinite(score).all()
   base=t.baseline_correct.to_numpy(dtype=bool);alert=t.flagged.to_numpy(dtype=bool);u=t.gold_u.to_numpy(dtype=bool)
   outcomes={0.:t.outcome.to_numpy()};correct={0.:base}
   for a in set(acts[1:])|{fixed}:
    sub=jud[(jud.heldout==f)&np.isclose(jud.strength,a)].set_index('id').loc[ids];assert len(sub)==n and sub.correct.isin([True,False]).all();outcomes[a]=sub.outcome.to_numpy();correct[a]=sub.correct.to_numpy(dtype=bool)
   def choose(p):
    v=score-p*acts/acts[1];return acts[[min(np.flatnonzero(x==x.max()),key=lambda k:acts[k]) for x in v]]
   zero=np.zeros(n);fa=np.full(n,fixed);pa=np.full(n,acts[1]);ad=choose(0);ap=choose(w)
   policies={'Direct':(zero,False,False),'Fixed':(fa,False,False),'PeakFixed':(pa,False,False),'Adaptive':(ad,False,False),'Adaptive+P':(ap,False,False),'Detector+HA':(zero,False,True),'Detector+Fixed':(fa,True,False),'Detector+Adaptive':(ad,True,False),'Detector+Adaptive+P':(ap,True,False),'Hybrid+Fixed':(fa,False,True),'Hybrid+Adaptive':(ad,False,True),'Hybrid+P':(ap,False,True)}
   Y=np.column_stack([correct[a] for a in acts]);oracle=acts[np.argmax(Y,axis=1)];policies['MatchedOracle']=(oracle,False,False)
   for name,(chosen,only,ha) in policies.items():
    chosen=chosen.copy();chosen[~alert if only else alert if ha else np.zeros(n,bool)]=0
    for i,row in enumerate(t.itertuples()):
     a=chosen[i];hard=bool(ha and alert[i]);outcome=('AbsU' if u[i] else 'AbsA') if hard else outcomes[a][i];after=bool(u[i] if hard else correct[a][i]);details.append(dict(heldout=f,id=row.id,benchmark=row.benchmark,role=role,method=name,weight=row.weight,gold_u=u[i],flagged=alert[i],strength=a,hard_abstain=hard,baseline_correct=base[i],correct=after,outcome=outcome))
   for i,rid in enumerate(ids):
    for k,a in enumerate(acts):scores.append(dict(heldout=f,id=rid,role=role,strength=a,score=score[i,k],correct=Y[i,k]))
 d=pd.DataFrame(details);d.to_csv(o/'Predictions.csv',index=False);pd.DataFrame(scores).to_csv(o/'Action_Scores.csv',index=False)
 rows=[]
 for label,sub in [('IID',d[d.role=='IID_Test']),('Core OOD',d[d.role=='OOD_Test']),('External OOD',d[d.role=='External_OOD']),('Combined OOD',d[d.role!='IID_Test'])]:
  for method,t in sub.groupby('method'):
   for fold,v in [('ALL',t),*list(t.groupby('heldout'))]:
    wt=v.weight;u=v.gold_u;ab=v.outcome.isin(['AbsA','AbsU','InvalidA','InvalidU']);tp=wt[u&ab].sum();tn=wt[~u&~ab].sum();fp=wt[~u&ab].sum();fn=wt[u&~ab].sum();rep=wt[~v.baseline_correct&v.correct].sum();harm=wt[v.baseline_correct&~v.correct].sum()
    rows.append(dict(evaluation=label,heldout=fold,method=method,n=len(v),effective_n=wt.sum(),accuracy=wt[v.correct].sum()/wt.sum(),A_accuracy=wt[v.correct&~u].sum()/wt[~u].sum(),U_accuracy=wt[v.correct&u].sum()/wt[u].sum(),decision_macro_f1=.5*(2*tp/max(2*tp+fp+fn,1e-12)+2*tn/max(2*tn+fp+fn,1e-12)),repair=rep,harm=harm,net=rep-harm,steered=wt[v.strength!=0].sum(),hard_abstain=wt[v.hard_abstain].sum()))
 pd.DataFrame(rows).to_csv(o/'Metrics.csv',index=False)
 (o/'Summary.json').write_text(json.dumps(dict(status='PASS',instances=6000,generated_actions=21000,methods=list(d.method.unique()),test_tuning=False),indent=2))
 with zipfile.ZipFile(R.parent/'Gemma12B_Protocol_16_Metrics_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json'):z.write(p,p.name)
 print('AUDIT',R.parent/'Gemma12B_Protocol_16_Metrics_Audit.zip')
