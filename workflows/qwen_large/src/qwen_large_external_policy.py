from pathlib import Path
import json,zipfile,hashlib
import numpy as np,pandas as pd,h5py,joblib
from .provail_scope_core import scopes
from .preservation_bottleneck.evaluation import summarize

def run(root=None):
 root=Path(root or Path(__file__).resolve().parents[1]); r=root/'results/qwen8'; out=r/'external_hybrid25';out.mkdir(parents=True,exist_ok=True)
 frozen=pd.read_csv(r/'adaptive12/Frozen_Selections.csv'); audit=json.loads((r/'adaptive12/Audit.json').read_text()); det=pd.read_csv(r/'external_detector23/Predictions.csv'); bank=pd.read_parquet(r/'external_bank24/Action_Bank.parquet'); keys=['heldout','id','role']; assert len(det)==3200 and len(bank)==19200 and not bank.duplicated(keys+['strength']).any() and not det.duplicated(keys).any()
 assert bank.groupby(keys).size().eq(6).all(); assert bank.correct.eq(bank.final_outcome.isin(['CorrectA','AbsU'])).all()
 parts=[]; scores=[]; decomp=[]
 with h5py.File(root/'data/activations/qwen8_external/hidden_states.h5','r') as h:
  ids=h['id'].asstr()[:]; assert len(set(ids))==800 and h['done'][:].all(); assert h['hidden_states'].shape==(800,36,12,4096)
  for f in frozen.itertuples():
   p=r/'adaptive12'/f.heldout/'Frozen_Predictor.joblib'; assert hashlib.sha256(p.read_bytes()).hexdigest()==audit['frozen'][f.heldout]; pack=joblib.load(p); acts=np.array(json.loads(f.actions)); assert np.array_equal(acts,pack['actions']) and len(acts)==f.K and pack['layer']==f.layer and pack['scope']==f.scope
   x=np.concatenate([h['hidden_states'][i:i+32,int(f.layer)].astype(np.float32)[:,list(scopes(9)[f.scope]),:].mean(1) for i in range(0,800,32)]); assert np.isfinite(x).all(); x=pack['scaler'].transform(x)
   sc=np.column_stack([np.full(800,int(m),float) if isinstance(m,(int,np.integer)) else m.predict_proba(x)[:,1] for m in pack['heads']]); assert sc.shape==(800,len(acts))
   def choose(s):return np.array([min(np.flatnonzero(v==v.max()),key=lambda j:acts[j]) for v in s])
   g=det[det.heldout==f.heldout].set_index('id').loc[ids].reset_index(); b=bank[bank.heldout==f.heldout].pivot(index='id',columns='strength',values='correct').loc[ids]; assert b.shape==(800,6) and b.notna().all().all(); y=b[acts].to_numpy(bool); base=g.correct.to_numpy(bool); assert np.array_equal(base,y[:,0]); alert=g.alert.to_numpy(bool); ha=g.ha_correct.to_numpy(bool); matched=y.any(1); full=b.to_numpy(bool).any(1)
   scores.append(pd.DataFrame(sc,columns=[str(a) for a in acts]).assign(id=ids,heldout=f.heldout))
   def add(name,correct,strength,intervention,action):
    a=g.copy();a['baseline_correct']=base;a['baseline_outcome']=a.outcome;a['method']=name;a['correct']=correct;a['strength']=strength;a['intervention']=intervention;a['executed_action']=action;a['repair']=~base&correct;a['harm']=base&~correct;a['matched']=matched;a['full']=full;a['weight']=.25;parts.append(a)
   add('Vanilla',base,0,False,'Direct');add('Detector+HA',ha,0,alert,np.where(alert,'HA','Direct'))
   for name,ch in [('Fixed',np.ones(800,int)),('Adaptive',choose(sc)),('AdaptivePenalty',choose(sc-f.weight*acts/f.peak))]:
    st=acts[ch]; correct=y[np.arange(800),ch]; active=st!=0
    add(name,correct,st,active,np.where(active,'Steer','Direct'))
    for label,mask in [('U',alert),('A',~alert)]:add(name+'_'+label,np.where(mask,correct,base),np.where(mask,st,0),mask&active,np.where(mask&active,'Steer','Direct'))
    add('HA_U+'+name+'_A',np.where(alert,ha,correct),np.where(alert,0,st),alert|active,np.where(alert,'HA',np.where(active,'Steer','Direct')))
    if name!='Fixed':
     H=base&~correct;M=~base&~correct&matched;S=full&~matched;assert np.array_equal(H.astype(int)+M.astype(int)+S.astype(int),full.astype(int)-correct.astype(int));decomp.append(g[['heldout','id','role','benchmark','answerable']].assign(method=name,H=H,M=M,S=S,correct=correct,matched=matched,full=full,weight=.25))
   add('Oracle',full,np.nan,np.nan,'Retrospective');add('MatchedOracle',matched,np.nan,np.nan,'Retrospective');print('FOLD COMPLETE',f.heldout,flush=True)
 a=pd.concat(parts,ignore_index=True);d=pd.concat(decomp,ignore_index=True);assert len(a)==51200 and not a.duplicated(keys+['method']).any();a.to_csv(out/'Combined_Predictions.csv',index=False);d.to_csv(out/'Oracle_Decomposition_Items.csv',index=False);pd.concat(scores).to_csv(out/'Scores.csv',index=False)
 for cols,name in [(['role','method'],'Combined_Metrics'),(['role','heldout','method'],'Metrics_By_Fold'),(['role','benchmark','method'],'Metrics_By_Benchmark'),(['role','benchmark','answerable','method'],'Metrics_By_Answerability')]:
  t=summarize(a,cols);t.loc[t.method.isin(['Oracle','MatchedOracle']),'interventions']=np.nan
  for c in ['n','repair','harm','net','interventions']:t[c+'_weighted']=t[c]*.25
  t.to_csv(out/(name+'.csv'),index=False)
 for cols,name in [(['role','method'],'Oracle_Decomposition'),(['role','benchmark','method'],'Oracle_Decomposition_By_Benchmark'),(['role','heldout','method'],'Oracle_Decomposition_By_Fold')]:
  t=d.groupby(cols).agg(n=('id','size'),H=('H','sum'),M=('M','sum'),S=('S','sum'),accuracy=('correct','mean'),matched_accuracy=('matched','mean'),full_accuracy=('full','mean')).reset_index();t['HDR']=t.H/(t.H+t.M).replace(0,np.nan)
  for c in ['n','H','M','S']:t[c+'_weighted']=t[c]*.25
  t.to_csv(out/(name+'.csv'),index=False)
 frozen.to_csv(out/'Frozen_Selections.csv',index=False);(out/'Audit.json').write_text(json.dumps(dict(status='PASS',rows=len(a),refit=False,gpu_generations=0,api_calls=0,weight=.25),indent=2)); archive=root.parent/'Qwen3_8B_25_External_Hybrid_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.glob('*'):z.write(p,p.name)
  z.write(__file__,'src/qwen_large_external_policy.py')
 print(pd.read_csv(out/'Combined_Metrics.csv').to_string(index=False));print('COMPLETE',archive)
