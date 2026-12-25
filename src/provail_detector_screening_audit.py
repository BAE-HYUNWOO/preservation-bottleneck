from pathlib import Path
import json, sqlite3, zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import provail_detector as det
from . import provail_detector_joint as joint
from . import provail_outcome_screening as scr
from .provail_scope_core import scopes, sha
from .provail_common import MODELS

def run(root):
    root=Path(root); base=root/'results/baseline_v1'; dataset=root/'data/splits/Final_Dataset.parquet'; dr=root/'results/detector_v4_joint'; sr=root/'results/outcome_screening_v1'; out=root/'results/detector_screening_audit_v1'; out.mkdir(parents=True,exist_ok=True)
    sel=pd.read_csv(dr/'Frozen_Selections.csv',float_precision='round_trip'); assert len(sel)==8 and not sel.duplicated(['model','outer_target']).any()
    predictions=[]; samples=[]; coverage=[]; checks=[]
    for model in MODELS:
        md,recs,hp,stamp,_=scr.validate_inputs(root,dataset,base,model)
        import h5py
        plans,_=joint.partitions(md); old=pd.read_csv(sr/f'{model}_Fixed_Validation_Plan.csv',dtype={'id':str}); oldsets={h:set(g.id) for h,g in old.groupby('heldout')}
        train=pd.read_csv(sr/f'{model}_Fixed_Train_Plan.csv',dtype={'id':str})
        for h,p in plans.items():
            assert set(train.loc[train.heldout==h,'id'])==set(md.iloc[p['Train']].id)
            r=sel[(sel.model==model)&(sel.outer_target==h)].iloc[0]; path=dr/'Frozen_Probes'/model/f'{h}.npz'; assert det.hash_file(path)==r.probe_sha256
            probe=det.load_probe(path); assert probe['layer']==r.layer and probe['key']==r.key and abs(probe['threshold']-r.threshold)<1e-12
            idx=p['Validation']; x=md.iloc[idx].copy(); assert len(x)==len(set(x.id))
            with h5py.File(hp,'r') as f: a=np.asarray(f['hidden_states'][idx,int(r.layer),:,:],dtype=np.float32)
            with threadpool_limits(limits=1): s=det.predict(probe,a)
            y=(~x.answerable.to_numpy()).astype(int); t=probe['threshold']; m=joint.metrics(y,s,t)
            assert abs(m['auroc']-r.validation_auroc)<1e-12 and abs(m['ba']-r.validation_ba)<1e-12
            alert=s>=t; after,state,repair,harm=joint.hard_abstention(y,alert,x.before,x.outcome)
            x=x.assign(model=model,heldout=h,score=s,threshold=t,alert=alert,ha_correct=after,ha_outcome=state,ha_repair=repair,ha_harm=harm,old_sample=x.id.isin(oldsets[h]),probe_sha256=r.probe_sha256)
            predictions.append(x); checks.append(dict(model=model,heldout=h,**m,probe_sha256=r.probe_sha256))
            # Proposed plan: up to 8 per original failure x alert, shared across methods. No test selection.
            for (state,flag),g in x[x.outcome.isin(scr.ACTIONS)].groupby(['outcome','alert']):
                ids=sorted(g.id,key=lambda i:(i not in oldsets[h],sha([42,h,state,bool(flag),i])))[:8]
                samples.append(g[g.id.isin(ids)])
        chosen=pd.concat([s for s in samples if s.model.iloc[0]==model]); k=MODELS[model][3]
        for layer in scr.LAYERS[model]:
            folder=sr/model/f'L{layer:02d}'; banks={}
            for h in plans:
                path=folder/f'bank_{h}.npz'
                if path.exists():
                    with np.load(path,allow_pickle=False) as z: banks[h]=(z['v'],z['norms'])
            scores=set(); db=folder/'paired_scores.sqlite'
            if db.exists():
                with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c: scores={r[0] for r in c.execute('SELECT key FROM scores')}
            for (h,state,flag),g in chosen.groupby(['heldout','outcome','alert']):
                keys=set(); total=len(g)*len(scopes(k))*len(scr.ACTIONS[state]); reused=0
                if h in banks:
                    fm={h:(plans[h]['Train'],g.id.tolist())}; jobs,aliases=scr.plan(md,recs,model,layer,fm,banks,k); keys=set(jobs); reused=len(keys & scores); total=len(keys)
                coverage.append(dict(model=model,layer=layer,heldout=h,outcome=state,alert=flag,n=len(g),actions=total,reusable=reused,pending=total-reused,bank_present=h in banks))
    p=pd.concat(predictions,ignore_index=True); assert len(p)==2406 and not p.duplicated(['model','heldout','id']).any()
    sample=pd.concat(samples,ignore_index=True); cov=pd.DataFrame(coverage)
    p.to_csv(out/'Validation_Predictions.csv',index=False); sample.to_csv(out/'Proposed_Samples.csv',index=False); cov.to_csv(out/'Proposed_Reuse.csv',index=False); pd.DataFrame(checks).to_csv(out/'Probe_Parity.csv',index=False)
    p.groupby(['model','heldout','outcome','alert','ha_outcome']).agg(n=('id','size'),old_sample=('old_sample','sum'),ha_repairs=('ha_repair','sum'),ha_harms=('ha_harm','sum')).reset_index().to_csv(out/'Outcome_Alert_Counts.csv',index=False)
    rows=[]
    for method,mask in [('Independent',np.ones(len(p),bool)),('Gated',p.alert),('HA+',~p.alert),('Unified',np.ones(len(p),bool))]:
        q=p[mask]; rows.append(q.groupby(['model','heldout','outcome','alert']).agg(n=('id','size'),old_sample=('old_sample','sum')).reset_index().assign(method=method))
    pd.concat(rows).to_csv(out/'Method_Eligibility.csv',index=False)
    print(cov.groupby(['model','layer'])[['actions','reusable','pending']].sum().to_string()); print('FROZEN DETECTOR AUDIT PASS')
    dest=root.parent/'ProVAIL_Detector_Conditioned_Audit.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.glob('*.csv'): z.write(f,f.name)
    print(dest)
