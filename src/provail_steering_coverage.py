from pathlib import Path
import numpy as np
import pandas as pd
import joblib, zipfile
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from . import provail_multi_detector as md
from . import provail_detector as old
from . import provail_detector_joint as joint
from . import provail_pilot_design as D

CONFIG={'qwen':[(18,'Q1+T'),(22,'Q1+T')],'llama':[(14,'T1'),(14,'T2')]}

def run(root):
    root=Path(root); out=root/'results/steering_coverage_v1'; out.mkdir(parents=True,exist_ok=True)
    det=root/'results/multi_detector_mlp64_v1'; sel=pd.read_csv(det/'Frozen_Selections.csv')
    assert len(sel)==24
    sources=['mll_training_acquisition_v1','shared18_mll_training_acquisition_v1','shared22_mll_training_acquisition_v1']
    data=pd.concat([pd.read_parquet(root/'results'/s/'Training_Actions.parquet').assign(source=s) for s in sources],ignore_index=True)
    keys=['model','heldout','id','layer','scope','direction','sign','strength']
    assert data.groupby(keys).edit_key.nunique().max()==1,'Conflicting edit keys'
    data=data.drop_duplicates(keys)
    data=data[np.isfinite(data.delta_mll)]
    pred=[]; reports=[]; missing=[]; outcomes=[]
    with threadpool_limits(limits=4):
      for model in old.MODELS:
        h,meta,j,stamp=old.load_inputs(root,model,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1')
        plans,_=joint.partitions(meta)
        ys={'D1':(~meta.answerable.to_numpy()).astype(int),'D2':j.outcome.eq('AnsU').astype(int).to_numpy(),'D3':np.where(j.outcome.eq('AnsU'),0,np.where(j.outcome.eq('AbsA'),1,2))}
        for target,parts in plans.items():
          tr=parts['Train']; va=parts['Validation']; groups=meta.group_id.iloc[tr].to_numpy()
          for detname,y in ys.items():
            path=det/'Frozen_Probes'/model/target/f'{detname}.joblib'; r=sel[(sel.model==model)&(sel.outer_target==target)&(sel.detector==detname)].iloc[0]
            assert old.hash_file(path)==r.probe_sha256
            b=joblib.load(path); c=b['selection']; l=int(c['layer']); idx=md.positions(h.shape[2],c['scope']); x=h[tr,l].astype(np.float32); xv=h[va,l].astype(np.float32)
            p=np.full((len(tr),len(md.LABELS[detname])),np.nan); decisions=np.full(len(tr),-1); folds=np.full(len(tr),-1); thresholds=np.full(len(tr),np.nan)
            for fold,(a,v) in enumerate(GroupKFold(3).split(x,y[tr],groups)):
                assert not set(groups[a])&set(groups[v]); assert len(np.unique(y[tr][a]))==p.shape[1]
                pack=md.fit(x[a],y[tr][a],idx,c['family'],c['regularization']); pp=md.predict(pack,x[v]); t=md.threshold(y[va],md.predict(pack,xv)) if detname!='D3' else None
                p[v]=pp; decisions[v]=md.decision(pp,t); folds[v]=fold
                if t is not None: thresholds[v]=t
            assert np.isfinite(p).all() and (folds>=0).all()
            ha=decisions==(0 if detname=='D3' else 1)
            q=meta.iloc[tr][['id','benchmark','group_id']].copy().assign(model=model,heldout=target,detector=detname,oof_fold=folds,threshold=thresholds,pred=np.array(md.LABELS[detname])[decisions],outcome=j.outcome.to_numpy()[tr],hard_abstain=ha)
            for k,lab in enumerate(md.LABELS[detname]):q['score_'+lab]=p[:,k]
            pred.append(q); remain=q[~ha]
            for outcome,g in q.groupby('outcome'):outcomes.append(dict(model=model,heldout=target,detector=detname,outcome=outcome,total=len(g),remaining=int((~g.hard_abstain).sum())))
            for layer,scope in CONFIG[model]:
                expected=pd.DataFrame([(i,d,s,t) for i in remain.id for d in D.DIRS for s in (-1,1) for t in D.STRENGTHS],columns=['id','direction','sign','strength']).assign(model=model,heldout=target,layer=layer,scope=scope)
                avail=data[(data.model==model)&(data.heldout==target)&(data.layer==layer)&(data.scope==scope)]
                merged=expected.merge(avail[keys+['edit_key']],on=keys,how='left',validate='one_to_one'); absent=merged.edit_key.isna(); counts=merged.groupby('id').edit_key.count()
                reports.append(dict(model=model,heldout=target,detector=detname,layer=layer,scope=scope,train=len(q),remaining=len(remain),expected_actions=len(merged),available_actions=int((~absent).sum()),missing_actions=int(absent.sum()),complete_questions=int(counts.eq(24).sum()),partial_questions=int(counts.between(1,23).sum()),zero_questions=int(counts.eq(0).sum())))
                missing.append(merged.loc[absent,keys].assign(detector=detname))
            print(model,target,detname,'remaining',len(remain),'/',len(q),flush=True)
        del h
    tables={'OOF_Routing':pd.concat(pred,ignore_index=True),'Coverage':pd.DataFrame(reports),'Outcome_Counts':pd.DataFrame(outcomes),'Missing_Actions':pd.concat(missing,ignore_index=True)}
    tables['Missing_Unique']=tables['Missing_Actions'][keys].drop_duplicates()
    for name,df in tables.items():df.to_csv(out/f'{name}.csv',index=False)
    summary=tables['Coverage'].groupby(['model','detector','layer','scope'],as_index=False)[['remaining','expected_actions','available_actions','missing_actions','complete_questions','partial_questions','zero_questions']].sum();summary['coverage']=summary.available_actions/summary.expected_actions.replace(0,np.nan);summary.to_csv(out/'Coverage_Summary.csv',index=False);print(summary.to_string(index=False))
    dest=root.parent/'ProVAIL_31_Coverage_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.csv'):z.write(p,p.name)
    print(dest)
