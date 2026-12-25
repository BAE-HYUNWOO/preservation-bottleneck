from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

TAU={'qwen':.5,'llama':.5}
TAU_NO={'qwen':2.,'llama':1.}

def thresholds(root):
    a=pd.read_csv(Path(root)/'results/shared18_mll_threshold_v1/Threshold_Macro_Results.csv')
    a=a.sort_values(['accuracy','tau'],ascending=[False,False]).drop_duplicates(['model','method'])
    return {(r.model,r.method):float(r.tau) for r in a.itertuples()}

def features(q,conditioned,steering):
    cols=[np.log1p(q.prompt_tokens.to_numpy(float))]
    if conditioned: cols.extend([(q.score-q.threshold).to_numpy(float),q.alert.to_numpy(float)])
    if steering: cols.append(q.predicted_utility.to_numpy(float))
    x=np.column_stack(cols); assert np.isfinite(x).all(); return x

def fit(q,conditioned,steering):
    if steering: q=q[q.action.eq('Steering')]
    assert len(q)>0
    y=(q.after if steering else (~q.gold_a).astype(int))-q.before
    return make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(features(q,conditioned,steering),y)

def policy(q,bundle):
    c=bundle['conditioned']; tau=bundle['tau']
    ha=np.clip(bundle['ha'].predict(features(q,c,False)),-1,1)
    st=np.clip(bundle['steer'].predict(features(q,c,True)),-1,1)
    st=np.where(q.predicted_utility.to_numpy(float)>tau,st,-np.inf)
    # Conservative tie breaking: NOOP, HA, Steering.
    choice=np.argmax(np.column_stack([np.zeros(len(q)),ha,st]),axis=1)
    return choice,ha,st

def bundle(q,c,tau):
    return dict(conditioned=c,tau=tau,ha=fit(q,c,False),steer=fit(q,c,True))

def run(root):
    root=Path(root); out=root/'results/shared18_unified_calibration_v1';out.mkdir(parents=True,exist_ok=True)
    ds=pd.read_parquet(root/'data/splits/Final_Dataset.parquet');assert ds.id.is_unique
    a=pd.read_csv(root/'results/shared18_mll_threshold_v1/evaluation/Final_Judgments.csv',keep_default_na=False)
    assert len(a)==12030 and not a.duplicated(['model','heldout','id','method']).any()
    a=a[a.method.isin(['Unified','Unified w/o det.'])].merge(ds[['id','split','group_id','answerable']],on='id',validate='many_to_one')
    assert len(a)==4812 and a.split.eq('Validation').all() and a.benchmark.ne(a.heldout).all()
    assert not set(a.group_id)&set(ds.loc[ds.split.ne('Validation'),'group_id'])
    assert a.answerable.isin([True,False,0,1]).all();a['gold_a']=a.answerable.astype(bool)
    assert a.before.isin([0,1]).all() and a.after.isin([0,1]).all()
    assert a.action.isin(['NOOP','Steering']).all()
    assert a.loc[a.predicted_utility.gt(0),'action'].eq('Steering').all()
    results=[]; summaries=[]; configs=[]
    for (m,h,method),q in a.groupby(['model','heldout','method']):
        q=q.reset_index(drop=True);c=method=='Unified';tau=thresholds(root)[m,method]
        choice=np.full(len(q),-1);ha=np.zeros(len(q));st=np.zeros(len(q));fold=np.full(len(q),-1)
        for k,(tr,va) in enumerate(GroupKFold(3).split(q,groups=q.group_id)):
            assert not set(q.iloc[tr].group_id)&set(q.iloc[va].group_id)
            choice[va],ha[va],st[va]=policy(q.iloc[va],bundle(q.iloc[tr],c,tau));fold[va]=k
        assert (choice>=0).all() and q.loc[choice==2,'action'].eq('Steering').all()
        b=q.copy();b['calibration_fold']=fold;b['ha_utility']=ha;b['steer_utility']=st;b['chosen_action']=np.array(['NOOP','HA','Steering'])[choice]
        b['policy_after']=np.select([choice==1,choice==2],[(~q.gold_a).astype(int),q.after],default=q.before).astype(int)
        b['policy_outcome']=np.select([choice==1,choice==2],[np.where(q.gold_a,'AbsA','AbsU'),q.final_outcome],default=q.baseline_outcome)
        b['repair']=((b.before==0)&(b.policy_after==1)).astype(int);b['harm']=((b.before==1)&(b.policy_after==0)).astype(int)
        b['ha_control_after']=np.where(q.alert.astype(bool),(~q.gold_a).astype(int),q.before)
        summaries.append(dict(model=m,heldout=h,method=method,tau=tau,n=len(b),noop=int((choice==0).sum()),ha=int((choice==1).sum()),steer=int((choice==2).sum()),repairs=int(b.repair.sum()),harms=int(b.harm.sum()),accuracy=b.policy_after.mean(),direct_accuracy=b.before.mean(),detector_ha_accuracy=b.ha_control_after.mean(),delta_pp=100*(b.policy_after-b.before).mean(),macro_f1=f1_score(b.gold_a,b.policy_outcome.isin(['CorrectA','WrongA','AnsU']),average='macro',zero_division=0)))
        name=f'{m}_{h}_{int(c)}.joblib';joblib.dump(bundle(q,c,tau),out/name);configs.append(dict(model=m,heldout=h,method=method,tau=tau,bundle=name,calibration='grouped OOF validation; full validation refit'))
        results.append(b[['model','heldout','id','method','calibration_fold','predicted_utility','ha_utility','steer_utility','chosen_action','baseline_outcome','policy_outcome','before','policy_after','repair','harm']]);print('CALIBRATED',m,h,method,flush=True)
    f=pd.DataFrame(summaries);assert len(f)==16;f.to_csv(out/'Unified_Fold_Results.csv',index=False)
    macro=f.groupby(['model','method'],as_index=False).mean(numeric_only=True);macro.to_csv(out/'Unified_Macro_Results.csv',index=False)
    pd.concat(results).to_csv(out/'Unified_OOF_Decisions.csv',index=False);pd.DataFrame(configs).to_csv(out/'Frozen_Unified_Configuration.csv',index=False)
    dest=root.parent/'ProVAIL_Shared18_23_Unified_Calibration_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.csv'):z.write(p,p.name)
    print(macro.to_string(index=False));print('COMPLETE',dest)
