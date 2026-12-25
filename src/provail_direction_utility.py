from pathlib import Path
import time, json, zipfile, hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

CONFIG={'qwen':[(18,'Q1+T')],'llama':[(14,'T2')]}
SOURCES=['mll_training_acquisition_v1','shared18_mll_training_acquisition_v1','shared22_mll_training_acquisition_v1']
KEY=['model','heldout','id','layer','scope','direction','sign','strength']
JOIN=['model','heldout','id']
SCORES={'D1':['score_A','score_U'],'D2':['score_Others','score_AnsU'],'D3':['score_AnsU','score_AbsA','score_Others']}
PARAMS=[(64,4,.8),(64,8,1.),(100,8,.8),(100,16,1.)]
DIRS=['D1','D2','D4','D5','D7','D8']
FEATURES=['f_dot_mean','f_dot_min','f_dot_max','f_norm','f_qlen','f_edit_norm','f_prompt_len']+[f'f_proj{i:02d}' for i in range(16)]+['sign','strength']

def matrix(g,det):
    x=g[FEATURES+SCORES[det]].astype('float32').copy()
    for d in DIRS:x['dir_'+d]=g.direction.eq(d).astype('float32')
    assert np.isfinite(x.to_numpy()).all()
    return x

ALLOWED={'AbsA':{('D1',1),('D2',1),('D5',1),('D7',1),('D8',1)},'AnsU':{('D1',-1),('D2',-1),('D4',1),('D7',-1),('D8',-1)}}
def ideal(g):
    return np.array([(d,int(s)) in ALLOWED.get(o,set()) for o,d,s in zip(g.outcome,g.direction,g.sign)],dtype=bool)
def target(g,penalty):
    assert g.outcome.isin(['CorrectA','AbsU','WrongA','AbsA','AnsU','InvalidA','InvalidU']).all()
    return np.where(ideal(g),g.delta_mll.to_numpy(),-float(penalty))

def choose(g,p):
    a=g[['id','group_id','outcome','edit_key','direction','sign','strength','delta_mll','proxy_target']].copy()
    a['predicted_delta']=p
    a=a.sort_values(['id','predicted_delta','edit_key'],ascending=[True,False,True]).drop_duplicates('id')
    a['oracle_delta']=a.id.map(g.groupby('id').delta_mll.max()).clip(lower=0)
    a['steer']=a.predicted_delta.gt(0)
    a['realized_delta']=a.delta_mll.where(a.steer,0.)
    a['ideal_steer']=a.steer & ideal(a)
    a['wrong_steer']=a.steer & ~ideal(a)
    a['realized_proxy']=a.proxy_target.where(a.steer,0.)
    return a

def fit(x,y,params):
    n,leaf,mf=params
    return ExtraTreesRegressor(n_estimators=n,min_samples_leaf=leaf,max_features=mf,n_jobs=8,random_state=42).fit(x,y)

def run(root,penalty=1.):
    assert penalty in (.5,1.,2.)
    root=Path(root); out=root/f'results/direction_utility_p{penalty:g}_v1'; out.mkdir(parents=True,exist_ok=True)
    route=root/'results/steering_coverage_v1/OOF_Routing.csv'
    paths=[root/'results'/s/'Training_Actions.parquet' for s in SOURCES]
    r=pd.read_csv(route); assert not r.duplicated(JOIN+['detector']).any()
    assert set(r.hard_abstain.unique()) <= {True,False}
    assert set(r.oof_fold.unique())=={0,1,2}
    data=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    assert data.split.eq('Train').all()
    assert np.allclose(data.steered_mll-data.base_mll,data.delta_mll,atol=1e-5,equal_nan=True)
    data=data[np.isfinite(data.delta_mll)].copy()
    assert data.groupby(KEY).edit_key.nunique().max()==1
    # Repeated computations may differ slightly in BF16; reject material disagreement.
    span=data.groupby(KEY).delta_mll.agg(['min','max']); diff=span['max']-span['min']
    if diff.max()>.1: raise ValueError(f'Conflicting duplicate delta MLL: {diff.max()}')
    data=data.drop_duplicates(KEY)
    assert set(data.direction.unique())<=set(DIRS)
    cov=pd.read_csv(route.parent/'Coverage.csv')
    reports=[]; choices=[]; selections=[]; coverage=[]; start=time.monotonic(); count=0
    with threadpool_limits(limits=2):
      for model,configs in CONFIG.items():
       for layer,scope in configs:
        for held in sorted(r.loc[r.model.eq(model),'heldout'].unique()):
         for det in SCORES:
          rr=r[(r.model==model)&(r.heldout==held)&(r.detector==det)&(~r.hard_abstain)].copy()
          a=data[(data.model==model)&(data.heldout==held)&(data.layer==layer)&(data.scope==scope)].copy()
          g=a.drop(columns=['group_id']).merge(rr[JOIN+['group_id','outcome','oof_fold']+SCORES[det]],on=JOIN,validate='many_to_one')
          sizes=g.groupby('id').size(); g=g[g.id.isin(sizes[sizes==24].index)].reset_index(drop=True)
          assert len(g)>0 and g.groupby('id').size().eq(24).all()
          assert not g.duplicated(["id","direction","sign","strength"]).any()
          c=cov[(cov.model==model)&(cov.heldout==held)&(cov.detector==det)&(cov.layer==layer)&(cov.scope==scope)].iloc[0]
          assert g.id.nunique()==c.complete_questions
          tag=dict(model=model,heldout=held,detector=det,layer=layer,scope=scope)
          for outcome,sub in rr.groupby('outcome'):
              coverage.append(dict(**tag,outcome=outcome,eligible=len(sub),available=sub.id.isin(g.id).sum()))
          g["proxy_target"]=target(g,penalty); x=matrix(g,det); y=g.proxy_target.to_numpy(); groups=g.group_id.to_numpy()
          splits=list(GroupKFold(3).split(x,y,groups)); best=None
          for pi,params in enumerate(PARAMS):
              p=np.full(len(g),np.nan)
              for tr,va in splits:
                  assert not set(groups[tr])&set(groups[va]); p[va]=fit(x.iloc[tr],y[tr],params).predict(x.iloc[va])
              assert np.isfinite(p).all()
              ch=choose(g,p); score=ch.realized_proxy.mean()
              reports.append(dict(**tag,param=pi,n_estimators=params[0],min_samples_leaf=params[1],max_features=params[2],questions=len(ch),mean_proxy=score,mean_delta=ch.realized_delta.mean(),oracle_delta=ch.oracle_delta.mean(),steer_rate=ch.steer.mean(),negative_rate=ch.realized_delta.lt(0).mean(),rmse=np.sqrt(np.mean((p-y)**2))))
              if best is None or score>best[0]:best=(score,pi,ch)
          score,pi,ch=best; estimator=fit(x,y,PARAMS[pi]); name=f'{model}_{held}_{det}_L{layer}_{scope.replace("+","p")}.joblib'
          tmp=out/(name+'.tmp'); joblib.dump(dict(estimator=estimator,features=list(x.columns),selection=tag,params=PARAMS[pi],threshold=0.,score_columns=SCORES[det]),tmp,compress=3); tmp.replace(out/name)
          selections.append(dict(**tag,param=pi,mean_proxy=score,mean_delta=ch.realized_delta.mean(),questions=len(ch),eligible=len(rr),bundle=name)); choices.append(ch.assign(**tag))
          count+=1; elapsed=time.monotonic()-start
          print(f'[{count}/24 {count/24:.1%}] {tag} n={len(ch)} delta={score:.4f} elapsed={elapsed/60:.1f}m ETA={elapsed/count*(24-count)/60:.1f}m',flush=True)
          pd.DataFrame(reports).to_csv(out/'CV_Results.csv',index=False); pd.DataFrame(selections).to_csv(out/'Frozen_Selections.csv',index=False)
    assert count==24
    s=pd.DataFrame(selections); s.groupby(['model','detector','layer','scope'],as_index=False).agg(mean_proxy=('mean_proxy','mean'),mean_delta=('mean_delta','mean'),questions=('questions','sum'),eligible=('eligible','sum')).to_csv(out/'Macro_Results.csv',index=False)
    all_choices=pd.concat(choices,ignore_index=True)
    all_choices.to_csv(out/'OOF_Action_Choices.csv',index=False)
    all_choices.groupby(['model','heldout','detector','outcome'],as_index=False).agg(n=('id','size'),steer_rate=('steer','mean'),ideal_rate=('ideal_steer','mean'),wrong_rate=('wrong_steer','mean'),mean_proxy=('realized_proxy','mean'),mean_delta=('realized_delta','mean')).to_csv(out/'Outcome_Steering.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'Outcome_Coverage.csv',index=False)
    (out/'Manifest.json').write_text(json.dumps(dict(penalty=penalty,configurations=count,cv_fits=count*12,refits=count,elapsed_seconds=time.monotonic()-start,duplicate_delta_max=float(diff.max()),inputs=[str(p) for p in paths]+[str(route)],note='Grouped utility CV conditional on existing direction banks and OOF routing; not nested end-to-end CV.'),indent=2))
    dest=root.parent/f'ProVAIL_37_Direction_Utility_P{penalty:g}_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ['.csv','.json']:z.write(p,p.name)
    print(dest,flush=True)
