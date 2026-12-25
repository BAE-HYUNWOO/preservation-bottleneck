"""Source-train grouped OOF regression; no generation or semantic labels."""
import hashlib,json,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error,mean_absolute_error
from threadpoolctl import threadpool_limits
from . import provail_pregen_predictors as P
FAMILIES=('Ridge','ExtraTrees','XGBoost','CatBoost','MLP')
METHODS=('Independent','Gated','HA+','Unified','Unified w/o det.')
def make(f):return P.make('Linear' if f=='Ridge' else f,False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(root):
    root=Path(root);src=root/'results/mll_training_acquisition_v1';out=root/'results/mll_predictor_selection_v1';out.mkdir(parents=True,exist_ok=True)
    a=pd.read_parquet(src/'Training_Actions.parquet');n=pd.read_parquet(src/'NOOP.parquet');cfg=pd.read_csv(src/'Frozen_Configuration.csv');manifest=json.loads((src/'Manifest.json').read_text())
    assert manifest['dataset']=='891b28fb8abd5dc8a59a019ad3ae0b27f289c572844696d68aa34ac70ea73cba'
    assert len(a)==182736 and a.split.eq('Train').all() and a.benchmark.ne(a.heldout).all()
    assert not a.duplicated(['model','heldout','id','layer','scope','direction','sign','strength']).any()
    assert np.isfinite(a[['base_mll','steered_mll','delta_mll']]).all().all() and np.allclose(a.delta_mll,a.steered_mll-a.base_mll,rtol=1e-6,atol=1e-7)
    assert set(a.direction)=={'D1','D2','D4','D5','D7','D8'} and set(a.sign)=={-1,1} and set(a.strength)=={.75,1.25}
    assert a.groupby(['model','heldout','id']).group_id.nunique().eq(1).all()
    e=a.assign(method=a.methods.str.split('|')).explode('method');keys=['model','heldout','id','method'];counts=e.groupby(keys).size();assert counts.eq(24).all()
    assert not n.duplicated(keys).any() and n.delta_mll.eq(0).all() and set(map(tuple,n[keys].to_numpy()))==set(counts.index)
    assert e.merge(cfg,on=['model','heldout','method','layer','scope'],how='inner').shape[0]==len(e)
    assert e.loc[e.method.eq('Gated'),'alert'].astype(bool).all() and not e.loc[e.method.eq('HA+'),'alert'].astype(bool).any()
    ds=pd.read_parquet(root/'data/splits/Final_Dataset.parquet');assert not ds.id.duplicated().any()
    check=a[['id','group_id','benchmark','split']].drop_duplicates().merge(ds[['id','group_id','benchmark','split']],on=['id','group_id','benchmark','split']);assert len(check)==a[['id','group_id','benchmark','split']].drop_duplicates().shape[0]
    assert not set(ds.loc[ds.split.eq('Train'),'group_id'])&set(ds.loc[~ds.split.eq('Train'),'group_id'])
    signature=dict(data=sha(src/'Training_Actions.parquet'),noop=sha(src/'NOOP.parquet'),code=sha(Path(__file__)),features_code=sha(Path(P.__file__)))
    mp=out/'Manifest.json';assert not mp.exists() or json.loads(mp.read_text())==signature,'Existing run differs';mp.write_text(json.dumps(signature,indent=2))
    print('AUDIT PASS',len(a),'actions',flush=True)
    results=[];choices=[];start=time.monotonic();total=8*2*5*3;done=0
    for (m,h),b in a.groupby(['model','heldout'],sort=True):
        b=b.reset_index(drop=True);y=b.delta_mll.to_numpy(float);splits=list(GroupKFold(3).split(b,groups=b.group_id));cv=np.full(len(b),-1)
        for k,(tr,va) in enumerate(splits):
            assert not set(b.iloc[tr].id)&set(b.iloc[va].id) and not set(b.iloc[tr].group_id)&set(b.iloc[va].group_id);cv[va]=k
        assert (cv>=0).all()
        for conditioned in (False,True):
            X=P.matrix(b,conditioned);methods=('Gated','HA+','Unified') if conditioned else ('Independent','Unified w/o det.')
            for f in FAMILIES:
                path=out/f'{m}_{h}_{int(conditioned)}_{f}.npz'
                if path.exists():
                    with np.load(path) as z:pred=z['pred'];assert np.array_equal(z['cv'],cv)
                    done+=3
                else:
                    pred=np.full(len(b),np.nan)
                    for tr,va in splits:
                        with threadpool_limits(limits=8):
                            est=make(f);est.fit(X[tr],y[tr]);pred[va]=est.predict(X[va])
                        done+=1;print(f'{done}/{total} ({done/total:.1%}) {m} {h} conditioned={conditioned} {f} elapsed={(time.monotonic()-start)/60:.1f} min',flush=True)
                    assert np.isfinite(pred).all();tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,pred=pred,cv=cv);tmp.replace(path)
                assert pred.shape==y.shape and np.isfinite(pred).all()
                for method in methods:
                    sub=b.loc[b.methods.str.split('|').map(lambda v:method in v),['id','edit_key','delta_mll']].copy();sub['pred']=pred[sub.index];sub['cv']=cv[sub.index]
                    assert sub.groupby('id').size().eq(24).all()
                    best=sub.sort_values(['id','pred','edit_key'],ascending=[True,False,True]).drop_duplicates('id').copy();oracle=sub.groupby('id').delta_mll.max().clip(lower=0)
                    best['steer']=best.pred.gt(0);best['realized']=best.delta_mll.where(best.steer,0);best['oracle']=best.id.map(oracle);best['selected_action']=best.edit_key.where(best.steer,'NOOP')
                    best=best.assign(model=m,heldout=h,method=method,family=f);choices.append(best)
                    results.append(dict(model=m,heldout=h,method=method,family=f,conditioned=conditioned,questions=len(best),actions=len(sub),mean_delta_mll=best.realized.mean(),oracle_delta_mll=best.oracle.mean(),regret=(best.oracle-best.realized).mean(),steer_rate=best.steer.mean(),negative_rate=best.realized.lt(0).mean(),rmse=np.sqrt(mean_squared_error(sub.delta_mll,sub.pred)),mae=mean_absolute_error(sub.delta_mll,sub.pred)))
    r=pd.DataFrame(results);r.to_csv(out/'Predictor_Results.csv',index=False);pd.concat(choices,ignore_index=True).to_parquet(out/'OOF_Choices.parquet',index=False)
    # One shared regressor per feature condition, equal method weighting without duplicate ablation.
    s=r[r.method.ne('Unified w/o det.')].groupby(['model','heldout','conditioned','family'],as_index=False).agg(mean_delta_mll=('mean_delta_mll','mean'),rmse=('rmse','mean'))
    frozen=s.sort_values(['model','heldout','conditioned','mean_delta_mll','rmse','family'],ascending=[True,True,True,False,True,True]).drop_duplicates(['model','heldout','conditioned']);assert len(frozen)==16
    s.to_csv(out/'Family_Rankings.csv',index=False);frozen.to_csv(out/'Frozen_Predictors.csv',index=False)
    r.groupby(['model','method','family'],as_index=False).mean(numeric_only=True).to_csv(out/'Macro_Results.csv',index=False)
    dest=root.parent/'ProVAIL_20_MLL_Predictor_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['Manifest.json','Predictor_Results.csv','OOF_Choices.parquet','Family_Rankings.csv','Frozen_Predictors.csv','Macro_Results.csv']:z.write(out/name,name)
    print(frozen.to_string(index=False));print('COMPLETE',dest,flush=True)
