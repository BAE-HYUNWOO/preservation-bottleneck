"""09: CPU-only final semantic utility estimator refit; no test inference."""
import json, time, fcntl, os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from threadpoolctl import threadpool_limits
from . import provail_pilot_design as D
from . import provail_pregen_predictors as P
from .provail_common import load_rows, digest


def feature_names(conditioned):
    return list(P.FEATURES)+['dir_'+s for s in D.DIRS]+['scope_'+s for s in ('Q1+T','Q2+T','T1','T2')]+(['detector_margin','detector_alert'] if conditioned else [])


def ha_matrix(q,conditioned):
    cols=[q.f_prompt_len]
    if conditioned: cols=[q.score-q.threshold,q.alert.astype(float)]+cols
    return np.column_stack(cols).astype(float)


def fit(X,y,family):
    classes=np.unique(y)
    assert set(classes)<=set(P.CLASSES) and np.isfinite(X).all()
    est=None
    if len(classes)>1:
        est=P.make(family,True)
        est.fit(X,np.searchsorted(classes,y))
    return dict(estimator=est,classes=classes.tolist())


def predict(bundle,X):
    classes=np.asarray(bundle['classes']); out=np.zeros((len(X),3))
    assert np.isfinite(X).all()
    a=np.ones((len(X),1)) if bundle['estimator'] is None else bundle['estimator'].predict_proba(X)
    out[:,np.searchsorted(P.CLASSES,classes)]=a
    assert np.isfinite(out).all() and np.allclose(out.sum(1),1,atol=1e-5)
    return out


def run(root):
    root=Path(root); pilot=root/'results/intervention_pilot_gen_v2'; base=root/'results/baseline_v1'; det=root/'results/detector_v4_joint'
    out=root/'results/pregen_final_predictor_v1'; out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run(root,pilot,base,det,out)


def _run(root,pilot,base,det,out):
    start=time.monotonic(); dataset=root/'data/splits/Final_Dataset.parquet'
    rows=load_rows(root,dataset); logical=digest(rows); md=pd.DataFrame(rows).set_index('id')
    stamp=json.loads((pilot/'Judging_Complete.json').read_text()); jp=pilot/'Intervention_Judged.csv'
    assert stamp['n']==64512 and D.filehash(jp)==stamp['sha256']
    assert json.loads((root/'results/pregen_predictor_comparison_v1/Predictor_Complete.json').read_text())['blocks']==80
    assert not {'f_baseline_gen_len','f_baseline_abstain'} & set(P.FEATURES)
    cols=list(dict.fromkeys(['model','heldout','id','benchmark','group_id','action_id','direction','scope','score','threshold','alert','probe_sha256','before','after','answerable','baseline_outcome','utility','repair','harm']+list(P.FEATURES)))
    d=pd.read_csv(jp,usecols=cols,float_precision='round_trip'); assert len(d)==64512 and d.action_id.is_unique
    plan=pd.read_csv(pilot/'Action_Plan.csv'); sample=pd.read_csv(pilot/'Frozen_Samples.csv')
    keys=['model','heldout','id','benchmark','group_id','region','layer','scope','direction','sign','strength','action_id']
    pd.testing.assert_frame_equal(d[keys].sort_values('action_id').reset_index(drop=True),plan[keys].sort_values('action_id').reset_index(drop=True),check_dtype=False)
    assert set(map(tuple,d[['model','heldout','id']].drop_duplicates().values))==set(map(tuple,sample[['model','heldout','id']].values)) and sample.split.eq('Train').all()
    assert d.utility.eq(d.after.astype(int)-d.before.astype(int)).all() and d.repair.eq(d.utility.eq(1)).all() and d.harm.eq(d.utility.eq(-1)).all()
    sel=pd.read_csv(det/'Frozen_Selections.csv',float_precision='round_trip'); cfg=pd.read_csv(root/'config/provail_pilot/Frozen_Selections.csv',float_precision='round_trip'); pd.testing.assert_frame_equal(sel.sort_values(['model','outer_target']).reset_index(drop=True),cfg.sort_values(['model','outer_target']).reset_index(drop=True))
    hashes={}; coverage=[]
    import h5py
    for m in D.REGIONS:
        pm=json.loads((pilot/f'{m}_Manifest.json').read_text()); bm=json.loads((base/m/'complete.json').read_text())
        assert logical==pm['dataset_sha256']==bm['dataset_sha256'], 'Logical dataset mismatch; stop'
        assert pm['baseline_signature']==bm['signature'] and D.filehash(base/'judging/Baseline_Judgments.csv')==pm['judgments_sha256']
        hp=base/m/'hidden_states.h5'; assert hp.stat().st_size==pm['h5_size'] and hp.stat().st_mtime_ns==pm['h5_mtime']
        with h5py.File(hp,'r') as f:
            assert f.attrs['signature']==bm['signature'] and f['done'][:].all() and set(f['id'].asstr()[:])==set(md.index)
        for h in D.DOMAINS:
            g=d[(d.model==m)&(d.heldout==h)]; q=md.loc[g.id]; assert len(g) and g.id.nunique()==64 and q.split.eq('Train').all() and q.benchmark.ne(h).all()
            for c in ['benchmark','group_id','answerable']: assert np.array_equal(q[c].to_numpy(),g[c].to_numpy())
            assert not set(q.group_id)&set(md.loc[md.benchmark.eq(h),'group_id'])
            assert set(g.layer)==set().union(*map(set,D.REGIONS[m])) and set(g.scope)==set(D.scope_map(m,h).values())
            assert g.groupby('id').layer.nunique().eq(3).all()
            r=sel[(sel.model==m)&(sel.outer_target==h)].iloc[0]; probe=det/'Frozen_Probes'/m/f'{h}.npz'; assert D.filehash(probe)==r.probe_sha256 and g.probe_sha256.eq(r.probe_sha256).all() and np.allclose(g.threshold,r.threshold,rtol=0,atol=1e-12) and g.alert.eq(g.score>=g.threshold).all()
            hashes[str(probe.relative_to(root))]=D.filehash(probe)
            for ell,n in g[['id','layer']].drop_duplicates().groupby('layer').size().items():
                coverage.append(dict(model=m,heldout=h,layer=int(ell),questions=int(n)))
                bank=pilot/'banks'/m/f'L{ell:02d}_{h}.npz'
                with np.load(bank,allow_pickle=False) as z:
                    expected=D.sha([pm,m,int(ell),D.VERSION,'A-positive',D.filehash(root/'src/provail_scope_core.py')]); assert str(z['sig'])==expected and np.isfinite(z['v']).all() and np.isfinite(z['n']).all()
                hashes[str(bank.relative_to(root))]=D.filehash(bank)
    print('Integrity PASS | logical SHA:',logical,'| parquet byte SHA:',D.filehash(dataset),flush=True)
    manifest=dict(version='pregen-final-predictor-v1',logical_dataset_sha256=logical,parquet_sha256=D.filehash(dataset),judged_sha256=stamp['sha256'],sklearn=sklearn.__version__,supervision='actual-only',family='ExtraTrees',features={str(c):feature_names(c) for c in (False,True)},scope=D.SCOPE,bank_probe_hashes=hashes,source_hashes={p.name:D.filehash(p) for p in [Path(__file__),Path(P.__file__),Path(D.__file__)]})
    mp=out/'Manifest.json'
    if mp.exists(): assert json.loads(mp.read_text())==json.loads(json.dumps(manifest)), 'Resume mismatch'
    D.atomic_json(mp,manifest); D.atomic_csv(out/'Layer_Coverage.csv',pd.DataFrame(coverage))
    done=[]; importance=[]; parity=[]
    with threadpool_limits(limits=1):
        for (m,h),g in d.groupby(['model','heldout']):
            g=g.sort_values('action_id').reset_index(drop=True); q=g.drop_duplicates('id'); y=g.utility.to_numpy(int); hy=(~q.answerable.astype(bool)).astype(int)-q.before.astype(int)
            for c in (False,True):
                name=f'{m}_{h}_{int(c)}'; path=out/(name+'.joblib'); marker=out/(name+'.json')
                if marker.exists():
                    meta=json.loads(marker.read_text()); assert D.filehash(path)==meta['sha256']; bundle=joblib.load(path)
                else:
                    X=P.matrix(g,c); H=ha_matrix(q,c)
                    bundle=dict(steering=fit(X,y,'ExtraTrees'),ha=fit(H,hy.to_numpy(),'Linear'),feature_names=feature_names(c),conditioned=c,model=m,heldout=h)
                    predict(bundle['steering'],X[:64]); predict(bundle['ha'],H)
                    tmp=path.with_suffix('.tmp'); joblib.dump(bundle,tmp,compress=3); os.replace(tmp,path)
                    meta=dict(model=m,heldout=h,conditioned=c,n_actions=len(g),n_questions=len(q),sha256=D.filehash(path)); D.atomic_json(marker,meta)
                assert bundle['feature_names']==feature_names(c) and bundle['conditioned']==c
                X=P.matrix(g,c); H=ha_matrix(q,c)
                assert X.shape[1]==len(feature_names(c))
                reloaded=joblib.load(path)
                for kind,xx in [('steering',X[:64]),('ha',H)]:
                    a = np.asarray(predict(bundle[kind],xx))
                    b = np.asarray(predict(reloaded[kind],xx))
                    assert a.shape == b.shape
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    diff = float(np.max(np.abs(a-b)))
                    print(f"Reload parity | {kind} | max_abs_diff={diff:.3e}", flush=True)
                    assert np.allclose(a,b,rtol=1e-8,atol=1e-10), f"Parity failed: {kind}, diff={diff}"
                parity.append(dict(model=m,heldout=h,conditioned=c,passed=True))
                est=bundle['steering']['estimator']
                if est is not None:
                    importance.extend(dict(model=m,heldout=h,conditioned=c,feature=f,importance=float(v)) for f,v in zip(feature_names(c),est.feature_importances_))
                done.append(meta); D.progress('FINAL REFIT',len(done),16,start,0,name)
    assert len(done)==16
    D.atomic_csv(out/'Training_Summary.csv',pd.DataFrame(done)); D.atomic_json(out/'Complete.json',dict(n_models=16,n_steering=16,n_ha=16,manifest_sha256=D.filehash(mp),seconds=time.monotonic()-start))
    D.atomic_csv(out/'Feature_Importance.csv',pd.DataFrame(importance)); D.atomic_csv(out/'Reload_Parity.csv',pd.DataFrame(parity))
    D.atomic_json(out/'Feature_Audit.json',dict(steering={str(c):feature_names(c) for c in (False,True)},ha={'False':['f_prompt_len'],'True':['detector_margin','detector_alert','f_prompt_len']},policy_parameters_selected=False))
    import zipfile
    archive=root.parent/'ProVAIL_PreGen_Final_Predictor_Audit.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.csv','.json'): z.write(f,f.name)
    print('COMPLETE:',out,archive,flush=True); return pd.DataFrame(done)
