from pathlib import Path
import json, sqlite3, zipfile
import numpy as np
import pandas as pd
from . import provail_outcome_screening as o
from .provail_scope_core import sha, direction_bank

def audit(root):
    import h5py
    from threadpoolctl import threadpool_limits
    from .provail_common import MODELS
    root=Path(root); out=root/'results/outcome_screening_v1'; legacy=root/'results/scope_screening_v4_stable64'; rows=[]
    for model,layers in o.LAYERS.items():
        md,recs,hp,stamp,manifest=o.validate_inputs(root,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1',model)
        name,_,_,k=MODELS[model]; o.model_identity(Path('/root/rlads_models')/name,manifest,recs,model,stamp['dataset_sha256'])
        fm=o.select(md,legacy)
        for label, expected in [('Train',[(h,md.iloc[int(i)].id) for h,(tr,_) in fm.items() for i in tr]),('Validation',[(h,i) for h,(_,ids) in fm.items() for i in ids])]:
            p=out/f'{model}_Fixed_{label}_Plan.csv'; got=pd.read_csv(p,dtype={'id':str}); assert sorted(map(tuple,got[['heldout','id']].to_numpy()))==sorted(expected),str(p)
        stamp.update(legacy_root=str(legacy),outcome_code=o.hash_file(Path(o.__file__)),direction_version='A-positive-v1')
        for layer in layers:
            folder=out/model/f'L{layer:02d}'; mp=folder/'Manifest.json'
            if not mp.exists():
                print('Not started:',model,layer,flush=True); continue
            expected={**stamp,'layer':layer,'fold_ids':{h:ids for h,(_,ids) in fm.items()},'scoring':'full-grouped-v1'}
            assert json.loads(mp.read_text())==expected, f'Manifest mismatch {model} {layer}'
            sig=sha(expected); banks={}
            indices=sorted(set(int(i) for tr,_ in fm.values() for i in tr))
            with h5py.File(hp,'r') as f: arr=np.asarray(f['hidden_states'][indices,layer,:,:],np.float32)
            ix={i:j for j,i in enumerate(indices)}
            for held,(tr,_) in fm.items():
                with threadpool_limits(limits=3): v,n,_,_=direction_bank(arr[[ix[int(i)] for i in tr]],md.iloc[tr])
                v[6:]*=-1
                with np.load(folder/f'bank_{held}.npz',allow_pickle=False) as b:
                    assert str(b['signature'])==sig
                    old=b['v']; norms=b['norms']; banks[held]=(old,norms)
                err=float(np.max(np.abs(v-old))); normerr=float(np.max(np.abs(n-norms)))
                cos=np.sum(v.astype('float64')*old,axis=-1)/(np.linalg.norm(v.astype('float64'),axis=-1)*np.linalg.norm(old.astype('float64'),axis=-1))
                ok=bool(np.allclose(v,old,rtol=1e-4,atol=1e-6) and np.allclose(n,norms,rtol=1e-6,atol=1e-6))
                rows.append(dict(model=model,layer=layer,heldout=held,max_vector_error=err,max_norm_error=normerr,min_cosine=float(cos.min()),bitwise=bool(np.array_equal(v,old) and np.array_equal(n,norms)),passed=ok))
                print(rows[-1],flush=True)
            jobs,p=o.plan(md,recs,model,layer,fm,banks,k)
            with sqlite3.connect(f'file:{folder/"paired_scores.sqlite"}?mode=ro',uri=True) as db:
                assert db.execute('SELECT signature FROM meta').fetchall()==[(sig,)]
                scores={key:(a,b) for key,a,b in db.execute('SELECT key,base,steered FROM scores')}
            assert set(scores)<=set(jobs) and np.isfinite(list(scores.values())).all()
            if layer==o.LEGACY_LAYERS[model]:
                old=pd.read_csv(legacy/model/f'L{layer:02d}'/'Pairs.csv',dtype={'id':str}).set_index(['heldout','id','scope','direction','sign'],verify_integrity=True)
                for r in p.itertuples():
                    idx=(r.heldout,r.id,r.scope,r.direction,-r.sign if r.direction in ('D7','D8') else r.sign)
                    if idx in old.index:
                        a=old.loc[idx]; assert a.key==r.key and a.before==0 and a.strength==o.STRENGTH
                        assert np.allclose(scores[r.key],[a.base_mll,a.steered_mll],rtol=0,atol=1e-12)
            if (folder/'Pairs.csv').exists():
                saved=pd.read_csv(folder/'Pairs.csv',dtype={'id':str}); assert len(saved)==len(p) and set(saved.key)==set(jobs)==set(scores)
                assert np.allclose(saved[['base_mll','steered_mll']],np.array([scores[k] for k in saved.key]),rtol=0,atol=1e-12)
                assert np.array_equal(saved.event,(saved.steered_mll-saved.base_mll>o.EPS).astype(int))
            print(f'Checkpoint {model} L{layer}: {len(scores)}/{len(jobs)}',flush=True)
    report=pd.DataFrame(rows); report.to_csv(out/'Final_Bank_Audit.csv',index=False)
    assert len(report)>0 and report.passed.all(), 'Direction reconstruction failed; do not resume'
    print('CPU AUDIT PASS',flush=True)
    return report

def matrices(root):
    out=Path(root)/'results/outcome_screening_v1'; g=pd.read_csv(out/'Repair_By_Fold.csv')
    g=g.sort_values(['repair_pct','delta_mll','layer','scope'],ascending=[False,False,True,True]); keys=['model','heldout','outcome']; g['rank']=g.groupby(keys).cumcount()+1
    g.to_csv(out/'Ranked_Actions_By_Fold.csv',index=False)
    g.drop_duplicates(keys+['direction']).to_csv(out/'Best_Scope_By_Direction.csv',index=False)
    for model in o.LAYERS:
        for metric,label in [('repair_pct','Repair'),('delta_mll','MLL'),('N','Support')]:
            p=g[g.model==model].pivot(index=['outcome','direction','sign','scope'],columns=['layer','heldout'],values=metric)
            p.to_csv(out/f'{model}_{label}_Matrix.csv')
    target=out/'ProVAIL_Final_Screening_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file() and p.suffix in ('.csv','.json'): z.write(p,p.relative_to(out))
    print(target)
