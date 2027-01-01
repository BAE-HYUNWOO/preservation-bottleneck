import json, zipfile
from pathlib import Path
import numpy as np, pandas as pd, h5py, joblib
from .qwen_large_detector_training import sha, metrics
ROOT=Path(__file__).resolve().parents[1]
def run():
    root=ROOT; out=root/'results/qwen8/external_detector23'; out.mkdir(parents=True,exist_ok=True)
    frozen=root/'artifacts/frozen/qwen8/detector'
    sel=pd.read_csv(frozen/'Frozen_Selections.csv'); assert len(sel)==4 and sel.heldout.is_unique
    d=pd.read_parquet(root/'data/banks/qwen8_external/baseline.parquet').sort_values('row_index').reset_index(drop=True)
    src=root/'data/activations/qwen8_external'; meta=json.loads((src/'complete.json').read_text())
    assert len(d)==800 and d.id.is_unique and d.baseline_signature.eq(meta['signature']).all()
    preds=[]; reports=[]
    with h5py.File(src/'hidden_states.h5','r') as h:
        assert h.attrs['signature']==meta['signature'] and h['id'].asstr()[:].tolist()==d.id.tolist() and h['done'][:].all()
        for f in sel.itertuples(index=False):
            p=frozen/f.heldout/'Frozen_Probe.joblib'; assert sha(p)==f.sha256
            pack=joblib.load(p); assert pack['threshold']==f.threshold or np.isclose(pack['threshold'],f.threshold,rtol=0,atol=1e-15)
            assert pack['pooling']==f.pooling and pack['normalization']==f.normalization
            pos=pack['scope_positions']; xs=[]
            for k in range(0,800,32):
                v=h['hidden_states'][k:k+32,int(f.layer)].astype(np.float32)[:,pos,:]
                x=v.mean(1) if f.pooling=='mean' else v.max(1) if f.pooling=='max' else v[:,-1,:]
                xs.append(x)
            x=np.concatenate(xs); z=(x-pack['mu'])/pack['sd']; tf=pack['transformer']; z=tf.transform(z) if tf is not None else z
            assert list(pack['clf'].classes_)==[0,1]
            sc=pack['clf'].predict_proba(z)[:,1]; t=pack['threshold']; alert=sc>=t
            y=~d.answerable.to_numpy(dtype=bool); b=d.correct.to_numpy(dtype=bool); after=np.where(alert,y,b)
            a=d[['id','benchmark','answerable','outcome','correct']].assign(heldout=f.heldout,role='External',score=sc,threshold=t,alert=alert,ha_correct=after,repair=~b&after,harm=b&~after,weight=.25)
            preds.append(a)
            for name,mask in [('All',np.ones(800,bool)),('newsqa',d.benchmark.eq('newsqa').to_numpy()),('qasper',d.benchmark.eq('qasper').to_numpy())]:
                reports.append(dict(heldout=f.heldout,benchmark=name,n=int(mask.sum()),**metrics(y[mask],sc[mask],t),direct=b[mask].mean(),ha=after[mask].mean(),repair=int((~b&after)[mask].sum()),harm=int((b&~after)[mask].sum()),net=(after[mask].astype(float)-b[mask]).mean()))
            print('[FOLD COMPLETE]',f.heldout,flush=True)
    a=pd.concat(preds,ignore_index=True); assert len(a)==3200 and not a.duplicated(['heldout','id']).any()
    r=pd.DataFrame(reports); a.to_csv(out/'Predictions.csv',index=False); r.to_csv(out/'Metrics.csv',index=False)
    r.groupby('benchmark')[['auroc','ap','ba','macro_f1','direct','ha','repair','harm','net']].mean().to_csv(out/'Fold_Mean.csv')
    sel.to_csv(out/'Frozen_Selections.csv',index=False)
    (out/'Audit.json').write_text(json.dumps(dict(status='PASS',instances=3200,unique_items=800,weight=.25,refit=False,signature=meta['signature']),indent=2))
    with zipfile.ZipFile(root.parent/'Qwen3_8B_23_External_Detector_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.csv','.json'): z.write(p,p.name)
        z.write(__file__,'src/qwen_large_external_detector.py')
    print(r.to_string(index=False),flush=True)
