"""Frozen external OOD detector and hard abstention replay."""
import json, hashlib, zipfile, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score, confusion_matrix
from .preservation_bottleneck import detector as D
from .preservation_bottleneck.paths import ROOT

FOLDS=('squad2','repliqa','nq','musique')
MODELS=('llama','qwen')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def boolean(s):
    v=s.astype(str).str.lower(); assert v.isin(['true','false','0','1']).all(); return v.isin(['true','1'])
def summarize(g):
    y=~g.answerable; a=g.alert; b=g.correct; h=g.ha_correct
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[False,True]).ravel()
    return dict(n=len(g),auroc=roc_auc_score(y,g.score),ap=average_precision_score(y,g.score),ba=balanced_accuracy_score(y,a),macro_f1=f1_score(y,a,average='macro'),tp=tp,fp=fp,tn=tn,fn=fn,alert_rate=a.mean(),direct=b.mean(),ha=h.mean(),repair=int(g.repair.sum()),harm=int(g.harm.sum()),net_count=int(g.repair.sum()-g.harm.sum()),net=g.repair.mean()-g.harm.mean())
def run(root=ROOT):
    root=Path(root).resolve(); assert root==ROOT
    base=root/'results/extensions/baseline13'; jp=root/'results/extensions/judging14/judging/Baseline_Judgments.csv'; rp=base/'registry.csv'; dp=root/'data/extensions/final_candidate09/Candidate_Dataset.parquet'
    out=root/'results/extensions/detector15'; out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(jp,keep_default_na=False); r=pd.read_csv(rp); ds=pd.read_parquet(dp)
    assert len(ds)==1544 and ds.id.is_unique and len(d)==len(r)==3088
    assert not d.duplicated(['model','id']).any() and not r.duplicated(['model','id']).any()
    assert set(d.model)==set(r.model)==set(MODELS)
    for c in ('answerable','correct'): d[c]=boolean(d[c])
    assert d.correct.eq(d.outcome.isin(['CorrectA','AbsU'])).all()
    assert d.outcome.isin(['CorrectA','WrongA','AbsA','AnsU','AbsU','InvalidA','InvalidU']).all()
    assert d.outcome.str[-1].eq(np.where(d.answerable,'A','U')).all()
    assert set(ds.id)==set(d.id)==set(r.id)
    for m in MODELS:
        g=d[d.model==m].set_index('id'); x=ds.set_index('id').loc[g.index]
        assert g.answerable.eq(x.answerable).all() and g.benchmark.eq(x.benchmark).all()
        manifest=json.loads((base/m/'complete.json').read_text()); assert manifest['completed']==1544 and g.baseline_signature.eq(manifest['signature']).all()
    parts=[]; configs=[]; inputs={str(p.relative_to(root)):sha(p) for p in (jp,rp,dp)}
    for m in MODELS:
        g=d[d.model==m].sort_values('id').copy(); assert len(g)==1544
        folder=root/'artifacts/frozen'/m/'detector'; selections=folder/'Frozen_Selections.csv'; inputs[str(selections.relative_to(root))]=sha(selections)
        assert set(pd.read_csv(selections).heldout)==set(FOLDS)
        for fold in FOLDS:
            row,pack=D.load_probe(m,fold); t=float(pack['threshold']); assert np.isclose(t,float(row.threshold),rtol=0,atol=1e-12)
            assert list(pack['clf'].classes_)==[0,1]
            score,alert=D.predict(m,fold,g.id.tolist(),registry=r)
            assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all() and np.array_equal(alert,score>=t)
            a=g[['model','id','benchmark','answerable','outcome','correct','baseline_signature']].copy(); a['heldout']=fold; a['role']='External_OOD_Test'; a['score']=score; a['threshold']=t; a['alert']=alert
            a['ha_outcome']=np.where(alert,np.where(a.answerable,'AbsA','AbsU'),a.outcome); a['ha_correct']=a.ha_outcome.isin(['CorrectA','AbsU']); a['repair']=~a.correct&a.ha_correct; a['harm']=a.correct&~a.ha_correct
            parts.append(a); configs.append(dict(model=m,heldout=fold,layer=int(row.layer),scope=row.scope,pooling=pack.get('pooling','mean'),threshold=t,sha256=row.sha256))
            print(f'[{len(parts)}/8] {m} {fold}: {len(a)} predictions, alerts={alert.sum()}',flush=True)
    p=pd.concat(parts,ignore_index=True); assert len(p)==12352 and not p.duplicated(['model','heldout','id']).any()
    reports=[]
    for (m,f,b),g in p.groupby(['model','heldout','benchmark']): reports.append(dict(model=m,heldout=f,benchmark=b,**summarize(g)))
    s=pd.DataFrame(reports); assert len(s)==16
    avg=s.groupby(['model','benchmark']).mean(numeric_only=True).reset_index(); avg.insert(2,'aggregation','mean_of_4_frozen_folds')
    p.to_csv(out/'Predictions.csv',index=False); s.to_csv(out/'Fold_Metrics.csv',index=False); avg.to_csv(out/'Fold_Mean.csv',index=False); pd.DataFrame(configs).to_csv(out/'Frozen_Configurations.csv',index=False)
    p.groupby(['model','heldout','benchmark','outcome','ha_outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Transitions.csv',index=False)
    (out/'complete.json').write_text(json.dumps(dict(predictions=len(p),folds=list(FOLDS),input_sha256=inputs,training=False,threshold_tuning=False,aggregation='fold mean, repeated items not independent'),indent=2))
    audit=root.parent/'Benchmark_Extension_15_16_Audit.zip'; tmp=audit.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('Predictions.csv','Fold_Metrics.csv','Fold_Mean.csv','Frozen_Configurations.csv','Outcome_Transitions.csv','complete.json'): z.write(out/name,name)
    os.replace(tmp,audit); print(avg.to_string(index=False),flush=True); print('COMPLETE',audit,flush=True)
