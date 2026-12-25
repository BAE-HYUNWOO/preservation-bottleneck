from pathlib import Path
import time, zipfile, json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score
from . import provail_detector as old
from . import provail_detector_joint as joint
from .provail_detector_reporting import summarize


def run(root):
    root=Path(root); out=root/'results/detector_shared_v1'; out.mkdir(exist_ok=True,parents=True)
    cfg=pd.read_csv(out/'Shared_Configuration.csv').set_index('model')
    preds=[]; selections=[]; start=time.monotonic()
    for m,scope,c,l in [('qwen','T3',.1,22),('llama','Q3+T',.01,18)]:
        r=cfg.loc[m]; assert r.family=='ScoreMean LR' and r.scope==scope and np.isclose(r.regularization,c) and r.layer==l
        hidden,meta,j,stamp=old.load_inputs(root,m,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1')
        plans,_=joint.partitions(meta); y=(~meta.answerable.to_numpy()).astype(int)
        configs=[x for x in old.configs(hidden.shape[2]) if x.family=='ScoreMean LR' and x.scope==scope and float(x.reg)==c]; assert len(configs)==1
        frozen=[]
        for h,p in plans.items():
            tr,va=p['Train'],p['Validation']; xt=np.ascontiguousarray(hidden[tr,l,:,:],dtype=np.float32); xv=np.ascontiguousarray(hidden[va,l,:,:],dtype=np.float32)
            with threadpool_limits(limits=4):
                rows,pack=joint.block(xt,xv,y[tr],y[va],configs,l,h,False)
            row=rows.iloc[0]; ref=pd.read_csv(root/f'results/detector_v4_joint/{m}/blocks/{h}_L{l:02d}.csv'); ref=ref[ref.key.eq(row.key)]; assert len(ref)==1
            diff=float(row.auroc-ref.iloc[0].auroc)
            dest=out/'Frozen_Probes'/m/f'{h}.npz'; old.save_probe(dest,pack,l,row.threshold,dict(model=m,outer_target=h)); fp=old.hash_file(dest)
            selections.append(dict(model=m,**row.to_dict(),screening_auroc=float(ref.iloc[0].auroc),auroc_difference=diff,probe_sha256=fp)); frozen.append((h,dest,fp))
            print(f'{m} {h}: validation AUROC={row.auroc:.6f}, screening difference={diff:+.6f}, elapsed={time.monotonic()-start:.1f}s',flush=True)
        for h,dest,fp in frozen:
            for role in ('IID_Test','OOD_Test'):
                preds.append(joint.evaluate(hidden,meta,j,old.load_probe(dest),plans[h][role],m,h,role,fp))
        del hidden
    pred=pd.concat(preds,ignore_index=True); keys=['model','outer_target','protocol','id']; assert len(pred)==6400 and not pred.duplicated(keys).any()
    orig=pd.read_csv(root/'results/detector_v4_joint/Frozen_Test_Predictions.csv'); assert set(map(tuple,pred[keys].to_numpy()))==set(map(tuple,orig[keys].to_numpy()))
    cost=pd.read_csv(root/'results/mll_final_test_v1/evaluation/Final_Judgments.csv',usecols=['model','heldout','protocol','id','method','baseline_flops','prefill_flops']); cost=cost[cost.method.eq('Independent')].rename(columns={'heldout':'outer_target'}); cost['protocol']=cost.protocol.str.upper().str.replace('_TEST','').map({'IID':'IID_Test','OOD':'OOD_Test'}); assert len(cost)==6400
    pred=pred.merge(cost.drop(columns='method'),on=keys,validate='one_to_one'); assert len(pred)==6400
    rows=[]
    for (m,h,p),g in pred.groupby(keys[:3]):
        assert len(g)==(300 if p=='IID_Test' else 500)
        rows.append(dict(model=m,outer_target=h,protocol=p,**summarize(g),response_macro_f1=f1_score(1-g.unanswerable,g.ha_outcome.isin(['CorrectA','WrongA','AnsU']),average='macro',zero_division=0),relative_flops=np.where(g.alert,g.prefill_flops,g.baseline_flops).sum()/g.baseline_flops.sum()))
    detail=pd.DataFrame(rows); macro=detail.groupby(['model','protocol'],as_index=False).mean(numeric_only=True)
    for name,frame in [('Frozen_Selections',pd.DataFrame(selections)),('Frozen_Test_Predictions',pred),('Shared_Fold_Results',detail),('Shared_Macro_Results',macro),('HA_Outcome_Transitions',pred.groupby(keys[:3]+['baseline_outcome','ha_outcome']).size().reset_index(name='count'))]: old.atomic_csv(out/f'{name}.csv',frame)
    old.atomic_json(out/'Complete.json',dict(predictions=len(pred),selection='shared across outer folds; not strict unseen-domain hyperparameter selection',cpu_refit=True,flops='same estimate as final test; excludes detector arithmetic'))
    dest=root.parent/'ProVAIL_25_Shared_Detector_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(root)))
    print(macro.to_string(index=False)); print('COMPLETE',dest)
