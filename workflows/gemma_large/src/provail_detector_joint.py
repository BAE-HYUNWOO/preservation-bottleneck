"""Outer LODO, joint source validation. Independent v4 outputs."""
import json, time, zipfile, fcntl, concurrent.futures as cf
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import provail_detector as old
from .provail_detector_metrics import metrics, threshold_ba, hard_abstention
from .provail_detector_reporting import factor_table, summarize


def require(ok, msg):
    if not ok: raise ValueError(msg)


def partitions(meta):
    plans={}; rows=[]
    for target in old.DOMAINS:
        src=meta.benchmark.ne(target); split=meta.split
        masks={'Train':src & split.eq('Train'),'Validation':src & split.eq('Validation'),
               'IID_Test':src & split.eq('Test'),'OOD_Test':~src}
        p={k:np.flatnonzero(v.to_numpy()) for k,v in masks.items()}
        require([len(v) for v in p.values()]==([900,300,300,500] if target=='squad2' else [899,301,300,500]), 'Unexpected partition sizes')
        for i,(a,idx) in enumerate(p.items()):
            x=meta.iloc[idx]; require(x.answerable.nunique()==2,'Missing class')
            for b in list(p)[i+1:]:
                z=meta.iloc[p[b]]
                require(not set(x.id)&set(z.id) and not set(x.group_id)&set(z.group_id),f'Leakage {target} {a} {b}')
            if a.endswith('Test'): require(int(x.answerable.sum())==len(x)//2,'Test balance')
            rows.append(x[['id','benchmark','split','group_id','answerable']].assign(outer_target=target,role=a))
        require(len(np.unique(np.concatenate(list(p.values()))))==len(meta),'Partition coverage')
        plans[target]=p
    return plans,pd.concat(rows,ignore_index=True)


def rank(df):
    return df.sort_values(['auroc','layer','key'],ascending=[False,True,True],kind='stable').reset_index(drop=True)


def block(xt,xv,yt,yv,cfgs,ell,target,gpu=False):
    # Only source Train and Validation arrays enter this function.
    lr={}; lda={}; rows=[]; best=None; bestpack=None
    keys=sorted({(p,c.reg) for c in cfgs if c.family!='Mean LDA' for p in c.positions})
    if gpu:
        from .provail_detector_gpu import lr_many, lda_many
        lr=lr_many(xt,yt,keys,old.lr_fit)
    else:
        lr={k:old.lr_fit(xt[:,k[0],:],yt,k[1]) for k in keys}
    for c in cfgs:
        if c.family=='Mean LDA':
            if c.positions not in lda:
                regs=sorted({a.reg for a in cfgs if a.family=='Mean LDA' and a.positions==c.positions})
                x=xt[:,c.positions,:].mean(1,dtype=np.float64)
                lda[c.positions]=lda_many(x,yt,regs,old.lda_fit_many) if gpu else old.lda_fit_many(x,yt,regs)
            w,b,a=lda[c.positions][c.reg]
            pack=dict(**c.record(),weights=np.array([w]),biases=np.array([b]),score_means=np.array([0.]),score_stds=np.array([1.]),shrinkage=a)
        else:
            f=[lr[p,c.reg] for p in c.positions]
            pack=dict(**c.record(),weights=np.stack([v[0] for v in f]),biases=np.array([v[1] for v in f]),score_means=np.array([v[2] for v in f]),score_stds=np.array([v[3] for v in f]))
        s=old.predict(pack,xv); t=threshold_ba(yv,s)
        row=dict(outer_target=target,layer=ell,**c.record(),threshold=t,source_n_train=len(yt),source_n_val=len(yv),**metrics(yv,s,t))
        rows.append(row)
        key=(-row['auroc'],ell,c.key)
        if best is None or key<best:
            best=key; bestpack=pack
    return rank(pd.DataFrame(rows)),bestpack


def evaluate(hidden,meta,j,probe,idx,model,target,role,fingerprint):
    x=np.ascontiguousarray(hidden[idx,probe['layer'],:,:],dtype=np.float32)
    y=(~meta.answerable.to_numpy()[idx]).astype(int); s=old.predict(probe,x); t=probe['threshold']; alert=s>=t
    b=j.correct.to_numpy()[idx]; state=j.outcome.to_numpy()[idx]
    a,after,r,h=hard_abstention(y,alert,b,state)
    return pd.DataFrame(dict(model=model,outer_target=target,protocol=role,id=meta.id.to_numpy()[idx],benchmark=meta.benchmark.to_numpy()[idx],original_split=meta.split.to_numpy()[idx],unanswerable=y,score=s,threshold=t,alert=alert,baseline_correct=b,ha_correct=a,baseline_outcome=state,ha_outcome=after,repair=r,harm=h,probe_sha256=fingerprint))


def run(root=old.ROOT,workers=16):
    import torch
    root=Path(root); out=root/'results/detector_v4_joint'; out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (out/'complete.json').unlink(missing_ok=True)
        allrows=[]; factors=[]; selections=[]; preds=[]; manifests=[]
        for model in old.MODELS:
            hidden,meta,j,stamp=old.load_inputs(root,model,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1')
            plans,manifest=partitions(meta); manifests.append(manifest.assign(model=model)); y=(~meta.answerable.to_numpy()).astype(int)
            cfgs=list(old.configs(hidden.shape[2])); require(len(cfgs)==(175 if model=='qwen' else 119),'Config count')
            mdir=out/model; mdir.mkdir(exist_ok=True); cache=mdir/'blocks'; cache.mkdir(exist_ok=True)
            gpu=torch.cuda.is_available(); stamp.update(protocol='joint-v4',joint_code=old.hash_file(Path(__file__)),gpu_code=old.hash_file(Path(__file__).with_name('provail_detector_gpu.py')),gpu=gpu,workers=workers,configurations=[c.record() for c in cfgs])
            mp=mdir/'manifest.json'
            if mp.exists(): require(json.loads(mp.read_text())==stamp,'Resume manifest mismatch; preserve old directory and use fresh run')
            else: require(not any(cache.iterdir()),'Untracked cache'); old.atomic_json(mp,stamp)
            jobs=[(target,ell) for target in old.DOMAINS for ell in range(hidden.shape[1])]
            def paths(target,ell): return cache/f'{target}_L{ell:02d}.csv',cache/f'{target}_L{ell:02d}.npz'
            def work(target,ell,use_gpu):
                csv,npz=paths(target,ell); p=plans[target]; tr,va=p['Train'],p['Validation']
                xt=np.ascontiguousarray(hidden[tr,ell,:,:],dtype=np.float32); xv=np.ascontiguousarray(hidden[va,ell,:,:],dtype=np.float32)
                require(np.isfinite(xt).all() and np.isfinite(xv).all(),'Nonfinite features')
                rows,pack=block(xt,xv,y[tr],y[va],cfgs,ell,target,use_gpu)
                old.save_probe(npz,pack,ell,rows.iloc[0].threshold,dict(outer_target=target,model=model))
                old.atomic_csv(csv,rows)
            pending=[(t,l) for t,l in jobs if not all(p.exists() for p in paths(t,l))]
            start=time.monotonic(); done=len(jobs)-len(pending); initial=done
            print(f'{model}: {done}/{len(jobs)} blocks resumed; GPU={gpu}',flush=True)
            # One GPU worker, remaining CPU workers. No simultaneous CUDA solves.
            import queue
            q=queue.Queue()
            gq=queue.Queue()
            for job in pending:
                (gq if gpu and jobs.index(job)%4==0 else q).put(job)
            def worker(use_gpu):
                while True:
                    try:t,l=(gq if use_gpu else q).get_nowait()
                    except queue.Empty:return
                    work(t,l,use_gpu)
                    yield_result.put((t,l))
            yield_result=queue.Queue()
            with threadpool_limits(limits=1),cf.ThreadPoolExecutor(max_workers=workers) as pool:
                futures=[pool.submit(worker,False) for _ in range(max(1,workers-1) if gpu else workers)]
                if gpu:futures.append(pool.submit(worker,True))
                while done<len(jobs):
                    for f in futures:
                        if f.done():f.result()
                    try:t,l=yield_result.get(timeout=5)
                    except queue.Empty:continue
                    done+=1; elapsed=time.monotonic()-start; eta=elapsed/max(1,done-initial)*(len(jobs)-done)/60
                    print(f'{model} {done}/{len(jobs)} ({100*done/len(jobs):.1f}%) | {t} L{l} | ETA {eta:.1f} min',flush=True)
                for f in futures:f.result()
            # Freeze all four probes before evaluation.
            frozen=[]
            for target in old.DOMAINS:
                parts=[]
                for ell in range(hidden.shape[1]):
                    csv,npz=paths(target,ell); r=pd.read_csv(csv,dtype={'regularization':str},float_precision='round_trip')
                    require(len(r)==len(cfgs) and set(r.key)=={c.key for c in cfgs} and r.layer.eq(ell).all() and r.outer_target.eq(target).all(),'Invalid checkpoint')
                    parts.append(r)
                r=rank(pd.concat(parts,ignore_index=True)); allrows.append(r.assign(model=model)); win=r.iloc[0]
                factors.append(factor_table(r,model,hidden.shape[2]).assign(outer_target=target))
                p=old.load_probe(paths(target,int(win.layer))[1]); require(p['key']==win.key,'Winner mismatch')
                va=plans[target]['Validation']
                with threadpool_limits(limits=1):
                    sv=old.predict(p,np.ascontiguousarray(hidden[va,p['layer'],:,:],dtype=np.float32)); vm=metrics(y[va],sv,p['threshold'])
                require(abs(vm['auroc']-win.auroc)<1e-12 and abs(vm['ba']-win.ba)<1e-12,'Frozen validation parity failed')
                dest=out/'Frozen_Probes'/model/f'{target}.npz'; dest.parent.mkdir(parents=True,exist_ok=True)
                import shutil
                shutil.copyfile(paths(target,int(win.layer))[1],dest); fp=old.hash_file(dest)
                selections.append(dict(model=model,outer_target=target,key=win.key,family=win.family,scope=win.scope,regularization=win.regularization,layer=int(win.layer),threshold=p['threshold'],validation_auroc=vm['auroc'],validation_ba=vm['ba'],probe_sha256=fp))
                frozen.append((target,dest,fp))
            for target,dest,fp in frozen:
                p=old.load_probe(dest)
                for role in ['IID_Test','OOD_Test']:
                    with threadpool_limits(limits=1):
                        preds.append(evaluate(hidden,meta,j,p,plans[target][role],model,target,role,fp))
            del hidden
        pred=pd.concat(preds,ignore_index=True); require(len(pred)==6400 and not pred.duplicated(['model','outer_target','protocol','id']).any(),'Prediction coverage')
        require(pred.groupby(['model','outer_target']).probe_sha256.nunique().eq(1).all(),'Freeze mismatch')
        report=[]
        for (model,target,role),g in pred.groupby(['model','outer_target','protocol']):
            require(len(g)==(300 if role=='IID_Test' else 500),'Evaluation size')
            report.append(dict(model=model,outer_target=target,protocol=role,**summarize(g)))
        detail=pd.DataFrame(report); macro=detail.groupby(['model','protocol'],as_index=False).mean(numeric_only=True).assign(outer_target='Macro')
        results=pd.concat([detail,macro],ignore_index=True)
        files={'Split_Manifest.csv':pd.concat(manifests,ignore_index=True),'Screening_All_Configs.csv':pd.concat(allrows,ignore_index=True),'Validation_Factor_Profile.csv':pd.concat(factors,ignore_index=True),'Frozen_Selections.csv':pd.DataFrame(selections),'Frozen_Test_Predictions.csv':pred,'Detector_HA_Results.csv':results,'Direct_QA_Results.csv':results[['model','outer_target','protocol','n','baseline_accuracy']],'HA_Outcome_Transitions.csv':pred.groupby(['model','outer_target','protocol','benchmark','baseline_outcome','ha_outcome']).size().reset_index(name='count')}
        for name,frame in files.items():old.atomic_csv(out/name,frame)
        old.atomic_json(out/'Integrity_Audit.json',dict(partition_id_group_disjoint=True,validation_parity=True,same_frozen_probe=True,predictions=len(pred),selection_count=len(selections),candidate_count=len(files['Screening_All_Configs.csv']),macro_definition='equal outer fold mean; n and repair/harm counts are per-fold means in Macro rows'))
        old.atomic_json(out/'complete.json',dict(protocol='joint-v4',models=list(old.MODELS)))
        archive=root.parent/'ProVAIL_Joint_Detector_Results.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in out.rglob('*'):
                if p.is_file() and 'blocks' not in p.parts and p.name!='.run.lock':z.write(p,str(p.relative_to(root)))
        print(results.to_string(index=False)); print('SAVED:',archive,flush=True)
