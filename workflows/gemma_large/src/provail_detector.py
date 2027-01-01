"""ProVAIL detector screening. No LLM inference, no API calls."""
from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, json, math, os, time, warnings
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .provail_detector_metrics import threshold_ba, metrics, hard_abstention

VERSION = "provail-detector-v3"
DATA_SHA = "891b28fb8abd5dc8a59a019ad3ae0b27f289c572844696d68aa34ac70ea73cba"
ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("squad2", "repliqa", "musique", "nq")
MODELS = {"qwen": (36,12,2560), "llama": (28,8,3072)}
CS = (0.001,0.01,0.1,1.0)
SHRINKS = ("OAS","0.1","0.5")
METRICS = ["auroc","auprc","ba","macro_f1"]

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); os.replace(tmp,path)

def atomic_csv(path, df):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    df.to_csv(tmp,index=False); os.replace(tmp,path)

def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

@dataclass(frozen=True)
class Config:
    family: str
    scope: str
    positions: tuple
    reg: str
    @property
    def key(self):
        return f"{self.family}|{self.scope}|{self.reg}"
    def record(self):
        return dict(key=self.key, family=self.family, scope=self.scope, positions=list(self.positions), regularization=self.reg)

def configs(p, cs=CS, shrinks=SHRINKS):
    # Positions are zero-based stored offsets: last 3 Q tokens followed by suffix.
    # Qk/Tk are the last k tokens within their own group (cumulative).
    q=3; t=p-q
    scopes={f"Q{k}":tuple(range(q-k,q)) for k in range(1,q+1)}
    scopes.update({f"T{k}":tuple(range(p-k,p)) for k in range(1,t)})
    scopes["T"]=tuple(range(q,p))  # T9 (Qwen) or T5 (Llama), alias reported separately
    scopes.update({f"Q{k}+T":tuple(range(q-k,p)) for k in range(1,q+1)})
    # Every individual position also receives a single-position probe.
    singles={"Q1":(q-1,),"Q@-2":(q-2,),"Q@-3":(q-3,),"T1":(p-1,)}
    singles.update({f"T@-{k}":(p-k,) for k in range(2,t+1)})
    yield from (Config("Single LR",s,idx,str(c)) for s,idx in singles.items() for c in cs)
    yield from (Config("ScoreMean LR",s,idx,str(c)) for s,idx in scopes.items() if len(idx)>1 for c in cs)
    # Include individual non-final positions in LDA scope exploration as well.
    scopes.update({s:idx for s,idx in singles.items() if s not in scopes})
    yield from (Config("Mean LDA",s,idx,a) for s,idx in scopes.items() for a in shrinks)

def partition(meta, source, heldout=None, outer=None):
    """Only source Train/Validation and heldout Validation, never Test.
    Purge source groups shared with either excluded domain (metadata only).
    Strict inner folds also purge the outer target from heldout validation.
    """
    b=meta.benchmark.to_numpy(); split=meta.split.to_numpy()
    g=meta.group_id.to_numpy()
    excluded=set(x for x in (heldout,outer) if x is not None)
    if set(source)&excluded: raise ValueError("Source overlaps target")
    blocked=set(g[np.isin(b,list(excluded))])
    safe=~np.isin(g,list(blocked))
    tr=np.flatnonzero(np.isin(b,source)&(split=="Train")&safe)
    va=np.flatnonzero(np.isin(b,source)&(split=="Validation")&safe)
    hv=np.flatnonzero((b==heldout)&(split=="Validation")&~np.isin(g,list(set(g[b==outer])))) if heldout else np.array([],int)
    if set(g[tr])&set(g[va]) or set(g[tr])&set(g[hv]) or set(g[va])&set(g[hv]):
        raise ValueError("Group leakage across train/validation")
    return tr,va,hv

def fold_specs(meta):
    specs=[]
    for held in DOMAINS:
        src=tuple(d for d in DOMAINS if d!=held)
        specs.append(("global",held,src,partition(meta,src,held)))
    for outer in DOMAINS:
        for held in DOMAINS:
            if held==outer: continue
            src=tuple(d for d in DOMAINS if d not in (outer,held))
            specs.append((outer,held,src,partition(meta,src,held,outer)))
    return specs

def lr_fit(x, y, c):
    """Exact liblinear-equivalent L2 logistic objective; robust primal L-BFGS.

    Minimize .5*(||w||^2+b^2) + C*sum(log(1+exp(-y*(Xw+b))))
    with default liblinear intercept_scaling=1. This avoids liblinear's
    dual-coordinate-descent nonconvergence for nearly separable hidden states.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if len(np.unique(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid detector LR training data")
    c = float(c)
    scale = max(float(np.sqrt(np.mean(x*x))), 1e-12)
    a = np.ascontiguousarray(x/scale)
    signed = np.where(y == 1, 1.0, -1.0)
    d = a.shape[1]

    def objective(beta):
        margin = signed*(a@beta[:d]+beta[d])
        loss = .5*np.dot(beta,beta) + c*np.logaddexp(0.0, -margin).sum()
        factor = c*signed*expit(-margin)
        gradient = np.empty_like(beta)
        gradient[:d] = beta[:d] - a.T@factor
        gradient[d] = beta[d] - factor.sum()
        return float(loss), gradient

    beta = np.zeros(d+1, dtype=np.float64)
    # Continue from the current iterate if the first time budget is exhausted.
    for n_iter in (300, 700):
        result = minimize(objective, beta, method="L-BFGS-B", jac=True,
                          options={"maxiter": n_iter, "ftol": 1e-12,
                                   "gtol": 1e-6, "maxls": 40, "maxcor": 15})
        beta = result.x
        value, grad = objective(beta)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError("Detector LR optimization produced nonfinite values")
        if result.success or np.max(np.abs(grad)) <= 3e-4:
            break
    else:
        # A finite, stalled optimizer is not a warning-as-exception: retain
        # a diagnostic and require an objective-based optimality check.
        max_gradient = float(np.max(np.abs(grad)))
        if max_gradient > 3e-3:
            for budget in (1500, 3000):
                result = minimize(objective, beta, method="L-BFGS-B", jac=True,
                                  options={"maxiter": budget, "ftol": 1e-15,
                                           "gtol": 1e-7, "maxls": 80, "maxcor": 30})
                beta = result.x
                value, grad = objective(beta)
                if not np.isfinite(value) or not np.isfinite(grad).all():
                    raise FloatingPointError("Detector LR retry produced nonfinite values")
                max_gradient = float(np.max(np.abs(grad)))
                if max_gradient <= 3e-3:
                    break
            else:
                raise RuntimeError(f"LR optimizer did not converge after retry: grad_inf={max_gradient:.12g}, C={c}")
    w = beta[:d]/scale
    bias = float(beta[d])
    scores = x@w+bias
    return w, bias, float(scores.mean()), max(float(scores.std()), 1e-12)

def lda_fit_many(x,y,regs):
    """Spherical shrinkage LDA via sample-space Woodbury; OAS is estimated on train only."""
    x=np.ascontiguousarray(x,dtype=np.float64)
    m0=x[y==0].mean(0); m1=x[y==1].mean(0); d=m1-m0
    z=(x-np.where(y[:,None]==1,m1,m0))/np.sqrt(len(x))
    gram=z@z.T; zd=z@d
    dim=x.shape[1]; mu=float(np.trace(gram)/dim)
    if mu<=1e-20: raise ValueError("Degenerate within-class covariance")
    mean_sq=float(np.sum(gram*gram)/(dim*dim))
    den=(len(x)+1)*(mean_sq-mu*mu/dim)
    oas=1.0 if den<=0 else min(1.,max(1e-6,(mean_sq+mu*mu)/den))
    prior=float(np.log((y==1).sum()/(y==0).sum()))
    out={}
    for reg in regs:
        a=oas if reg=="OAS" else float(reg)
        # covariance = (1-a) Z'Z + a mu I
        if a>=1-1e-12: w=d/mu
        else:
            lam=a*mu; k=(1-a)/lam
            mat=gram*k; mat.flat[::len(x)+1]+=1
            u=cho_solve(cho_factor(mat,lower=True,check_finite=False),zd,check_finite=False)
            w=(d-k*(z.T@u))/lam
        bias=float(-.5*(m1+m0)@w+prior)
        out[reg]=(w,bias,a)
    return out

def predict(pack,x):
    """x: [samples, positions, hidden]. Scores oriented U-positive."""
    idx=pack["positions"]
    if pack["family"]=="Mean LDA":
        return x[:,idx,:].mean(axis=1,dtype=np.float64)@pack["weights"][0]+pack["biases"][0]
    s=np.column_stack([x[:,p,:]@w+b for p,w,b in zip(idx,pack["weights"],pack["biases"])])
    if pack["family"]=="ScoreMean LR":
        s=(s-pack["score_means"])/pack["score_stds"]
    return s.mean(axis=1)

def fit_pack(x,y,cfg):
    idx=cfg.positions
    if cfg.family=="Mean LDA":
        w,b,a=lda_fit_many(x[:,idx,:].mean(axis=1,dtype=np.float64),y,[cfg.reg])[cfg.reg]
        return dict(**cfg.record(),weights=np.array([w]),biases=np.array([b]),score_means=np.array([0.]),score_stds=np.array([1.]),shrinkage=a)
    fits=[lr_fit(x[:,p,:],y,cfg.reg) for p in idx]
    return dict(**cfg.record(),weights=np.stack([f[0] for f in fits]),biases=np.array([f[1] for f in fits]),score_means=np.array([f[2] for f in fits]),score_stds=np.array([f[3] for f in fits]))

def score_layer(x,y,specs,cfgs,layer,gpu=False,log=None):
    log = log or (lambda msg: None)
    rows=[]
    # One layer is loaded once, then all folds operate on it.
    groups={}
    for spec in specs:
        tr,va,hv=spec[3]
        groups.setdefault((tr.tobytes(),va.tobytes()),[]).append(spec)
    for group in groups.values():
        tr,va,_=group[0][3]; yt=y[tr]; yv=y[va]
        held_indices=[spec[3][2] for spec in group]
        if any(len(np.unique(v))!=2 for v in [yt,yv]+[y[h] for h in held_indices]):
            raise ValueError("Missing class in fold")
        eval_idx=np.concatenate([va]+held_indices); xe=x[eval_idx]; xt=x[tr]
        lr={}; lda={}
        if gpu:
            from .provail_detector_gpu import lr_many, lda_many
            keys=sorted({(p,c.reg) for c in cfgs if c.family != "Mean LDA" for p in c.positions})
            for (p,r),(w,b,mu,sd) in lr_many(xt,yt,keys,lr_fit,log=log).items():
                raw=xe[:,p,:]@w+b; lr[p,r]=(raw,(raw-mu)/sd)
        for cfg in cfgs:
            if cfg.family in ("Single LR","ScoreMean LR"):
                for p in cfg.positions:
                    key=(p,cfg.reg)
                    if key not in lr:
                        w,b,mu,sd=lr_fit(xt[:,p,:],yt,cfg.reg)
                        raw=xe[:,p,:]@w+b
                        lr[key]=(raw,(raw-mu)/sd)
                        log(f"LR DONE position={p} C={cfg.reg}")
                s=np.mean([lr[(p,cfg.reg)][cfg.family=="ScoreMean LR"] for p in cfg.positions],axis=0)
            else:
                key=cfg.positions
                if key not in lda:
                    regs=sorted({c.reg for c in cfgs if c.family=="Mean LDA" and c.positions==key})
                    fit=(lda_many(xt[:,key,:].mean(axis=1,dtype=np.float64),yt,regs,lda_fit_many) if gpu else lda_fit_many(xt[:,key,:].mean(axis=1,dtype=np.float64),yt,regs))
                    ex=xe[:,key,:].mean(axis=1,dtype=np.float64)
                    lda[key]={r:ex@w+b for r,(w,b,a) in fit.items()}
                    log(f"LDA DONE positions={key} regs={regs}")
                s=lda[key][cfg.reg]
            sv=s[:len(va)]; threshold=threshold_ba(yv,sv)
            auc=float(roc_auc_score(yv,sv)); offset=len(va)
            for outer,held,src,(_,_,hv) in group:
                sh=s[offset:offset+len(hv)]; offset+=len(hv)
                row=dict(outer=outer,heldout=held,source="+".join(src),layer=layer,
                         **cfg.record(),source_n_train=len(tr),source_n_val=len(va),
                         source_val_auc=auc,threshold=threshold)
                row.update(metrics(y[hv],sh,threshold)); rows.append(row)
            log(f"CONFIG DONE {cfg.key} | evaluations={len(group)}")
    return pd.DataFrame(rows)

def select_layers(rows):
    """Layer is selected by source-validation AUC only, never heldout AUC."""
    return (rows.sort_values(["source_val_auc","layer"],ascending=[False,True],kind="stable")
            .drop_duplicates(["outer","heldout","key"]).reset_index(drop=True))

def aggregate(selected, outer):
    s=selected[selected.outer==outer]
    expected=4 if outer=="global" else 3
    g=s.groupby(["key","family","scope","regularization"],as_index=False)
    a=g[METRICS].mean()
    a["folds"]=g.size()["size"]
    if not (a.folds==expected).all(): raise ValueError("Incomplete fold coverage")
    return a.sort_values(["auroc","auprc","ba","macro_f1","key"],ascending=[False,False,False,False,True]).reset_index(drop=True)

def progress(n,total,start,initial=0):
    elapsed=max(time.monotonic()-start,1e-6); rate=(n-initial)/elapsed
    eta=(total-n)/rate/60 if rate>0 else float("nan")
    print(f"SCREEN {n}/{total} ({100*n/total:.1f}%) | {rate:.3f} layer-fold blocks/s | ETA {eta:.1f} min",flush=True)

def screen(hidden,meta,cfgs,out,workers=16):
    """Parallel layer tasks, fold-level atomic checkpoints, no HDF5 access inside workers."""
    y=(~meta.answerable.to_numpy()).astype(int)
    specs=fold_specs(meta); nlayer=hidden.shape[1]; out=Path(out)
    cache=out/"screen_cache"; cache.mkdir(parents=True,exist_ok=True)
    expected=len(cfgs); tasks=[]; done=[]
    for ell in range(nlayer):
        missing=[]
        for spec in specs:
            outer,held=spec[:2]; p=cache/f"L{ell:02d}_{outer}_{held}.csv"
            if p.exists():
                r=pd.read_csv(p,dtype={"regularization":str})
                if len(r)!=expected or set(r.key)!=set(c.key for c in cfgs) or not (r.layer==ell).all() or not (r.outer==outer).all() or not (r.heldout==held).all():
                    raise ValueError(f"Invalid checkpoint: {p}")
                done.append(p)
            else: missing.append(spec)
        if missing: tasks.append((ell,missing))
    total=nlayer*len(specs); initial=len(done)
    print(f"{out.name}: {len(cfgs)} configurations, {total} layer-fold blocks, resumed {initial}",flush=True)
    start=time.monotonic(); completed=initial; last_update=start
    import queue
    q=queue.Queue()
    import torch
    gpu=torch.cuda.is_available()
    jobs=queue.Queue()
    # Same excluded domain pair => identical training/validation indices.
    # Reuse fitted probes for both held-out evaluations; never reuse across different splits.
    for ell,missing in tasks:
        groups={}
        for spec in missing:
            tr,va,_=spec[3]
            groups.setdefault((tr.tobytes(),va.tobytes()),[]).append(spec)
        for group in groups.values(): jobs.put((ell,group))
    # One contiguous FP32 copy per layer, shared by all workers (about 9 GB for Qwen).
    layers={}
    for i,(ell,_) in enumerate(tasks,1):
        x=np.ascontiguousarray(hidden[:,ell,:,:],dtype=np.float32)
        if not np.isfinite(x).all(): raise ValueError(f"Nonfinite hidden layer {ell}")
        layers[ell]=x
        if i == 1 or i % 5 == 0 or i == len(tasks):
            print(f"[{out.name}] PRELOAD {i}/{len(tasks)}",flush=True)
    import threading
    log_lock=threading.Lock()
    job_total=jobs.qsize(); job_done=0
    def emit(msg):
        with log_lock: print(f"[{out.name}] {msg}",flush=True)
    emit(f"QUEUE READY | independent jobs={job_total} | evaluation blocks={total} | resumed={initial}")
    config_done=0
    config_total=sum(len(group)*len(cfgs) for _,group in list(jobs.queue))
    def task(use_gpu):
        nonlocal job_done, config_done
        while True:
            try: ell,group=jobs.get_nowait()
            except queue.Empty: return
            tag=f"{'GPU' if use_gpu else 'CPU'} L={ell}"
            def on_log(msg):
                nonlocal config_done
                if msg.startswith("CONFIG DONE"):
                    with log_lock:
                        before=config_done
                        config_done+=len(group)
                        if before//100 != config_done//100 or config_done==config_total:
                            elapsed=max(time.monotonic()-start,1e-6)
                            eta=(config_total-config_done)*elapsed/config_done/60
                            print(f"[{out.name}] CONFIG {config_done}/{config_total} ({100*config_done/config_total:.1f}%) | ETA~{eta:.1f} min | {tag}",flush=True)
                elif "RETRY" in msg:
                    emit(tag+" "+msg)
            r=score_layer(layers[ell],y,group,cfgs,ell,gpu=use_gpu,log=on_log)
            for outer,held,*_ in group:
                p=cache/f"L{ell:02d}_{outer}_{held}.csv"
                atomic_csv(p,r[(r.outer==outer)&(r.heldout==held)]); q.put(p)
            with log_lock:
                job_done+=1
    emit(f"Hybrid: GPU={gpu}, CPU workers={max(1,workers-3) if gpu else workers}")
    def report():
        with log_lock:
            elapsed=max(time.monotonic()-start,1e-6)
            rate=(completed-initial)/elapsed
            eta=(total-completed)/rate/60 if rate else float('nan')
            mem=f" | VRAM allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB" if gpu else ""
            print(f"[{out.name}] SCREEN {completed}/{total} ({100*completed/total:.1f}%) | jobs {job_done}/{job_total} | elapsed {elapsed/60:.1f} min | ETA {eta:.1f} min{mem}",flush=True)
    with threadpool_limits(limits=1), cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(task,False) for _ in range(max(1,workers-3) if gpu else workers)]
        if gpu: futures.extend(pool.submit(task,True) for _ in range(min(2,max(1,workers-1))))
        while futures:
            try:
                p=q.get(timeout=1); done.append(p); completed+=1
                if (completed-initial)%5==0 or completed==total:
                    report(); last_update=time.monotonic()
            except queue.Empty:
                if time.monotonic()-last_update>=60:
                    report(); last_update=time.monotonic()
            futures_left=[]
            for f in futures:
                if f.done(): f.result()
                else: futures_left.append(f)
            futures=futures_left
        while not q.empty():
            done.append(q.get()); completed+=1
        report()
    if len(done)!=total: raise RuntimeError("Incomplete screening")
    return pd.concat([pd.read_csv(p,dtype={"regularization":str}) for p in sorted(done)],ignore_index=True)

def load_inputs(root, model, dataset, base, strict=True):
    import h5py
    md=pd.read_parquet(dataset,columns=["id","benchmark","answerable","split","group_id","cv_fold"])
    md["id"]=md.id.astype(str); md["group_id"]=md.group_id.astype(str)
    if md.id.duplicated().any() or md.answerable.isna().any() or not pd.api.types.is_bool_dtype(md.answerable):
        raise ValueError("Invalid dataset ids/labels")
    if set(md.benchmark)!=set(DOMAINS) or set(md.split)!={"Train","Validation","Test"}: raise ValueError("Dataset roster/split mismatch")
    if md.groupby("group_id").split.nunique().max()!=1: raise ValueError("Group leakage across fixed splits")
    if strict and (len(md)!=2000 or md.split.value_counts().to_dict()!={"Train":1199,"Validation":401,"Test":400}): raise ValueError("Unexpected dataset counts")
    p=base/model; hp=p/"hidden_states.h5"
    m=json.loads((p/"complete.json").read_text()); jdir=base/"judging"
    jc=json.loads((jdir/"complete.json").read_text())
    if m["dataset_sha256"]!=jc["dataset_sha256"] or (strict and m["dataset_sha256"]!=DATA_SHA):
        raise ValueError("Dataset fingerprint mismatch")
    if jc["completed"]!=2*len(md): raise ValueError("Judging incomplete")
    from .provail_common import load_rows, digest
    if digest(load_rows(root,dataset)) != m["dataset_sha256"]:
        raise ValueError("Master dataset logical fingerprint differs from baseline")
    judgments=pd.read_csv(jdir/"Baseline_Judgments.csv",dtype={"id":str})
    if len(judgments)!=2*len(md) or judgments.duplicated(["model","id"]).any(): raise ValueError("Invalid judgment count/duplicates")
    if set(judgments.model)!=set(MODELS): raise ValueError("Unexpected judgment model names")
    if len(pd.read_csv(jdir/"Unresolved.csv")): raise ValueError("Unresolved judgments")
    j=judgments[judgments.model==model].set_index("id")
    if set(j.index)!=set(md.id) or set(j.baseline_signature)!={m["signature"]}: raise ValueError("Judgment ID/signature mismatch")
    with h5py.File(hp,"r") as h:
        ids=h["id"].asstr()[:].tolist()
        if len(ids)!=len(set(ids)) or set(ids)!=set(md.id) or not h["done"][:].all(): raise ValueError("HDF5 incomplete or ID mismatch")
        if h.attrs["signature"]!=m["signature"]: raise ValueError("HDF5 signature mismatch")
        expected=(len(md),*MODELS[model])
        if tuple(h["hidden_states"].shape)!=expected or tuple(m["shape"])!=expected: raise ValueError("Unexpected hidden shape")
        md=md.set_index("id").loc[ids].reset_index(); j=j.loc[ids]
        for col in ["benchmark","split","answerable","group_id"]:
            if not np.array_equal(md[col].to_numpy(),j[col].to_numpy()): raise ValueError(f"Judgment metadata mismatch: {col}")
        if not np.array_equal(j.correct.to_numpy(),j.outcome.isin(["CorrectA","AbsU"]).to_numpy()): raise ValueError("Inconsistent semantic labels")
        if not set(j.outcome)<=set(["CorrectA","WrongA","AbsA","AnsU","AbsU","InvalidA","InvalidU"]): raise ValueError("Unexpected outcome")
        print(f"Loading {model} hidden states {expected}, read-only",flush=True)
        hidden=h["hidden_states"][:]
    stamp=dict(version=VERSION,model=model,baseline_signature=m["signature"],dataset_sha256=m["dataset_sha256"],
               parquet_file_sha256=hash_file(dataset),judgments_file_sha256=hash_file(jdir/"Baseline_Judgments.csv"),
               h5_size=hp.stat().st_size,h5_mtime_ns=hp.stat().st_mtime_ns,
               code_sha256=hash_file(Path(__file__)), metrics_sha256=hash_file(Path(__file__).with_name("provail_detector_metrics.py")))
    return hidden,md,j.reset_index(),stamp

def save_probe(path,pack,layer,threshold,metadata):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    meta={k:v for k,v in pack.items() if not isinstance(v,np.ndarray)}
    meta.update(layer=int(layer),threshold=float(threshold),**metadata)
    tmp=path.with_name(path.name+".tmp")
    with open(tmp,"wb") as f:
        np.savez_compressed(f,weights=pack["weights"],biases=pack["biases"],score_means=pack["score_means"],score_stds=pack["score_stds"],metadata=np.array(json.dumps(meta)))
    os.replace(tmp,path)

def load_probe(path):
    with np.load(path,allow_pickle=False) as z:
        p=json.loads(z["metadata"].item())
        p.update({k:z[k] for k in ("weights","biases","score_means","score_stds")})
    return p

def fit_final(hidden,meta,cfg,source,target=None,layer=None):
    tr,va,_=partition(meta,source,outer=target)
    y=(~meta.answerable.to_numpy()).astype(int)
    best=None; history=[]
    for ell in (range(hidden.shape[1]) if layer is None else [int(layer)]):
        x=np.ascontiguousarray(hidden[:,ell,:,:],dtype=np.float32)
        pack=fit_pack(x[tr],y[tr],cfg)
        sv=predict(pack,x[va]); auc=float(roc_auc_score(y[va],sv))
        history.append((int(ell),auc))
        if best is None or auc>best[0]:
            best=(auc,int(ell),pack,threshold_ba(y[va],sv))
    vauc,ell,pack,t=best
    return pack,ell,t,dict(source_val_auc=vauc,source_train_n=len(tr),source_validation_n=len(va),
                           source_domains=list(source),target=target,layer_search=history)

def evaluate_frozen(hidden,meta,j,pack,layer,t,model,protocol,target):
    mask=(meta.split=="Test") & ((meta.benchmark==target) if target else True)
    idx=np.flatnonzero(mask.to_numpy()); x=np.ascontiguousarray(hidden[idx,layer,:,:],dtype=np.float32)
    y=(~meta.answerable.to_numpy()[idx]).astype(int); s=predict(pack,x); alerts=s>=t
    b=j.correct.to_numpy()[idx]; state=j.outcome.to_numpy()[idx]
    after,state_after,r,h=hard_abstention(y,alerts,b,state)
    return pd.DataFrame(dict(model=model,protocol=protocol,target=target or "all",id=meta.id.to_numpy()[idx],
        benchmark=meta.benchmark.to_numpy()[idx],unanswerable=y,score=s,threshold=t,alert=alerts,
        baseline_correct=b,ha_correct=after,baseline_outcome=state,ha_outcome=state_after,repair=r,harm=h))

def run(root=ROOT,dataset=None,base=None,output=None,workers=16,models=("qwen","llama")):
    from .provail_detector_reporting import report_all, factor_table
    root=Path(root); dataset=Path(dataset or root/"data/splits/Final_Dataset.parquet")
    base=Path(base or root/"results/baseline_v1"); output=Path(output or root/"results/detector_v3")
    if workers<1: raise ValueError("workers must be positive")
    output.mkdir(parents=True,exist_ok=True)
    # Lock avoids concurrent notebook runs writing checkpoints.
    import fcntl
    with open(output/".run.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (output/"complete.json").unlink(missing_ok=True)
        allframes=[]; factors=[]; selections=[]
        for model in models:
            out=output/model; out.mkdir(exist_ok=True)
            hidden,meta,j,stamp=load_inputs(root,model,dataset,base)
            cfgs=list(configs(hidden.shape[2])); registry={c.key:c for c in cfgs}
            stamp["gpu_code_sha256"]=hash_file(Path(__file__).with_name("provail_detector_gpu.py"))
            stamp["configurations"]=[c.record() for c in cfgs]
            manifest=out/"manifest.json"
            if manifest.exists() and json.loads(manifest.read_text())!=stamp:
                previous=json.loads(manifest.read_text())
                compatible=dict(stamp,code_sha256="44727d53afb28b7c75ef98794ab52b365d09dfb523ab05aaa7d073fc0dd9ac53",gpu_code_sha256="e1dbe177389cadfc954cf8313135f7cb9f687812c098a3ed29472c4154de1014")
                compatible_logging=dict(stamp,code_sha256="1fe2d751f13ed42500a274bd87367b68534ff9fbfbbf08f37d59c9e3ce1d2cfc",gpu_code_sha256="eb8603259961e5e6a47389e1c444aed424f0fd5c19d1fe8088a95f6a190a9fb5")
                compatible_compact=dict(stamp,code_sha256="205f613b51b61823e2d0b4cabb063322d097293a17931ab56a64683dd3c7fde5",gpu_code_sha256="eb8603259961e5e6a47389e1c444aed424f0fd5c19d1fe8088a95f6a190a9fb5")
                compatible_cuda=dict(stamp,code_sha256="ced24cb3c174b0560bfebb833ab473846325f0c5a73ab3304da3fa9db4e649c1",gpu_code_sha256="f304653cd14d9ed96aafd3b7ee4ec13f8b530ea956a207630131cf26e21e6fdb")
                if previous not in (compatible,compatible_logging,compatible_compact,compatible_cuda):
                    raise RuntimeError(f"Resume signature changed; use new output directory: {out}")
                print(f"{model}: verified v3 compatible checkpoint migration",flush=True)
            if not manifest.exists() and any(out.iterdir()):
                raise RuntimeError(f"Untracked existing outputs: {out}")
            atomic_json(manifest,stamp)
            rows=screen(hidden,meta,cfgs,out,workers)
            atomic_csv(out/"Screening_All_Layers.csv",rows)
            chosen=select_layers(rows); atomic_csv(out/"LODO_Selected_Layers.csv",chosen)
            agg=aggregate(chosen,"global"); atomic_csv(out/"LODO_Validation.csv",agg)
            factors.append(factor_table(agg,model,hidden.shape[2]))
            # Freeze global IID configuration and strict per-target configuration
            # before loading any test score or outcome into an evaluation.
            plans=[("IID",None,tuple(DOMAINS),agg.iloc[0],None)]
            for target in DOMAINS:
                inner=aggregate(chosen,target); atomic_csv(out/f"Nested_LODO_{target}.csv",inner)
                win=inner.iloc[0]
                # Outer target is excluded from all selection; source layer chosen on
                # other domains' source validation, not outer held-out metrics.
                selected=chosen[(chosen.outer=="global")&(chosen.heldout==target)&(chosen.key==win.key)]
                if len(selected)!=1: raise RuntimeError("Outer source layer missing")
                plans.append(("Strict_OOD",target,tuple(d for d in DOMAINS if d!=target),win,int(selected.iloc[0].layer)))
            frozen=[]
            with threadpool_limits(limits=min(workers,4)):
                for protocol,target,source,win,layer in plans:
                    cfg=registry[win.key]; tag=target or "iid"
                    print(f"FREEZE {model} {tag}: {cfg.key}",flush=True)
                    pack,ell,t,info=fit_final(hidden,meta,cfg,source,target,layer)
                    path=out/"probes"/f"{tag}.npz"
                    extra=dict(model=model,protocol=protocol,config_selection_auc=float(win.auroc),**info)
                    save_probe(path,pack,ell,t,extra)
                    frozen.append(dict(model=model,protocol=protocol,target=tag,key=cfg.key,family=cfg.family,
                                       scope=cfg.scope,regularization=cfg.reg,layer=ell,threshold=t,
                                       **{k:v for k,v in extra.items() if k not in ("model","protocol","target","layer_search")}))
            atomic_json(out/"Frozen_Selections.json",frozen)
            selections.extend(frozen)
            for spec in frozen:
                t=spec["target"]; p=load_probe(out/"probes"/f"{t}.npz")
                allframes.append(evaluate_frozen(hidden,meta,j,p,p["layer"],p["threshold"],model,spec["protocol"],None if t=="iid" else t))
            atomic_csv(out/"Frozen_Test_Predictions.csv",pd.concat([f for f in allframes if f.model.iloc[0]==model],ignore_index=True))
            del hidden,rows,chosen
        report_all(output,pd.concat(allframes,ignore_index=True),pd.concat(factors,ignore_index=True),selections)
        atomic_json(output/"complete.json",dict(version=VERSION,models=list(models),dataset_sha256=DATA_SHA))
        print("DETECTOR COMPLETE:",output,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=ROOT); ap.add_argument("--dataset",type=Path)
    ap.add_argument("--base",type=Path); ap.add_argument("--output",type=Path); ap.add_argument("--workers",type=int,default=16)
    ap.add_argument("--models",nargs="+",choices=list(MODELS),default=list(MODELS)); args=ap.parse_args()
    run(args.root,args.dataset,args.base,args.output,args.workers,tuple(args.models))
