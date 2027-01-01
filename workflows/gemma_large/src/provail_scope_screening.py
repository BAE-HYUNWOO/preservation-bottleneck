"""Notebook entry point: 4-fold source-only 102B scope screening."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl, gc, hashlib, json, os, time, zipfile
import numpy as np
import pandas as pd
from .provail_scope_core import (DOMAINS,DEFAULT_LAYERS,DIRECTIONS,EPS,STRENGTH,DATA_HASH,
    MIN_CONTRAST,LR_C,DIRECTION_VERSION,sha,scopes,event,folds,direction_bank,action_delta,
    action_key,Checkpoint,summarize)
VERSION="scope-v4-stable64"
N=64
PARITY_TOL=.02
# Current audited baseline uses right-padded teacher forcing (not old engine).
MODEL_DISPLAY={"qwen":"Qwen3-4B","llama":"Llama-3.2-3B"}

def hash_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def json_save(path,x):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False));os.replace(tmp,path)

def csv_save(path,x):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    x.to_csv(tmp,index=False);os.replace(tmp,path)

def npz_save(path,**k):
    path=Path(path);tmp=path.with_suffix(".tmp")
    with open(tmp,"wb") as f:np.savez_compressed(f,**k)
    os.replace(tmp,path)

def validate_inputs(root,dataset,base,model):
    import h5py
    from .provail_common import load_rows,digest,MODELS,VERSION as BV
    rows=load_rows(root,dataset); data_hash=digest(rows)
    if data_hash!=DATA_HASH:raise ValueError("Wrong dataset: scope experiment requires frozen 2,000 dataset")
    md=pd.DataFrame(rows)[["id","benchmark","answerable","split","group_id","context_id"]]
    bpath=base/model; hp=bpath/"hidden_states.h5"
    manifest=json.loads((bpath/"complete.json").read_text())
    jpath=base/"judging/Baseline_Judgments.csv"
    jc=json.loads((base/"judging/complete.json").read_text())
    if manifest["dataset_sha256"]!=data_hash or jc["dataset_sha256"]!=data_hash or manifest["completed"]!=len(rows) or jc["completed"]!=2*len(rows):
        raise ValueError("Incomplete/nonmatching baseline or judging")
    j=pd.read_csv(jpath,dtype={"id":str})
    if len(j)!=4000 or j.duplicated(["id","model"]).any() or set(j.model)!={"qwen","llama"}:
        raise ValueError("Invalid judgments")
    if len(pd.read_csv(base/"judging/Unresolved.csv")):raise ValueError("Unresolved judgments")
    j=j[j.model==model].set_index("id")
    with h5py.File(hp,"r") as f:
        ids=f["id"].asstr()[:].tolist()
        if len(ids)!=2000 or len(set(ids))!=2000 or set(ids)!=set(md.id) or not f["done"][:].all() or f.attrs["signature"]!=manifest["signature"]:
            raise ValueError("H5 incomplete or mismatched")
        name,l,h,k=MODELS[model]
        expected=(len(ids),l,k+3,h)
        if tuple(f["hidden_states"].shape)!=expected or tuple(manifest["shape"])!=expected:
            raise ValueError("Wrong H5 dimensions")
        if set(j.index)!=set(ids) or set(j.baseline_signature)!={manifest["signature"]}:raise ValueError("Judgment ID/signature mismatch")
        j=j.loc[ids];md=md.set_index("id").loc[ids].reset_index()
        for c in ["benchmark","split","group_id","context_id","answerable"]:
            if not np.array_equal(md[c].to_numpy(),j[c].to_numpy()):raise ValueError("Incorrect judgment metadata: "+c)
        md["outcome"]=j.outcome.to_numpy()
        md["before"]=md.outcome.isin(["CorrectA","AbsU"])
        if not np.array_equal(md.before.to_numpy(),j.correct.to_numpy()):raise ValueError("Incorrect baseline success flags")
        raw=f["records"].asstr()[:]
    recs={}
    for rid,s in zip(ids,raw):
        r=json.loads(s);p=r["prompt_ids"];gold=r["gold_ids"]
        if not p or not 1<=len(gold)<=10 or r["positions"]!=list(range(len(p)-k-3,len(p))):
            raise ValueError("Prompt scope/target mismatch: "+rid)
        if not np.isfinite(r["mll"]) or abs(float(np.mean(r["gold_logp"]))-r["mll"])>1e-6:
            raise ValueError("Invalid cached baseline MLL: "+rid)
        recs[rid]={**r,"id":rid}
    stamp=dict(version=VERSION,model=model,dataset_sha256=data_hash,
           baseline_signature=manifest["signature"],judgments_sha256=hash_file(jpath),
           h5_size=hp.stat().st_size,h5_mtime=hp.stat().st_mtime_ns,
           code={p.name:("6df4c49ea63e1ea8f81273f2dfafa61340326c7b42ffc6c31851fe1d18c5296d" if p.name=="provail_scope_screening.py" else hash_file(p)) for p in Path(__file__).parent.glob("provail_scope*.py")},
           n=N,epsilon=EPS,strength=STRENGTH,min_contrast=MIN_CONTRAST,lr_c=LR_C,
           direction_version=DIRECTION_VERSION,parity_tolerance=PARITY_TOL)
    return md,recs,hp,stamp,manifest

def model_identity(model_path,manifest,recs,model,data_hash):
    """Rebuild acquisition signature from existing records without retokenizing."""
    import torch, transformers
    from .provail_common import digest,VERSION as BV,INSTRUCTION,MAX_NEW
    files=[(str(p.relative_to(model_path)),p.stat().st_size,p.stat().st_mtime_ns)
           for p in sorted(model_path.rglob("*")) if p.is_file()]
    keys=("prompt_ids","positions","position_tokens","gold_ids","gold_tokens")
    prepared=[{k:recs[rid][k] for k in keys} for rid in sorted(recs)]
    sig=digest([BV,data_hash,model,files,INSTRUCTION,MAX_NEW,prepared,str(torch.__version__),transformers.__version__])
    if sig!=manifest["signature"]:
        raise ValueError("Model files/runtime or prompt records changed since baseline. Refusing stale MLL/hidden reuse.")
    return sig

def get_banks(md,hp,foldmap,folder,layer,signature):
    """Read H5 once per layer; fit 4 independent folds concurrently."""
    import h5py
    from threadpoolctl import threadpool_limits
    paths={held:folder/f"bank_{held}.npz" for held in DOMAINS}
    banks={};missing=[]
    for held,p in paths.items():
        if p.exists():
            with np.load(p,allow_pickle=False) as f:
                if str(f["signature"])!=signature:raise ValueError("bank checkpoint signature mismatch")
                banks[held]=(f["v"],f["norms"])
        else:missing.append(held)
    if not missing:return banks
    # Only one layer, not the 6–9 GiB full tensor. Read relevant source train rows.
    indices=sorted(set(int(i) for h in missing for i in foldmap[h][0]))
    with h5py.File(hp,"r") as f:
        arr=np.asarray(f["hidden_states"][indices,layer,:,:],np.float32)
    ind={i:j for j,i in enumerate(indices)}
    def fit(held):
        tr=foldmap[held][0]
        x=arr[[ind[int(i)] for i in tr]]
        v,n,s,g=direction_bank(x,md.iloc[tr]);return held,v,n,s,g
    with threadpool_limits(limits=3),ThreadPoolExecutor(max_workers=min(4,len(missing))) as ex:
        fs=[ex.submit(fit,h) for h in missing]
        for f in fs:
            held,v,n,s,g=f.result()
            csv_save(folder/f"Direction_Support_{held}.csv",pd.DataFrame(s))
            json_save(folder/f"Direction_Fit_{held}.json",{"lr_iterations":g,"definition":DIRECTION_VERSION})
            npz_save(paths[held],v=v,norms=n,signature=np.array(signature))
            banks[held]=(v,n)
            print(f"CPU D1-D8 bank ready | layer={layer} held-out={held}",flush=True)
    return banks

def plan(md,recs,model,layer,foldmap,banks,k):
    """128 x 16 x scopes per fold; alias duplicate actual edits to one hash."""
    jobs={};aliases=[]
    before=md.set_index("id").before.to_dict()
    ds=md.set_index("id").benchmark.to_dict()
    for held,(_,ids) in foldmap.items():
        v,n=banks[held]
        for name,pos in scopes(k).items():
            for d,dname in enumerate(DIRECTIONS):
                for sign in (-1,1):
                    delta=action_delta(v[d],n,pos,sign)
                    for rid in ids:
                        key=action_key(rid,pos,delta)
                        if key not in jobs:jobs[key]=(rid,pos,delta)
                        aliases.append(dict(key=key,model=model,layer=layer,heldout=held,
                            id=rid,benchmark=ds[rid],scope=name,token_count=len(pos),
                            direction=dname,sign=sign,strength=STRENGTH,
                            before=int(before[rid]),base_mll=float(recs[rid]["mll"])))
    p=pd.DataFrame(aliases)
    assert len(p)==sum(len(ids) for _,ids in foldmap.values())*len(DIRECTIONS)*2*len(scopes(k))
    assert not p.duplicated(["heldout","scope","direction","sign","id"]).any()
    assert not (p.benchmark==p.heldout).any()
    return jobs,p

def layer_run(model,layer,md,recs,hp,stamp,foldmap,folder,model_obj,tok,k,force_full=False):
    import torch, sqlite3
    from .provail_acquisition import AdaptiveBatch
    from .provail_scope_gpu import ScopeGPU,run_adaptive
    folder.mkdir(parents=True,exist_ok=True)
    stamp={**stamp,"layer":layer,"fold_ids":{h:ids for h,(_,ids) in foldmap.items()},"scoring":"full-grouped-v1"}
    sig=sha(stamp); mp=folder/"Manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=stamp:raise ValueError("Manifest mismatch; use new output")
    if not mp.exists():json_save(mp,stamp)
    banks=get_banks(md,hp,foldmap,folder,layer,sig)
    jobs,p=plan(md,recs,model,layer,foldmap,banks,k)
    engine=ScopeGPU(model_obj,tok,layer)
    p=p.rename(columns={"base_mll":"acquisition_mll"})
    db=sqlite3.connect(folder/"paired_scores.sqlite")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS meta (signature TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, base REAL NOT NULL, steered REAL NOT NULL)")
        old=db.execute("SELECT signature FROM meta").fetchall()
        if old and old!=[(sig,)]:raise ValueError("Checkpoint mismatch")
        if not old:db.execute("INSERT INTO meta VALUES (?)",(sig,));db.commit()
        scores={key:(base,steer) for key,base,steer in db.execute("SELECT key,base,steered FROM scores")}
        if not set(scores)<=set(jobs):raise ValueError("Unexpected checkpoint keys")
        pending=sorted(set(jobs)-set(scores),key=lambda key:(engine.seq_length(recs[jobs[key][0]]),jobs[key][0],key))
        def length(key):return engine.seq_length(recs[jobs[key][0]])
        def score(keys):
            rs=[recs[jobs[key][0]] for key in keys];ed=[jobs[key][1:] for key in keys]
            base=engine.score(rs,[None]*len(rs),"full")
            steer=engine.score(rs,ed,"full")
            return list(zip(base,steer))
        if pending:
            # Zero-edit hook must match the no-edit path at identical shape.
            sample=sorted(jobs,key=length); sample=[sample[i] for i in np.linspace(0,len(sample)-1,12,dtype=int)]
            checks=[]
            for key in sample:
                rid,pos,d=jobs[key];rs=[recs[rid]]
                base=engine.score(rs,[None],"full")[0]
                zero=engine.score(rs,[(pos,np.zeros_like(d))],"full")[0]
                repeat=engine.score(rs,[None],"full")[0]
                checks.append(dict(id=rid,acquisition_mll=recs[rid]["mll"],fresh_mll=base,zero_mll=zero,repeat_mll=repeat,zero_error=abs(zero-base),repeat_error=abs(repeat-base)))
            audit=pd.DataFrame(checks);csv_save(folder/"Paired_Parity.csv",audit)
            if max(audit.zero_error.max(),audit.repeat_error.max())>1e-5:raise RuntimeError("Same-shape zero/repeat parity failed")
        def commit(keys,values):
            rows=[(key,float(a),float(b)) for key,(a,b) in zip(keys,values)]
            if not np.isfinite([(a,b) for _,a,b in rows]).all():raise FloatingPointError("Nonfinite paired score")
            with db:db.executemany("INSERT INTO scores VALUES (?,?,?)",rows)
            scores.update({key:(a,b) for key,a,b in rows})
        torch.cuda.reset_peak_memory_stats()
        # Full HF forward only. Reuse the entire baseline vector at identical
        # question, batch size, padding, and row order. No cross-shape reuse.
        groups={}
        for key in pending:groups.setdefault(jobs[key][0],[]).append(key)
        start=time.monotonic(); initial=len(scores); last=initial
        safe={}; streak={}
        last_safe=0; last_n=0; next_cap=0
        first_oom=False; stable=0
        print(f"FULL GROUPED START | resumed={initial}/{len(jobs)}",flush=True)
        for rid,keys in sorted(groups.items(),key=lambda kv:length(kv[1][0])):
            r=recs[rid]; n=engine.seq_length(r)
            bucket=(n-1)//128
            limit=512
            limit=512
            if last_safe:
                ratio=min(1.0,(last_n/n)**2)
                cap=max(1,min(limit,int((next_cap or last_safe)*ratio)))
            else:
                cap=min(limit,32)
            off=0; cache={}
            while off<len(keys):
                batch=keys[off:off+cap]; size=len(batch)
                rs=[r]*size; ed=[jobs[key][1:] for key in batch]
                oom=False
                try:
                    if size not in cache:
                        cache[size]=engine.score(rs,[None]*size,"full")
                    steer=engine.score(rs,ed,"full")
                    vals=list(zip(cache[size],steer))
                except torch.OutOfMemoryError:
                    oom=True
                if oom:
                    gc.collect();torch.cuda.empty_cache()
                    if size==1:raise RuntimeError(f"Full forward OOM at batch 1: {rid}")
                    if not first_oom:
                        cap=max(1,min(size-1,last_safe or size//2))
                        first_oom=True
                    else:
                        cap=max(1,min(size-1,size*9//10))
                    stable=0
                    print(f"OOM length={n} batch={size}->{cap}; retry",flush=True)
                    continue
                commit(batch,vals);off+=size
                if size==cap:
                    last_safe=size
                    last_n=n
                    stable+=1
                    if not first_oom:
                        cap=min(limit,cap*2)
                    elif stable>=4:
                        cap=min(limit,max(cap+1,(cap*11+9)//10))
                        stable=0
                    next_cap=cap
                if len(scores)-last>=100 or len(scores)==len(jobs):
                    rate=(len(scores)-initial)/max(time.monotonic()-start,1e-9)
                    print(f"[{model} L={layer}] FULL {len(scores)}/{len(jobs)} | {rate:.2f}/s | ETA {(len(jobs)-len(scores))/max(rate,1e-9)/60:.1f} min | length={n} batch={size}->{cap} | peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
                    last=len(scores)

        if set(scores)!=set(jobs):raise RuntimeError("Incomplete paired scores")
        p["base_mll"]=p.key.map({key:v[0] for key,v in scores.items()})
        p["steered_mll"]=p.key.map({key:v[1] for key,v in scores.items()})
        p["delta_mll"]=p.steered_mll-p.base_mll
        p["event"]=[event(b,d) for b,d in zip(p.before,p.delta_mll)]
        csv_save(folder/"Pairs.csv",p)
        json_save(folder/"Complete.json",dict(signature=sig,pairs=len(p),unique=len(scores),mode="full-grouped"))
        return p
    finally:
        db.close();del engine;gc.collect();torch.cuda.empty_cache()

def latex(macro,dest,layers):
    # Preserve the Overleaf original table structure, row names, and label.
    primary={m:ls[0] for m,ls in layers.items()}
    top=macro[macro.apply(lambda r:r.layer==primary[r.model],axis=1)]
    lookup=top.set_index(["model","scope"])
    names=list(scopes(9))
    def label(s):
        return "$T$" if s=="T" else "$"+s[0]+"_"+s[1]+("+T" if "+T" in s else "")+"$"
    lines=[r"\begin{table*}[tp]",r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",r"\toprule",
           f" & \\multicolumn{{4}}{{c}}{{Qwen3-4B (layer {primary.get('qwen','--')})}} & \\multicolumn{{4}}{{c}}{{Llama-3.2-3B (layer {primary.get('llama','--')})}} "+r"\\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
           r"Scope & R $\uparrow$ & H $\downarrow$ & $U_{\mathrm{proxy}}$ $\uparrow$ & $\Delta$MLL $\uparrow$ & R $\uparrow$ & H $\downarrow$ & $U_{\mathrm{proxy}}$ $\uparrow$ & $\Delta$MLL $\uparrow$ \\",r"\midrule"]
    metrics=["repair_pct","harm_pct","net_pp","delta_mll"]
    ranks={}
    for m,g in top.groupby("model"):
        for c in metrics:
            vals=sorted(set(g[c]),reverse=c!="harm_pct")
            ranks[m,c]=vals[:2]
    for s in names:
        row=[label(s)]
        for m in ("qwen","llama"):
            if (m,s) not in lookup.index:row+=["--"]*4;continue
            a=lookup.loc[m,s]
            for c in metrics:
                v=float(a[c]);f=f"{v:.3f}" if c=="delta_mll" else f"{v:.2f}"
                rank=ranks[m,c]
                if v==rank[0]:f=r"\textbf{"+f+"}"
                elif len(rank)>1 and v==rank[1]:f=r"\underline{"+f+"}"
                row.append(f)
        lines.append(" & ".join(row)+" "+r"\\")
    lines+= [r"\bottomrule",r"\end{tabular*}",
       r"\caption{Source-validation screening of token scopes across four LODO folds (64 questions per fold), eight direction families and both signs at strength 0.75. R and H are proxy repair and harm percentages; utility is R minus H (pp). Layers are zero-indexed.}",
       r"\label{tab:pilot_scope}",r"\end{table*}"]
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text("\n".join(lines)+"\n")

def report(out,frames,layers):
    p=pd.concat(frames,ignore_index=True)
    fold,macro,diag,best,descriptive=summarize(p)
    primary={m:ls[0] for m,ls in layers.items()}
    table=macro[macro.apply(lambda r:r.layer==primary[r.model],axis=1)].copy()
    for name,df in [("Scope_By_Fold",fold),("Scope_Macro",macro),("Direction_Diagnostics",diag),
        ("Selected_Scope_By_Fold",best),("Selected_Scope_By_Model_DESCRIPTIVE",descriptive),
        ("Table10_Scope_Screening_Long",table)]:
        csv_save(out/(name+".csv"),df)
    wide=pd.DataFrame({"scope":list(scopes(9))})
    for model in ("qwen","llama"):
        group=table[table.model==model].set_index("scope")
        for col,label in [("repair_pct","R_pct"),("harm_pct","H_pct"),("net_pp","U_proxy_pp"),("delta_mll","delta_MLL")]:
            wide[f"{model}_{label}"]=wide.scope.map(group[col])
    csv_save(out/"Table10_Scope_Screening.csv",wide)
    latex(macro,out/"overleaf/tables/pilot_scope.tex",layers)
    # Results only, no private contexts or model assets.
    target=out/"ProVAIL_Scope_Screening_Results.zip"
    with zipfile.ZipFile(target.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and f.suffix in (".csv",".json",".tex",".npz"):
                z.write(f,f.relative_to(out))
    target.with_suffix(".tmp").replace(target)
    print("TABLE 10:",out/"Table10_Scope_Screening.csv","\nRESULTS:",target,flush=True)
    return wide

def run(root,dataset=None,base=None,output=None,layers=None,force_full=False):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .provail_common import MODELS
    root=Path(root);dataset=Path(dataset or root/"data/splits/Final_Dataset.parquet")
    base=Path(base or root/"results/baseline_v1");out=Path(output or root/"results/scope_screening_v4_stable64")
    layers=layers or DEFAULT_LAYERS
    layers={m:list(ls) for m,ls in layers.items()}
    if not layers or any(m not in MODELS or not ls or len(set(ls))!=len(ls) or any(not isinstance(i,int) or not 0<=i<MODELS[m][1] for i in ls) for m,ls in layers.items()):
        raise ValueError("Invalid layer mapping")
    if not torch.cuda.is_available():raise RuntimeError("AutoDL CUDA required")
    if transformers.__version__!="4.57.3":raise RuntimeError("Use audited Transformers 4.57.3 (no automatic package changes)")
    torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frames=[]
    try:
        json_save(out/"Design.json",dict(version=VERSION,layers=layers,n_per_fold=N,
            directions=DIRECTIONS,signs=[-1,1],strength=STRENGTH,epsilon=EPS,
            proxy="strict 102B semantic gate; matched-batch fresh MLL",direction_version=DIRECTION_VERSION,
            source_only=True,force_full=force_full,
            primary_layers={m:ls[0] for m,ls in layers.items()}))
        first_plan=None
        for model,ls in layers.items():
            md,recs,hp,stamp,manifest=validate_inputs(root,dataset,base,model)
            foldmap=folds(md,N)
            ids={h:va for h,(_,va) in foldmap.items()}
            if first_plan is not None and first_plan!=ids:raise ValueError("Different validation sample across models")
            first_plan=ids
            csv_save(out/"Fixed_Train_Plan.csv",pd.DataFrame([dict(heldout=h,id=md.iloc[int(i)].id) for h,(tr,_) in foldmap.items() for i in tr]))
            csv_save(out/"Fixed_Validation_Plan.csv",pd.DataFrame([dict(heldout=h,id=i) for h,va in ids.items() for i in va]))
            name,_,_,k=MODELS[model];path=Path("/root/rlads_models")/name
            if not path.is_dir():raise FileNotFoundError(path)
            model_identity(path,manifest,recs,model,stamp["dataset_sha256"])
            print(f"{model}: layers={ls}; 4 folds x {N} questions x {len(scopes(k))} scopes x 16 actions",flush=True)
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
            if tok.pad_token_id is None:tok.pad_token=tok.eos_token
            model_obj=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                       attn_implementation="sdpa").eval().to("cuda")
            model_obj.requires_grad_(False)
            try:
                for layer in ls:
                    frames.append(layer_run(model,layer,md,recs,hp,stamp,foldmap,out/model/f"L{layer:02d}",model_obj,tok,k,force_full))
            finally:del model_obj,tok;gc.collect();torch.cuda.empty_cache()
        return report(out,frames,layers)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
