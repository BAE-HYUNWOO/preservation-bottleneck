"""Notebook entry point: 4-fold source-only 102B scope screening."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl, gc, hashlib, json, os, time, zipfile
import numpy as np
import pandas as pd
from .provail_scope_core import (DOMAINS,DEFAULT_LAYERS,DIRECTIONS,EPS,STRENGTH,DATA_HASH,
    MIN_CONTRAST,LR_C,DIRECTION_VERSION,sha,scopes,event,folds,direction_bank,action_delta,
    action_key,Checkpoint,summarize)
VERSION="outcome-v1"
N=8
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

LEGACY_LAYERS={"qwen":8,"llama":4}
LAYERS={"qwen":[8,18,28],"llama":[4,14,22]}
ACTIONS={"AnsU":{"D1":-1,"D2":-1,"D3":1,"D4":1,"D7":-1,"D8":-1},"AbsA":{"D1":1,"D2":1,"D3":1,"D5":1,"D7":1,"D8":1},"WrongA":{"D3":1,"D6":1}}

def select(md,old):
    fm=folds(md,64); result={}
    for h,(tr,ids) in fm.items():
        excluded=set(md.loc[md.benchmark==h,"group_id"])
        src=md[(md.split=="Validation")&(md.benchmark!=h)&~md.group_id.isin(excluded)]
        selected=[]
        for state in ACTIONS:
            candidates=src[src.outcome==state].id.tolist()
            candidates.sort(key=lambda x:(x not in ids,sha([42,h,state,x])))
            selected.extend(candidates[:N])
        result[h]=(tr,selected)
    return result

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
        v,n,s,g=direction_bank(x,md.iloc[tr]);v[6:]*=-1
        for row in s:
            if row["direction"] in ("D7","D8"):row["pos"],row["neg"]=row["neg"],row["pos"]
        return held,v,n,s,g
    with threadpool_limits(limits=3),ThreadPoolExecutor(max_workers=min(4,len(missing))) as ex:
        fs=[ex.submit(fit,h) for h in missing]
        for f in fs:
            held,v,n,s,g=f.result()
            csv_save(folder/f"Direction_Support_{held}.csv",pd.DataFrame(s))
            json_save(folder/f"Direction_Fit_{held}.json",{"lr_iterations":g,"definition":"A-positive-v1"})
            npz_save(paths[held],v=v,norms=n,signature=np.array(signature))
            banks[held]=(v,n)
            print(f"CPU D1-D8 bank ready | layer={layer} held-out={held}",flush=True)
    return banks

def plan(md,recs,model,layer,foldmap,banks,k):
    jobs={};aliases=[]; meta=md.set_index("id")
    for held,(_,ids) in foldmap.items():
        v,n=banks[held]
        for rid in ids:
            row=meta.loc[rid]; state=row.outcome
            assert row.split=="Validation" and row.benchmark!=held and not row.before
            for name,pos in scopes(k).items():
                for dname,sign in ACTIONS[state].items():
                    delta=action_delta(v[DIRECTIONS.index(dname)],n,pos,sign)
                    key=action_key(rid,pos,delta)
                    jobs[key]=(rid,pos,delta)
                    aliases.append(dict(key=key,model=model,layer=layer,heldout=held,id=rid,benchmark=row.benchmark,outcome=state,scope=name,token_count=len(pos),direction=dname,sign=sign,strength=STRENGTH,before=0,base_mll=float(recs[rid]["mll"])))
    p=pd.DataFrame(aliases)
    assert not p.duplicated(["heldout","scope","direction","sign","id"]).any()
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
    legacy=Path(stamp["legacy_root"])/model/f"L{layer:02d}"
    if layer==LEGACY_LAYERS[model]:
        oldmanifest=json.loads((legacy/"Manifest.json").read_text())
        for field in ("dataset_sha256","baseline_signature","judgments_sha256","h5_size","h5_mtime","strength","epsilon","layer"):
            if oldmanifest[field]!=stamp[field]:raise ValueError("Legacy mismatch: "+field)
        banks={}
        for held in DOMAINS:
            with np.load(legacy/f"bank_{held}.npz",allow_pickle=False) as f:
                if str(f["signature"])!=sha(oldmanifest):raise ValueError("Legacy bank signature mismatch")
                v=f["v"].copy();n=f["norms"].copy();v[6:]*=-1
                banks[held]=(v,n)
                npz_save(folder/f"bank_{held}.npz",v=v,norms=n,signature=np.array(sig))
    else:banks=get_banks(md,hp,foldmap,folder,layer,sig)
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
        if layer==LEGACY_LAYERS[model]:
            oldpairs=pd.read_csv(legacy/"Pairs.csv",dtype={"id":str})
            lookup=oldpairs.set_index(["heldout","id","scope","direction","sign"],verify_integrity=True)
            reused={}
            for r in p.itertuples():
                idx=(r.heldout,r.id,r.scope,r.direction,-r.sign if r.direction in ("D7","D8") else r.sign)
                if idx not in lookup.index:continue
                oldrow=lookup.loc[idx]
                if oldrow.key!=r.key or oldrow.before!=0 or oldrow.strength!=STRENGTH:raise ValueError("Legacy action mismatch")
                reused[r.key]=(float(oldrow.base_mll),float(oldrow.steered_mll))
            with db:db.executemany("INSERT OR IGNORE INTO scores VALUES (?,?,?)",[(k,*v) for k,v in reused.items()])
            for k,v in reused.items():
                if k in scores and scores[k]!=v:raise ValueError("Reuse checkpoint mismatch")
            scores.update(reused)
        else:reused={}
        p["reused"]=p.key.isin(reused)
        print(f"REUSE {model} L{layer}: {len(reused)}/{len(jobs)}",flush=True)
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
        last_safe=0; last_n=0; next_cap=0
        first_oom=False; stable=0
        print(f"FULL GROUPED START | resumed={initial}/{len(jobs)}",flush=True)
        for rid,keys in sorted(groups.items(),key=lambda kv:length(kv[1][0])):
            r=recs[rid]; n=engine.seq_length(r)
            limit=512
            if last_safe:
                ratio=min(1.0,(last_n/n)**2)
                cap=max(1,min(limit,int((next_cap or last_safe)*ratio)))
            else:
                cap=min(limit,4)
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
                        cap=max(1,min(size-1,size-(1 if size<32 else 2)))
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
                        cap=min(limit,cap+(1 if cap<32 else 2))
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
    keys=["model","layer","heldout","outcome","direction","scope","sign"]
    g=p.groupby(keys,as_index=False).agg(N=("event","size"),repair=("event","sum"),delta_mll=("delta_mll","mean"),reused=("reused","sum"))
    g["repair_pct"]=100*g.repair/g.N
    macro=g.groupby([k for k in keys if k!="heldout"],as_index=False).agg(repair_pct=("repair_pct","mean"),delta_mll=("delta_mll","mean"),N=("N","sum"),folds=("heldout","nunique"))
    csv_save(out/"Repair_By_Fold.csv",g);csv_save(out/"Repair_Macro.csv",macro)
    target=out/"ProVAIL_Outcome_Screening_Results.zip"
    with zipfile.ZipFile(target.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and f.suffix in (".csv",".json"):
                z.write(f,f.relative_to(out))
    target.with_suffix(".tmp").replace(target)
    print("RESULTS:",target,flush=True)
    return macro

def run(root,dataset=None,base=None,output=None,layers=None,force_full=False):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .provail_common import MODELS
    root=Path(root);dataset=Path(dataset or root/"data/splits/Final_Dataset.parquet")
    base=Path(base or root/"results/baseline_v1");out=Path(output or root/"results/outcome_screening_v1")
    layers=layers or LAYERS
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
            directions=DIRECTIONS,signs=ACTIONS,strength=STRENGTH,epsilon=EPS,
            proxy="failure-only proxy repair; matched-batch fresh MLL",direction_version="A-positive-v1",
            source_only=True,force_full=force_full,
            primary_layers={m:ls[0] for m,ls in layers.items()}))
        first_plan=None
        for model,ls in layers.items():
            md,recs,hp,stamp,manifest=validate_inputs(root,dataset,base,model)
            stamp={**stamp,"legacy_root":str(root/"results/scope_screening_v4_stable64"),"outcome_code":hash_file(Path(__file__)),"direction_version":"A-positive-v1"}
            foldmap=select(md,Path(stamp["legacy_root"]))
            ids={h:va for h,(_,va) in foldmap.items()}
            
            first_plan=ids
            csv_save(out/f"{model}_Fixed_Train_Plan.csv",pd.DataFrame([dict(heldout=h,id=md.iloc[int(i)].id) for h,(tr,_) in foldmap.items() for i in tr]))
            csv_save(out/f"{model}_Fixed_Validation_Plan.csv",pd.DataFrame([dict(heldout=h,id=i) for h,va in ids.items() for i in va]))
            name,_,_,k=MODELS[model];path=Path("/root/rlads_models")/name
            if not path.is_dir():raise FileNotFoundError(path)
            model_identity(path,manifest,recs,model,stamp["dataset_sha256"])
            print(f"{model}: layers={ls}; 4 folds; max {N} per failure outcome; {len(scopes(k))} scopes",flush=True)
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
