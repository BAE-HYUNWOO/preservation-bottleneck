"""Detector-conditioned screening; original GPU scoring implementation preserved."""
from .provail_outcome_screening import *
from . import provail_outcome_screening as original
from .provail_detector_screening_audit import run as detector_audit
from .provail_final_screening_audit import audit as prior_audit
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
        # Import only exact actual-edit keys from the independently audited old run.
        prior=Path(stamp["prior_root"])/model/f"L{layer:02d}"
        imported={}
        if (prior/"paired_scores.sqlite").exists():
            pm=json.loads((prior/"Manifest.json").read_text())
            for field in ("dataset_sha256","baseline_signature","judgments_sha256","h5_size","h5_mtime","strength","epsilon","layer","scoring"):
                if pm[field]!=stamp[field]:raise ValueError("Prior mismatch: "+field)
            for held,(v,n) in banks.items():
                with np.load(prior/f"bank_{held}.npz",allow_pickle=False) as z:
                    if str(z["signature"])!=sha(pm) or not np.array_equal(v,z["v"]) or not np.array_equal(n,z["norms"]):raise ValueError("Prior bank mismatch")
            with sqlite3.connect((prior/"paired_scores.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
                if c.execute("SELECT signature FROM meta").fetchall()!=[(sha(pm),)]:raise ValueError("Prior checkpoint signature mismatch")
                imported={key:(a,b) for key,a,b in c.execute("SELECT key,base,steered FROM scores") if key in jobs}
            if not np.isfinite(list(imported.values())).all():raise ValueError("Nonfinite prior scores")
            for key,val in imported.items():
                if key in scores and not np.allclose(scores[key],val,rtol=0,atol=1e-12):raise ValueError("Conflicting reused score")
            with db:db.executemany("INSERT OR IGNORE INTO scores VALUES (?,?,?)",[(key,*val) for key,val in imported.items()])
            scores.update(imported)
        reused.update(imported)
        p["reused"]=p.key.isin(reused)
        p["checkpoint_at_start"]=p.key.isin(scores)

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

def conditioned_report(out,frames,sample):
    p=pd.concat(frames,ignore_index=True).merge(sample[["model","heldout","id","alert","score","threshold","probe_sha256","ha_correct","ha_outcome"]],on=["model","heldout","id"],validate="many_to_one")
    assert len(p)==sum(map(len,frames)) and not p.duplicated(["model","layer","heldout","id","direction","scope","sign"]).any()
    assert np.isfinite(p.delta_mll).all() and np.array_equal(p.event,(p.delta_mll>EPS).astype(int))
    csv_save(out/"Conditioned_Pairs.csv",p)
    keys=["model","heldout","outcome","alert","layer","direction","scope","sign"]
    g=p.groupby(keys,as_index=False).agg(N=("event","size"),repair=("event","sum"),delta_mll=("delta_mll","mean"),reused=("reused","sum"))
    g["repair_pct"]=100*g.repair/g.N
    csv_save(out/"Repair_By_Fold_Alert.csv",g)
    ranks=[]
    for method,mask in [("Independent",np.ones(len(p),bool)),("Gated",p.alert),("HA+",~p.alert),("Unified",np.ones(len(p),bool))]:
        q=p[mask]; group=keys if method=="Unified" else [k for k in keys if k!="alert"]
        r=q.groupby(group,as_index=False).agg(N=("event","size"),repair=("event","sum"),delta_mll=("delta_mll","mean"))
        r["repair_pct"]=100*r.repair/r.N
        r=r.sort_values(["repair_pct","delta_mll","layer","scope","direction"],ascending=[False,False,True,True,True]); rk=["model","heldout","outcome"]+(["alert"] if method=="Unified" else [])
        r["rank"]=r.groupby(rk).cumcount()+1; r["method"]=method; ranks.append(r)
    csv_save(out/"Method_Candidate_Rankings.csv",pd.concat(ranks,ignore_index=True))
    for model in LAYERS:
        for metric,label in [("repair_pct","Repair"),("delta_mll","MLL"),("N","Support")]:
            g[g.model==model].pivot(index=["outcome","alert","direction","sign","scope"],columns=["layer","heldout"],values=metric).to_csv(out/f"{model}_{label}_Matrix.csv")
    target=out/"ProVAIL_Detector_Conditioned_Screening_Results.zip"
    with zipfile.ZipFile(target.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and f.suffix in (".csv",".json"):z.write(f,f.relative_to(out))
    target.with_suffix(".tmp").replace(target); print("RESULTS:",target,flush=True)
    return g
def run(root,dataset=None,base=None,output=None,layers=None,force_full=False):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .provail_common import MODELS
    root=Path(root);dataset=Path(dataset or root/"data/splits/Final_Dataset.parquet")
    base=Path(base or root/"results/baseline_v1");out=Path(output or root/"results/detector_conditioned_screening_v1")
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
        prior_audit(root)
        detector_audit(root)
        sample=pd.read_csv(root/"results/detector_screening_audit_v1/Proposed_Samples.csv",dtype={"id":str})
        if sample.duplicated(["model","heldout","id"]).any():raise ValueError("Duplicate sample")
        csv_save(out/"Frozen_Samples.csv",sample)
        json_save(out/"Design.json",dict(version="detector-conditioned-v1",layers=layers,n_per_outcome_alert=N,
            directions=DIRECTIONS,signs=ACTIONS,strength=STRENGTH,epsilon=EPS,
            proxy="failure-only proxy repair; matched-batch fresh MLL",direction_version="A-positive-v1",
            source_only=True,force_full=force_full,
            primary_layers={m:ls[0] for m,ls in layers.items()}))
        first_plan=None
        for model,ls in layers.items():
            md,recs,hp,stamp,manifest=validate_inputs(root,dataset,base,model)
            stamp={**stamp,"legacy_root":str(root/"results/scope_screening_v4_stable64"),"outcome_code":hash_file(Path(__file__)),"direction_version":"A-positive-v1"}
            foldmap=select(md,Path(stamp["legacy_root"]))
            chosen=sample[sample.model==model]
            foldmap={h:(tr,chosen.loc[chosen.heldout==h,"id"].tolist()) for h,(tr,_) in foldmap.items()}
            stamp.update(prior_root=str(root/"results/outcome_screening_v1"),conditioned_code=hash_file(Path(__file__)),sample_hash=sha(chosen.sort_values(["heldout","id"])[["heldout","id","alert","probe_sha256"]].values.tolist()))
            ids={h:va for h,(_,va) in foldmap.items()}
            
            first_plan=ids
            csv_save(out/f"{model}_Fixed_Train_Plan.csv",pd.DataFrame([dict(heldout=h,id=md.iloc[int(i)].id) for h,(tr,_) in foldmap.items() for i in tr]))
            csv_save(out/f"{model}_Fixed_Validation_Plan.csv",pd.DataFrame([dict(heldout=h,id=i) for h,va in ids.items() for i in va]))
            name,_,_,k=MODELS[model];path=Path("/root/rlads_models")/name
            if not path.is_dir():raise FileNotFoundError(path)
            model_identity(path,manifest,recs,model,stamp["dataset_sha256"])
            print(f"{model}: layers={ls}; 4 folds; max {N} per failure outcome/alert; {len(scopes(k))} scopes",flush=True)
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
            if tok.pad_token_id is None:tok.pad_token=tok.eos_token
            model_obj=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                       attn_implementation="sdpa").eval().to("cuda")
            model_obj.requires_grad_(False)
            try:
                for layer in ls:
                    frames.append(layer_run(model,layer,md,recs,hp,stamp,foldmap,out/model/f"L{layer:02d}",model_obj,tok,k,force_full))
            finally:del model_obj,tok;gc.collect();torch.cuda.empty_cache()
        return conditioned_report(out,frames,sample)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
