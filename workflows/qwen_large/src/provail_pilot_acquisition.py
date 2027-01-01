"""06: frozen intervention action acquisition."""
import gc,json,time,fcntl
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from . import provail_pilot_design as D
from .provail_scope_core import scopes,direction_bank,sha as old_sha
from .provail_outcome_screening import validate_inputs,model_identity
from .provail_common import MODELS
from .provail_acquisition import AdaptiveBatch,prepare_one

class PilotBatch(AdaptiveBatch):
    def success(self,n):
        if not self.first_oom:return super().success(n)
        self.last_success=n
        if n==self.cap:
            self.streak+=1
            if self.streak>=self.stable_batches:
                self.cap=min(self.maximum,self.cap+2);self.streak=0
        return self.cap
    def oom(self,n):
        if not self.first_oom or n==1:return super().oom(n)
        self.cap=max(1,n-2);self.streak=0;return self.cap

from .provail_pilot_gpu import Engine

def check_scopes(root):
    p=pd.read_csv(root/"config/provail_pilot/Selected_Scopes.csv")
    for (m,h),g in p.groupby(["model","heldout"]):
        a=g.set_index("method").scope.to_dict();s=D.scope_map(m,h)
        assert a=={"Independent/Unified":s["Independent"],"Gated":s["Gated"],"HA+":s["HA+"]}
    assert len(p)==24

def load_plan(root,model,md,hp):
    import h5py
    from . import provail_detector as det
    from .provail_detector_joint import partitions
    from .provail_detector_metrics import metrics
    from threadpoolctl import threadpool_limits
    dr=root/"results/detector_v4_joint"
    cols=pd.read_csv(root/"config/provail_pilot/Frozen_Selections.csv",float_precision="round_trip")
    live=pd.read_csv(dr/"Frozen_Selections.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(cols.sort_values(["model","outer_target"]).reset_index(drop=True),live.sort_values(["model","outer_target"]).reset_index(drop=True))
    plans,sm=partitions(md)
    saved=pd.read_csv(dr/"Split_Manifest.csv")
    z=saved[saved.model==model].drop(columns="model")
    order=["outer_target","role","id"]
    pd.testing.assert_frame_equal(sm.sort_values(order).reset_index(drop=True)[z.columns],z.sort_values(order).reset_index(drop=True))
    samples=[]
    for h,p in plans.items():
        r=cols[(cols.model==model)&(cols.outer_target==h)].iloc[0]
        path=dr/"Frozen_Probes"/model/f"{h}.npz"
        assert D.filehash(path)==r.probe_sha256
        pr=det.load_probe(path);assert pr["layer"]==r.layer and pr["key"]==r.key and abs(pr["threshold"]-r.threshold)<1e-12
        v=p["Validation"];s=D.select(md,model,h)
        lookup={rid:i for i,rid in enumerate(md.id)}
        idx=np.array([lookup[rid] for rid in s.id]);assert set(idx)<=set(p["Train"])
        with h5py.File(hp,"r") as f,threadpool_limits(limits=1):
            xv=np.asarray(f["hidden_states"][v,int(r.layer)],np.float32)
            sv=det.predict(pr,xv)
            y=(~md.iloc[v].answerable.to_numpy()).astype(int);mm=metrics(y,sv,r.threshold)
            assert abs(mm["auroc"]-r.validation_auroc)<1e-12 and abs(mm["ba"]-r.validation_ba)<1e-12
            orderidx=np.argsort(idx);x=np.asarray(f["hidden_states"][idx[orderidx],int(r.layer)],np.float32)
            scores=det.predict(pr,x)[np.argsort(orderidx)]
        s=s.assign(score=scores,threshold=float(r.threshold),alert=scores>=r.threshold,probe_sha256=r.probe_sha256)
        samples.append(s)
    return pd.concat(samples,ignore_index=True),plans

def bank_reuse(root,model,layer,h,stamp,trainids):
    folder=root/"results/detector_conditioned_screening_v1"
    p=folder/model/f"L{layer:02d}"
    try:
        m=json.loads((p/"Manifest.json").read_text())
        for key in ("dataset_sha256","baseline_signature","judgments_sha256","h5_size","h5_mtime"):
            if m[key]!=stamp[key]:return None
        if m["direction_version"]!="A-positive-v1" or m["layer"]!=layer or m["min_contrast"]!=5 or m["lr_c"]!=.01:return None
        if m["code"]["provail_scope_core.py"]!=D.filehash(Path(__file__).with_name("provail_scope_core.py")):return None
        train=pd.read_csv(folder/f"{model}_Fixed_Train_Plan.csv")
        if set(train.loc[train.heldout==h,"id"])!=set(trainids):return None
        with np.load(p/f"bank_{h}.npz",allow_pickle=False) as z:
            if str(z["signature"])!=old_sha(m):return None
            return z["v"].copy(),z["norms"].copy()
    except (OSError,KeyError,ValueError):return None

def prep_banks(root,out,model,md,hp,stamp,plans,act):
    import h5py
    from threadpoolctl import threadpool_limits
    ididx={r:i for i,r in enumerate(md.id)}
    banks={};features={};total=act.layer.nunique()
    rng=np.random.default_rng(2026);proj=rng.normal(size=(MODELS[model][2],16)).astype(np.float32)/np.sqrt(MODELS[model][2])
    folder=out/"banks"/model;folder.mkdir(parents=True,exist_ok=True)
    with h5py.File(hp,"r") as f,threadpool_limits(limits=3),ThreadPoolExecutor(max_workers=4) as pool:
        for step,(ell,g) in enumerate(act.groupby("layer"),1):
            hs=sorted(g.heldout.unique());sig=D.sha([stamp,model,int(ell),D.VERSION,"A-positive",D.filehash(Path(__file__).with_name("provail_scope_core.py"))])
            missing=[];reused=0
            for h in hs:
                p=folder/f"L{ell:02d}_{h}.npz"
                if p.exists():
                    with np.load(p,allow_pickle=False) as zz:
                        assert str(zz["sig"])==sig;v,n=zz["v"],zz["n"]
                    banks[ell,h]=(v,n);reused+=1;continue
                old=None
                legacy=root/"results/intervention_pilot_v1"
                lp=legacy/"banks"/model/f"L{ell:02d}_{h}.npz"
                lm=legacy/f"{model}_Manifest.json"
                if lp.exists() and lm.exists():
                    om=json.loads(lm.read_text());ignore={"pilot_version","code_pilot","force_full","maximum"}
                    if {k:v for k,v in om.items() if k not in ignore}=={k:v for k,v in stamp.items() if k not in ignore}:
                        expected=D.sha([om,model,int(ell),"pilot-v1","A-positive",D.filehash(Path(__file__).with_name("provail_scope_core.py"))])
                        with np.load(lp,allow_pickle=False) as zz:
                            if str(zz["sig"])==expected:old=(zz["v"].copy(),zz["n"].copy())
                if old is None:old=bank_reuse(root,model,int(ell),h,stamp,md.iloc[plans[h]["Train"]].id)
                if old is not None:banks[ell,h]=old;reused+=1
                else:missing.append(h)
            ids=sorted({ididx[r] for r in g.id})
            idx=sorted(set(ids)|{int(i) for h in missing for i in plans[h]["Train"]})
            a=np.asarray(f["hidden_states"][idx,int(ell)],np.float32);ii={v:i for i,v in enumerate(idx)}
            for i in ids:
                x=a[ii[i]];features[int(ell),md.iloc[i].id]=x.copy()
            def fit(h):
                tr=plans[h]["Train"];v,n,_,_=direction_bank(a[[ii[int(i)] for i in tr]],md.iloc[tr]);v[6:]*=-1
                return h,v,n
            for h,v,n in pool.map(fit,missing):banks[ell,h]=(v,n)
            for h in hs:
                p=folder/f"L{ell:02d}_{h}.npz";v,n=banks[ell,h]
                assert v.shape==(8,a.shape[1],a.shape[2]) and n.shape==(a.shape[1],) and np.isfinite(v).all() and np.isfinite(n).all()
                if not p.exists():
                    tmp=p.with_suffix(".tmp")
                    with tmp.open("wb") as q:np.savez(q,v=v,n=n,sig=np.array(sig))
                    tmp.replace(p)
            print(f"[{model}] BANK {step}/{total} L{ell} | reused {reused}/{len(hs)}",flush=True)
    return banks,features,proj

def get_edit(row,banks,features,proj,k):
    pos=scopes(k)[row["scope"]];idx=tuple(p+k+3 for p in pos)
    v,n=banks[row["layer"],row["heldout"]];v=v[int(row["direction"][1:])-1]
    d=D.delta(v,n,idx,row["sign"],row["strength"])
    x=features[row["layer"],row["id"]];q=x[list(idx)]
    u=q/(np.linalg.norm(q,axis=-1,keepdims=True)+1e-6)
    dot=(u*v[list(idx)]).sum(-1)
    feat={"f_dot_mean":float(dot.mean()),"f_dot_min":float(dot.min()),"f_dot_max":float(dot.max()),
          "f_norm":float(np.linalg.norm(q,axis=-1).mean()),"f_qlen":len(pos),"f_edit_norm":float(np.linalg.norm(d))}
    for i,val in enumerate((u@proj).mean(0)):feat[f"f_proj{i:02d}"]=float(val)
    return D.edit_key(row["model"],row["layer"],row["id"],pos,d),(pos,d),feat

def run(root,output=None,maximum=512,force_full=False):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root=Path(root);D.verify_sources(root);out=Path(output or root/"results/intervention_pilot_gen_v2");out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or transformers.__version__!="4.57.3":raise RuntimeError("Requires audited CUDA / transformers 4.57.3")
    assert 4<=maximum<=512
    torch.set_num_threads(4);check_scopes(root)
    lock=(out/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    allframes=[];allplans=[];allsamples=[]
    try:
        for model,(name,_,_,k) in MODELS.items():
            md,recs,hp,stamp,manifest=validate_inputs(root,root/"data/splits/Final_Dataset.parquet",root/"results/baseline_v1",model)
            path=Path("/root/rlads_models")/name
            model_identity(path,manifest,recs,model,stamp["dataset_sha256"])
            sample,plans=load_plan(root,model,md,hp)
            act=D.actions(sample);allplans.append(act);allsamples.append(sample)
            assert len(act)==(36864 if model=="qwen" else 27648)
            sm=sample.set_index(["heldout","id"])
            stamp={**stamp,"pilot_version":D.VERSION,"plan":D.sha(act.to_dict("records")),"sample":D.sha(sample[["heldout","id","score","alert","probe_sha256"]].to_dict("records")),
                   "force_full":force_full,"maximum":maximum,"code_pilot":{p.name:D.filehash(p) for p in Path(__file__).parent.glob("provail_pilot*.py")}}
            # JSON roundtrip before signature comparison; never migrate incompatible results.
            mp=out/f"{model}_Manifest.json"
            if mp.exists() and json.loads(mp.read_text())!=stamp:raise ValueError("Pilot manifest changed")
            D.atomic_json(mp,stamp)
            D.atomic_csv(out/f"{model}_Sample.csv",sample);D.atomic_csv(out/f"{model}_Plan.csv",act)
            db=D.DB(out/f"{model}.sqlite",D.sha(stamp));done=db.read("actions");cached=db.read("edits")
            try:
                assert set(done)<=set(act.action_id)
                print(f"{model}: resumed {len(done)}/{len(act)} actions",flush=True)
                if len(done)==len(act):
                    allframes.append(pd.DataFrame(done.values()));continue
                with ThreadPoolExecutor(max_workers=1) as cpu:
                    f=cpu.submit(prep_banks,root,out,model,md,hp,stamp,plans,act)
                    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
                    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
                    mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval().to("cuda");mod.requires_grad_(False)
                    banks,features,proj=f.result()
                # Retokenize every sampled record with original prompt implementation, rather than trust a new template.
                from .provail_common import load_rows
                raw={r["id"]:r for r in load_rows(root)}
                for rid in sorted(set(sample.id)):
                    fresh=prepare_one(tok,raw[rid],model,k,mod.config.max_position_embeddings)
                    if any(fresh[z]!=recs[rid][z] for z in fresh):raise ValueError("Prompt/token mismatch "+rid)
                engine=Engine(mod,tok);parity=[]
                paritypath=out/f"{model}_Parity.json"
                if paritypath.exists():
                    pp=json.loads(paritypath.read_text());assert pp["signature"]==D.sha(stamp);modes=tuple(pp["modes"])
                else:
                    if not force_full:
                        # Three regions, short/medium/long prompts, four contrasting actions each.
                        for region in range(3):
                            a=act[act.region==region];rids=sorted(a.id.unique(),key=lambda r:len(recs[r]["prompt_ids"]))
                            rid=rids[[0,len(rids)//2,-1][region]];g=a[a.id==rid];ell=int(g.layer.iloc[0]);g=g[g.layer==ell]
                            chosen=g.iloc[np.linspace(0,len(g)-1,4,dtype=int)].to_dict("records")
                            edits=[None]+[get_edit(z,banks,features,proj,k)[1] for z in chosen[1:]]
                            try:
                                p=engine.parity(recs[rid],ell,edits,len(recs[rid]["prompt_ids"])-k-3)
                            except torch.cuda.OutOfMemoryError:
                                engine.clear();gc.collect();torch.cuda.empty_cache()
                                p=dict(gen_exact=False,error="Parity batch OOM; use full reference")
                            parity.append(dict(region=region,layer=ell,id=rid,**p));print(f"{model} PARITY {parity[-1]}",flush=True)
                    modes=("kv" if parity and all(p["gen_exact"] and p.get("reference_noop_matches_acquisition") for p in parity) else "full",)
                    D.atomic_json(paritypath,dict(signature=D.sha(stamp),modes=modes,checks=parity))
                print(f"{model} generation={modes[0]} (generation only)",flush=True)
                initial=len(done);start=time.monotonic();controller=PilotBatch(initial=4,maximum=maximum);last=initial;last_log=time.monotonic()
                for (rid,ell),g in act.groupby(["id","layer"],sort=True):
                    pending=g[~g.action_id.isin(done)]
                    if pending.empty:continue
                    edits={};aliases=defaultdict(list)
                    for z in pending.to_dict("records"):
                        key,e,feat=get_edit(z,banks,features,proj,k);r=sm.loc[z["heldout"],rid];ref=recs[rid]
                        base={**z,**feat,"edit_key":key,"score":float(r.score),"threshold":float(r.threshold),"alert":bool(r.alert),
                              "probe_sha256":r.probe_sha256,"before":bool(r.before),"baseline_outcome":r.outcome,"answerable":bool(r.answerable),
                              "f_prompt_len":len(ref["prompt_ids"]),"f_baseline_gen_len":len(ref["generation_ids"]),
                              "f_baseline_abstain":int(ref["response"].strip().casefold()=="abstain"),
                              "baseline_response":ref["response"]}
                        aliases[key].append(base);edits[key]=e
                    def commit(keys,vals,new):
                        newed=[];newrows=[]
                        for key,v in zip(keys,vals):
                            if new:newed.append((key,v))
                            for z in aliases[key]:newrows.append((z["action_id"],{**z,**v}))
                        db.commit(newed,newrows);done.update(newrows);cached.update(newed)
                    hits=[key for key in edits if key in cached and not all(z["action_id"] in done for z in aliases[key])];commit(hits,[cached[key] for key in hits],False)
                    if len(done)-last>=100 or len(done)==len(act) or time.monotonic()-last_log>=30:
                        D.progress(model,len(done),len(act),start,initial,f"L{ell} cache reuse");last=len(done);last_log=time.monotonic()
                    queue=[key for key in edits if key not in cached]
                    while queue:
                        keys=queue[:controller.cap]
                        try:
                            vals=engine.score(recs[rid],int(ell),[edits[key] for key in keys],len(recs[rid]["prompt_ids"])-k-3,modes)
                        except torch.cuda.OutOfMemoryError:
                            engine.clear();gc.collect();torch.cuda.empty_cache()
                            controller.oom(len(keys));print(f"{model} OOM retry cap={controller.cap}",flush=True);continue
                        commit(keys,vals,True);controller.success(len(keys));del queue[:len(keys)]
                        if len(done)-last>=100 or len(done)==len(act) or time.monotonic()-last_log>=30:
                            D.progress(model,len(done),len(act),start,initial,f"L{ell} batch={len(keys)} cap={controller.cap}");last=len(done);last_log=time.monotonic()
                if set(done)!=set(act.action_id):raise RuntimeError("Incomplete acquisition")
                allframes.append(pd.DataFrame(done.values()))
                del engine,mod,tok,banks,features;gc.collect();torch.cuda.empty_cache()
            finally:db.close()
        frame=pd.concat(allframes,ignore_index=True);plan=pd.concat(allplans,ignore_index=True)
        assert len(frame)==64512 and set(frame.action_id)==set(plan.action_id)
        D.atomic_csv(out/"Frozen_Samples.csv",pd.concat(allsamples,ignore_index=True))
        D.atomic_csv(out/"Action_Plan.csv",plan)
        D.atomic_csv(out/"Intervention_Acquisition.csv",frame)
        D.atomic_json(out/"Acquisition_Complete.json",dict(n=len(frame),sha256=D.filehash(out/"Intervention_Acquisition.csv"),version=D.VERSION))
        return frame
    finally:lock.close()
