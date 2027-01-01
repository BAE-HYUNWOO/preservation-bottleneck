"""Greedy baseline + prefill residuals + offline gold teacher forcing."""
import gc, hashlib, json, os, time
from pathlib import Path
from collections import Counter
from .provail_common import *

def prepare_one(tok, r, key, suffix_n, max_positions):
    messages = [{"role":"user","content":user_content(r)}]
    kw = {"enable_thinking":False} if key=="qwen" else {}
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    content = messages[0]["content"]
    start = rendered.rfind(content)
    if start < 0: raise ValueError("Cannot locate exact user content in rendered template")
    qend = start+len(content)
    qstart = qend-len(r["question"].strip())
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    native = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw)
    assert ids == list(native), "Rendered vs native tokenization mismatch"
    qpos = [i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<qend and b>qstart and b>a]
    assert len(qpos)>=3 and qpos[-3:]==list(range(qpos[-1]-2,qpos[-1]+1))
    suffix = list(range(qpos[-1]+1,len(ids)))
    assert len(suffix)==suffix_n, f"Unexpected suffix length {len(suffix)} for {r['id']}"
    # End of question must not consume template characters.
    assert enc["offset_mapping"][qpos[-1]][1] == qend
    pos = qpos[-3:]+suffix
    gold = list(tok(r["gold_answer"],add_special_tokens=False)["input_ids"])
    assert 1<=len(gold)<=10, f"Gold token length: {r['id']}"
    joined = list(tok(rendered+r["gold_answer"],add_special_tokens=False)["input_ids"])
    assert joined==ids+gold, f"Gold boundary mismatch: {r['id']}"
    assert len(ids)+max(MAX_NEW,len(gold))<=max_positions, f"Context overflow: {r['id']}"
    return dict(prompt_ids=ids, positions=pos, position_tokens=tok.convert_ids_to_tokens([ids[i] for i in pos]),
                gold_ids=gold, gold_tokens=tok.convert_ids_to_tokens(gold))

def pad(seqs, pad_id, left, torch):
    n=max(map(len,seqs))
    ids=torch.full((len(seqs),n),pad_id,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,s in enumerate(seqs):
        off=n-len(s) if left else 0
        ids[i,off:off+len(s)]=torch.tensor(s)
        mask[i,off:off+len(s)]=1
    return ids.cuda(), mask.cuda()

def trim_generated(seq, eos_ids):
    out=[]
    for t in seq:
        out.append(int(t))
        if t in eos_ids: break
    return out

def logical_flops(cfg, p, t):
    l,h,f,v=cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.vocab_size
    d=getattr(cfg,"head_dim",None) or h//cfg.num_attention_heads
    q,k=cfg.num_attention_heads*d,cfg.num_key_value_heads*d
    w=l*(2*h*(q+k)+3*h*f)
    n=p+t-1
    return 2*w*n+2*l*q*n*(n+1)+2*h*v*t

def run_batch(model,tok,items,key):
    import torch
    from transformers import GenerationConfig
    prompts=[x["prompt_ids"] for x in items]
    ids,mask=pad(prompts,tok.pad_token_id,True,torch)
    b,n=ids.shape
    layers=model.model.layers
    pos=torch.tensor([[p+n-len(x["prompt_ids"]) for p in x["positions"]] for x in items],device="cuda")
    br=torch.arange(b,device="cuda")[:,None]
    cached={}
    hooks=[]
    def make_hook(i):
        def hook(module,args,out):
            if i not in cached:
                v=out[0] if isinstance(out,tuple) else out
                assert v.shape[:2]==(b,n), "First hook call is not prefill"
                cached[i]=v[br,pos].detach().to(torch.float16)
        return hook
    eos=model.generation_config.eos_token_id
    if eos is None: eos=tok.eos_token_id
    eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos])
    assert None not in eos_ids
    cfg=GenerationConfig(do_sample=False,max_new_tokens=MAX_NEW,use_cache=True,
                         eos_token_id=eos,pad_token_id=tok.pad_token_id,
                         bos_token_id=tok.bos_token_id)
    torch.cuda.synchronize()
    started=time.monotonic()
    try:
        for i,l in enumerate(layers): hooks.append(l.register_forward_hook(make_hook(i)))
        generated=model.generate(input_ids=ids,attention_mask=mask,generation_config=cfg,
                                 logits_to_keep=1)
    finally:
        for h in hooks: h.remove()
    assert len(cached)==len(layers)
    hs=torch.stack([cached[i] for i in range(len(layers))],dim=1).cpu().numpy()
    cached.clear()
    continuation=generated[:,n:].cpu().tolist()
    del generated,ids,mask
    # Separate teacher-forced pass. No gold information reaches saved prefill features.
    seqs=[x["prompt_ids"]+x["gold_ids"][:-1] for x in items]
    ids,mask=pad(seqs,tok.pad_token_id,False,torch)
    last=model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
    bi=[]; ti=[]; targets=[]
    for i,x in enumerate(items):
        for j,t in enumerate(x["gold_ids"]):
            bi.append(i); ti.append(len(x["prompt_ids"])-1+j); targets.append(t)
    logits=model.lm_head(last[bi,ti]).float()
    del last,ids,mask
    y=torch.tensor(targets,device=logits.device)
    ar=torch.arange(len(y),device=y.device)
    gold_logits=logits[ar,y]
    logps=gold_logits-torch.logsumexp(logits,dim=-1)
    ranks=1+(logits>gold_logits[:,None]).sum(-1)
    tops=logits.argmax(-1)
    matches=tops==y
    logits[ar,y]=-torch.inf
    margins=gold_logits-logits.max(-1).values
    data=[v.cpu().tolist() for v in (logps,ranks,margins,tops,matches)]
    del logits
    torch.cuda.synchronize()
    elapsed=time.monotonic()-started
    results=[]; cursor=0
    for i,x in enumerate(items):
        g=trim_generated(continuation[i],eos_ids)
        text=tok.decode(g,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        t=len(x["gold_ids"])
        lp,rank,margin,top,match=[v[cursor:cursor+t] for v in data]
        cursor+=t
        assert all(math.isfinite(v) for v in lp+margin)
        results.append(dict(prompt_ids=x["prompt_ids"],prompt_length=len(x["prompt_ids"]),
            positions=x["positions"],position_tokens=x["position_tokens"],gold_ids=x["gold_ids"],
            gold_tokens=x["gold_tokens"],generation_ids=g,response=text,
            generation_length=len(g),terminated_eos=bool(g and g[-1] in eos_ids),
            gold_logp=lp,gold_rank=rank,gold_margin=margin,top1_ids=top,
            top1_agreement=match,mll=sum(lp)/t,mean_rank=sum(rank)/t,mean_margin=sum(margin)/t,
            first_token_agreement=bool(match[0]),all_token_agreement=all(match),
            generation_flops=logical_flops(model.config,len(x["prompt_ids"]),len(g)),
            teacher_forcing_flops=logical_flops(model.config,len(x["prompt_ids"]),t),
            batch_seconds=elapsed,batch_size=b,amortized_seconds=elapsed/b))
    return hs,results

class Store:
    def __init__(self,path,rows,shape,signature):
        import h5py
        self.path=Path(path)
        self.f=h5py.File(path,"a")
        f=self.f
        if "signature" not in f.attrs:
            if len(f): raise RuntimeError("Incomplete H5 initialization; inspect before removal")
            f.create_dataset("hidden_states",shape=shape,dtype="float16",chunks=(1,*shape[1:]))
            f.create_dataset("done",shape=(len(rows),),dtype="bool")
            f.create_dataset("id",data=[r["id"] for r in rows],dtype=h5py.string_dtype("utf-8"))
            f.create_dataset("records",shape=(len(rows),),dtype=h5py.string_dtype("utf-8"))
            f.attrs["signature"]=signature
            f.attrs["layer_order"]="block outputs 0-based, before final norm"
            f.flush()
        assert f.attrs["signature"]==signature,"Incompatible checkpoint; use a new output directory"
        assert f["hidden_states"].shape==shape
        assert f["id"].asstr()[:].tolist()==[r["id"] for r in rows]
    def close(self): self.f.close()
    def done(self): return self.f["done"][:]
    def commit(self,idx,hs,recs):
        import numpy as np
        assert hs.shape[0]==len(idx)==len(recs)
        assert np.isfinite(hs).all(),"Nonfinite hidden state"
        for j,i in enumerate(idx):
            self.f["hidden_states"][i]=hs[j]
            self.f["records"][i]=json.dumps(recs[j],ensure_ascii=False,allow_nan=False)
        self.f.flush()
        for i in idx: self.f["done"][i]=True
        self.f.flush()
    def validate(self,idx,prepared):
        import numpy as np
        for i in idx:
            assert self.f["done"][i]
            x=json.loads(self.f["records"].asstr()[i])
            assert x["positions"]==prepared[i]["positions"]
            assert x["gold_ids"]==prepared[i]["gold_ids"]
            assert len(x["gold_logp"])==len(x["gold_ids"])
            assert np.isfinite(self.f["hidden_states"][i]).all()
    def export(self,rows,out):
        import pandas as pd
        assert self.done().all()
        records=[]
        for i,r in enumerate(rows):
            x=json.loads(self.f["records"].asstr()[i])
            records.append({**{k:r[k] for k in ("id","benchmark","answerable","split","cv_fold","context_id","group_id","gold_answer","original_gold_answers")},**x})
        tmp=out/"baseline.jsonl.tmp"
        with tmp.open("w") as f:
            for x in records: f.write(json.dumps(x,ensure_ascii=False)+"\n")
        os.replace(tmp,out/"baseline.jsonl")
        df=pd.DataFrame(records).drop(columns=["prompt_ids"])
        for c in df:
            if len(df) and isinstance(df[c].iloc[0],list): df[c]=df[c].map(lambda x:json.dumps(x,ensure_ascii=False))
        df.to_csv(out/"baseline_review.csv.tmp",index=False)
        os.replace(out/"baseline_review.csv.tmp",out/"baseline_review.csv")

class AdaptiveBatch:
    """Double until first OOM; then additive-ish 10% steps with a cooldown."""
    def __init__(self, initial=4, maximum=512, stable_batches=4):
        assert 1 <= initial <= maximum <= 1536 and stable_batches >= 1
        self.cap=initial
        self.maximum=maximum
        self.stable_batches=stable_batches
        self.last_success=None
        self.first_oom=False
        self.streak=0

    def success(self,n):
        assert 1 <= n <= self.cap
        self.last_success=n
        # A short final/bucket-tail batch is not evidence that the cap fits.
        if n < self.cap:
            return self.cap
        if not self.first_oom:
            self.cap=min(self.maximum,self.cap*2)
        else:
            self.streak+=1
            if self.streak>=self.stable_batches:
                self.cap=min(self.maximum,self.cap+max(1,math.ceil(self.cap*0.10)))
                self.streak=0
        return self.cap

    def oom(self,n):
        assert 1 <= n <= self.cap
        if n==1:
            raise RuntimeError("Single-example CUDA OOM; cannot reduce batch further")
        if not self.first_oom:
            # Restore the last actual successful smaller batch. If length growth
            # caused an OOM at the same size (or no batch succeeded), halve.
            fallback=self.last_success
            self.cap=fallback if fallback is not None and fallback<n else max(1,n//2)
            self.first_oom=True
        else:
            self.cap=max(1,n-max(1,math.ceil(n*0.10)))
        self.streak=0
        return self.cap

    @property
    def mode(self):
        return "gradual" if self.first_oom else "doubling"

def select_length_batch(pending, prepared, cap):
    """Sorted input; avoid excessive padding without a fixed token-budget ceiling."""
    if not pending:
        return []
    shortest=len(prepared[pending[0]]["prompt_ids"])+MAX_NEW
    # Allow at most 25% length spread in each batch.
    batch=[]
    for i in pending[:cap]:
        length=len(prepared[i]["prompt_ids"])+MAX_NEW
        if batch and length>shortest*1.25:
            break
        batch.append(i)
    return batch

def execute_phase(model,tok,prepared,store,indices,key,label,controller=None):
    import torch
    if controller is None: controller=AdaptiveBatch()
    completed=store.done()
    pending=sorted((i for i in indices if not completed[i]),key=lambda i:len(prepared[i]["prompt_ids"]))
    total=len(indices); initial=total-len(pending); done=initial
    start=time.monotonic()
    total_mem=torch.cuda.get_device_properties(0).total_memory
    while pending:
        idx=select_length_batch(pending,prepared,controller.cap)
        n=len(idx)
        torch.cuda.reset_peak_memory_stats()
        oom=False
        try:
            with torch.inference_mode(): hs,recs=run_batch(model,tok,[prepared[i] for i in idx],key)
        except torch.OutOfMemoryError:
            oom=True
        if oom:
            gc.collect(); torch.cuda.empty_cache()
            if n==1: raise RuntimeError(f"Single example OOM, row {idx[0]}; no checkpoint committed")
            next_cap=controller.oom(n)
            print(f"{key} {label} OOM: batch={n} -> cap={next_cap}; retry same pending rows; mode={controller.mode}",flush=True)
            continue
        peak=torch.cuda.max_memory_allocated()/total_mem
        store.commit(idx,hs,recs)
        del hs,recs
        del pending[:n]; done+=n
        next_cap=controller.success(n)
        progress(f"{key} {label}",done,total,start,initial,
                 f"batch={n} next_cap={next_cap} peak={peak:.1%} mode={controller.mode} stable={controller.streak}/{controller.stable_batches}")
    print(f"{key} {label} COMPLETE: {done}/{total}",flush=True)

def run_acquisition(root=ROOT,dataset_path=None,output_dir=None,models=("qwen","llama")):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import shutil
    root=Path(root); outroot=Path(output_dir or root/"results/baseline_v1")
    outroot.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available(), "Use /root/miniconda3/bin/python on the AutoDL GPU"
    rows=load_rows(root,dataset_path)
    dataset_hash=digest(rows)
    pilot=pilot_indices(rows)
    for key in models:
        name,l,h,suffix=MODELS[key]
        path=Path("/root/rlads_models")/name
        out=outroot/key; out.mkdir(exist_ok=True)
        model_files=[(str(p.relative_to(path)),p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(path.rglob("*")) if p.is_file()]
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        assert tok.is_fast
        if tok.pad_token_id is None: tok.pad_token=tok.eos_token
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa").eval().to("cuda")
        assert (model.config.num_hidden_layers,model.config.hidden_size)==(l,h)
        prepared=[]
        for i,r in enumerate(rows):
            prepared.append(prepare_one(tok,r,key,suffix,model.config.max_position_embeddings))
            if (i+1)%250==0: print(f"{key} prompt validation {i+1}/{len(rows)}",flush=True)
        signature=digest([VERSION,dataset_hash,key,model_files,INSTRUCTION,MAX_NEW,prepared,str(torch.__version__),transformers.__version__])
        shape=(len(rows),l,3+suffix,h)
        need=math.prod(shape)*2
        if not (out/"hidden_states.h5").exists():
            assert shutil.disk_usage(out).free>need+300_000_000,"Insufficient free disk space"
        store=Store(out/"hidden_states.h5",rows,shape,signature)
        try:
            controller=AdaptiveBatch(initial=4,maximum=512,stable_batches=4)
            execute_phase(model,tok,prepared,store,pilot,key,"PILOT",controller)
            store.validate(pilot,prepared)
            manifest=dict(version=VERSION,model=name,signature=signature,dataset_sha256=dataset_hash,
                          shape=shape,pilot_ids=[rows[i]["id"] for i in pilot],pilot_passed=True,
                          prompt=INSTRUCTION,precision="bfloat16->float16",max_new_tokens=MAX_NEW)
            (out/"pilot.json").write_text(json.dumps(manifest,indent=2))
            execute_phase(model,tok,prepared,store,list(range(len(rows))),key,"FULL",controller)
            store.export(rows,out)
            (out/"complete.json").write_text(json.dumps({**manifest,"completed":len(rows)},indent=2))
        finally:
            store.close()
            del model,tok
            gc.collect(); torch.cuda.empty_cache()
    print("ACQUISITION COMPLETE:",outroot,flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--dataset-path")
    p.add_argument("--output-dir")
    p.add_argument("--models",nargs="+",choices=tuple(MODELS),default=list(MODELS))
    a=p.parse_args()
    run_acquisition(dataset_path=a.dataset_path,output_dir=a.output_dir,models=tuple(a.models))
