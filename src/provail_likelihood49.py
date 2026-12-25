from pathlib import Path
import gc,time,sqlite3,json,hashlib
import numpy as np
import pandas as pd
from . import provail_action39 as A

def extract(root,out,samples,recs,maximum,S):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    D=A.D; path=Path('/root/rlads_models')/A.MODELS['llama'][0]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    target=tok.encode('ABSTAIN',add_special_tokens=False)
    assert target and tok.decode(target).strip()=='ABSTAIN'
    pos=A.scopes(A.MODELS['llama'][3])['Q1+T']; idx=[p+A.MODELS['llama'][3]+3 for p in pos]
    q=pd.concat(samples.values()).drop_duplicates(['heldout','id']).sort_values(['heldout','id'])
    banks={h:A.bank(root,'llama',h,14) for h in q.heldout.unique()}
    jobs=[]
    for r in q.itertuples():
        v,n=banks[r.heldout]
        for j,strength in enumerate(S):
            d=None if j==0 else D.delta(v[0],n,idx,-1,strength)
            key=hashlib.sha256(json.dumps([r.heldout,r.id,j,target,recs[r.id]['prompt_ids'],None if d is None else hashlib.sha256(d.tobytes()).hexdigest()]).encode()).hexdigest()
            jobs.append((r.heldout,r.id,j,d,key))
    stamp=D.sha([D.filehash(Path(__file__)),D.filehash(root/'results/baseline_v1/llama/complete.json')]); db=sqlite3.connect(out/'likelihood.sqlite');db.execute('create table if not exists scores (key text primary key, value text)'); db.execute('create table if not exists meta (stamp text)'); old=db.execute('select stamp from meta').fetchone()
    if old is None:db.execute('insert into meta values (?)',(stamp,));db.commit()
    else:assert old[0]==stamp,'Likelihood cache signature mismatch'
    done={k:json.loads(v) for k,v in db.execute('select key,value from scores')}; pending=[r for r in jobs if r[4] not in done]; print('LIKELIHOOD cached',len(jobs)-len(pending),'new',len(pending),flush=True)
    parity=[]
    if pending:
        mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False)
        def forward(batch):
            prompts=[recs[r[1]]['prompt_ids'] for r in batch]; width=max(map(len,prompts)); n=len(batch); t=len(target); seq=[]; masks=[]
            for p in prompts:
                pad=width-len(p);seq.append([tok.pad_token_id]*pad+p+target[:-1]);masks.append([0]*pad+[1]*(len(p)+t-1))
            ids=torch.tensor(seq,device='cuda');mask=torch.tensor(masks,device='cuda');positions=(mask.cumsum(1)-1).clamp_min(0); coords=[(i,width+p,d[k]) for i,r in enumerate(batch) if (d:=r[3]) is not None for k,p in enumerate(pos)]
            handle=None; fired=[False]
            if coords:
                ii=torch.tensor([a for a,b,c in coords],device='cuda');pp=torch.tensor([b for a,b,c in coords],device='cuda');ds=torch.from_numpy(np.stack([c for a,b,c in coords])).to('cuda')
                def hook(m,args,o):
                    fired[0]=True;h=o[0] if isinstance(o,tuple) else o;h=h.clone();h[ii,pp]=(h[ii,pp].float()+ds).to(h.dtype);return (h,*o[1:]) if isinstance(o,tuple) else h
                handle=mod.model.layers[14].register_forward_hook(hook)
            try:
                with torch.inference_mode():
                    o=mod(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False,logits_to_keep=t,return_dict=True);logits=o.logits.float();assert logits.shape[1]==t
                    lp=logits.log_softmax(-1); tt=torch.tensor(target,device='cuda'); score=lp[:,torch.arange(t,device='cuda'),tt].sum(1); first=logits[:,0]; own=first[:,target[0]].clone();first[:,target[0]]=-torch.inf; margin=own-first.max(1).values; result=torch.stack([score,margin],1).cpu().numpy();assert np.isfinite(result).all()
                assert not coords or fired[0];return result
            finally:
                if handle:handle.remove()
        pending.sort(key=lambda r:len(recs[r[1]]['prompt_ids']))
        # Mixed prompts and strengths, including no-op. Numeric tolerance in log-probability units.
        probes=[jobs[i] for i in np.linspace(0,len(jobs)-1,12,dtype=int)]; ref=np.concatenate([forward([r]) for r in probes]); mixed=forward(probes); err=np.abs(ref-mixed); passed=bool((err[:,0]<=.15).all() and (err[:,1]<=.25).all());parity.append(dict(n=len(probes),max_logp_error=float(err[:,0].max()),max_margin_error=float(err[:,1].max()),passed=passed));print('LIKELIHOOD PARITY',parity,flush=True)
        ctl=A.PilotBatch(initial=4,maximum=min(512,maximum));i=0;start=time.monotonic()
        while i<len(pending):
            batch=pending[i:i+(ctl.cap if passed else 1)]
            try: vals=forward(batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch)==1:raise
                gc.collect();torch.cuda.empty_cache();ctl.oom(len(batch));continue
            rows=[(r[4],v.tolist()) for r,v in zip(batch,vals)];db.executemany('insert or replace into scores values (?,?)',[(k,json.dumps(v)) for k,v in rows]);db.commit();done.update(rows);i+=len(batch);ctl.success(len(batch));D.progress('LIKELIHOOD',i,len(pending),start,0,f'batch={len(batch)} cap={ctl.cap}')
        del mod;gc.collect();torch.cuda.empty_cache();D.atomic_json(out/'Likelihood_Parity.json',dict(checks=parity,selected='mixed' if passed else 'singleton'))
    db.close(); rows=[dict(heldout=h,id=i,action_id=j,strength=S[j],logp=done[k][0],margin=done[k][1]) for h,i,j,d,k in jobs]; frame=pd.DataFrame(rows);D.atomic_csv(out/'Likelihood.csv',frame);result={}
    for key,g in frame.groupby(['heldout','id']):
        a=g.sort_values('action_id')[['logp','margin']].to_numpy();assert a.shape==(len(S),2);result[key]=np.r_[a.ravel(),(a[1:]-a[0]).ravel()]
    return result
