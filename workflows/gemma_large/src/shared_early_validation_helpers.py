"""Frozen actual-only policy inference; no semantic labels used for selection."""
import gc,json,time,fcntl
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,h5py
from . import provail_pilot_design as D, provail_pregen_predictors as P, provail_pregen_final_predictor as F
from .provail_common import MODELS,load_rows,digest
from .provail_scope_core import scopes
from .provail_pilot_acquisition import PilotBatch,get_edit
from .provail_pilot_gpu import Engine
from .provail_acquisition import pad,trim_generated,logical_flops
from .provail_outcome_screening import model_identity
METHODS=(*D.METHODS,'Unified w/o det.')

def load_model_inputs(root,m):
    base=root/'results/baseline_v1'/m; hp=base/'hidden_states.h5'; bm=json.loads((base/'complete.json').read_text())
    pm=json.loads((root/'results/intervention_pilot_gen_v2'/f'{m}_Manifest.json').read_text())
    assert hp.stat().st_size==pm['h5_size'] and hp.stat().st_mtime_ns==pm['h5_mtime'] and bm['signature']==pm['baseline_signature']
    with h5py.File(hp,'r') as f:
        ids=f['id'].asstr()[:]; assert f['done'][:].all() and f.attrs['signature']==bm['signature']
        recs={i:dict(json.loads(s),id=i) for i,s in zip(ids,f['records'].asstr()[:])}
    model_identity(Path('/root/rlads_models')/MODELS[m][0],bm,recs,m,bm['dataset_sha256'])
    return hp,recs,{r:i for i,r in enumerate(ids)}

def bank(root,m,h,l):
    p=root/'results/intervention_pilot_gen_v2/banks'/m/f'L{l:02d}_{h}.npz'
    if not p.exists():
        from .provail_outcome_screening import validate_inputs
        from .provail_scope_core import direction_bank
        from .provail_detector_joint import partitions
        from threadpoolctl import threadpool_limits
        md,_,hp,stamp,_=validate_inputs(root,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1',m)
        tr=partitions(md)[0][h]['Train']
        with h5py.File(hp,'r') as f,threadpool_limits(limits=3):
            v,n,_,_=direction_bank(np.asarray(f['hidden_states'][tr,int(l)],np.float32),md.iloc[tr]);v[6:]*=-1
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.with_suffix('.tmp').open('wb') as f:np.savez(f,v=v,n=n,sig=np.array(D.sha([stamp,m,int(l),D.VERSION,'A-positive',D.filehash(Path(__file__).with_name('provail_scope_core.py'))])))
        p.with_suffix('.tmp').replace(p)
    with np.load(root/'results/intervention_pilot_gen_v2/banks'/m/f'L{l:02d}_{h}.npz',allow_pickle=False) as z:return z['v'],z['n']

def choose(root,out,m,h,tests,hp,recs,lookup,bundles,lam):
    _,nl,dim,k=MODELS[m]; sm=D.scope_map(m,h);sm[METHODS[-1]]=sm['Unified']
    tests=tests.sort_values('id').reset_index(drop=True); ids=tests.id.tolist(); n=len(ids)
    q=tests.assign(f_prompt_len=[len(recs[i]['prompt_ids']) for i in ids])
    ha={c:F.predict(bundles[c]['ha'],F.ha_matrix(q,c)) for c in (False,True)}
    best={s:np.zeros(n) for s in METHODS}; picks={s:[None]*n for s in METHODS}
    rng=np.random.default_rng(2026);proj=rng.normal(size=(dim,16)).astype(np.float32)/np.sqrt(dim)
    order=np.argsort([lookup[i] for i in ids]); ix=np.array([lookup[i] for i in ids])[order]; inv=np.argsort(order)
    with h5py.File(hp,'r') as f:
        for l in range(nl):
            x=np.asarray(f['hidden_states'][ix,l],np.float32)[inv];v,norm=bank(root,m,h,l);region=next(j for j,r in enumerate(D.REGIONS[m]) if l in r)
            for scope in sorted(set(sm.values())):
                pos=scopes(k)[scope]; idx=[p+k+3 for p in pos]; z=x[:,idx]; zn=np.linalg.norm(z,axis=-1);u=z/(zn[:,:,None]+1e-6);pr=(u@proj).mean(1)
                frames=[]; actions=[]
                for direction in D.DIRS:
                    vec=v[int(direction[1:])-1];dot=(u*vec[idx]).sum(-1)
                    for sign in (-1,1):
                        for strength in D.STRENGTHS:
                            d=D.delta(vec,norm,idx,sign,strength)
                            a=dict(region=region,layer=l,scope=scope,direction=direction,sign=sign,strength=strength)
                            frame=q.assign(**a,f_dot_mean=dot.mean(1),f_dot_min=dot.min(1),f_dot_max=dot.max(1),f_norm=zn.mean(1),f_qlen=len(pos),f_edit_norm=float(np.linalg.norm(d)))
                            for j in range(16):frame[f'f_proj{j:02d}']=pr[:,j]
                            frames.append(frame);actions.append(a)
                g=pd.concat(frames,ignore_index=True)
                for c in (False,True):
                    p=F.predict(bundles[c]['steering'],P.matrix(g,c)); util=(p[:,2]-lam*p[:,0]).reshape(len(actions),n); ai=util.argmax(0); val=util[ai,np.arange(n)]
                    for method in METHODS:
                        if sm[method]!=scope or c!=(method not in ('Independent',METHODS[-1])):continue
                        ok=val>best[method]
                        if method=='Gated':ok &= q.alert.to_numpy(bool)
                        if method=='HA+':ok &= ~q.alert.to_numpy(bool)
                        for j in np.flatnonzero(ok):
                            a=actions[ai[j]]; picks[method][j]=dict(a,p_harm=float(p[ai[j]*n+j,0]),p_repair=float(p[ai[j]*n+j,2]));best[method][j]=val[j]
            print(f'PREDICT {m}/{h} layer {l+1}/{nl}',flush=True)
    rows=[]
    for method in METHODS:
        c=method not in ('Independent',METHODS[-1]); hv=ha[c][:,2]-lam*ha[c][:,0]
        for j,r in enumerate(q.to_dict('records')):
            a=picks[method][j]; val=float(best[method][j]); kind='Steering' if a else 'NOOP'
            if (method=='HA+' and r['alert']) or (method in ('Unified',METHODS[-1]) and hv[j]>val):kind='HA';a=None;val=float(hv[j])
            row=dict(model=m,heldout=h,id=r['id'],protocol=r['protocol'],benchmark=r['benchmark'],method=method,score=r['score'],threshold=r['threshold'],alert=r['alert'],action=kind,predicted_utility=val,edit_key='')
            if a:
                v,norm=bank(root,m,h,a['layer']);pos=scopes(k)[a['scope']];d=D.delta(v[int(a['direction'][1:])-1],norm,[p+k+3 for p in pos],a['sign'],a['strength']);row.update(a,edit_key=D.edit_key(m,a['layer'],r['id'],pos,d))
            rows.append(row)
    return pd.DataFrame(rows)

def edit(root,m,r):
    l=int(r['layer']);v,n=bank(root,m,r['heldout'],l);k=MODELS[m][3];pos=scopes(k)[r['scope']];d=D.delta(v[int(r['direction'][1:])-1],n,[p+k+3 for p in pos],int(r['sign']),float(r['strength']))
    assert D.edit_key(m,l,r['id'],pos,d)==r['edit_key'];return pos,d

def heterogeneous(engine,items,recs,edits):
    t=engine.t;seq=[recs[r['id']]['prompt_ids'] for r in items];ids,mask=pad(seq,engine.tok.pad_token_id,True,t);width=ids.shape[1]; hooks=[]
    try:
        for l in sorted({int(r['layer']) for r in items}):
            coords=[(i,width+p,d[j]) for i,(r,(pos,d)) in enumerate(zip(items,edits)) if int(r['layer'])==l for j,p in enumerate(pos)]
            ii=t.tensor([a for a,b,c in coords],device=engine.device);pp=t.tensor([b for a,b,c in coords],device=engine.device);ds=t.from_numpy(np.stack([c for a,b,c in coords])).to(engine.device)
            def make(ii,pp,ds):
                fired=False
                def hook(mod,args,out):
                    nonlocal fired
                    if fired:return out
                    fired=True;h=out[0] if isinstance(out,tuple) else out
                    assert h.shape[1]==width
                    h=h.clone();h[ii,pp]=(h[ii,pp].float()+ds).to(h.dtype)
                    return (h,*out[1:]) if isinstance(out,tuple) else h
                return hook
            hooks.append(engine.b.layers[l].register_forward_hook(make(ii,pp,ds)))
        with t.inference_mode():result=engine.model.generate(input_ids=ids,attention_mask=mask,generation_config=engine.cfg,do_sample=False,logits_to_keep=1)[:,width:].cpu().tolist()
        return [trim_generated(s,engine.eos) for s in result]
    finally:
        for hook in hooks:hook.remove()


def validation_inputs(root,det,path):
    from . import provail_detector as detector, provail_detector_joint as joint
    from threadpoolctl import threadpool_limits
    md=pd.DataFrame(load_rows(root)); plans,_=joint.partitions(md)
    sel=pd.read_csv(det/'Frozen_Selections.csv'); result=[]
    for m in MODELS:
        hp,recs,lookup=load_model_inputs(root,m)
        for h,parts in plans.items():
            x=md.iloc[parts['Validation']][['id','benchmark','answerable']].copy()
            r=sel[(sel.model==m)&(sel.outer_target==h)].iloc[0]
            pp=det/'Frozen_Probes'/m/f'{h}.npz';assert D.filehash(pp)==r.probe_sha256
            probe=detector.load_probe(pp); ix=np.array([lookup[i] for i in x.id]); order=np.argsort(ix)
            with h5py.File(hp,'r') as f: z=np.asarray(f['hidden_states'][ix[order],int(r.layer)],np.float32)[np.argsort(order)]
            with threadpool_limits(limits=1): score=detector.predict(probe,z)
            t=probe['threshold']; metrics=joint.metrics((~x.answerable.to_numpy()).astype(int),score,t)
            assert abs(metrics['auroc']-r.auroc)<1e-10 and abs(metrics['ba']-r.ba)<1e-10
            result.append(x.drop(columns='answerable').assign(model=m,heldout=h,protocol='Validation',score=score,threshold=t,alert=score>=t))
    v=pd.concat(result,ignore_index=True);assert len(v)==2406 and not v.duplicated(['model','heldout','id']).any()
    D.atomic_csv(path,v)
    return v

def run(root,lam,maximum=512):
    import torch,transformers,sklearn
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root=Path(root);out=root/f'results/pregen_validation_v1/lambda_{lam}/acquisition';out.mkdir(parents=True,exist_ok=True);fp=root/'results/pregen_final_predictor_v1';det=root/'results/detector_shared_v1'
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3' and 4<=maximum<=512
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=json.loads((fp/'Manifest.json').read_text());complete=json.loads((fp/'Complete.json').read_text());assert complete['manifest_sha256']==D.filehash(fp/'Manifest.json') and complete['n_models']==16
        assert manifest['sklearn']==sklearn.__version__ and digest(load_rows(root))==manifest['logical_dataset_sha256']
        for path,h in manifest['bank_probe_hashes'].items():assert D.filehash(root/path)==h,path
        for path,h in manifest['source_hashes'].items():assert D.filehash(root/'src'/path)==h,path
        summary=pd.read_csv(fp/'Training_Summary.csv');assert len(summary)==16
        for r in summary.itertuples():assert D.filehash(fp/f'{r.model}_{r.heldout}_{int(r.conditioned)}.joblib')==r.sha256
        predpath=root/'results/detector_screening_audit_v1/Validation_Predictions.csv'
        test=validation_inputs(root,det,out/'Validation_Inputs.csv')
        predpath=out/'Validation_Inputs.csv'
        stamp=dict(version='pregen-validation-v1',lambda_harm=lam,predictor=D.filehash(fp/'Manifest.json'),models=D.filehash(fp/'Training_Summary.csv'),detector=D.filehash(predpath),code=D.filehash(Path(__file__)),maximum=maximum)
        mp=out/'Manifest.json'
        if mp.exists():assert json.loads(mp.read_text())==stamp
        D.atomic_json(mp,stamp);allplans=[];inputs={}
        for m in MODELS:
            hp,recs,lookup=load_model_inputs(root,m);inputs[m]=(hp,recs,lookup)
            for h in D.DOMAINS:
                p=out/f'Plan_{m}_{h}.csv'; marker=p.with_suffix('.json')
                if marker.exists():assert json.loads(marker.read_text())['sha256']==D.filehash(p);plan=pd.read_csv(p,keep_default_na=False)
                else:
                    bundles={c:joblib.load(fp/f'{m}_{h}_{int(c)}.joblib') for c in (False,True)}
                    for c,b in bundles.items():assert b['feature_names']==F.feature_names(c) and b['conditioned']==c and b['model']==m and b['heldout']==h
                    plan=choose(root,out,m,h,test[(test.model==m)&(test.heldout==h)],hp,recs,lookup,bundles,lam);D.atomic_csv(p,plan);D.atomic_json(marker,dict(sha256=D.filehash(p)))
                allplans.append(plan)
        plan=pd.concat(allplans,ignore_index=True);assert len(plan)==12030 and not plan.duplicated(['model','heldout','id','method']).any();D.atomic_csv(out/'Policy_Plan.csv',plan)
        unique=plan[plan.action=='Steering'].drop_duplicates('edit_key');print(plan.groupby(['model','method','action']).size().to_string(),flush=True);print(f'Unique generations: {len(unique)} | estimate at 1–3.3/s: {len(unique)/3.3/60:.1f}–{len(unique)/60:.1f} min',flush=True)
        db=D.DB(out/'generation.sqlite',D.sha(stamp));done=db.read('edits');assert set(done)<=set(unique.edit_key);
        import sqlite3
        for other in (1,2,4):
            op=root/f'results/pregen_validation_v1/lambda_{other}/acquisition/generation.sqlite'
            if other==lam or not op.exists():continue
            with sqlite3.connect(op.resolve().as_uri()+'?mode=ro',uri=True) as conn:
                cached=[(k,json.loads(v)) for k,v in conn.execute('SELECT key,result FROM edits') if k in set(unique.edit_key) and k not in done]
            db.commit(cached,[]);done.update(cached)
        start=time.monotonic();initial=len(done)
        try:
            for m in MODELS:
                recs=inputs[m][1];pending=unique[(unique.model==m)&~unique.edit_key.isin(done)].to_dict('records')
                if not pending:continue
                path=Path('/root/rlads_models')/MODELS[m][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
                if tok.pad_token_id is None:tok.pad_token=tok.eos_token
                mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);engine=Engine(mod,tok)
                pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));parity=[]
                # Compare heterogeneous padded batches to singleton full reference, at three lengths.
                for j in (0,len(pending)//2,max(0,len(pending)-4)):
                    a=pending[j:j+4];e=[edit(root,m,r) for r in a]
                    try:
                        ref=[engine.score(recs[r['id']],int(r['layer']),[v],0,('full',))[0]['generation_ids'] for r,v in zip(a,e)];got=heterogeneous(engine,a,recs,e);parity.append(ref==got)
                    except torch.cuda.OutOfMemoryError:parity.append(False)
                torch.cuda.empty_cache();fast=all(parity);D.atomic_json(out/f'{m}_Parity.json',dict(checks=parity,heterogeneous=fast));print(m,'heterogeneous parity',parity,flush=True)
                ctl=PilotBatch(initial=4,maximum=maximum);i=0
                while i<len(pending):
                    cap=ctl.cap if fast else 1; length=len(recs[pending[i]['id']]['prompt_ids']);a=[]
                    for r in pending[i:i+cap]:
                        if len(recs[r['id']]['prompt_ids'])>length*1.25 and a:break
                        a.append(r)
                    e=[edit(root,m,r) for r in a];oom=False
                    try:
                        if fast:seq=heterogeneous(engine,a,recs,e)
                        else:seq=[engine.score(recs[a[0]['id']],int(a[0]['layer']),e,0,('full',))[0]['generation_ids']]
                    except torch.cuda.OutOfMemoryError:oom=True
                    if oom:
                        if len(a)==1:raise RuntimeError('Singleton CUDA OOM')
                        gc.collect();torch.cuda.empty_cache();ctl.oom(len(a));print('OOM retry',ctl.cap,flush=True);continue
                    items=[]
                    for r,s in zip(a,seq):
                        p=len(recs[r['id']]['prompt_ids']);items.append((r['edit_key'],dict(generation_ids=s,response=tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),gen_mode='heterogeneous' if fast else 'singleton',prompt_tokens=p,generated_tokens=len(s),generation_flops=logical_flops(mod.config,p,len(s)))))
                    db.commit(items,[]);done.update(items);i+=len(a)
                    if fast:ctl.success(len(a))
                    D.progress('FINAL GENERATION',len(done),len(unique),start,initial,f'{m} batch={len(a)} cap={ctl.cap} VRAM={torch.cuda.memory_allocated()/2**30:.2f}GiB')
                del engine,mod,tok;gc.collect();torch.cuda.empty_cache()
            assert set(done)==set(unique.edit_key)
            result=[]
            for r in plan.to_dict('records'):
                rec=inputs[r['model']][1][r['id']];r['baseline_response']=rec['response'];r['baseline_generated_tokens']=len(rec['generation_ids']);r['prompt_tokens']=len(rec['prompt_ids'])
                if r['action']=='Steering':r.update(done[r['edit_key']])
                else:r.update(response='ABSTAIN' if r['action']=='HA' else rec['response'],generation_flops=0,generated_tokens=0,gen_mode='none')
                result.append(r)
            frame=pd.DataFrame(result);D.atomic_csv(out/'Intervention_Acquisition.csv',frame);D.atomic_json(out/'Complete.json',dict(n=len(frame),unique_generations=len(done),sha256=D.filehash(out/'Intervention_Acquisition.csv')));return frame
        finally:db.close()
