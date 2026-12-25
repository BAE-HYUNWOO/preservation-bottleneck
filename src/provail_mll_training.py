"""Frozen source-train action acquisition only. No generation or predictor fitting."""
from pathlib import Path
import gc, json, time, fcntl, zipfile
import numpy as np
import pandas as pd
from . import provail_pilot_design as D
from .provail_common import MODELS, load_rows, digest
from .provail_scope_core import scopes
from .provail_scope_gpu import ScopeGPU
from .provail_layer_fast import acquire
from .provail_pregen_val_acquisition import load_model_inputs, bank
from .provail_outcome_screening import validate_inputs
from . import provail_detector as detector, provail_detector_joint as joint
LAYERS={'qwen':{'squad2':(18,18,28),'repliqa':(18,18,18),'nq':(18,18,28),'musique':(28,18,28)},'llama':{h:(14,14,14) for h in D.DOMAINS}}
METHODS=(*D.METHODS,'Unified w/o det.')
def configs():
    rows=[]
    for m, folds in LAYERS.items():
        for h,(a,b,c) in folds.items():
            sm=D.scope_map(m,h);sm[METHODS[-1]]=sm['Independent']
            for method,l in zip(METHODS,(a,b,c,a,a)):
                rows.append(dict(model=m,heldout=h,method=method,layer=l,scope=sm[method]))
    return pd.DataFrame(rows)

def sample_llama(q, md0):
    q=q.copy()
    q['answerable']=q.id.map(md0.set_index('id').answerable)
    assert q.answerable.notna().all()
    chosen=[]
    for a in (False,True):
        sub=q[q.answerable.eq(a)]
        groups=list(sub.groupby('benchmark',sort=True))
        sizes=np.array([len(g) for _,g in groups]); raw=225*sizes/sizes.sum()
        alloc=np.floor(raw).astype(int)
        for j in np.argsort(-(raw-alloc),kind='stable')[:225-alloc.sum()]:alloc[j]+=1
        for (_,g),n in zip(groups,alloc):
            chosen.extend(g.sort_values('id').sample(n=int(n),random_state=42).id.tolist())
    result=q[q.id.isin(chosen)].drop(columns='answerable')
    assert len(result)==450
    return result

def run(root,maximum=1024):
    import torch,h5py,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from threadpoolctl import threadpool_limits
    root=Path(root);out=root/'results/mll_training_acquisition_v1';out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3' and 1<=maximum<=1024
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=configs();md0=pd.DataFrame(load_rows(root));plans,_=joint.partitions(md0)
        det=root/'results/detector_v4_joint';sel=pd.read_csv(det/'Frozen_Selections.csv');inputs={};allrows=[];allkeys={};alledits={};hashes={}
        for m,(name,nl,dim,k) in MODELS.items():
            md,recs,hp,stamp,bm=validate_inputs(root,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1',m)
            _,_,lookup=load_model_inputs(root,m);inputs[m]=(recs,hp,bm['signature'])
            proj=np.random.default_rng(2026).normal(size=(dim,16)).astype(np.float32)/np.sqrt(dim)
            with h5py.File(hp,'r') as f:
                for h,parts in plans.items():
                    q=md0.iloc[parts['Train']][['id','benchmark','group_id','split']].copy();assert q.split.eq('Train').all() and q.benchmark.ne(h).all()
                    if m=='llama':q=sample_llama(q,md0)
                    r=sel[(sel.model==m)&(sel.outer_target==h)].iloc[0];pp=det/'Frozen_Probes'/m/f'{h}.npz';assert D.filehash(pp)==r.probe_sha256;hashes[str(pp.relative_to(root))]=r.probe_sha256
                    probe=detector.load_probe(pp);ix=np.array([lookup[i] for i in q.id]);order=np.argsort(ix)
                    def hidden(l):return np.asarray(f['hidden_states'][ix[order],int(l)],np.float32)[np.argsort(order)]
                    with threadpool_limits(limits=1):score=detector.predict(probe,hidden(r.layer))
                    q=q.assign(model=m,heldout=h,score=score,threshold=probe['threshold'],alert=score>=probe['threshold'],probe_sha256=r.probe_sha256)
                    for (l,scope),g in cfg[(cfg.model==m)&(cfg.heldout==h)].groupby(['layer','scope']):
                        bp=root/'results/intervention_pilot_gen_v2/banks'/m/f'L{l:02d}_{h}.npz';hashes[str(bp.relative_to(root))]=D.filehash(bp);v,n=bank(root,m,h,l)
                        assert v.shape==(8,k+3,dim) and n.shape==(k+3,) and np.isfinite(v).all() and np.isfinite(n).all()
                        pos=scopes(k)[scope];idx=[p+k+3 for p in pos];z=hidden(l)[:,idx];zn=np.linalg.norm(z,axis=-1);u=z/(zn[:,:,None]+1e-6);pr=(u@proj).mean(1)
                        keys=allkeys.setdefault((m,int(l)),{});edits=alledits.setdefault((m,int(l)),{});ms=g.method.tolist()
                        eligible=[ '|'.join(s for s in ms if (s!='Gated' or a) and (s!='HA+' or not a)) for a in q.alert ]
                        keep=np.array([bool(s) for s in eligible]);region=next(j for j,rg in enumerate(D.REGIONS[m]) if l in rg)
                        for direction in D.DIRS:
                            vec=v[int(direction[1:])-1];dot=(u*vec[idx]).sum(-1)
                            for sign in (-1,1):
                                for strength in D.STRENGTHS:
                                    d=D.delta(vec,n,idx,sign,strength);ek=[D.edit_key(m,l,rid,pos,d) for rid in q.id];
                                    for rid,key,ok in zip(q.id,ek,keep):
                                        if ok:keys[key]=rid;edits[key]=(pos,d)
                                    frame=q.assign(layer=l,scope=scope,region=region,direction=direction,sign=sign,strength=strength,methods=eligible,edit_key=ek,f_dot_mean=dot.mean(1),f_dot_min=dot.min(1),f_dot_max=dot.max(1),f_norm=zn.mean(1),f_qlen=len(pos),f_edit_norm=float(np.linalg.norm(d)),f_prompt_len=[len(recs[i]['prompt_ids']) for i in q.id])
                                    for j in range(16):frame[f'f_proj{j:02d}']=pr[:,j]
                                    allrows.append(frame.loc[keep].copy())
        plan=pd.concat(allrows,ignore_index=True);assert not plan.duplicated(['model','heldout','id','layer','scope','direction','sign','strength']).any()
        counts=plan.assign(method=plan.methods.str.split('|')).explode('method').groupby(['model','heldout','id','method']).size();assert counts.eq(24).all()
        manifest=dict(version='mll-training-v1-llama450',dataset=digest(load_rows(root)),config=cfg.to_dict('records'),hashes=hashes,baseline={m:x[2] for m,x in inputs.items()},code={p:D.filehash(Path(__file__).with_name(p)) for p in ['provail_mll_training.py','provail_layer_fast.py','provail_scope_gpu.py','provail_pilot_design.py']},plan_hash=D.sha(plan.edit_key.tolist()),maximum=maximum)
        mp=out/'Manifest.json'
        if mp.exists():
            old=json.loads(mp.read_text())
            if old!=manifest:
                assert old['version']=='mll-training-v1','Unexpected manifest version'
                for key in ('dataset','config','hashes','baseline','maximum'):
                    assert old[key]==manifest[key],f'Migration mismatch: {key}'
                for key in ('provail_layer_fast.py','provail_scope_gpu.py','provail_pilot_design.py'):
                    assert old['code'][key]==manifest['code'][key],f'Changed dependency: {key}'
                for l in (18,28):
                    p=out/f'qwen_L{l:02d}.parquet';mark=out/f'qwen_L{l:02d}.done.json'
                    if mark.exists():
                        assert D.filehash(p)==json.loads(mark.read_text())['sha256']
                        expected=plan[(plan.model=='qwen')&(plan.layer==l)].edit_key
                        actual=pd.read_parquet(p,columns=['edit_key']).edit_key
                        assert sorted(expected)==sorted(actual),'Qwen plan changed'
                backup=out/'Manifest.full_train.backup.json'
                if not backup.exists():D.atomic_json(backup,old)
                for p in (out/'llama_L14.done.json',out/'llama_L14.parquet'):
                    if p.exists():p.replace(p.with_name(p.name+'.full_train.bak'))
                print('MIGRATION: Qwen preserved; Llama 450/fold; matching journals reused',flush=True)
        D.atomic_json(mp,manifest);D.atomic_csv(out/'Frozen_Configuration.csv',cfg)
        summary=plan.groupby(['model','heldout','layer','scope']).size().rename('rows').reset_index();D.atomic_csv(out/'Plan_Summary.csv',summary)
        total=sum(map(len,allkeys.values()));print(f'PLAN rows={len(plan):,} unique GPU actions={total:,} | estimated at 30–70/s: {total/70/60:.1f}–{total/30/60:.1f} min',flush=True)
        print(summary.to_string(index=False),flush=True)
        for m,(name,nl,dim,k) in MODELS.items():
            recs,hp,_=inputs[m];layers=sorted(l for mm,l in allkeys if mm==m);pending=[l for l in layers if not (out/f'{m}_L{l:02d}.done.json').exists()]
            if not pending:continue
            path=Path('/root/rlads_models')/name;tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.pad_token=tok.pad_token or tok.eos_token
            mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False)
            for l in pending:
                e=ScopeGPU(mod,tok,l);keys=allkeys[m,l];edits=alledits[m,l];base,values,modes=acquire(e,recs,keys,edits,out,m,l,maximum)
                a=plan[(plan.model==m)&(plan.layer==l)].copy();a['base_mll']=a.id.map(base);a['steered_mll']=a.edit_key.map(values);a['delta_mll']=a.steered_mll-a.base_mll;a['mll_mode']=a.id.map(modes);assert np.isfinite(a.delta_mll).all()
                dest=out/f'{m}_L{l:02d}.parquet';tmp=dest.with_suffix('.tmp');a.to_parquet(tmp,index=False);tmp.replace(dest);D.atomic_json(out/f'{m}_L{l:02d}.done.json',dict(sha256=D.filehash(dest),rows=len(a)));del e,a;gc.collect();torch.cuda.empty_cache()
            del mod;gc.collect();torch.cuda.empty_cache()
        frames=[]
        for m,l in allkeys:
            p=out/f'{m}_L{l:02d}.parquet';mark=json.loads((out/f'{m}_L{l:02d}.done.json').read_text());assert D.filehash(p)==mark['sha256'];frames.append(pd.read_parquet(p))
        data=pd.concat(frames,ignore_index=True);assert len(data)==len(plan);data.to_parquet(out/'Training_Actions.parquet',index=False)
        noop=data.assign(method=data.methods.str.split('|')).explode('method').drop_duplicates(['model','heldout','id','method'])[['model','heldout','id','method','layer','scope','base_mll']].assign(action='NOOP',delta_mll=0.0);noop.to_parquet(out/'NOOP.parquet',index=False)
        report=data.groupby(['model','heldout','layer','scope','mll_mode']).delta_mll.agg(['size','mean','min','max']).reset_index();D.atomic_csv(out/'Acquisition_Summary.csv',report)
        dest=root.parent/'ProVAIL_19_MLL_Training_Results.zip'
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for n in ['Training_Actions.parquet','NOOP.parquet','Manifest.json','Frozen_Configuration.csv','Plan_Summary.csv','Acquisition_Summary.csv']:z.write(out/n,n)
        print('COMPLETE',dest,flush=True)
