from pathlib import Path
import gc,json,time,fcntl
import numpy as np
import pandas as pd
import joblib,h5py
from . import provail_pilot_design as D, provail_pregen_predictors as P
from .provail_common import MODELS,load_rows,digest
from .provail_scope_core import scopes
from .provail_pilot_acquisition import PilotBatch
from .provail_pilot_gpu import Engine
from .provail_acquisition import logical_flops
from .provail_shared18_pregen_val_acquisition import load_model_inputs,bank,edit,heterogeneous,validation_inputs
from .provail_shared18_mll_training import configs,METHODS,MODELS

def choose(root,m,h,q,hp,recs,lookup,models,cfg):
    q=q.sort_values('id').reset_index(drop=True)
    _,nl,dim,k=MODELS[m]; proj=np.random.default_rng(2026).normal(size=(dim,16)).astype(np.float32)/np.sqrt(dim)
    ix=np.array([lookup[i] for i in q.id]); order=np.argsort(ix); frames=[]
    with h5py.File(hp,'r') as f:
        for (l,scope),g in cfg.groupby(['layer','scope']):
            l=int(l);v,n=bank(root,m,h,l);pos=scopes(k)[scope];idx=[p+k+3 for p in pos]
            z=np.asarray(f['hidden_states'][ix[order],l],np.float32)[np.argsort(order)][:,idx];zn=np.linalg.norm(z,axis=-1);u=z/(zn[:,:,None]+1e-6);pr=(u@proj).mean(1)
            region=next(j for j,rg in enumerate(D.REGIONS[m]) if l in rg)
            candidates=[]
            for direction in D.DIRS:
                vec=v[int(direction[1:])-1];dot=(u*vec[idx]).sum(-1)
                for sign in (-1,1):
                    for strength in D.STRENGTHS:
                        d=D.delta(vec,n,idx,sign,strength)
                        a=q.assign(layer=l,scope=scope,region=region,direction=direction,sign=sign,strength=strength,edit_key=[D.edit_key(m,l,i,pos,d) for i in q.id],f_dot_mean=dot.mean(1),f_dot_min=dot.min(1),f_dot_max=dot.max(1),f_norm=zn.mean(1),f_qlen=len(pos),f_edit_norm=float(np.linalg.norm(d)),f_prompt_len=[len(recs[i]['prompt_ids']) for i in q.id])
                        for j in range(16):a[f'f_proj{j:02d}']=pr[:,j]
                        candidates.append(a)
            b=pd.concat(candidates,ignore_index=True);assert b.groupby('id').size().eq(24).all()
            for method in g.method:
                c=method not in ('Independent','Unified w/o det.')
                b['predicted_utility']=models[c].predict(P.matrix(b,c))
                a=b.sort_values(['id','predicted_utility','edit_key'],ascending=[True,False,True]).drop_duplicates('id').copy();a['method']=method
                eligible=np.ones(len(a),bool)
                if method=='Gated':eligible=a.alert.to_numpy(bool)
                if method=='HA+':eligible=~a.alert.to_numpy(bool)
                a['action']=np.where(eligible & a.predicted_utility.gt(0),'Steering','NOOP')
                if method=='HA+':a.loc[a.alert,'action']='HA'
                a.loc[a.action.ne('Steering'),'edit_key']=''
                frames.append(a[['model','heldout','id','protocol','benchmark','method','score','threshold','alert','action','predicted_utility','edit_key','layer','scope','direction','sign','strength']])
    return pd.concat(frames,ignore_index=True)

def run(root,maximum=512):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root=Path(root);out=root/'results/shared18_mll_final_test_v1/acquisition';out.mkdir(parents=True,exist_ok=True);src=root/'results/shared18_mll_training_acquisition_v1';det=root/'results/detector_shared_v1'
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3'
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=json.loads((src/'Manifest.json').read_text());assert digest(load_rows(root))==manifest['dataset']
        for p,h in manifest['hashes'].items():assert D.filehash(root/p)==h,p
        cfg=pd.read_csv(src/'Frozen_Configuration.csv');pd.testing.assert_frame_equal(cfg,configs(),check_dtype=False)
        from .provail_shared18_unified_calibration import policy, thresholds
        taus=thresholds(root)
        from . import provail_detector_joint as joint
        ds=pd.DataFrame(load_rows(root)); parts,_=joint.partitions(ds)
        predpath=det/'Frozen_Test_Predictions.csv'
        test=pd.read_csv(predpath).rename(columns={'outer_target':'heldout'})[['model','heldout','id','protocol','benchmark','score','threshold','alert']]
        test=test[test.model.isin(MODELS)].copy();test['protocol']=test.protocol.str.upper().replace({'IID_TEST':'IID','OOD_TEST':'OOD'})
        assert len(test)==6400 and not test.duplicated(['model','heldout','id']).any()
        assert test.alert.eq(test.score>=test.threshold).all()
        for (m,h),g in test.groupby(['model','heldout']):
            iid=set(ds.loc[ds.split.eq('Test') & ds.benchmark.ne(h),'id']);ood=set(ds.loc[ds.benchmark.eq(h),'id'])
            assert set(g.loc[g.protocol.str.upper().eq('IID'),'id'])==iid
            assert set(g.loc[g.protocol.str.upper().eq('OOD'),'id'])==ood
        D.atomic_csv(out/'Test_Inputs.csv',test)
        fp=root/'results/shared18_mll_threshold_v1/acquisition'; cp=root/'results/shared18_unified_calibration_v1'
        cf=pd.read_csv(cp/'Frozen_Unified_Configuration.csv');assert len(cf)==16
        files=[predpath,src/'Frozen_Configuration.csv',fp/'Manifest.json',cp/'Frozen_Unified_Configuration.csv',Path(__file__),Path(P.__file__)] + sorted(fp.glob('*.joblib'))+sorted(cp.glob('*.joblib'))
        assert len(list(fp.glob('*.joblib')))==len(list(cp.glob('*.joblib')))==16
        stamp=dict(version='mll-final-test-v1',hashes={str(x):D.filehash(x) for x in files},maximum=maximum)
        mp=out/'Manifest.json'
        if mp.exists():assert json.loads(mp.read_text())==stamp
        D.atomic_json(mp,stamp);allplans=[];inputs={}
        for m in MODELS:
            hp,recs,lookup=load_model_inputs(root,m);inputs[m]=(hp,recs,lookup)
            for h in D.DOMAINS:
                models={c:joblib.load(fp/f'{m}_{h}_{int(c)}.joblib') for c in (False,True)}
                plan=choose(root,m,h,test[(test.model==m)&(test.heldout==h)],hp,recs,lookup,models,cfg[(cfg.model==m)&(cfg.heldout==h)])
                plan['prompt_tokens']=[len(recs[i]['prompt_ids']) for i in plan.id]
                for method,g in plan.groupby('method'):
                    if method.startswith('Unified'):
                        c=method=='Unified';b=joblib.load(cp/f'{m}_{h}_{int(c)}.joblib');assert b['conditioned']==c and b['tau']==taus[m,method]
                        choice,ha,st=policy(g,b);plan.loc[g.index,'action']=np.array(['NOOP','HA','Steering'])[choice]
                        plan.loc[g.index,'ha_utility']=ha;plan.loc[g.index,'steer_utility']=st
                    else:
                        tau=taus[m,method]
                        plan.loc[g.index[g.action.eq('Steering') & g.predicted_utility.le(tau)],'action']='NOOP'
                plan.loc[plan.action.ne('Steering'),'edit_key']=''
                allplans.append(plan.drop(columns=['prompt_tokens','ha_utility','steer_utility'],errors='ignore'))
        plan=pd.concat(allplans,ignore_index=True);assert len(plan)==32000 and not plan.duplicated(['model','heldout','id','method']).any();D.atomic_csv(out/'Policy_Plan.csv',plan)
        unique=plan[plan.action=='Steering'].drop_duplicates('edit_key');print(plan.groupby(['model','method','action']).size().to_string(),flush=True);print(f'Unique generations: {len(unique)} | estimate at 1–3.3/s: {len(unique)/3.3/60:.1f}–{len(unique)/60:.1f} min',flush=True)
        db=D.DB(out/'generation.sqlite',D.sha(stamp));done=db.read('edits');assert set(done)<=set(unique.edit_key);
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
