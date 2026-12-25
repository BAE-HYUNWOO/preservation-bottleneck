import gc,json,time,fcntl
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from .provail_pregen_val_acquisition import load_model_inputs,choose,edit,METHODS,D,F,MODELS,load_rows,digest
from .provail_pregen_cache import CacheEngine
def run(root,maximum=512):
    import torch,transformers,sklearn
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root=Path(root);out=root/'results/pregen_final_test_v1/acquisition';out.mkdir(parents=True,exist_ok=True);fp=root/'results/pregen_final_predictor_v1';det=root/'results/detector_v4_joint'
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3' and 4<=maximum<=512
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=json.loads((fp/'Manifest.json').read_text());complete=json.loads((fp/'Complete.json').read_text());assert complete['manifest_sha256']==D.filehash(fp/'Manifest.json') and complete['n_models']==16
        assert manifest['sklearn']==sklearn.__version__ and digest(load_rows(root))==manifest['logical_dataset_sha256']
        for path,h in manifest['bank_probe_hashes'].items():assert D.filehash(root/path)==h,path
        for path,h in manifest['source_hashes'].items():assert D.filehash(root/'src'/path)==h,path
        summary=pd.read_csv(fp/'Training_Summary.csv');assert len(summary)==16
        for r in summary.itertuples():assert D.filehash(fp/f'{r.model}_{r.heldout}_{int(r.conditioned)}.joblib')==r.sha256
        predpath=det/'Frozen_Test_Predictions.csv'
        test=pd.read_csv(predpath).rename(columns={'outer_target':'heldout'})
        test=test[['model','heldout','id','protocol','benchmark','score','threshold','alert']]
        assert len(test)==6400 and not test.duplicated(['model','heldout','id']).any()
        frozenpath=root/'results/pregen_validation_v1/Frozen_Parameters.csv'
        frozen=pd.read_csv(frozenpath);assert len(frozen)==40 and not frozen.duplicated(['model','heldout','method']).any()
        stamp=dict(version='pregen-final-test-v1',predictor=D.filehash(fp/'Manifest.json'),models=D.filehash(fp/'Training_Summary.csv'),detector=D.filehash(predpath),frozen=D.filehash(frozenpath),code=D.filehash(Path(__file__)),engine=D.filehash(Path(__file__).with_name('provail_pregen_cache.py')))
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
                    parts=[]
                    for lam,g in frozen[(frozen.model==m)&(frozen.heldout==h)].groupby('lambda_harm'):
                        z=choose(root,out,m,h,test[(test.model==m)&(test.heldout==h)],hp,recs,lookup,bundles,lam)
                        for f in g.itertuples():
                            q=z[z.method==f.method].copy();q['lambda_harm']=lam;q['tau']=f.tau
                            stop=~(q.method.eq('HA+') & q.alert) & (q.predicted_utility<=f.tau)
                            q.loc[stop,'action']='NOOP';q.loc[stop,'edit_key']='';parts.append(q)
                    plan=pd.concat(parts,ignore_index=True);D.atomic_csv(p,plan);D.atomic_json(marker,dict(sha256=D.filehash(p)))
                allplans.append(plan)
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
                mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);engine=CacheEngine(mod,tok)
                pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));engine=CacheEngine(mod,tok);parity=[]
                for j in sorted(set([0,len(pending)//4,len(pending)//2,3*len(pending)//4,len(pending)-1])):
                    r=pending[j];_,v=engine.execute(recs[r['id']],int(r['layer']),edit(root,m,r),check=True);parity.append(v)
                fast=all(v['passed'] for v in parity);D.atomic_json(out/f'{m}_Parity.json',dict(checks=parity,partial=fast));print(m,'partial parity',parity,flush=True)
                for r in pending:
                    v,_=engine.execute(recs[r['id']],int(r['layer']),edit(root,m,r),force_full=not fast)
                    db.commit([(r['edit_key'],v)],[]);done[r['edit_key']]=v
                    D.progress('FINAL GENERATION',len(done),len(unique),start,initial,f"{m} batch=1 mode={v['gen_mode']} VRAM={torch.cuda.memory_allocated()/2**30:.2f}GiB")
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
