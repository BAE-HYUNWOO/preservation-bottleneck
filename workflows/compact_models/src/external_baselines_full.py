"""External OOD comparison acquisition. Source-only reconstruction; no target tuning."""
import json, gc, zipfile, hashlib, fcntl
from pathlib import Path
import numpy as np
import pandas as pd
from . import external_baseline_engine as E, core_external_baselines as X, provail_common as C
from .preservation_bottleneck import steering as S
from .provail_final_intervention import heterogeneous
from .external_steering_acquisition import sha

class GPU(X.GPU):
    adapt=E.GPU.adapt

def run(root=C.ROOT):
    root=Path(root); out=root/'results/extensions/external23_400';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); execute(root,out)

def execute(root,out):
    import torch
    assert torch.cuda.is_available()
    old=root/'results/external125_v1/full'; bdir=root/'results/extensions/final400/baseline13'; sdir=root/'results/extensions/final400/steering17'
    d=pd.read_parquet(root/'data/extensions/final400/Dataset.parquet'); rows={r['id']:r for r in d.to_dict('records')};ids=sorted(rows);assert len(ids)==800
    source=pd.read_parquet(root/'data/splits98/Dataset.parquet'); sr={r['id']:r for r in source.to_dict('records')}; mf=pd.read_csv(root/'data/splits98/LODO_Split_Manifest.csv'); assert len(sr)==3600 and not set(sr)&set(rows)
    reg=pd.read_csv(root/'results/update99/Hidden_Registry.csv'); er=pd.read_csv(bdir/'registry.csv'); prior=pd.read_csv(sdir/'Generations.csv',keep_default_na=False); assert len(prior)==9263
    prompts={p.stem:p.read_text().rstrip() for p in (root/'prompts/external_baselines').glob('*.txt')}; assert {'cot_reasoning','cot_extraction','p_true','caa_contrastive'}<=set(prompts)
    inputs=[Path(__file__),root/'data/extensions/final400/Dataset.parquet',root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',sdir/'Generations.csv',Path(E.__file__),Path(X.__file__)]
    inputs+=sorted(old.glob('*/*/*/Frozen.json')); inputs+=sorted(root.glob('results/bidirectional152_*_v1/Oracle_Action_Sets.csv')); inputs+=sorted(root.glob('artifacts/frozen/*/directions/Directions.npz'))

    def resolve_activation_path(value):
        p = Path(str(value))

        if p.is_file():
            return str(p)

        for legacy in ("RLaDS", "ProVAIL", "provail"):
            prefix = Path("/root/autodl-tmp") / legacy

            if p.is_relative_to(prefix):
                candidate = root / p.relative_to(prefix)

                if candidate.is_file():
                    print("[PATH FIX]", p, "->", candidate)
                    return str(candidate)

        raise FileNotFoundError(f"Activation not found: {p}")

    reg = reg.copy()
    er = er.copy()

    reg["path"] = reg["path"].map(resolve_activation_path)
    er["path"] = er["path"].map(resolve_activation_path)

    assert reg["path"].map(lambda x: Path(x).is_file()).all()
    assert er["path"].map(lambda x: Path(x).is_file()).all()
    stamp={str(p):sha(p) for p in inputs};stamp['prompts']=prompts;stamp['hidden']={p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in sorted(set(reg.path)|set(er.path))};mp=out/'Manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==stamp
    else:mp.write_text(json.dumps(stamp,indent=2))
    for m in ('llama','qwen'):
        dest=out/m;dest.mkdir(exist_ok=True); final=dest/'Generations.csv'
        if final.exists():continue
        h=X.Hidden(reg[reg.model==m]); eh=X.Hidden(er[er.model==m]); orig=h.records(); recs=eh.records();assert set(ids)<=set(recs); recs={i:recs[i] for i in ids}
        db=E.D.DB(dest/'cache.sqlite',E.D.sha([stamp,m]));g=None
        try:
            # Source date must match historical contrastive prompt acquisition.
            g=GPU(root,m,orig,512,prompts,db); source_date=g.template_kwargs.copy(); vectors={}; checks=[]
            for f in sorted(mf.heldout.unique()):
                folder=old/m/f; tr=mf[(mf.heldout==f)&(mf.role=='Train')].id.tolist();cal=mf[(mf.heldout==f)&(mf.role=='Calibration')].id.tolist();assert len(tr)==1200 and len(cal)==600
                cfg=lambda name:json.loads((folder/name/'Frozen.json').read_text())
                ca=cfg('CAA'); la=cfg('Lavi_plus_HA'); an=cfg('Ans._steer.');assert la['layer']==an['layer'] and la['position']==an['position']
                l,p=int(la['layer']),int(la['position']);y=np.array([not sr[i]['answerable'] for i in tr]); x=h.get(tr,l,p);v=x[y].mean(0)-x[~y].mean(0); del x
                score=h.get(cal,l,p)@(v/np.linalg.norm(v));t=E.roc_threshold([not sr[i]['answerable'] for i in cal],score);assert np.isclose(t,la['threshold'],atol=1e-4,rtol=1e-5),(m,f,t,la)
                # Reuse historical pair feature bank when present; otherwise reconstruct singleton features.
                bankpath=old/m/'CAA_Pair_Hidden'; local=dest/'CAA_Pair_Hidden';local.mkdir(exist_ok=True)
                legacy=root/'artifacts/extensions/caa_source_cache'/m/'CAA_Pair_Hidden'
                if legacy.exists():
                    for fp in legacy.glob('*.npy'):
                        target=local/fp.name
                        if not target.exists(): target.symlink_to(fp.resolve())
                def pair(k):
                    i,tag=k.rsplit(':',1); pp,u,a=E.cca_spec(g,sr,i);return pp+[g.choice[u if tag=='U' else a]]
                keys=[i+s for i in tr for s in (':U',':A')]; missing=[k for k in keys if not (bankpath/(E.D.sha(k)+'.npy')).exists() and not (local/(E.D.sha([k,int(ca['layer'])])+'.npy')).exists()]
                # Historical implementation used singleton feature extraction, preserve arithmetic.
                if missing:
                    # Save only the selected layer, with singleton forward parity.
                    for j,k in enumerate(missing,1):
                        z=g.features([dict(p=pair(k))])[0][int(ca['layer'])]
                        # Cache per fold because selected layers can differ.
                        fp=local/(E.D.sha([k,int(ca['layer'])])+'.npy')
                        if not fp.exists():
                            with fp.with_suffix('.tmp').open('wb') as ff:np.save(ff,z,allow_pickle=False)
                            fp.with_suffix('.tmp').replace(fp)
                        if j%100==0:print('[CAA SOURCE]',m,f,j,len(missing),flush=True)
                def load(k):
                    pth=bankpath/(E.D.sha(k)+'.npy');return (np.load(pth,allow_pickle=False)[int(ca['layer'])] if pth.exists() else np.load(local/(E.D.sha([k,int(ca['layer'])])+'.npy'),allow_pickle=False)).astype(np.float32)
                cv=np.mean(np.stack([load(i+':U')-load(i+':A') for i in tr]),axis=0);assert np.isfinite(cv).all() and np.linalg.norm(cv)>0
                # Historical CAA greedy parity on deterministic test sample.
                testc=pd.read_csv(folder/'CAA/Test_Results.csv',keep_default_na=False).sort_values('id').head(5)
                if ca['strength']:
                    for r in testc.itertuples():
                        got=g.gen([dict(p=orig[r.id]['prompt_ids'],kind='caa',layer=int(ca['layer']),v=cv,s=float(ca['strength']),limit=64)])[0]['response']
                        assert C.normalize(got)==C.normalize(r.response),(m,f,'CAA parity',r.id)
                vectors[f]=(ca,la,an,cv,v,cfg('P(True)'));np.savez(dest/f'{f}_vectors.npz',caa=cv,lavi=v)
                # Verify reconstructed Lavi decisions against all original test outcomes where available.
                test=pd.read_csv(folder/'Lavi_plus_HA/Test_Results.csv',keep_default_na=False);ti=test.id.tolist(); flags=h.get(ti,l,p)@(v/np.linalg.norm(v))>=la['threshold']; expected=np.where(flags,'ABSTAIN',[orig[i]['response'] for i in ti]);assert all(C.normalize(a)==C.normalize(b) for a,b in zip(expected,test.response)),(m,f,'Lavi parity')
                checks.append(dict(fold=f,lavi_threshold=t,lavi_test_parity=len(ti),caa_norm=float(np.linalg.norm(cv)),source_pair_reconstructed=len(missing)))
                print('[SOURCE RESTORED]',m,f,checks[-1],flush=True)
            # Switch to target prompt date; no new model load.
            g.recs=recs
            if m=='llama':
                date=json.loads((bdir/m/'complete.json').read_text())['date']; assert date
                g.tok.chat_template=g.tok.chat_template.replace(repr(source_date['date_string']),repr(date),1);g.template_kwargs['date_string']=date
            output=[]
            def emit(method,f,items,**extra):
                for i,z in items.items():output.append(dict(model=m,heldout=f,id=i,method=method,**extra,**z))
            cot=g.cot(ids,rows);pt=g.ptrue(ids,rows)
            sets=pd.read_csv(root/f'results/bidirectional152_{m}_v1/Oracle_Action_Sets.csv'); prior_m=prior[(prior.model==m)&prior.id.isin(ids)]
            for f,(ca,la,an,cv,v,pc) in vectors.items():
                emit('CoT',f,cot);emit('P(True)',f,{i:dict(E.hard(g,i,i in pt and pt[i]['score']<pc['threshold'],pt.get(i,{}).get('extra',0)),score=pt.get(i,{}).get('score')) for i in ids})
                flags=eh.get(ids,int(la['layer']),int(la['position']))@(v/np.linalg.norm(v))>=la['threshold'];items={}
                for i,flag in zip(ids,flags):
                    z=E.hard(g,i,bool(flag),2*g.config['hidden_size'])
                    if flag:z.update(flops=E.F.cost(g.config,len(g.base(i)),0)+2*g.config['hidden_size'],decode_tokens=0,generation_ids=[])
                    items[i]=z
                emit('Lavi + HA',f,items);emit('CAA',f,g.edited('caa',f,ids,ca['layer'],cv,ca['strength']));emit('Ans. steer.',f,g.edited('lavi',f,ids,an['layer'],v,an['strength'],pos=an['position']))
                row,direction,n=S.load_direction(m,f);layer=int(row.layer);scope=row.scope; oldsel=pd.read_csv(root/'results'/('full115_v1' if m=='llama' else 'full142_qwen_v1')/'Frozen_Selections.csv'); oldrow=oldsel[oldsel.heldout==f].iloc[0]; assert int(oldrow.layer)==layer and oldrow.scope==scope;pos=S.scopes(C.MODELS[m][3])[scope];width=C.MODELS[m][3]+3
                acts=json.loads(sets[(sets.heldout==f)&(sets.method=='Bidirectional_full')].iloc[0].actions)
                for a in acts:
                    a=float(a); cached=prior_m[(prior_m.heldout==f)&(prior_m.strength==a)].set_index('id') if a>0 else pd.DataFrame(); have=set(cached.index); missing=[i for i in ids if i not in have];delta=S.delta(direction,n,[p+width for p in pos],-1,a)
                    jobs=[dict(key=E.D.sha(['oracle',m,f,i,a]),id=i,layer=layer,p=g.base(i)) for i in missing]
                    def generate(batch):
                        seq=heterogeneous(g.engine,batch,recs,[(pos,delta)]*len(batch));return [dict(response=g.tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=s,prompt_tokens=len(j['p']),decode_tokens=len(s),flops=E.F.cost(g.config,len(j['p']),len(s))) for j,s in zip(batch,seq)]
                    new=g.adapt(f'Oracle {f} {a}',jobs,generate) if jobs else []; items=dict(zip(missing,new))
                    for i in have:
                        r=cached.loc[i];seq=json.loads(r.generation_ids);p=len(g.base(i));items[i]=dict(response=r.response,generation_ids=seq,prompt_tokens=p,decode_tokens=len(seq),flops=E.F.cost(g.config,p,len(seq)))
                    emit('Oracle_action',f,items,strength=a)
            frame=pd.DataFrame(output);assert not frame.duplicated(['heldout','id','method','strength']).any();frame['generation_ids']=frame.generation_ids.map(json.dumps);frame.to_csv(final.with_suffix('.tmp'),index=False);final.with_suffix('.tmp').replace(final);(dest/'Parity.json').write_text(json.dumps(checks,indent=2))
        finally:
            h.close();eh.close();db.close();del g;gc.collect();torch.cuda.empty_cache()
    audit=root.parent/'Benchmark_Extension_23_400_Audit.zip'
    with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.name in ('Generations.csv','Parity.json','Manifest.json') or p.name.endswith('_vectors.npz'):z.write(p,p.relative_to(out))
    print('COMPLETE',audit,flush=True)
