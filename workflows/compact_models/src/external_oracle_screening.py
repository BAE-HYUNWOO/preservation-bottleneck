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
    root=Path(root); out=root/'results/extensions/fullscreen38';out.mkdir(parents=True,exist_ok=True)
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
    inputs+= [root/'results/complement114_150_v1/Complementary_Selections.csv',root/'results/complement141_qwen_v1/Complementary_Selections.csv']; inputs+=sorted(old.glob('*/*/*/Frozen.json')); inputs+=sorted(root.glob('results/bidirectional152_*_v1/Oracle_Action_Sets.csv')); inputs+=sorted(root.glob('artifacts/frozen/*/directions/Directions.npz'))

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
        source_sel=pd.read_csv(root/'results'/('complement114_150_v1' if m=='llama' else 'complement141_qwen_v1')/'Complementary_Selections.csv')
        old_actions=pd.read_csv(root/f'results/bidirectional152_{m}_v1/Oracle_Action_Sets.csv')
        expected={'llama':{'repliqa':[0.6]},'qwen':{'nq':[0.15],'squad2':[0.1]}}[m]
        for f in sorted(mf.heldout.unique()):
            k={'musique':2,'nq':4,'repliqa':3,'squad2':4}[f] if m=='llama' else int(source_sel[(source_sel.heldout==f)&(source_sel.additional>0)].K.max())
            full=set(json.loads(source_sel[(source_sel.heldout==f)&(source_sel.K==k)].iloc[0].actions))-{0}
            have=set(json.loads(old_actions[(old_actions.heldout==f)&(old_actions.method=='Bidirectional_full')].iloc[0].actions))
            assert full-have==set(expected.get(f,[])),(m,f,full,have)

        dest=out/m;dest.mkdir(exist_ok=True); final=dest/'Fullscreen_Additional_Generations.csv'
        if final.exists():continue
        h=X.Hidden(reg[reg.model==m]); eh=X.Hidden(er[er.model==m]); orig=h.records(); recs=eh.records();assert set(ids)<=set(recs); recs={i:recs[i] for i in ids}
        db=E.D.DB(dest/'cache.sqlite',E.D.sha([stamp,m]));g=None
        try:
            # Source date must match historical contrastive prompt acquisition.
            g=GPU(root,m,orig,512,prompts,db); source_date=g.template_kwargs.copy(); vectors={}; checks=[]
            # Switch to target prompt date; no new model load.
            g.recs=recs
            if m=='llama':
                date=json.loads((bdir/m/'complete.json').read_text())['date']; assert date
                g.tok.chat_template=g.tok.chat_template.replace(repr(source_date['date_string']),repr(date),1);g.template_kwargs['date_string']=date
            output=[]
            def emit(method,f,items,**extra):
                for i,z in items.items():output.append(dict(model=m,heldout=f,id=i,method=method,**extra,**z))
            missing_actions={'llama':{'repliqa':[0.6]},'qwen':{'nq':[0.15],'squad2':[0.1]}}
            prior_m=prior[(prior.model==m)&prior.id.isin(ids)]
            for f, acts in missing_actions[m].items():
                row,direction,n=S.load_direction(m,f);layer=int(row.layer);scope=row.scope; oldsel=pd.read_csv(root/'results'/('full115_v1' if m=='llama' else 'full142_qwen_v1')/'Frozen_Selections.csv'); oldrow=oldsel[oldsel.heldout==f].iloc[0]; assert int(oldrow.layer)==layer and oldrow.scope==scope;pos=S.scopes(C.MODELS[m][3])[scope];width=C.MODELS[m][3]+3
                for a in acts:
                    a=float(a); cached=prior_m[(prior_m.heldout==f)&(prior_m.strength==a)].set_index('id') if a>0 else pd.DataFrame(); have=set(cached.index); missing=[i for i in ids if i not in have];delta=S.delta(direction,n,[p+width for p in pos],-1,a)
                    jobs=[dict(key=E.D.sha(['oracle',m,f,i,a]),id=i,layer=layer,p=g.base(i)) for i in missing]
                    def generate(batch):
                        seq=heterogeneous(g.engine,batch,recs,[(pos,delta)]*len(batch));return [dict(response=g.tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=s,prompt_tokens=len(j['p']),decode_tokens=len(s),flops=E.F.cost(g.config,len(j['p']),len(s))) for j,s in zip(batch,seq)]
                    new=g.adapt(f'Oracle {f} {a}',jobs,generate) if jobs else []; items=dict(zip(missing,new))
                    for i in have:
                        r=cached.loc[i];seq=json.loads(r.generation_ids);p=len(g.base(i));items[i]=dict(response=r.response,generation_ids=seq,prompt_tokens=p,decode_tokens=len(seq),flops=E.F.cost(g.config,p,len(seq)))
                    emit('Oracle_action',f,items,strength=a)
            frame=pd.DataFrame(output);assert not frame.duplicated(['heldout','id','method','strength']).any();frame['generation_ids']=frame.generation_ids.map(json.dumps);frame.to_csv(final.with_suffix('.tmp'),index=False);final.with_suffix('.tmp').replace(final);assert len(frame)==800*sum(map(len,missing_actions[m].values()))
        finally:
            h.close();eh.close();db.close();del g;gc.collect();torch.cuda.empty_cache()
    audit=root.parent/'Benchmark_Extension_38_Fullscreen_Audit.zip'
    with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.name in ('Fullscreen_Additional_Generations.csv','Manifest.json'):z.write(p,p.relative_to(out))
    print('COMPLETE',audit,flush=True)
