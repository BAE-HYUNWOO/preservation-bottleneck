from pathlib import Path
import gc,json,time,sqlite3,zipfile,fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib,h5py
from sklearn.metrics import f1_score
from . import provail_pilot_design as D
from .provail_common import load_rows,digest,outcome,JUDGE
from .provail_judging import JUDGE_VERSION,SYSTEM,judge_payload,request_judge,get_key,parse_verdict
from .provail_pilot_judging import positive_exact
from .provail_shared18_pregen_val_acquisition import load_model_inputs,bank,edit,heterogeneous
from .provail_shared18_mll_training import MODELS
from .provail_scope_core import scopes
from .provail_pilot_acquisition import PilotBatch
from .provail_pilot_gpu import Engine
from .provail_acquisition import logical_flops
def generate(root,out,plan,inputs,maximum):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3'
    unique=plan[plan.action.eq('Steering')].drop_duplicates('edit_key'); stamp=dict(plan=D.filehash(out/'Policy_Plan.csv'),code=D.filehash(Path(__file__)),baseline={m:json.loads((root/'results/baseline_v1'/m/'complete.json').read_text())['signature'] for m in inputs}); db=D.DB(out/'generation.sqlite',D.sha(stamp)); done=db.read('edits'); assert set(done)<=set(unique.edit_key)
    reused,audit={},[]; fresh=[(k,v) for k,v in reused.items() if k not in done]; db.commit(fresh,[]); done.update(fresh); D.atomic_json(out/'Reuse_Audit.json',dict(sources=audit,unique=len(unique),reused=len(fresh),remaining=len(unique)-len(done))); print(f'PLAN {len(plan)} decisions | {len(unique)} unique | {len(done)} cached | {len(unique)-len(done)} new | ETA {(len(unique)-len(done))/3.3/60:.1f}–{(len(unique)-len(done))/60:.1f} min',flush=True)
    start=time.monotonic();initial=len(done)
    try:
        for m in inputs:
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
        return done
    finally:db.close()

def judge(root,out,plan,gen):
    rows={r['id']:r for r in load_rows(root)}; base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False); base=base.set_index(['model','id']); db=D.DB(out/'judge.sqlite',D.sha([JUDGE,JUDGE_VERSION,SYSTEM,D.filehash(out/'Policy_Plan.csv')])); saved=db.read('edits'); legacy={}
    for p in (root/'results').rglob('judge.sqlite'):
        if p==out/'judge.sqlite':continue
        try:
            with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as c:legacy.update({k:json.loads(v) for k,v in c.execute('SELECT key,result FROM edits')})
        except sqlite3.Error:continue
    bp=root/'results/baseline_v1/judging/judge_cache.sqlite'
    if bp.exists():
        with sqlite3.connect(bp.resolve().as_uri()+'?mode=ro',uri=True) as c:legacy.update({k:json.loads(v) for k,v in c.execute('SELECT key,result FROM cache')})
    mapping={}; pending={}
    try:
        for r in plan[plan.action.eq('Steering')].drop_duplicates('edit_key').itertuples():
            row=rows[r.id]; response=gen[r.edit_key]['response']; payload=judge_payload(row,response); k=digest([JUDGE_VERSION,JUDGE,SYSTEM,payload]); v=positive_exact(row,response); k='exact:'+k if v else k; mapping[r.edit_key]=k
            if k in saved:continue
            known={'verdict':v,'reason':'Positive exact'} if v else legacy.get(k)
            if known is not None:
                val=parse_verdict(json.dumps(known),row['answerable']);db.commit([(k,val)],[]);saved[k]=val
            else:pending[k]=(payload,row['answerable'])
        print('NEW API REQUESTS',len(pending),flush=True); errors=[]
        if pending:
            api=get_key(root); start=time.monotonic()
            with ThreadPoolExecutor(max_workers=32) as pool:
                futures={pool.submit(request_judge,api,v[0]):k for k,v in pending.items()}
                for i,f in enumerate(as_completed(futures),1):
                    k=futures[f]
                    try:
                        val=parse_verdict(json.dumps(f.result()),pending[k][1]);db.commit([(k,val)],[]);saved[k]=val
                    except Exception as e:errors.append(dict(key=k,error=str(e)[:300]))
                    if i%20==0 or i==len(pending):D.progress('JUDGE',i,len(pending),start)
        D.atomic_csv(out/'Judge_Errors.csv',pd.DataFrame(errors,columns=['key','error']));assert not errors,'Rerun to resume unresolved judgments'
        result=[]
        for r in plan.to_dict('records'):
            row=rows[r['id']]; a=bool(row['answerable']); b=base.loc[(r['model'],r['id'])]; before=b.outcome; ha=('AbsA' if a else 'AbsU') if r['alert'] else before; final=outcome(a,saved[mapping[r['edit_key']]]['verdict']) if r['action']=='Steering' else ha
            result.append(dict(**r,gold_a=a,baseline_outcome=before,ha_outcome=ha,final_outcome=final,baseline_response=b.response,response=gen[r['edit_key']]['response'] if r['action']=='Steering' else 'ABSTAIN' if r['action']=='HA' else b.response))
        return pd.DataFrame(result)
    finally:db.close()


LAYERS=(14,18,22)
STRENGTHS=(.75,1.75)
ALLOWED={'AnsU':(('D1',-1),('D2',-1),('D4',1),('D7',-1),('D8',-1)), 'AbsA':(('D1',1),('D2',1),('D5',1),('D7',1),('D8',1))}
def run(root,maximum=512):
    from .provail_detector_joint import partitions
    root=Path(root);out=root/'results/llama_repair_screening_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m='llama'; inputs={m:load_model_inputs(root,m)}; hp,recs,lookup=inputs[m]; _,nl,dim,k=MODELS[m]
        md=pd.DataFrame(load_rows(root));parts,_=partitions(md)
        base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False);base=base[base.model.eq(m)].set_index('id');assert base.index.is_unique
        pos=scopes(k)['Q1+T'];idx=[p+k+3 for p in pos];rows=[];samples=[];hashes={}
        for h,fold in sorted(parts.items()):
            q=md.iloc[fold['Train']].copy();assert q.split.eq('Train').all() and q.benchmark.ne(h).all();q['baseline_outcome']=q.id.map(base.outcome);assert q.baseline_outcome.notna().all()
            selected=[]
            for o in ALLOWED:
                a=q[q.baseline_outcome.eq(o)].sort_values('id');assert len(a)>=10,(h,o,len(a));selected.append(a.sample(n=10,random_state=42))
            q=pd.concat(selected);samples.append(q[['id','benchmark','split','baseline_outcome']].assign(heldout=h))
            for l in LAYERS:
                v,n=bank(root,m,h,l);assert v.shape==(8,k+3,dim) and n.shape==(k+3,) and np.isfinite(v).all() and np.isfinite(n).all();assert (n[idx]>0).all()
                bp=root/'results/intervention_pilot_gen_v2/banks'/m/f'L{l:02d}_{h}.npz';hashes[str(bp)]=D.filehash(bp)
                for r in q.itertuples():
                    assert r.id in recs
                    for direction,sign in ALLOWED[r.baseline_outcome]:
                        for strength in STRENGTHS:
                            d=D.delta(v[int(direction[1:])-1],n,idx,sign,strength)
                            rows.append(dict(model=m,heldout=h,id=r.id,benchmark=r.benchmark,protocol='Train',alert=False,action='Steering',layer=l,scope='Q1+T',direction=direction,sign=sign,strength=strength,edit_key=D.edit_key(m,l,r.id,pos,d)))
        a=pd.DataFrame(rows);assert len(a)==2400 and not a.duplicated(['heldout','id','layer','direction','sign','strength']).any()
        D.atomic_csv(out/'Samples.csv',pd.concat(samples,ignore_index=True));D.atomic_csv(out/'Policy_Plan.csv',a);D.atomic_json(out/'Screening_Manifest.json',dict(banks=hashes,scope=pos,layers=LAYERS,strengths=STRENGTHS,seed=42,logical_actions=len(a),unique_actions=a.edit_key.nunique()))
        g=generate(root,out,a,inputs,maximum);b=judge(root,out,a,g);assert b.baseline_outcome.isin(ALLOWED).all();b['repair']=b.final_outcome.isin(['CorrectA','AbsU']);D.atomic_csv(out/'Final_Judgments.csv',b)
        for name,cols in [('Action_Results',['heldout','baseline_outcome','layer','direction','sign','strength']),('Layer_Strength_Results',['layer','strength','baseline_outcome']),('Layer_Outcome_Results',['layer','baseline_outcome'])]:
            t=b.groupby(cols,as_index=False).repair.agg(n='size',repairs='sum',repair_rate='mean');D.atomic_csv(out/(name+'.csv'),t)
        per=b.groupby(['heldout','id','layer'],as_index=False).repair.agg(mean_repair='mean',oracle_repair='max');t=per.groupby('layer',as_index=False).agg(n=('id','size'),repair_rate=('mean_repair','mean'),oracle_repair_rate=('oracle_repair','mean')).sort_values(['repair_rate','oracle_repair_rate','layer'],ascending=[False,False,True]);D.atomic_csv(out/'Layer_Results.csv',t);D.atomic_csv(out/'Top2_Exploratory.csv',t.head(2));print(t.to_string(index=False),flush=True)
        f=per.groupby(['heldout','layer'],as_index=False).agg(repair_rate=('mean_repair','mean'),oracle_repair_rate=('oracle_repair','mean'));f=f.sort_values(['heldout','repair_rate','oracle_repair_rate','layer'],ascending=[True,False,False,True]);D.atomic_csv(out/'Top2_Per_Fold.csv',f.groupby('heldout').head(2))
        archive=root.parent/'ProVAIL_38_Llama_Repair_Screening_Results.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in out.glob('*'):
                if p.suffix in ('.csv','.json'):z.write(p,p.name)
        print(archive,flush=True)
