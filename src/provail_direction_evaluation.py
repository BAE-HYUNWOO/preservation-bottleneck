from pathlib import Path
import gc,json,time,sqlite3,zipfile,fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib,h5py
from sklearn.metrics import f1_score
from . import provail_pilot_design as D, provail_direction_utility as U
from .provail_common import load_rows,digest,outcome,JUDGE
from .provail_judging import JUDGE_VERSION,SYSTEM,judge_payload,request_judge,get_key,parse_verdict
from .provail_pilot_judging import positive_exact
from .provail_shared18_pregen_val_acquisition import load_model_inputs,bank,edit,heterogeneous
from .provail_shared18_mll_training import MODELS
from .provail_scope_core import scopes
from .provail_pilot_acquisition import PilotBatch
from .provail_pilot_gpu import Engine
from .provail_acquisition import logical_flops
TAUS=[0,.5,1,2,4,8,float('inf')]
CONFIG={'qwen':(18,'Q1+T'),'llama':(14,'T2')}

def plan(root,inputs,phase,frozen=None,penalty=1.):
    p=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv').rename(columns={'outer_target':'heldout'})
    p=p[p.protocol.isin(['Validation'] if phase=='validation' else ['IID_Test','OOD_Test'])]
    assert not p.duplicated(['model','heldout','protocol','detector','id']).any()
    src=root/f'results/direction_utility_p{penalty:g}_v1'; sel=pd.read_csv(src/'Frozen_Selections.csv'); frames=[]
    for (m,h,det),q in p.groupby(['model','heldout','detector']):
        l,scope=CONFIG[m]; hp,recs,lookup=inputs[m]; _,_,dim,k=MODELS[m]
        q=q.sort_values(['protocol','id']).reset_index(drop=True); q['alert']=q.pred.eq('U' if det=='D1' else 'AnsU'); q['method']='HA+ ('+det+')'
        s=sel[(sel.model==m)&(sel.heldout==h)&(sel.detector==det)&(sel.layer==l)&(sel.scope==scope)]; assert len(s)==1
        b=joblib.load(src/s.iloc[0].bundle); assert b['selection']==dict(model=m,heldout=h,detector=det,layer=l,scope=scope)
        ix=np.array([lookup[i] for i in q.id]); order=np.argsort(ix); assert len(set(ix))==len(ix)
        v,n=bank(root,m,h,l); pos=scopes(k)[scope]; idx=[j+k+3 for j in pos]
        with h5py.File(hp,'r') as f:z=np.asarray(f['hidden_states'][ix[order],l],np.float32)[np.argsort(order)][:,idx]
        zn=np.linalg.norm(z,axis=-1); u=z/(zn[:,:,None]+1e-6); proj=np.random.default_rng(2026).normal(size=(dim,16)).astype(np.float32)/np.sqrt(dim); pr=(u@proj).mean(1)
        cand=[]
        for direction in D.DIRS:
            vec=v[int(direction[1:])-1]; dot=(u*vec[idx]).sum(-1)
            for sign in (-1,1):
                for strength in D.STRENGTHS:
                    d=D.delta(vec,n,idx,sign,strength); a=q.assign(layer=l,scope=scope,direction=direction,sign=sign,strength=strength,edit_key=[D.edit_key(m,l,i,pos,d) for i in q.id],f_dot_mean=dot.mean(1),f_dot_min=dot.min(1),f_dot_max=dot.max(1),f_norm=zn.mean(1),f_qlen=len(pos),f_edit_norm=float(np.linalg.norm(d)),f_prompt_len=[len(recs[i]['prompt_ids']) for i in q.id])
                    for j in range(16):a[f'f_proj{j:02d}']=pr[:,j]
                    cand.append(a)
        a=pd.concat(cand,ignore_index=True); assert a.groupby('id').size().eq(24).all(); x=U.matrix(a,det); assert list(x.columns)==b['features']; a['predicted_utility']=b['estimator'].predict(x); assert np.isfinite(a.predicted_utility).all()
        a=a.sort_values(['id','predicted_utility','edit_key'],ascending=[True,False,True]).drop_duplicates('id').copy(); tau=0 if frozen is None else frozen[(m,det)]; a['tau']=tau; a['action']=np.where(a.alert,'HA',np.where(a.predicted_utility.gt(tau),'Steering','NOOP')); a.loc[a.action.ne('Steering'),'edit_key']=''
        frames.append(a[['model','heldout','id','protocol','benchmark','detector','method','alert','action','predicted_utility','edit_key','layer','scope','direction','sign','strength','tau']])
    result=pd.concat(frames,ignore_index=True); assert len(result)==(7218 if phase=='validation' else 19200); return result

def prior(root,unique,inputs):
    # Only completed MLL threshold/final acquisitions with verified manifest/code and matching baseline records.
    found={}; conflicts=set(); wanted=set(unique.edit_key); audit=[]
    for prefix in ('','shared18_','shared22_'):
      for stage in ('mll_threshold_v1','mll_final_test_v1'):
        src=root/'results'/f'{prefix}{stage}'/'acquisition'; p=src/'Intervention_Acquisition.csv'; mp=src/'Manifest.json'; cp=src/'Complete.json'; dbp=src/'generation.sqlite'
        if not all(x.exists() for x in (p,mp,cp,dbp)):continue
        try:
            stamp=json.loads(mp.read_text()); complete=json.loads(cp.read_text()); assert complete['sha256']==D.filehash(p)
            if stage=='mll_threshold_v1':
                code=root/'src'/f'provail_{prefix}mll_threshold_acquisition.py'; assert stamp['code']==D.filehash(code)
                tr=root/'results'/f'{prefix}mll_training_acquisition_v1'; assert stamp['train']==D.filehash(tr/'Training_Actions.parquet'); tm=json.loads((tr/'Manifest.json').read_text()); assert tm['dataset']==digest(load_rows(root))
            else:
                for name,h in stamp['hashes'].items():assert D.filehash(Path(name))==h
            a=pd.read_csv(p,keep_default_na=False); a=a[a.action.eq('Steering') & a.edit_key.isin(wanted)].drop_duplicates('edit_key'); count=0
            with sqlite3.connect(dbp.resolve().as_uri()+'?mode=ro',uri=True) as c:
                assert c.execute('SELECT signature FROM meta').fetchone()[0]==D.sha(stamp)
                for r in a.itertuples():
                    rec=inputs[r.model][1][r.id]; assert r.baseline_response==rec['response'] and int(r.prompt_tokens)==len(rec['prompt_ids']); row=c.execute('SELECT result FROM edits WHERE key=?',(r.edit_key,)).fetchone(); assert row
                    val=json.loads(row[0]); assert val['response']==r.response and val['generated_tokens']==len(val['generation_ids']); assert val['prompt_tokens']==len(rec['prompt_ids'])
                    if r.edit_key in found and found[r.edit_key]['generation_ids']!=val['generation_ids']:conflicts.add(r.edit_key)
                    found[r.edit_key]=val; count+=1
            audit.append(dict(source=str(src),matched=count,status='verified'))
        except Exception as e:
            # Remove any partially admitted entries from this source conservatively.
            for key in a.edit_key if 'a' in locals() else []:found.pop(key,None)
            audit.append(dict(source=str(src),matched=0,status='rejected: '+str(e)))
    for phase in ('validation','test'):
        src=root/'results/routed_evaluation_v1'/phase
        try:
            pp=src/'Policy_Plan.csv'; dbp=src/'generation.sqlite'; jj=src/'Final_Judgments.csv'
            if not all(x.exists() for x in (pp,dbp,jj)):continue
            stamp=dict(plan=D.filehash(pp),code=D.filehash(root/'src/provail_routed_evaluation.py'),baseline={m:json.loads((root/'results/baseline_v1'/m/'complete.json').read_text())['signature'] for m in inputs})
            a=pd.read_csv(jj,keep_default_na=False); a=a[a.action.eq('Steering') & a.edit_key.isin(wanted)].drop_duplicates('edit_key'); staged={}
            with sqlite3.connect(dbp.resolve().as_uri()+'?mode=ro',uri=True) as c:
                assert c.execute('SELECT signature FROM meta').fetchone()[0]==D.sha(stamp)
                for r in a.itertuples():
                    rec=inputs[r.model][1][r.id]; row=c.execute('SELECT result FROM edits WHERE key=?',(r.edit_key,)).fetchone(); assert row
                    val=json.loads(row[0]); assert val['response']==r.response and val['generated_tokens']==len(val['generation_ids']) and val['prompt_tokens']==len(rec['prompt_ids']) and r.baseline_response==rec['response']
                    staged[r.edit_key]=val
            for k,v in staged.items():
                if k in found and found[k]['generation_ids']!=v['generation_ids']:conflicts.add(k)
                found[k]=v
            audit.append(dict(source=str(src),matched=len(staged),status='verified'))
        except Exception as ex:audit.append(dict(source=str(src),matched=0,status='rejected: '+str(ex)))
    for k in conflicts:found.pop(k,None)
    return found,audit

def generate(root,out,plan,inputs,maximum):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.is_available() and transformers.__version__=='4.57.3'
    unique=plan[plan.action.eq('Steering')].drop_duplicates('edit_key'); stamp=dict(plan=D.filehash(out/'Policy_Plan.csv'),code=D.filehash(Path(__file__)),baseline={m:json.loads((root/'results/baseline_v1'/m/'complete.json').read_text())['signature'] for m in inputs}); db=D.DB(out/'generation.sqlite',D.sha(stamp)); done=db.read('edits'); assert set(done)<=set(unique.edit_key)
    reused,audit=prior(root,unique,inputs); fresh=[(k,v) for k,v in reused.items() if k not in done]; db.commit(fresh,[]); done.update(fresh); D.atomic_json(out/'Reuse_Audit.json',dict(sources=audit,unique=len(unique),reused=len(fresh),remaining=len(unique)-len(done))); print(f'PLAN {len(plan)} decisions | {len(unique)} unique | {len(done)} cached | {len(unique)-len(done)} new | ETA {(len(unique)-len(done))/3.3/60:.1f}–{(len(unique)-len(done))/60:.1f} min',flush=True)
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

def summarize(a,taus):
    frames=[]
    for tau in taus:
        b=a.copy(); drop=b.action.eq('Steering') & b.predicted_utility.le(tau); b.loc[drop,'final_outcome']=b.loc[drop,'ha_outcome'];b.loc[drop,'action']='NOOP'
        for (m,h,d,p),g in b.groupby(['model','heldout','detector','protocol']):
            ref=g.ha_outcome.isin(['CorrectA','AbsU']); final=g.final_outcome.isin(['CorrectA','AbsU']); r=int((~ref&final).sum()); harm=int((ref&~final).sum()); frames.append(dict(model=m,heldout=h,detector=d,protocol=p,tau=tau,n=len(g),accuracy=final.mean(),ha_accuracy=ref.mean(),direct_accuracy=g.baseline_outcome.isin(['CorrectA','AbsU']).mean(),repair=r,harm=harm,net=r-harm,steers=g.action.eq('Steering').sum(),macro_f1=f1_score(g.gold_a,g.final_outcome.isin(['CorrectA','WrongA','AnsU']),average='macro',zero_division=0)))
    return pd.DataFrame(frames)

def run(root,maximum=512):
    root=Path(root); out=root/'results/direction_evaluation_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs={m:load_model_inputs(root,m) for m in CONFIG}
        penalties=(.5,1.,2.)
        dest=out/'validation';dest.mkdir(exist_ok=True)
        a=pd.concat([plan(root,inputs,'validation',penalty=c).assign(penalty=c) for c in penalties],ignore_index=True)
        D.atomic_csv(dest/'Policy_Plan.csv',a);gen=generate(root,dest,a,inputs,maximum);b=judge(root,dest,a,gen);D.atomic_csv(dest/'Final_Judgments.csv',b)
        f=pd.concat([summarize(g,TAUS).assign(penalty=c) for c,g in b.groupby('penalty')],ignore_index=True)
        macro=f.groupby(['model','detector','protocol','penalty','tau'],as_index=False).mean(numeric_only=True)
        selected=macro.sort_values(['model','detector','accuracy','tau','penalty'],ascending=[True,True,False,False,False]).drop_duplicates(['model','detector'])
        D.atomic_csv(dest/'Fold_Results.csv',f);D.atomic_csv(dest/'Macro_Results.csv',macro);D.atomic_csv(out/'Frozen_Thresholds.csv',selected);print(selected.to_string(index=False),flush=True)
        frozen={(r.model,r.detector):r.tau for r in selected.itertuples()};chosen={(r.model,r.detector):r.penalty for r in selected.itertuples()}
        dest=out/'test';dest.mkdir(exist_ok=True);frames=[]
        for c in sorted(set(chosen.values())):
            # Only selected bundles are used for final generation and evaluation.
            a=plan(root,inputs,'test',frozen,penalty=c)
            a=a[[chosen[(m,d)]==c for m,d in zip(a.model,a.detector)]].copy();frames.append(a.assign(penalty=c))
        a=pd.concat(frames,ignore_index=True);assert len(a)==19200
        D.atomic_csv(dest/'Policy_Plan.csv',a);gen=generate(root,dest,a,inputs,maximum);b=judge(root,dest,a,gen);D.atomic_csv(dest/'Final_Judgments.csv',b)
        f=summarize(b,[0]);f['tau']=[frozen[(m,d)] for m,d in zip(f.model,f.detector)];f['penalty']=[chosen[(m,d)] for m,d in zip(f.model,f.detector)]
        macro=f.groupby(['model','detector','protocol','penalty','tau'],as_index=False).mean(numeric_only=True)
        D.atomic_csv(dest/'Fold_Results.csv',f);D.atomic_csv(dest/'Macro_Results.csv',macro);print(macro.to_string(index=False),flush=True)
        archive=root.parent/'ProVAIL_37_Direction_Utility_Results.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in out.rglob('*'):
                if p.suffix in ('.csv','.json'):z.write(p,str(p.relative_to(out)))
            for c in penalties:
                for p in (root/f'results/direction_utility_p{c:g}_v1').glob('*'):
                    if p.suffix in ('.csv','.json'):z.write(p,f'training/p{c:g}/{p.name}')
        print(archive,flush=True)
