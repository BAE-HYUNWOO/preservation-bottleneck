from pathlib import Path
import gc, time, json, hashlib, sqlite3, traceback, zipfile, fcntl
import numpy as np
import pandas as pd
from . import provail_action39 as A
from .provail_detector_joint import partitions
S=(0.,.05,.1,.15,.2,.3,.45,.6,.75)
CONFIGS=(('llama',14,'Q1+T'),)
FOLDS=('squad2','repliqa','nq','musique')
D=A.D

def run(root,maximum=512):
    root=Path(root); out=root/'results/training62_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out,min(512,maximum))

def execute(root,out,maximum):
    import torch, transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert transformers.__version__=='4.57.3'
    md=pd.DataFrame(A.load_rows(root)); parts,_=partitions(md)
    errors=[]; status=[]; ready=set(); inputs={}; legacy={}; oldll={}
    def error(stage,c,h,e):
        errors.append(dict(stage=stage,config=str(c),heldout=h,error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('ERROR',stage,c,h,repr(e),flush=True)
    # Only exact edit keys from existing response banks; no judge calls.
    for folder in ('strength46_v1','strength47_v2','strength48_v1','strength49_v1','strength50_v1','strength51_v1'):
        for name in ('Labels.csv','Test_Results.csv','Action_Bank.csv'):
            p=root/'results'/folder/name
            if not p.exists():continue
            try:
                t=pd.read_csv(p,keep_default_na=False,usecols=lambda x:x in ('edit_key','response','action'))
                if not {'edit_key','response','action'}<=set(t):continue
                for r in t[t.action.eq('Steering')].itertuples():
                    if r.edit_key in legacy and legacy[r.edit_key]!=r.response:legacy[r.edit_key]=None
                    else:legacy[r.edit_key]=r.response
            except Exception as e:error('legacy',folder,name,e)
    p=root/'results/strength49_v1/likelihood.sqlite'
    if p.exists():
        try:
            with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
                stamp=D.sha([D.filehash(Path(__file__).with_name('provail_likelihood49.py')),D.filehash(root/'results/baseline_v1/llama/complete.json')])
                if db.execute('select stamp from meta').fetchone()==(stamp,):oldll={k:json.loads(v) for k,v in db.execute('select key,value from scores')}
        except Exception as e:error('legacy likelihood','llama','all',e)
    print('Legacy response keys',len(legacy),'likelihood keys',len(oldll),flush=True)
    def load(m):
        if m not in inputs:inputs[m]=A.load_model_inputs(root,m)
        path=Path('/root/rlads_models')/A.MODELS[m][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False)
        return A.Engine(mod,tok)
    def clean():gc.collect();torch.cuda.empty_cache()
    def fold(c,h,eng,smoke=False):
        m,l,scope=c;hp,recs,lookup=inputs[m];k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[p+k+3 for p in pos];v,n=A.bank(root,m,h,l)
        assert np.isfinite(v).all() and np.isfinite(n).all() and v.shape[-1]==A.MODELS[m][2]
        target=eng.tok.encode('ABSTAIN',add_special_tokens=False);assert target and eng.tok.decode(target).strip()=='ABSTAIN'
        q=pd.concat([md.iloc[parts[h][r]].assign(role=r) for r in ('Train','Validation')],ignore_index=True).sort_values(['role','id']);assert len(q)==1200 and q.id.is_unique
        if smoke:q=q.groupby('role',group_keys=False).head(2)
        dest=out/('smoke' if smoke else 'full')/f'{m}_L{l}_{scope}'/h;dest.mkdir(parents=True,exist_ok=True)
        stamp=D.sha([D.filehash(Path(__file__)),D.filehash(root/'results/baseline_v1'/m/'complete.json'),D.filehash(root/'results/intervention_pilot_gen_v2/banks'/m/f'L{l:02d}_{h}.npz'),list(S),list(pos),q.id.tolist()])
        db=sqlite3.connect(dest/'bank.sqlite');db.execute('pragma journal_mode=WAL');db.execute('create table if not exists meta (stamp text)');db.execute('create table if not exists results (key text primary key,response text,logp real,margin real)');got=db.execute('select stamp from meta').fetchone()
        if got is None:db.execute('insert into meta values (?)',(stamp,));db.commit()
        elif got!=(stamp,):db.close();raise RuntimeError('checkpoint signature mismatch')
        try:
            ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s}; jobs=[]
            for r in q.itertuples():
                assert len(recs[r.id]['prompt_ids'])>=-min(pos)
                for j,s in enumerate(S):
                    key=D.edit_key(m,l,r.id,pos,ds[s]) if s else 'noop:'+r.id
                    jobs.append(dict(id=r.id,heldout=h,model=m,layer=l,scope=scope,role=r.role,benchmark=r.benchmark,group_id=r.group_id,action_id=j,strength=s,edit_key=key))
            done={a:(b,c,d) for a,b,c,d in db.execute('select * from results')}
            if not smoke:
                old=root/'results/overnight52_v1/full'/f'{m}_L{l}_{scope}'/h/'Acquisition.csv'
                if old.exists():
                    prior=pd.read_csv(old,keep_default_na=False)
                    assert not prior.edit_key.duplicated().any()
                    for r in prior.itertuples():
                        if r.edit_key not in done and np.isfinite(float(r.logp)) and np.isfinite(float(r.margin)):
                            done[r.edit_key]=(r.response,float(r.logp),float(r.margin))
                print('Prior exact-key cache',len(done),flush=True)
            def save(key,response,lp,margin):
                db.execute('insert or replace into results values (?,?,?,?)',(key,response,lp,margin));done[key]=(response,lp,margin)
            def gen(batch):
                return [eng.tok.decode(x,skip_special_tokens=True,clean_up_tokenization_spaces=False) for x in A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])]
            def likelihood(batch):
                prompts=[recs[r['id']]['prompt_ids'] for r in batch];width=max(map(len,prompts));t=len(target);seq=[];masks=[]
                for p in prompts:
                    pad=width-len(p);seq.append([eng.tok.pad_token_id]*pad+p+target[:-1]);masks.append([0]*pad+[1]*(len(p)+t-1))
                ids=torch.tensor(seq,device='cuda');mask=torch.tensor(masks,device='cuda');positions=(mask.cumsum(1)-1).clamp_min(0)
                coords=[(i,width+p,ds[r['strength']][j]) for i,r in enumerate(batch) if r['strength'] for j,p in enumerate(pos)];handle=None;fired=[False]
                if coords:
                    ii=torch.tensor([a for a,b,c in coords],device='cuda');pp=torch.tensor([b for a,b,c in coords],device='cuda');dd=torch.from_numpy(np.stack([c for a,b,c in coords])).to('cuda')
                    def hook(mod,args,o):
                        fired[0]=True;z=o[0] if isinstance(o,tuple) else o;z=z.clone();z[ii,pp]=(z[ii,pp].float()+dd).to(z.dtype);return (z,*o[1:]) if isinstance(o,tuple) else z
                    handle=eng.b.layers[l].register_forward_hook(hook)
                try:
                    with torch.inference_mode():
                        logits=eng.model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False,logits_to_keep=t,return_dict=True).logits.float();assert logits.shape[1]==t
                        lp=logits.log_softmax(-1)[:,torch.arange(t,device='cuda'),torch.tensor(target,device='cuda')].sum(1);first=logits[:,0];own=first[:,target[0]].clone();first[:,target[0]]=-torch.inf;vals=torch.stack([lp,own-first.max(1).values],1).cpu().numpy();assert np.isfinite(vals).all() and (not coords or fired[0]);return vals.tolist()
                finally:
                    if handle:handle.remove()
            for r in jobs:
                key=r['edit_key'];response,lp,margin=done.get(key,(None,None,None));s=r['strength']
                if not smoke:
                    if response is None:response=recs[r['id']]['response'] if not s else legacy.get(key)
                    if lp is None and s in (0.,.2,.3,.35,.4,.45,.5,.6,.75,.9):
                        j=(0.,.2,.3,.35,.4,.45,.5,.6,.75,.9).index(s);d=None if not s else ds[s];oldkey=hashlib.sha256(json.dumps([h,r['id'],j,target,recs[r['id']]['prompt_ids'],None if d is None else hashlib.sha256(d.tobytes()).hexdigest()]).encode()).hexdigest()
                        if oldkey in oldll:lp,margin=oldll[oldkey]
                elif not s:response=recs[r['id']]['response']
                save(key,response,lp,margin)
            db.commit()
            for stage,fn,col in [('generation',gen,0),('likelihood',likelihood,1)]:
                pending=[r for r in jobs if done[r['edit_key']][col] is None];print(c,h,stage,'pending',len(pending),'/',len(jobs),flush=True)
                if not pending:continue
                probes=pending[:2]+pending[-2:];ref=[fn([r])[0] for r in probes];fast=False
                try:
                    mixed=fn(probes);fast=ref==mixed if stage=='generation' else bool((np.abs(np.array(ref)-np.array(mixed))<=np.array([.15,.25])).all())
                except Exception:clean()
                D.atomic_json(dest/f'{stage}_parity.json',dict(passed=fast,n=len(probes)))
                pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));ctl=A.PilotBatch(initial=4,maximum=maximum);i=0;start=time.monotonic()
                while i<len(pending):
                    batch=pending[i:i+(ctl.cap if fast else 1)]
                    try:vals=fn(batch);assert len(vals)==len(batch)
                    except Exception as e:
                        clean()
                        if len(batch)>1:
                            if isinstance(e,torch.cuda.OutOfMemoryError):ctl.oom(len(batch))
                            else:fast=False
                            continue
                        error(stage,c,h,RuntimeError(f'{batch[0]["id"]} strength={batch[0]["strength"]}: {e}'));i+=1;continue
                    for r,val in zip(batch,vals):
                        key=r['edit_key'];response,lp,margin=done[key]
                        if col==0:response=val
                        else:lp,margin=val
                        save(key,response,lp,margin)
                    db.commit();i+=len(batch);ctl.success(len(batch));D.progress(f'{c} {h} {stage}',i,len(pending),start,0,f'batch={len(batch)} cap={ctl.cap}')
            rows=[dict(r,response=done[r['edit_key']][0],logp=done[r['edit_key']][1],margin=done[r['edit_key']][2]) for r in jobs];frame=pd.DataFrame(rows);D.atomic_csv(dest/'Acquisition.csv',frame);missing=int(frame[['response','logp','margin']].isna().any(axis=1).sum());D.atomic_json(dest/'Complete.json',dict(rows=len(frame),missing=missing,smoke=smoke));return missing==0
        finally:db.close()
    # All smoke tests precede full acquisition. Reuse model within contiguous configurations.
    for phase in ('smoke','full','retry'):
        eng=None;current=None
        for c in CONFIGS:
            m=c[0]
            if phase=='retry' and all((c,h) in ready for h in FOLDS):continue
            if current!=m or eng is None:
                eng=None;clean()
                try:eng=load(m);current=m
                except Exception as e:error(phase,c,'model',e);continue
            for h in FOLDS:
                if phase=='retry' and (c,h) in ready:continue
                try:
                    ok=fold(c,h,eng,phase=='smoke');status.append(dict(phase=phase,config=str(c),heldout=h,complete=ok))
                    if phase=='smoke' and not ok:raise RuntimeError('Smoke incomplete')
                    if phase!='smoke' and ok:ready.add((c,h))
                except Exception as e:error(phase,c,h,e);clean()
                D.atomic_json(out/'Status.json',status)
        eng=None;clean()
        if phase=='smoke' and (len(status)!=4 or not all(x['complete'] for x in status)):raise RuntimeError('Smoke failed; inspect Errors.json')
    if len(ready)!=4:raise RuntimeError('Acquisition incomplete; rerun to resume')
    judge_all(root,out)
    D.atomic_json(out/'Manifest.json',dict(configs=CONFIGS,strengths=S,complete=len(ready),expected=4,api_judging=True,train_policy='source Train only; source IID_Test excluded',errors=len(errors)))
    target=root.parent/'ProVAIL_62_Training_Bank_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json'):z.write(p,p.relative_to(out))
    print('SAVED',target,'COMPLETE',len(ready),'/4',flush=True)


def judge_all(root,out):
    for h in FOLDS:
        dest=out/'full'/'llama_L14_Q1+T'/h
        p=pd.read_csv(dest/'Acquisition.csv',keep_default_na=False)
        assert len(p)==1200*len(S) and set(p.role)=={'Train','Validation'}
        assert not p.duplicated(['id','action_id']).any()
        p['action']=np.where(p.action_id.eq(0),'NOOP','Steering');p['alert']=False;p['protocol']=p.role;p['direction']='D1';p['sign']=-1
        plan=p.drop(columns=['response','logp','margin']);D.atomic_csv(dest/'Policy_Plan.csv',plan)
        gen={r.edit_key:{'response':r.response} for r in p[p.action_id.ne(0)].itertuples()}
        j=A.judge(root,dest,plan,gen)
        assert len(j)==len(p) and j.response.tolist()==p.response.tolist()
        j['logp']=p.logp;j['margin']=p.margin
        j['correct']=j.final_outcome.isin({'CorrectA','AbsU'});j['before_correct']=j.baseline_outcome.isin({'CorrectA','AbsU'})
        j['repair']=~j.before_correct & j.correct;j['harm']=j.before_correct & ~j.correct
        D.atomic_csv(dest/'Judgments.csv',j)
        summary=j.groupby(['role','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();summary['net']=summary.repair-summary.harm
        D.atomic_csv(dest/'Summary.csv',summary);print(h,summary.to_string(index=False),flush=True)
        D.atomic_json(dest/'Judged.json',dict(rows=len(j)))
