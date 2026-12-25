from pathlib import Path
import gc,json,time,traceback,sqlite3,zipfile,fcntl
import numpy as np
import pandas as pd
import h5py,joblib
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
from . import provail_detector71 as G
from . import provail_llama_repair_screening as J
A=P.A;D=P.D;S=np.array(P.S);GOOD={'CorrectA','AbsU'}
FOLDS=('squad2','repliqa','nq','musique')
METHODS={'68 raw':'Conditional Logistic','Multiclass transformed':'Conditional Multiclass Transformed','Fixed':'Fixed','Direct QA':'Direct QA','Detector + HA':'Detector + HA'}

def run(root,maximum=512):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 started=time.monotonic();root=Path(root);out=root/'results/refine81_peak_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert transformers.__version__=='4.57.3'
  execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM)
  print(f'TOTAL ELAPSED {(time.monotonic()-started)/60:.2f} min',flush=True)

def execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM):
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
 started=time.monotonic();errors=[];status={};results=[];cache={};conflicts=set()
 def error(stage,m,h,e):
  errors.append(dict(stage=stage,model=m,heldout=h,error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('ERROR',stage,m,h,repr(e),flush=True)
 def add(k,v):
  if not isinstance(v,str) or str(k).startswith('noop:'):return
  if k in cache and cache[k]!=v:conflicts.add(k)
  else:cache[k]=v
 # Exact edit keys include model, layer, position and delta bytes. Conflicts are regenerated.
 for p in []: # only reuse the verified validation bank below
  if out in p.parents or p.name not in ('Acquisition.csv','Judgments.csv','Labels.csv','Test_Results.csv','Action_Bank.csv'):continue
  try:
   cols=pd.read_csv(p,nrows=0).columns
   if {'edit_key','response'}<=set(cols):
    for r in pd.read_csv(p,usecols=['edit_key','response'],keep_default_na=False).itertuples():add(r.edit_key,r.response)
  except Exception as e:error('cache','all',str(p),e)
 for k in conflicts:cache.pop(k,None)
 print('CACHE',len(cache),'conflicts',len(conflicts),flush=True)
 def publish():
  D.atomic_json(out/'Status.json',status);D.atomic_json(out/'Errors.json',errors)
  tables=[]
  for tag,state in status.items():
   if state=='complete':
    m,h=tag.split('/');t=pd.read_csv(out/m/h/'Sweep.csv');tables.append(t[t.stage.eq(1)].assign(model=m,heldout=h))
  if tables:D.atomic_csv(out/'Summary.csv',pd.concat(tables,ignore_index=True))
  D.atomic_json(out/'Runtime.json',dict(elapsed_seconds=time.monotonic()-started))
  target=root.parent/'ProVAIL_81_Peak_Validation_Results.zip';tmp=target.with_suffix('.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for p in out.rglob('*'):
    if p.suffix in ('.csv','.json'):z.write(p,p.relative_to(out))
  tmp.replace(target)
 for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
  eng=None;mod=None
  try:
   hp,recs,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[p+k+3 for p in pos]
   def hidden(ids):
    ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
    with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
   tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,use_fast=True)
   if tok.pad_token_id is None:tok.pad_token=tok.eos_token
   mod=AutoModelForCausalLM.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok)
   for h in FOLDS:
    dest=out/m/h;dest.mkdir(parents=True,exist_ok=True);tag=m+'/'+h
    try:
     cache.clear();v,n=A.bank(root,m,h,l);ds={};assert all(np.isfinite(d).all() for d in ds.values())
     def plan(q,actions):
      rows=[]
      for r,js in zip(q.itertuples(),actions):
       for j in js:
        s=float(j);key=D.edit_key(m,l,r.id,pos,ds[s]) if s else 'noop:'+r.id
        rows.append(dict(id=r.id,model=m,heldout=h,benchmark=r.benchmark,role=r.role,protocol=r.role,group_id=r.group_id,layer=l,scope=scope,strength=s,action_id=int(round(s*1000)),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key))
      return pd.DataFrame(rows)
     def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])
     def acquire(p,d,smoke=False):
      d.mkdir(parents=True,exist_ok=True);D.atomic_csv(d/'Policy_Plan.csv',p);db=D.DB(d/'generation.sqlite',D.sha([D.filehash(d/'Policy_Plan.csv'),D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
      try:
       done=db.read('edits');unique=p[p.action.eq('Steering')].drop_duplicates('edit_key');reuse=[(r.edit_key,dict(response=cache[r.edit_key])) for r in unique.itertuples() if not smoke and r.edit_key in cache and r.edit_key not in done];db.commit(reuse,[]);done.update(reuse)
       pending=unique[~unique.edit_key.isin(done)].to_dict('records');pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));fast=True
       if pending:
        probe=pending[:2]+pending[-2:];single=[gen([r])[0] for r in probe]
        try:fast=gen(probe)==single
        except Exception:fast=False;gc.collect();torch.cuda.empty_cache()
       D.atomic_json(d/'Parity.json',dict(passed=fast,pending=len(pending),reused=len(reuse)))
       cap=4;last=1;oom=False;streak=0;i=0;start=time.monotonic()
       while i<len(pending):
        batch=pending[i:i+(cap if fast else 1)]
        try:
         seq=gen(batch);assert len(seq)==len(batch)
         vals=[(r['edit_key'],dict(response=tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False))) for r,t in zip(batch,seq)];db.commit(vals,[]);done.update(vals);i+=len(batch);last=len(batch);streak+=1
         if streak>=4:cap=min(maximum,cap+2 if oom else cap*2);streak=0
        except Exception as e:
         gc.collect();torch.cuda.empty_cache()
         if len(batch)>1:cap=max(1,min(last,len(batch)-1) if not oom else len(batch)-2);oom=True;streak=0;continue
         error('generation',m,h,e);i+=1
        D.progress(tag,i,len(pending),start,0,f'batch={len(batch)} cap={cap}')
       valid=p[(p.action!='Steering')|p.edit_key.isin(done)].copy();D.atomic_csv(d/'Pending_Generation.csv',p[~p.index.isin(valid.index)])
       return valid,done
      finally:db.close()
     def judged(p,d,smoke=False):
      valid,done=acquire(p,d,smoke);j=judge_partial(root,d,valid,done)
      if len(j)<len(valid):j=judge_partial(root,d,valid,done)
      D.atomic_csv(d/'Judgments.csv',j);return j
     q=md.iloc[parts[h]['Validation']].sort_values('id').assign(role='Validation');assert q.id.is_unique
     source=root/'results/refine80_fine_v1'/m/h/'Validation_Bank.csv'
     j=pd.read_csv(source,keep_default_na=False);assert set(j.id)==set(q.id) and j.role.eq('Validation').all()
     assert not j.duplicated(['id','strength']).any() and set(j.final_outcome)<=set(G.LABELS)
     bank={float(a):g.copy() for a,g in j.groupby('strength')};assert all(set(g.id)==set(q.id) for g in bank.values()) and 0. in bank
     baseline=bank[0.].set_index('id').final_outcome.isin(GOOD)
     def metric(a):
      g=bank[a].set_index('id').reindex(baseline.index);assert g.final_outcome.notna().all();y=g.final_outcome.isin(GOOD);r=int((~baseline&y).sum());hh=int((baseline&~y).sum());return dict(strength=a,n=len(y),accuracy=float(y.mean()),repair=r,harm=hh,net=r-hh)
     def best():return max(bank,key=lambda a:(metric(a)['net'],-a))
     initial=best();history=[]
     def record(stage,grid):
      for a in sorted(grid):history.append(dict(stage=stage,**metric(a)))
      D.atomic_csv(dest/'Sweep.csv',pd.DataFrame(history))
     # Only requested strengths are reported.
     record(0,list(bank))
     for stage in (1,):
      center=best();ties=sorted(a for a in bank if metric(a)['net']==metric(center)['net'])
      grid=sorted({round(a+d,2) for a in ties for d in (-.01,.01)})
      grid=sorted(set(a for a in grid if 0<=a<=1.0));D.atomic_json(dest/'Candidate_Plan.json',dict(ties=ties,grid=grid,new=[a for a in grid if a not in bank]))
      new=[a for a in grid if a not in bank];print(tag,'ROUND',stage,'center',center,'new',new,flush=True)
      for a in new:ds[a]=D.delta(v[0],n,idx,-1,a)
      # Reuse exact-key prior Validation judgments from the same fold/configuration.
      for a in list(new):
       pp=plan(q,[[a]]*len(q)); wanted=set(pp.edit_key); found={}; bad=set()
       paths=[root/'results/overnight52_v1/full'/f'{m}_L{l}_{scope}'/h/'Acquisition.csv']
       paths += [root/'results/final73_v1'/m/h/'train/Judgments.csv', root/'results/refine79_v1'/m/h/'round1/Judgments.csv',root/'results/refine79_v1'/m/h/'round2/Judgments.csv',root/'results/refine79_v1'/m/h/'round3/Judgments.csv',root/'results/refine79_manual_v1'/m/h/'Validation_Bank.csv',root/'results/refine80_v1'/m/h/'Validation_Bank.csv',root/'results/refine80_v1'/m/h/'round1/Judgments.csv',root/'results/refine80_fine_v1'/m/h/'Validation_Bank.csv']
       for path in set(paths):
        if not path.exists() or out in path.parents:continue
        try:
         t=pd.read_csv(path,keep_default_na=False)
         if 'role' not in t and 'protocol' in t:t['role']=t['protocol']
         if not {'edit_key','response','id','role'}<=set(t):continue
         t=t[t.role.eq('Validation') & t.id.isin(q.id) & t.edit_key.isin(wanted)]
         for r in t.itertuples():
          if r.edit_key in found and found[r.edit_key]!=r.response:bad.add(r.edit_key)
          else:found[r.edit_key]=r.response
        except (ValueError, OSError):continue
       for key,response in found.items():
        if key not in bad:cache[key]=response
       print(tag,'strength',a,'exact cached responses',len(set(found)-bad),'of',len(q),flush=True)
      if new:
       # smoke verifies actual generation and judging on two validation examples
       if stage==1:
        sm=q.head(2);sj=judged(plan(sm,[new[:1]]*len(sm)),dest/'smoke',True);assert len(sj)==len(sm)
       pp=plan(q,[new]*len(q));jj=judged(pp,dest/f'round{stage}');assert len(jj)==len(pp) and not jj.duplicated(['id','strength']).any()
       assert set(jj.final_outcome)<=set(G.LABELS)
       for a,g in jj.groupby('strength'):bank[float(a)]=g.copy()
      record(stage,list(bank));print(tag,'REQUESTED SWEEP',flush=True);print(pd.DataFrame([metric(a) for a in sorted(bank)]).to_string(index=False),flush=True)
     D.atomic_csv(dest/'Validation_Bank.csv',pd.concat(bank.values(),ignore_index=True));D.atomic_json(dest/'Selection.json',dict(initial=metric(initial),selected=metric(best()),tested=grid,tie_break='lower strength',upper_bound=1.0));status[tag]='complete'
    except Exception as e:error('fold',m,h,e);status[tag]='failed';gc.collect();torch.cuda.empty_cache()
    publish()
  except Exception as e:error('model',m,'all',e)
  finally:eng=None;mod=None;gc.collect();torch.cuda.empty_cache()
 publish()

from .provail_frozen78 import judge_partial
