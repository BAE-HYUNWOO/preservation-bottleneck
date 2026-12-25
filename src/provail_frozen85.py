from pathlib import Path
import gc,json,time,traceback,sqlite3,zipfile,fcntl
import numpy as np
import pandas as pd
import h5py,joblib
from scipy.special import expit,logit
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
from . import provail_detector71 as G
from .provail_final73 import judge_partial
A=P.A;D=P.D;S=np.array(P.S);GOOD={'CorrectA','AbsU'}
FOLDS=('squad2','repliqa','nq','musique')
METHODS={'68 raw':'Conditional Logistic','Multiclass transformed':'Conditional Multiclass Transformed','Fixed':'Fixed','Direct QA':'Direct QA','Detector + HA':'Detector + HA'}

def run(root,maximum=512):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 root=Path(root);out=root/'results/frozen85_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert transformers.__version__=='4.57.3'
  execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM)

def execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM):
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
 ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 start_all=time.monotonic();errors=[];status={};results=[];cache={};conflicts=set()
 def error(stage,m,h,e):
  errors.append(dict(stage=stage,model=m,heldout=h,error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('ERROR',stage,m,h,repr(e),flush=True)
 def add(k,v):
  if not isinstance(v,str) or str(k).startswith('noop:'):return
  if k in cache and cache[k]!=v:conflicts.add(k)
  else:cache[k]=v
 # Exact edit keys include model, layer, position and delta bytes. Conflicts are regenerated.
 for p in (root/'results').rglob('*.csv'):
  if out in p.parents or p.name not in ('Acquisition.csv','Judgments.csv','Labels.csv','Test_Results.csv','Action_Bank.csv'):continue
  try:
   cols=pd.read_csv(p,nrows=0).columns
   if {'edit_key','response'}<=set(cols):
    for r in pd.read_csv(p,usecols=['edit_key','response'],keep_default_na=False).itertuples():add(r.edit_key,r.response)
  except Exception as e:error('cache','all',str(p),e)
 for k in conflicts:cache.pop(k,None)
 print('CACHE',len(cache),'conflicts',len(conflicts),flush=True)
 def publish():
  f=pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=['model','heldout','protocol','method','before','after']);D.atomic_csv(out/'Item_Results.csv',f);rows=[]
  for key,g in f.groupby(['model','heldout','protocol','method']):
   b=g.before.isin(GOOD);a=g.after.isin(GOOD);expected=300 if key[2]=='IID_Test' else 500
   rows.append(dict(zip(['model','heldout','protocol','method'],key),n=len(g),expected=expected,complete=len(g)==expected,accuracy=100*a.mean() if len(g)==expected else None,macro_f1=100*f1_score(g.gold_a.astype(bool),~g.after.isin(['AbsA','AbsU']),average='macro',labels=[False,True],zero_division=0) if len(g)==expected else None,repair=int((~b&a).sum()),harm=int((b&~a).sum()),net=int(a.sum()-b.sum())))
  D.atomic_csv(out/'Summary.csv',pd.DataFrame(rows));D.atomic_json(out/'Status.json',status);D.atomic_json(out/'Runtime.json',dict(elapsed_seconds=time.monotonic()-start_all))
  target=root.parent/'ProVAIL_85_Llama_Test_Results.zip';tmp=target.with_suffix('.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for p in out.rglob('*'):
    if p.suffix in ('.csv','.json','.joblib'):z.write(p,p.relative_to(out))
  tmp.replace(target)
 for m,l,scope in [('llama',14,'Q1+T')]:
  eng=None;mod=None
  try:
   hp,recs,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[p+k+3 for p in pos]
   def hidden(ids):
    ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
    with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
   tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,use_fast=True)
   if tok.pad_token_id is None:tok.pad_token=tok.eos_token
   mod=AutoModelForCausalLM.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok)
   for h in FOLDS[2:]:
    dest=out/m/h;dest.mkdir(parents=True,exist_ok=True);tag=m+'/'+h
    try:
     from . import provail_validation77 as V
     frozen_dir=root/'results/adaptive83_v1'/m/h
     assert all((frozen_dir/f'Frozen_{method}.joblib').is_file() for method in ('Binary','Multiclass')), f'Missing frozen policies: {frozen_dir}'
     packs=[joblib.load(frozen_dir/f'Frozen_{method}.joblib') for method in ('Binary','Multiclass')]
     S=np.asarray(packs[0]['strengths']);V.S=S
     assert all(np.array_equal(b['strengths'],S) and b['feature']=='hidden_only' for b in packs)
     v,n=A.bank(root,m,h,l);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};assert all(np.isfinite(d).all() for d in ds.values())
     def plan(q,actions):
      rows=[]
      for r,js in zip(q.itertuples(),actions):
       for j in js:
        s=S[j];key=D.edit_key(m,l,r.id,pos,ds[s]) if s else 'noop:'+r.id
        rows.append(dict(id=r.id,model=m,heldout=h,benchmark=r.benchmark,role=r.role,protocol=r.role,group_id=r.group_id,layer=l,scope=scope,strength=s,action_id=int(j),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key))
      return pd.DataFrame(rows)
     def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])
     def acquire(p,d,smoke=False):
      d.mkdir(exist_ok=True);D.atomic_csv(d/'Policy_Plan.csv',p);db=D.DB(d/'generation.sqlite',D.sha([D.filehash(d/'Policy_Plan.csv'),D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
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
        except torch.cuda.OutOfMemoryError as e:
         gc.collect();torch.cuda.empty_cache()
         if len(batch)>1:cap=max(1,min(last,len(batch)-1) if not oom else len(batch)-2);oom=True;streak=0;continue
         raise
        D.progress(tag,i,len(pending),start,0,f'batch={len(batch)} cap={cap}')
       valid=p[(p.action!='Steering')|p.edit_key.isin(done)].copy();D.atomic_csv(d/'Pending_Generation.csv',p[~p.index.isin(valid.index)])
       return valid,done
      finally:db.close()
     def judged(p,d,smoke=False):
      valid,done=acquire(p,d,smoke);j=judge_partial(root,d,valid,done)
      if len(j)<len(valid):j=judge_partial(root,d,valid,done)
      D.atomic_csv(d/'Judgments.csv',j);return j
     q=pd.concat([md.iloc[parts[h][r]].assign(role=r) for r in ('Train','Validation')]).sort_values('id');assert len(q)==1200 and q.id.is_unique
     va=q.role.eq('Validation').to_numpy()
     j=pd.read_csv(root/'results/refine81_peak_v1'/m/h/'Validation_Bank.csv',keep_default_na=False)
     j=j[j.strength.isin(S)].sort_values(['id','strength']);assert len(j)==va.sum()*len(S) and not j.duplicated(['id','strength']).any()
     assert np.array_equal(j.id.to_numpy(),np.repeat(q.id[va].to_numpy(),len(S))) and np.allclose(j.strength,np.tile(S,va.sum()))
     yv=j.final_outcome.isin(GOOD).to_numpy().reshape(va.sum(),len(S)).astype(int)
     fixed_strength=float(packs[0]['selection']['fixed_strength']);assert all(float(b['selection']['fixed_strength'])==fixed_strength for b in packs)
     fixed=int(np.flatnonzero(S==fixed_strength)[0]);selection=[];policies=[];alltest=[];assign=[]
     for pack in packs:
      method=pack['method'];grid=pack['k'];params=pack['params'];bundle=pack['model'];r=pack['selection']
      assert set(pack['train_ids'])==set(q.id[~va]) and set(pack['validation_ids'])==set(q.id[va])
      V.GRIDS={grid:pack['allowed']};assert len(pack['allowed'])==grid and fixed in pack['allowed'] and 0 in pack['allowed']
      z=V.choose(V.B.predict_parts(bundle,hidden(q.id[va])),method,grid,params)
      st=V.stats(yv,z,q.benchmark.to_numpy()[va])[0]
      assert all(st[k]==r[k] for k in ('n','repair','harm','net')), (m,h,method,st,r)
      saved=pd.read_csv(frozen_dir/'Validation_Predictions.csv');saved=saved[(saved.method==method)&(saved.k==grid)&(saved.dim==r['dim'])&np.isclose(saved.C,r['C'])].set_index('id')
      assert saved.index.is_unique and np.allclose(saved.loc[q.id[va],'strength'],S[z])
      policies.append((method,grid,params,bundle,pack['allowed']));selection.append(dict(**r,allowed_strengths=S[pack['allowed']].tolist()))
     D.atomic_json(dest/'Selection.json',json.loads(json.dumps(dict(fixed_strength=fixed_strength,policies=selection),default=lambda x:x.item() if isinstance(x,np.generic) else str(x))))
     print(tag,'FROZEN VALIDATION REPLAY PASS',flush=True)
     for role in ('IID_Test','OOD_Test'):
      t=md.iloc[parts[h][role]].sort_values('id').assign(role=role);assert not set(t.id)&set(q.id) and not set(t.group_id)&set(q.group_id)
      xx=hidden(t.id);choices={'Fixed':np.full(len(t),fixed)}
      for method,grid,params,bundle,allowed in policies:
       V.GRIDS={grid:allowed};choices['Adaptive '+method]=V.choose(V.B.predict_parts(bundle,xx),method,grid,params)
      for name,zz in choices.items():
       pp=plan(t,[[int(a)] for a in zz]);alltest.append(pp);assign.append(pp.assign(method=name))
     pp=pd.concat(alltest).drop_duplicates('edit_key');jj=judged(pp,dest/'test').set_index('edit_key');rows=[]
     for a in pd.concat(assign).itertuples():
      if a.edit_key not in jj.index:continue
      r=jj.loc[a.edit_key];rows.append(dict(model=m,heldout=h,protocol=a.role,id=a.id,method=a.method,gold_a=r.gold_a,before=r.baseline_outcome,after=r.final_outcome,response=r.response,strength=a.strength))
     for role in ('IID_Test','OOD_Test'):
      t=md.iloc[parts[h][role]].sort_values('id');f=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert f.index.is_unique and set(f.index)==set(t.id)
      for r in t.itertuples():
       b=base.loc[(m,r.id)];flag=f.loc[r.id].pred=='U'
       for method in ('Direct QA','Detector + HA'):
        abstain=flag and method=='Detector + HA';rows.append(dict(model=m,heldout=h,protocol=role,id=r.id,method=method,gold_a=r.answerable,before=b.outcome,after=('AbsA' if r.answerable else 'AbsU') if abstain else b.outcome,response='ABSTAIN' if abstain else b.response,strength=0.))
     frame=pd.DataFrame(rows);D.atomic_csv(dest/'Results.csv',frame);results.append(frame);assert not frame.duplicated(['protocol','method','id']).any();status[tag]='complete' if len(frame)==4000 else 'partial'
    except Exception as e:error('fold',m,h,e);status[tag]='failed';gc.collect();torch.cuda.empty_cache()
    publish()
  except Exception as e:error('model',m,'all',e)
  finally:eng=None;mod=None;gc.collect();torch.cuda.empty_cache()
 publish()

 assert len(status)==2 and all(v=='complete' for v in status.values()), 'Incomplete test; inspect Errors.json and rerun'
 print('TOTAL ELAPSED MINUTES',round((time.monotonic()-start_all)/60,2),flush=True)
