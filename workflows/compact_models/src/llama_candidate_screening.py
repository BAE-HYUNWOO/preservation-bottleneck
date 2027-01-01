import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A,provail_judging as J
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
S=scopes(5); strengths=(.25,.45); good={'CorrectA','AbsU'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def sample(v,seed):
 from scipy.optimize import milp,Bounds,LinearConstraint
 v=v.sort_values('id').reset_index(drop=True);v=v[~v.outcome.str.startswith('Invalid')].reset_index(drop=True)
 rng=np.random.default_rng(seed);n=len(v); targets={'CorrectA':2,'WrongA':2,'AbsA':2,'AnsU':3,'AbsU':3}
 # Hard benchmark and A/U quotas; minimize absolute outcome deviations.
 rows=[];lo=[];hi=[]
 def add(mask,a,b,extra=None):
  x=np.zeros(n+10);x[:n]=mask
  if extra is not None:x[n+extra]=1;x[n+extra+5]=-1
  rows.append(x);lo.append(a);hi.append(b)
 for b in sorted(v.benchmark.unique()):
  for a in (False,True):add((v.benchmark.eq(b)&v.answerable.eq(a)),2,2)
 for i,(o,k) in enumerate(targets.items()):add(v.outcome.eq(o),k,k,i)
 res=milp(np.r_[rng.random(n)*.001,np.ones(10)],integrality=np.ones(n+10),bounds=Bounds(np.zeros(n+10),np.r_[np.ones(n),np.full(10,12)]),constraints=LinearConstraint(np.array(rows),lo,hi))
 assert res.success,res.message
 q=v[np.asarray(res.x[:n])>.5];assert len(q)==12
 return q

def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root);out=root/'results/screen102_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3' and torch.cuda.is_available()
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_csv(paths[2],keep_default_na=False);j=j[j.model=='llama'];reg=pd.read_csv(paths[3]);reg=reg[reg.model=='llama'];assert len(d)==len(j)==len(reg)==3600 and all(x.id.is_unique for x in (d,j,reg))
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 folds=sorted(m.heldout.unique());assert len(folds)==4
 stamp={'inputs':{str(p):sha(p) for p in paths},'code':sha(__file__),'dependencies':{str(p):sha(p) for p in [Path(A.__file__),Path(J.__file__),Path(C.__file__),Path(__file__).parent/'provail_final_intervention.py',Path(__file__).parent/'provail_pilot_design.py',Path(__file__).parent/'provail_scope_core.py',Path(__file__).parent/'provail_pilot_gpu.py']},'hidden':{p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in reg.path.unique()}}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 samples=[];tr={}
 for i,f in enumerate(folds):
  g=m[m.heldout==f];assert g.id.is_unique
  tr[f]=g[g.role=='Train'].id.tolist();va=g[g.role=='Validation'].id.tolist();assert len(tr[f])==1200 and len(va)==600 and not set(tr[f])&set(va)
  assert not d.loc[tr[f]+va].benchmark.eq(f).any()
  samples.append(sample(d.loc[va].reset_index(drop=True),42+i).assign(heldout=f))
 q=pd.concat(samples);q[['heldout','id','benchmark','answerable','outcome']].to_csv(out/'Screening_Samples.csv',index=False)
 q.groupby(['heldout','benchmark','outcome']).size().rename('n').reset_index().to_csv(out/'Sampling_Balance.csv',index=False)
 print(q.groupby(['heldout','outcome']).size().unstack(fill_value=0),flush=True)
 lookup={rid:i for i,rid in enumerate(d.id)}; recs={};bank={};files=[]
 try:
  for p,g in reg.groupby('path'):
   h=h5py.File(p,'r');files.append((h,g));assert h['hidden_states'].shape[1:]==(28,8,3072)
   for r in g.itertuples():
    assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]
    if r.id in set(q.id):recs[r.id]=json.loads(h['records'].asstr()[r.row])
  for l in range(28):
   x=np.empty((len(d),8,3072),np.float32)
   for h,g in files:
    g=g.sort_values('row');rr=g.row.to_numpy();ii=[lookup[i] for i in g.id]
    for k in range(0,len(rr),128):x[ii[k:k+128]]=h['hidden_states'][rr[k:k+128],l]
   for f in folds:
    ids=tr[f];z=x[[lookup[i] for i in ids]];a=d.loc[ids].answerable.to_numpy();ds=d.loc[ids].benchmark.to_numpy();assert a.sum()==600
    v=contrast(z,ds,a,~a,'D1',[],1);n=np.maximum(np.median(np.linalg.norm(z,axis=-1),axis=0),1e-6);assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=-1),1,atol=1e-5)
    bank[f,l]=(v,n)
   print('DIRECTION',l+1,'/28',flush=True)
 finally:
  for h,g in files:h.close()
 np.savez_compressed(out/'Directions.npz',**{f'{f}_{l}_{k}':a for (f,l),pair in bank.items() for k,a in zip(('v','n'),pair)})
 plan=[];edits={}
 for f in folds:
  for l in range(28):
   v,n=bank[f,l]
   for s,pos in S.items():
    for a in strengths:
     edits[f,l,s,a]=(pos,delta(v,n,[p+8 for p in pos],-1,a))
     for rid in q[q.heldout==f].id:plan.append(dict(heldout=f,layer=l,scope=s,strength=a,id=rid))
 for i,r in enumerate(plan):r['key']=str(i)
 assert len(plan)==29568
 pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 done=dict(db.execute('SELECT k,response FROM gen'));pending=[r for r in plan if r['key'] not in done]
 if pending:
  path=Path('/root/rlads_models')/C.MODELS['llama'][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
  if tok.pad_token_id is None:tok.pad_token=tok.eos_token
  mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=Engine(mod,tok)
  for rid,r in recs.items():
   import re
   row=d.loc[rid].to_dict()
   original_template=tok.chat_template
   stored_text=tok.decode(r['prompt_ids'],skip_special_tokens=False)
   date=re.search(r'Today Date: (\d{1,2} [A-Za-z]{3} \d{4})',stored_text)
   assert date is not None, rid
   try:
    tok.chat_template="{% set date_string = '"+date.group(1)+"' %}"+original_template
    p=A.prepare_one(tok,row,'llama',5,mod.config.max_position_embeddings)
    assert p['prompt_ids']==r['prompt_ids'], f'Prompt mismatch after date restoration: {rid}'
    assert p['positions']==r['positions'], f'Position mismatch: {rid}'
   finally:
    tok.chat_template=original_template
  print('PROMPT CONSISTENCY PASS',len(recs),flush=True)
  def gen(batch):return heterogeneous(eng,batch,recs,[edits[r['heldout'],r['layer'],r['scope'],r['strength']] for r in batch])
  pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']))
  parity=[]
  def check(name,items,zero=False):
   ee=[edits[r['heldout'],r['layer'],r['scope'],r['strength']] for r in items]
   if zero:ee=[(pos,np.zeros_like(d)) for pos,d in ee]
   ref=[eng.score(recs[r['id']],int(r['layer']),[e],0,('full',))[0]['generation_ids'] for r,e in zip(items,ee)]
   single=[heterogeneous(eng,[r],recs,[e])[0] for r,e in zip(items,ee)]
   bat=heterogeneous(eng,items,recs,ee)
   for r,a,b,c in zip(items,ref,single,bat):
    row=dict(check=name,id=r['id'],layer=r['layer'],scope=r['scope'],strength=r['strength'],prompt_length=len(recs[r['id']]['prompt_ids']),reference_equal=a==b,batch_equal=b==c,reference_text=tok.decode(a,skip_special_tokens=True),single_text=tok.decode(b,skip_special_tokens=True),batch_text=tok.decode(c,skip_special_tokens=True),reference_ids=a,single_ids=b,batch_ids=c)
    parity.append(row)
    print('PARITY',name,row['reference_equal'],row['batch_equal'],row['single_text'][:100],row['batch_text'][:100],flush=True)
   torch.cuda.empty_cache()
  for probe_idx in (0,len(pending)//2,len(pending)-1):
   anchor=pending[probe_idx]
   same=[r for r in pending if r['id']==anchor['id']]
   check('homogeneous',[same[k] for k in np.linspace(0,len(same)-1,4,dtype=int)])
   length=len(recs[anchor['id']]['prompt_ids'])
   near={}
   for r in pending:
    n=len(recs[r['id']]['prompt_ids'])
    if length/1.12<=n<=length*1.12:
     near.setdefault(r['id'],r)
   mixed=list(near.values())[:4]
   if len(mixed)>=2:
    check('heterogeneous',mixed)
    check('zero_steering',mixed,True)
  (out/'Batch_Parity_Debug.json').write_text(json.dumps(parity,ensure_ascii=False,indent=2))
  assert all(r['reference_equal'] for r in parity),'Singleton reference mismatch'
  print('SINGLETON REFERENCE CHECK PASSED',flush=True)
  ctl=A.AdaptiveBatch(initial=1,maximum=1);i=0;start=time.monotonic();logs=[]
  while i<len(pending):
   batch=pending[i:i+1];low=len(recs[batch[0]['id']]['prompt_ids']);batch=[r for r in batch if len(recs[r['id']]['prompt_ids'])<=low*1.25];t=time.monotonic()
   try:seq=gen(batch)
   except torch.OutOfMemoryError:
    gc.collect();torch.cuda.empty_cache();ctl.oom(len(batch));continue
   vals=[(r['key'],tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False)) for r,s in zip(batch,seq)];db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.commit();done.update(vals);i+=len(batch);ctl.success(len(batch));rate=i/max(time.monotonic()-start,1e-6);logs.append(dict(batch=len(batch),seconds=time.monotonic()-t,rate=rate,completed=len(done)))
   print(f'GEN {len(done)}/29568 ({len(done)/29568:.1%}) {rate:.2f}/s ETA {(29568-len(done))/rate/60:.1f} min batch={len(batch)}->{ctl.cap}',flush=True)
   pd.DataFrame(logs[-1:]).to_csv(out/'Runtime.csv',mode='a',header=not (out/'Runtime.csv').exists(),index=False)
  del eng,mod;gc.collect();torch.cuda.empty_cache()
 assert len(done)==len(plan)
 pd.DataFrame(plan).assign(response=[done[r['key']] for r in plan]).to_csv(out/'Generations.csv',index=False)
 cached={k:json.loads(v) for k,v in db.execute('SELECT k,result FROM judge')};waiting={};keys=[]
 def save(k,v):
  cached[k]=v;db.execute('INSERT OR REPLACE INTO judge VALUES (?,?)',(k,json.dumps(v,ensure_ascii=False)));db.commit()
 for r in plan:
  row=d.loc[r['id']].to_dict();row['original_gold_answers']=[str(x) for x in C.list_value(row['original_gold_answers'])];response=done[r['key']];payload=J.judge_payload(row,response);k=C.digest([J.JUDGE_VERSION,C.JUDGE,J.SYSTEM,payload]);keys.append(k)
  if k in cached:continue
  if response==row['response']:
   v=j.set_index('id').loc[r['id'],'verdict'];save(k,dict(verdict=v,method='baseline_reuse'))
  elif (v:=C.exact(row,response)):save(k,dict(verdict=v,method='python_exact'))
  else:waiting[k]=payload
 print('JUDGE unique API',len(waiting),flush=True)
 if waiting:
  key=J.get_key(root);k=next(iter(waiting));save(k,J.request_judge(key,waiting.pop(k)))
  with ThreadPoolExecutor(max_workers=workers) as pool:
   fs={pool.submit(J.request_judge,key,p):k for k,p in waiting.items()}
   for i,f in enumerate(as_completed(fs),1):
    save(fs[f],f.result())
    if i%16==0:print('JUDGE',i,'/',len(fs),flush=True)
 rows=[]
 for r,k in zip(plan,keys):
  b=d.loc[r['id']];v=cached[k];o=C.outcome(bool(b.answerable),v['verdict']);before=b.outcome in good;after=o in good;rows.append(dict(r,benchmark=b.benchmark,answerable=b.answerable,baseline_outcome=b.outcome,final_outcome=o,response=done[r['key']],correct=after,repair=not before and after,harm=before and not after,judge_key=k,**v))
 df=pd.DataFrame(rows);df.to_csv(out/'Judgments.csv',index=False);g=df.groupby(['heldout','layer','scope','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();assert len(g)==2464 and g.n.eq(12).all();g['net']=g.repair-g.harm;g.to_csv(out/'Candidate_Metrics.csv',index=False)
 rank=g.groupby(['heldout','layer','scope']).agg(best_accuracy=('accuracy','max'),mean_accuracy=('accuracy','mean'),total_harm=('harm','sum')).reset_index().sort_values(['heldout','best_accuracy','mean_accuracy','total_harm','layer','scope'],ascending=[True,False,False,True,True,True]);rank['rank']=rank.groupby('heldout').cumcount()+1;rank.to_csv(out/'Layer_Scope_Ranking.csv',index=False);rank[rank['rank']<=5].to_csv(out/'Top5_Per_Fold.csv',index=False)
 df.groupby(['heldout','layer','scope','strength','baseline_outcome','final_outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Transitions.csv',index=False);db.close()
 archive=root.parent/'ProVAIL_102_Steering_Screening_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):z.write(p,p.name)
  z.write(__file__,'src/llama_candidate_screening.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)
