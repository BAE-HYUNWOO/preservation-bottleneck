import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A,provail_judging as J
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
S=scopes(5); strengths=(.15,.25,.35,.45,.55); good={'CorrectA','AbsU'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def select_candidates(g):
 rank=g.groupby(['heldout','layer','scope']).agg(max_net=('net','max'),sum_net=('net','sum'),total_harm=('harm','sum')).reset_index()
 rank['rank']=rank.groupby('heldout').max_net.rank(method='min',ascending=False).astype(int)
 rank=rank.sort_values(['heldout','rank','sum_net','total_harm','layer','scope'],ascending=[True,True,False,True,True,True])
 choices={};grids={};peaks={}
 for f,h in rank.groupby('heldout'):
  choices[f]=h[h['rank']==1].copy()
  for c in choices[f].itertuples():
   k=(f,int(c.layer),c.scope);v=g[(g.heldout==f)&(g.layer==c.layer)&(g.scope==c.scope)]
   p=sorted({round(float(a),2) for a in v[v.net==c.max_net].strength});peaks[k]=p
   grids[k]=p
 return rank,choices,grids,peaks

def sample(v,seed,old):
 from scipy.optimize import milp,Bounds,LinearConstraint
 v=v.sort_values('id').reset_index(drop=True);v=v[~v.outcome.str.startswith('Invalid')].reset_index(drop=True)
 assert set(old)<=set(v.id) and len(old)==72
 rng=np.random.default_rng(seed);n=len(v); targets={'CorrectA':25,'WrongA':25,'AbsA':25,'AnsU':38,'AbsU':37}
 rows=[];lo=[];hi=[]
 def add(mask,a,b,extra=None):
  x=np.zeros(n+10);x[:n]=mask
  if extra is not None:x[n+extra]=1;x[n+extra+5]=-1
  rows.append(x);lo.append(a);hi.append(b)
 for b in sorted(v.benchmark.unique()):
  for a in (False,True):add(v.benchmark.eq(b)&v.answerable.eq(a),25,25)
 for i,(o,k) in enumerate(targets.items()):add(v.outcome.eq(o),k,k,i)
 lb=np.r_[v.id.isin(old).astype(int),np.zeros(10)]
 res=milp(np.r_[rng.random(n)*.001,np.ones(10)],integrality=np.ones(n+10),bounds=Bounds(lb,np.r_[np.ones(n),np.full(10,150)]),constraints=LinearConstraint(np.array(rows),lo,hi))
 assert res.success,res.message
 q=v[np.asarray(res.x[:n])>.5];assert len(q)==150 and set(old)<=set(q.id)
 return q

def run(root=C.ROOT,maximum=1,workers=32):
 root=Path(root);out=root/'results/complement114_150_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3' and torch.cuda.is_available() and maximum==1
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_csv(paths[2],keep_default_na=False);j=j[j.model=='llama'];reg=pd.read_csv(paths[3]);reg=reg[reg.model=='llama'];assert len(d)==len(j)==len(reg)==3600 and all(x.id.is_unique for x in (d,j,reg))
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 folds=sorted(m.heldout.unique());assert len(folds)==4
 stamp={'inputs':{str(p):sha(p) for p in paths},'code':sha(__file__),'dependencies':{str(p):sha(p) for p in [Path(A.__file__),Path(J.__file__),Path(C.__file__),Path(__file__).parent/'provail_final_intervention.py',Path(__file__).parent/'provail_pilot_design.py',Path(__file__).parent/'provail_scope_core.py',Path(__file__).parent/'provail_pilot_gpu.py']},'hidden':{p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in reg.path.unique()}}
 stamp['execution']={'maximum':maximum,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'batch_policy':'singleton_v1','reuse_104':True}
 prev=root/'results/refine104_fine_v1';directions=root/'results/screen102_v1/Directions.npz'
 stamp['previous']={n:sha(prev/n) for n in ('Manifest.json','Screening_Samples.csv','Candidate_Metrics.csv','Judgments.csv','Generation_Provenance.csv')};stamp['directions']=sha(directions)
 stamp['sample150']=sha(root/'results/refine105_v1/Screening_Samples.csv');stamp['reuse_sources']={name:sha(root/'results'/name/'Judgments.csv') for name in ['refine103_guarded_v1','refine104_fine_v1','refine105_v1','adaptive106_v1']}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 oldq=pd.read_csv(prev/'Screening_Samples.csv');q=pd.read_csv(root/'results/refine105_v1/Screening_Samples.csv');assert q.groupby('heldout').size().eq(150).all() and not q.duplicated(['heldout','id']).any();assert set(zip(oldq.heldout,oldq.id))<=set(zip(q.heldout,q.id));stamp_sample=sha(root/'results/refine105_v1/Screening_Samples.csv')
 q=d.loc[q.id].reset_index(drop=True).assign(heldout=q.heldout.to_numpy())
 settings={'musique':(8,'T4',.43),'nq':(14,'T1',.43),'repliqa':(12,'Q1+T',.56),'squad2':(14,'T2',.44)}
 sources=['refine103_guarded_v1','refine104_fine_v1','refine105_v1','adaptive106_v1']
 fields=['heldout','layer','scope','strength','id'];parts=[]
 for name in sources:
  p=root/'results'/name;manifest=json.loads((p/'Manifest.json').read_text())
  for k in ('inputs','dependencies','hidden'):assert manifest[k]==stamp[k],(name,k)
  if 'directions' in manifest:assert manifest['directions']==sha(directions)
  else:assert manifest['previous']['Directions.npz']==sha(directions),name
  assert pd.read_csv(p/'Generation_Provenance.csv').batch.eq(1).all(),name
  x=pd.read_csv(p/'Judgments.csv',keep_default_na=False);x['source']=name;x.strength=x.strength.round(8);parts.append(x)
 allold=pd.concat(parts,ignore_index=True);old=allold.drop_duplicates(fields,keep='last')
 conflicts=allold.groupby(fields).agg(responses=('response','nunique'),verdicts=('verdict','nunique')).reset_index();conflicts=conflicts[(conflicts.responses>1)|(conflicts.verdicts>1)]
 allold.merge(conflicts,on=fields).to_csv(out/'Cache_Conflicts.csv',index=False)
 choices={};grids={}
 for f,(l,scope,peak) in settings.items():
  choices[f]=pd.DataFrame([dict(layer=l,scope=scope)])
  x=old[(old.heldout==f)&(old.layer==l)&(old.scope==scope)&old.strength.between(.000001,.60)]
  grids[f,l,scope]=sorted(set(x.strength)|{i/100 for i in range(5,61,5)}|{peak})
 q[['heldout','id','benchmark','answerable','outcome']].to_csv(out/'Screening_Samples.csv',index=False)
 lookup={rid:i for i,rid in enumerate(d.id)}; recs={};bank={};files=[]
 try:
  for p,g in reg.groupby('path'):
   h=h5py.File(p,'r');files.append((h,g));assert h['hidden_states'].shape[1:]==(28,8,3072)
   for r in g.itertuples():
    assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]
    if r.id in set(q.id):recs[r.id]=json.loads(h['records'].asstr()[r.row])
 finally:
  for h,g in files:h.close()
 assert set(recs)==set(q.id)
 with np.load(directions) as saved:
  for f in folds:
   for l in choices[f].layer.unique():bank[f,int(l)]=(saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n'])
 print('REUSED DIRECTIONS',len(bank),flush=True)
 plan=[];edits={}
 for f in folds:
  for c in choices[f].itertuples():
   l=int(c.layer);s=c.scope;pos=S[s];v,n=bank[f,l]
   for a in grids[f,l,s]:
    edits[f,l,s,a]=(pos,delta(v,n,[p+8 for p in pos],-1,a))
    for rid in q[q.heldout==f].id:plan.append(dict(heldout=f,layer=l,scope=s,strength=a,id=rid))
 for i,r in enumerate(plan):r['key']=str(i)
 total=sum(map(len,grids.values()))*150
 assert len(plan)==total
 assert len({(r['heldout'],r['layer'],r['scope'],r['strength'],r['id']) for r in plan})==total
 pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 fields=['heldout','layer','scope','strength','id'];oldmap={tuple(getattr(r,k) for k in fields):r.response for r in old.itertuples()}
 reuse=[(r['key'],oldmap[tuple(r[k] for k in fields)]) for r in plan if tuple(r[k] for k in fields) in oldmap]
 pd.DataFrame([dict(key=r["key"],source=oldmap.get(tuple(r[k] for k in fields)) is not None) for r in plan]).to_csv(out/"Reuse_Flags.csv",index=False)
 db.executemany('INSERT OR IGNORE INTO gen VALUES (?,?)',reuse)
 # Reuse verdict by exact judge payload hash; retain original method.
 for rr in old.drop_duplicates('judge_key',keep='last').itertuples():
  db.execute('INSERT OR IGNORE INTO judge VALUES (?,?)',(rr.judge_key,json.dumps({'verdict':rr.verdict,'method':rr.method})))
 db.execute('CREATE TABLE IF NOT EXISTS provenance (k TEXT PRIMARY KEY, batch INTEGER, source TEXT)');db.executemany('INSERT OR IGNORE INTO provenance VALUES (?,1,?)',[(k,'latest_compatible_reuse') for k,_ in reuse])
 db.commit();print('REUSED GENERATIONS',len(reuse),'TOTAL',total,flush=True)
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
  for r in pending[:2]+pending[-2:]:
   e=edits[r['heldout'],r['layer'],r['scope'],r['strength']]
   assert eng.score(recs[r['id']],int(r['layer']),[e],0,('full',))[0]['generation_ids']==gen([r])[0]
  # Conservative semantic guard: identical decoded text after whitespace normalization.
  # Any other difference is rejected, even if it might be semantically equivalent.
  def norm(ids):return ' '.join(tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).split())
  def compare(items,seq,indices):
   return [dict(key=items[k]['key'],single=norm(gen([items[k]])[0]),batch=norm(seq[k])) for k in indices]
  def audit(rows,cap,phase):
   for r in rows:r.update(cap=cap,phase=phase,equal=r['single']==r['batch'])
   with (out/'Parity_Guard.jsonl').open('a') as fp:
    for r in rows:fp.write(json.dumps(r,ensure_ascii=False)+'\n')
   return all(r['equal'] for r in rows)
  rng=np.random.default_rng(10342)
  cap=1
  # Test actual batch sizes across short, medium and long prompts, 8 sentinels each.
  for size in [2,4,8,16,32,64,128,256,512]:
   if size>maximum or size>len(pending):break
   passed=True
   for start_idx in (0,max(0,(len(pending)-size)//2),len(pending)-size):
    items=pending[start_idx:start_idx+size]
    try:seq=gen(items)
    except torch.OutOfMemoryError:
     gc.collect();torch.cuda.empty_cache();passed=False;break
    ix=sorted(rng.choice(len(items),size=min(8,len(items)),replace=False).tolist())
    if not audit(compare(items,seq,ix),size,'preflight'):passed=False;break
   print('GUARD PREFLIGHT',size,passed,flush=True)
   if not passed:break
   cap=size
  (out/'Guard_Cap.json').write_text(json.dumps({'cap':cap,'criterion':'normalized decoded text equality','sampled_only':True}))
  i=0;start=time.monotonic()
  while i<len(pending):
   batch=pending[i:i+cap];low=len(recs[batch[0]['id']]['prompt_ids']);batch=[r for r in batch if len(recs[r['id']]['prompt_ids'])<=low*1.25];t=time.monotonic()
   try:seq=gen(batch)
   except torch.OutOfMemoryError:
    gc.collect();torch.cuda.empty_cache()
    if cap==1:raise
    cap=max(1,cap//2);continue
   if len(batch)>1:
    ix=sorted(rng.choice(len(batch),size=min(4,len(batch)),replace=False).tolist())
    if not audit(compare(batch,seq,ix),len(batch),'runtime'):
     cap=max(1,len(batch)//2);print('GUARD REJECT; retry',cap,flush=True);continue
   assert len(seq)==len(batch)
   vals=[(r['key'],tok.decode(v,skip_special_tokens=True,clean_up_tokenization_spaces=False)) for r,v in zip(batch,seq)]
   db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.executemany('INSERT INTO provenance VALUES (?,?,?)',[(k,len(batch),'114_singleton') for k,_ in vals]);db.commit();done.update(vals);i+=len(batch)
   rate=i/max(time.monotonic()-start,1e-6)
   print(f'GEN {len(done)}/{total} ({len(done)/total:.1%}) {rate:.2f}/s ETA {(total-len(done))/rate/60:.1f} min batch={len(batch)} cap={cap}',flush=True)
   pd.DataFrame([dict(batch=len(batch),seconds=time.monotonic()-t,rate=rate,completed=len(done))]).to_csv(out/'Runtime.csv',mode='a',header=not (out/'Runtime.csv').exists(),index=False)
  del eng,mod;gc.collect();torch.cuda.empty_cache()
 assert len(done)==len(plan)
 provenance=pd.read_sql_query('SELECT * FROM provenance',db);assert len(provenance)==len(plan);provenance.to_csv(out/'Generation_Provenance.csv',index=False)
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
 df=pd.DataFrame(rows);df.to_csv(out/'Judgments.csv',index=False);g=df.groupby(['heldout','layer','scope','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();assert g.n.eq(150).all();g['net']=g.repair-g.harm;g.to_csv(out/'Candidate_Metrics.csv',index=False)
 selected=[]
 for f,(l,scope,peak) in settings.items():
  x=df[df.heldout==f];base=set(q[(q.heldout==f)&q.outcome.isin(good)].id);hits={a:set(t[t.correct].id) for a,t in x.groupby('strength')};nets=g[g.heldout==f].set_index('strength').net.to_dict();covered=base|hits[peak];actions=[0,peak]
  selected.append(dict(heldout=f,K=2,actions=json.dumps(actions),added=peak,additional=len(hits[peak]-base),oracle_correct=len(covered)))
  for K in range(3,7):
   a=min(set(hits)-set(actions),key=lambda a:(-len(hits[a]-covered),-nets[a],a));gain=len(hits[a]-covered);covered|=hits[a];actions.append(a);selected.append(dict(heldout=f,K=K,actions=json.dumps(actions),added=a,additional=gain,oracle_correct=len(covered)))
 pd.DataFrame(selected).to_csv(out/'Complementary_Selections.csv',index=False);print(pd.DataFrame(selected).to_string(index=False))
 df.groupby(['heldout','layer','scope','strength','baseline_outcome','final_outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Transitions.csv',index=False);db.close()
 archive=root.parent/'ProVAIL_114_Complement_150_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz','.jsonl'):z.write(p,p.name)
  z.write(__file__,'src/llama_complementary_search.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)
