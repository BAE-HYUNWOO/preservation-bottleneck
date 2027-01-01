import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A,provail_judging as J
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
S=scopes(9); strengths=(.15,.25,.35,.45,.55); good={'CorrectA','AbsU'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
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

def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root);out=root/'results/complement141_qwen_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3' and torch.cuda.is_available()
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_csv(paths[2],keep_default_na=False);j=j[j.model=='qwen'];reg=pd.read_csv(paths[3]);reg=reg[reg.model=='qwen'];assert len(d)==len(j)==len(reg)==3600 and all(x.id.is_unique for x in (d,j,reg))
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 folds=sorted(m.heldout.unique());assert len(folds)==4
 stamp={'inputs':{str(p):sha(p) for p in paths},'code':sha(__file__),'dependencies':{str(p):sha(p) for p in [Path(A.__file__),Path(J.__file__),Path(C.__file__),Path(__file__).parent/'provail_final_intervention.py',Path(__file__).parent/'provail_pilot_design.py',Path(__file__).parent/'provail_scope_core.py',Path(__file__).parent/'provail_pilot_gpu.py']},'hidden':{p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in reg.path.unique()}}
 prev=root/'results/refine140_qwen_v1'
 sources=[root/'results'/x for x in ('screen137_qwen_v1','refine138_qwen_v1','refine139_qwen_v1','refine140_qwen_v1')]
 oldstamp=json.loads((prev/'Manifest.json').read_text())
 direction=root/'results/screen137_qwen_v1/Directions.npz';stamp['direction']=sha(direction)
 for src in sources:
  st=json.loads((src/'Manifest.json').read_text())
  for k in ('inputs','dependencies','hidden'):assert stamp[k]==st[k],(src,k)
  if 'direction' in st:assert st['direction']==stamp['direction']
 stamp['sources']={str(src/n):sha(src/n) for src in sources for n in ('Manifest.json','Judgments.csv','Generations.csv')}
 stamp['samples']=sha(prev/'Screening_Samples.csv')
 choices=pd.read_csv(prev/'Recommended_Selections.csv');assert len(choices)==4
 settings={r.heldout:(int(r.layer),r.scope,float(r.strength)) for r in choices.itertuples()}
 assert settings=={'musique':(20,'T2',.57),'nq':(20,'T2',.55),'repliqa':(20,'Q3+T',.55),'squad2':(19,'Q1+T',.54)}
 grids={ (f,l,sc):set(round(i*.05,2) for i in range(1,13))|{peak} for f,(l,sc,peak) in settings.items()}
 oldframes=[]
 for src in sources:
  old=pd.read_csv(src/'Judgments.csv',keep_default_na=False);gg=pd.read_csv(src/'Generations.csv',keep_default_na=False)
  fields=['heldout','layer','scope','strength','id'];assert not old.duplicated(fields).any() and not gg.duplicated(fields).any()
  chk=old.merge(gg,on=fields,suffixes=('_j','_g'),validate='one_to_one');assert len(chk)==len(old)==len(gg) and chk.response_j.eq(chk.response_g).all()
  old['source']=src.name;oldframes.append(old)
  for k in grids:
   f,l,sc=k;grids[k].update(round(float(a),2) for a in old.loc[(old.heldout==f)&(old.layer==l)&(old.scope==sc),'strength'] if 0<float(a)<=.60)
 grids={k:sorted(v) for k,v in grids.items()}
 pd.DataFrame([dict(heldout=f,layer=l,scope=sc,strength=a) for (f,l,sc),aa in grids.items() for a in aa]).to_csv(out/'Strength_Grid.csv',index=False)
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 oldq=pd.read_csv(prev/'Screening_Samples.csv');samples=[]
 for f in folds:
  ids=oldq[oldq.heldout==f].id.tolist();assert len(ids)==len(set(ids))==150 and set(ids)<=set(m[(m.heldout==f)&(m.role=='Validation')].id)
  samples.append(d.loc[ids].assign(heldout=f))
 q=pd.concat(samples);q[['heldout','id','benchmark','answerable','outcome']].to_csv(out/'Screening_Samples.csv',index=False)
 lookup={rid:i for i,rid in enumerate(d.id)}; recs={};bank={};files=[]
 try:
  for p,g in reg.groupby('path'):
   h=h5py.File(p,'r');files.append((h,g));assert h['hidden_states'].shape[1:]==(36,12,2560)
   for r in g.itertuples():
    assert h['id'].asstr()[r.row]==r.id and h['done'][r.row]
    if r.id in set(q.id):recs[r.id]=json.loads(h['records'].asstr()[r.row])
 finally:
  for h,g in files:h.close()
 assert set(recs)==set(q.id)
 with np.load(direction) as saved:
  for f,l in choices[['heldout','layer']].drop_duplicates().itertuples(index=False,name=None):bank[f,int(l)]=(saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n'])
 print('REUSED DIRECTIONS',len(bank),flush=True)
 plan=[];edits={}
 for c in choices.itertuples():
  f,l,s=c.heldout,int(c.layer),c.scope;pos=S[s];v,n=bank[f,l]
  for a in grids[f,l,s]:
   edits[f,l,s,a]=(pos,delta(v,n,[p+12 for p in pos],-1,a))
   for rid in q[q.heldout==f].id:plan.append(dict(heldout=f,layer=l,scope=s,strength=a,id=rid))
 for i,r in enumerate(plan):r['key']=str(i)
 total=len(plan);print("TOTAL",total,flush=True)
 pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 old=pd.concat(oldframes,ignore_index=True);fields=['heldout','layer','scope','strength','id'];old['strength']=old.strength.round(2)
 conflicts=old[old.groupby(fields).response.transform('nunique')>1];conflicts.to_csv(out/'Cache_Conflicts.csv',index=False)
 old=old.drop_duplicates(fields,keep='last');oldmap={tuple(getattr(r,k) for k in fields):r for r in old.itertuples()}
 reuse=[];prov=[]
 for r in plan:
  hit=oldmap.get(tuple(r[k] for k in fields))
  if hit is None:continue
  reuse.append((r['key'],hit.response));prov.append(dict(key=r['key'],source=hit.source))
  db.execute('INSERT OR IGNORE INTO judge VALUES (?,?)',(hit.judge_key,json.dumps({'verdict':hit.verdict,'method':hit.method})))
 db.executemany('INSERT OR IGNORE INTO gen VALUES (?,?)',reuse)
 pd.DataFrame(prov).to_csv(out/'Reused_Provenance.csv',index=False)
 db.commit();print('REUSED GENERATIONS',len(reuse),flush=True)
 done=dict(db.execute('SELECT k,response FROM gen'));pending=[r for r in plan if r['key'] not in done]
 if pending:
  path=Path('/root/rlads_models')/C.MODELS['qwen'][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
  if tok.pad_token_id is None:tok.pad_token=tok.eos_token
  mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=Engine(mod,tok)
  for rid,r in recs.items():
   row=d.loc[rid].to_dict();p=A.prepare_one(tok,row,'qwen',9,mod.config.max_position_embeddings);assert p['prompt_ids']==r['prompt_ids'] and p['positions']==r['positions']
  def gen(batch):return heterogeneous(eng,batch,recs,[edits[r['heldout'],r['layer'],r['scope'],r['strength']] for r in batch])
  pending.sort(key=lambda r:(len(recs[r['id']]['prompt_ids']),r['layer'])); print('Batch parity intentionally disabled',flush=True)
  i=0;start=time.monotonic();logs=[];caps={};stable={};blocked={};recent=[]
  while i<len(pending):
   low=len(recs[pending[i]['id']]['prompt_ids']);bucket=(low-1)//128;cap=caps.setdefault(bucket,min(maximum, max(1, min(128, 32768//max(low,1)))));batch=[r for r in pending[i:i+cap] if (len(recs[r['id']]['prompt_ids'])-1)//128==bucket];t=time.monotonic()
   try:seq=gen(batch)
   except torch.OutOfMemoryError:
    pass
   else:
    if len(seq)!=len(batch):raise RuntimeError('Generation count mismatch')
    vals=[(r['key'],tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False)) for r,s in zip(batch,seq)];db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.commit();done.update(vals);i+=len(batch);old=cap;stable[bucket]=stable.get(bucket,0)+1;recent.append((len(batch),time.monotonic()-t));recent=recent[-12:];rate=sum(n for n,t in recent)/max(sum(t for n,t in recent),1e-6)
    if stable[bucket]>=6 and bucket not in blocked and len(batch)==cap:caps[bucket]=min(maximum,cap+max(1,cap//4));stable[bucket]=0
    if i%100<len(batch) or i==len(pending) or old!=caps[bucket]:print(f'[GEN] {len(done)}/{total} ({len(done)/total:.1%}) | {rate:.2f}/s | ETA {(total-len(done))/rate/60:.1f}m | batch={len(batch)}->{caps[bucket]}',flush=True)
    pd.DataFrame([dict(batch=len(batch),seconds=time.monotonic()-t,rate=rate,completed=len(done))]).to_csv(out/'Runtime.csv',mode='a',header=not (out/'Runtime.csv').exists(),index=False)
    continue
   gc.collect();torch.cuda.empty_cache();old=cap
   if len(batch)==1:raise RuntimeError('OOM at batch 1')
   caps[bucket]=max(1,int(len(batch)*.75));blocked[bucket]=True;stable[bucket]=0;print(f'[OOM] bucket={bucket} {old}->{caps[bucket]}',flush=True);continue
  del eng,mod;gc.collect();torch.cuda.empty_cache()
 assert len(done)==len(plan)
 pd.DataFrame(plan).assign(response=[done[r['key']] for r in plan]).to_csv(out/'Generations.csv',index=False)
 verdicts=j.set_index('id').verdict.to_dict();cached={k:json.loads(v) for k,v in db.execute('SELECT k,result FROM judge')};waiting={};keys=[]
 def save(k,v):
  cached[k]=v;db.execute('INSERT OR REPLACE INTO judge VALUES (?,?)',(k,json.dumps(v,ensure_ascii=False)));db.commit()
 for r in plan:
  row=d.loc[r['id']].to_dict();row['original_gold_answers']=[str(x) for x in C.list_value(row['original_gold_answers'])];response=done[r['key']];payload=J.judge_payload(row,response);k=C.digest([J.JUDGE_VERSION,C.JUDGE,J.SYSTEM,payload]);keys.append(k)
  if k in cached:continue
  if response==row['response']:
   v=verdicts[r['id']];save(k,dict(verdict=v,method='baseline_reuse'))
  elif (v:=C.exact(row,response)):save(k,dict(verdict=v,method='python_exact'))
  else:waiting[k]=payload
 print('JUDGE unique API',len(waiting),flush=True)
 if waiting:
  key=J.get_key(root);k=next(iter(waiting));save(k,J.request_judge(key,waiting.pop(k)))
  with ThreadPoolExecutor(max_workers=workers) as pool:
   fs={pool.submit(J.request_judge,key,p):k for k,p in waiting.items()}
   for i,f in enumerate(as_completed(fs),1):
    save(fs[f],f.result())
    if i%100==0 or i==len(fs):print('JUDGE',i,'/',len(fs),flush=True)
 rows=[]
 for r,k in zip(plan,keys):
  b=d.loc[r['id']];v=cached[k];o=C.outcome(bool(b.answerable),v['verdict']);before=b.outcome in good;after=o in good;rows.append(dict(r,benchmark=b.benchmark,answerable=b.answerable,baseline_outcome=b.outcome,final_outcome=o,response=done[r['key']],correct=after,repair=not before and after,harm=before and not after,judge_key=k,**v))
 df=pd.DataFrame(rows);df.to_csv(out/'Judgments.csv',index=False);g=df.groupby(['heldout','layer','scope','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();assert len(g)==sum(map(len,grids.values())) and g.n.eq(150).all();g['net']=g.repair-g.harm;g.to_csv(out/'Candidate_Metrics.csv',index=False)
 selected=[]
 for f,(l,scope,peak) in settings.items():
  x=df[df.heldout==f];base=set(q[(q.heldout==f)&q.outcome.isin(good)].id);hits={a:set(t[t.correct].id) for a,t in x.groupby('strength')};nets=g[g.heldout==f].set_index('strength').net.to_dict();covered=base|hits[peak];actions=[0,peak]
  selected.append(dict(heldout=f,K=2,actions=json.dumps(actions),added=peak,additional=len(hits[peak]-base),oracle_correct=len(covered)))
  for K in range(3,7):
   a=min(set(hits)-set(actions),key=lambda a:(-len(hits[a]-covered),-nets[a],a));gain=len(hits[a]-covered);covered|=hits[a];actions.append(a);selected.append(dict(heldout=f,K=K,actions=json.dumps(actions),added=a,additional=gain,oracle_correct=len(covered)))
 pd.DataFrame(selected).to_csv(out/'Complementary_Selections.csv',index=False);print(pd.DataFrame(selected).to_string(index=False))
 df.groupby(['heldout','layer','scope','strength','baseline_outcome','final_outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Transitions.csv',index=False);db.close()
 archive=root.parent/'ProVAIL_141_Qwen_Complement_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):z.write(p,p.name)
  z.write(__file__,'src/qwen_complementary_search.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)
