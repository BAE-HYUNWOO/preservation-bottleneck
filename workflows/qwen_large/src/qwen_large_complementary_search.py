import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .qwen_large_core_acquisition import MODEL, SUFFIX
from .preservation_bottleneck import judging as J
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
 root=Path(root);out=root/'results/qwen8/complement10';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert torch.cuda.is_available()
 from transformers import GenerationConfig
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'data/banks/qwen8/baseline.parquet',root/'data/activations/qwen8/complete.json']
 assert sha(paths[0])=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
 assert sha(paths[1])=='29299ac6af39d1c292377cba17168edf034f29bedd8875998a6fb04dd83b0c6e'
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_parquet(paths[2]);assert len(d)==len(j)==3600 and d.id.is_unique and j.id.is_unique and set(d.id)==set(j.id)
 meta=json.loads(paths[3].read_text());hp=paths[3].parent/'hidden_states.h5'
 assert set(j.baseline_signature)=={meta['signature']}
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 folds=sorted(m.heldout.unique());assert len(folds)==4
 stamp={'inputs':{str(p):sha(p) for p in paths},'code':sha(__file__),'hidden':[hp.stat().st_size,hp.stat().st_mtime_ns], 'model':[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(MODEL.iterdir()) if p.is_file()], 'runtime':[str(torch.__version__),transformers.__version__]}
 prev=root/'results/qwen8/refine4'
 oldstamp=json.loads((prev/'Manifest.json').read_text())
 for k in ('inputs','hidden','model','runtime'):assert json.loads(json.dumps(stamp[k]))==oldstamp[k],k
 stamp['previous']={n:sha(prev/n) for n in ('Manifest.json','Screening_Samples.csv','Layer_Scope_Ranking.csv','Directions.npz','Candidate_Metrics.csv','Judgments.csv')}
 choices=pd.read_csv(prev/'Recommended_Selections.csv');assert len(choices)==4 and choices.heldout.is_unique
 settings={r.heldout:(int(r.layer),r.scope,float(r.strength)) for r in choices.itertuples()}
 grids={(f,l,sc):set(round(i*.05,2) for i in range(1,13))|{peak} for f,(l,sc,peak) in settings.items()}
 oldframes=[]
 for name in ('screening','refine2','refine3','refine4'):
  src=root/'results/qwen8'/name
  st=json.loads((src/'Manifest.json').read_text())
  for k in ('inputs','hidden','model','runtime'):assert st[k]==oldstamp[k],(name,k)
  for n in ('Manifest.json','Judgments.csv','Generations.csv'):stamp['previous'][name+'/'+n]=sha(src/n)
  old=pd.read_csv(src/'Judgments.csv',keep_default_na=False);gg=pd.read_csv(src/'Generations.csv',keep_default_na=False)
  fields=['heldout','layer','scope','strength','id'];assert not old.duplicated(fields).any() and not gg.duplicated(fields).any()
  chk=old.merge(gg,on=fields,suffixes=('_j','_g'),validate='one_to_one');assert len(chk)==len(old)==len(gg) and chk.response_j.eq(chk.response_g).all()
  old['source']=name;oldframes.append(old)
  for f,l,sc in grids:grids[f,l,sc].update(round(float(a),2) for a in old.loc[(old.heldout==f)&(old.layer==l)&(old.scope==sc),'strength'] if 0<float(a)<=.60)
 grids={k:sorted(v) for k,v in grids.items()}
 oldq=pd.read_csv(prev/'Screening_Samples.csv')
 pd.DataFrame([dict(heldout=f,layer=l,scope=s,strength=a) for (f,l,s),aa in grids.items() for a in aa]).to_csv(out/'Strength_Grid.csv',index=False)
 choices.to_csv(out/'Selected_Candidates.csv',index=False)
 sp=out/'Manifest.json' 
 if sp.exists():assert json.loads(sp.read_text())==json.loads(json.dumps(stamp)),'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 samples=[];tr={}
 for i,f in enumerate(folds):
  g=m[m.heldout==f];assert g.id.is_unique
  tr[f]=g[g.role=='Train'].id.tolist();va=g[g.role=='Validation'].id.tolist();assert len(tr[f])==1200 and len(va)==600 and not set(tr[f])&set(va)
  assert not d.loc[tr[f]+va].benchmark.eq(f).any()
  ids=oldq[oldq.heldout==f].id.tolist();assert len(ids)==len(set(ids))==150 and set(ids)<=set(va)
  samples.append(d.loc[ids].assign(heldout=f))
 q=pd.concat(samples);q[['heldout','id','benchmark','answerable','outcome']].to_csv(out/'Screening_Samples.csv',index=False)
 q.groupby(['heldout','benchmark','outcome']).size().rename('n').reset_index().to_csv(out/'Sampling_Balance.csv',index=False)
 print(q.groupby(['heldout','outcome']).size().unstack(fill_value=0),flush=True)
 recs={};bank={}
 with h5py.File(hp,'r') as h:
  ids=h['id'].asstr()[:].tolist();lookup={rid:i for i,rid in enumerate(ids)}
  assert len(lookup)==3600 and set(ids)==set(d.id) and h['done'][:].all() and h.attrs['signature']==meta['signature'] and h['hidden_states'].shape==(3600,36,12,4096)
  for rid in set(q.id):
   r=json.loads(h['records'].asstr()[lookup[rid]]);assert r['prompt_ids'][-9:]==SUFFIX and r['positions']==list(range(len(r['prompt_ids'])-12,len(r['prompt_ids'])));recs[rid]=r
 with np.load(prev/'Directions.npz') as saved:
  for f,l in choices[['heldout','layer']].drop_duplicates().itertuples(index=False,name=None):bank[f,int(l)]=(saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n'])
 print('REUSED DIRECTIONS',len(bank),flush=True)
 np.savez_compressed(out/'Directions.npz',**{f'{f}_{l}_{k}':a for (f,l),pair in bank.items() for k,a in zip(('v','n'),pair)})
 plan=[];edits={}
 for c in choices.itertuples():
  f,l,scope=c.heldout,int(c.layer),c.scope;pos=S[scope];v,n=bank[f,l]
  for a in grids[f,l,scope]:
   edits[f,l,scope,a]=(pos,delta(v,n,[p+12 for p in pos],-1,a))
   for rid in q[q.heldout==f].id:plan.append(dict(heldout=f,layer=l,scope=scope,strength=a,id=rid))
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
  tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);tok.padding_side='left'
  if tok.pad_token_id is None:tok.pad_token=tok.eos_token
  mod=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False).eval();mod.requires_grad_(False)
  assert len(mod.model.layers)==36 and mod.config.hidden_size==4096
  eos=mod.generation_config.eos_token_id or tok.eos_token_id;es=set(eos if isinstance(eos,list) else [eos]);cfg=GenerationConfig(do_sample=False,max_new_tokens=64,use_cache=True,eos_token_id=eos,pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id)
  for rid,r in recs.items():
   text=C.user_content(d.loc[rid].to_dict());render=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False);assert tok(render,add_special_tokens=False)['input_ids']==r['prompt_ids']
  def gen(batch,zero=False,plain=False):
   inp=tok.pad({'input_ids':[recs[r['id']]['prompt_ids'] for r in batch]},padding=True,return_tensors='pt').to('cuda');n=inp.input_ids.shape[1];hooks=[];seen=set();groups={}
   for i,r in enumerate(batch):
    pos,dd=edits[r['heldout'],r['layer'],r['scope'],r['strength']];groups.setdefault(r['layer'],[]).append((i,pos,dd))
   def hook(l):
    def fn(m,a,o):
     if l in seen:return o
     seen.add(l);h=o[0] if isinstance(o,tuple) else o;assert h.shape[1]==n
     if zero:return o
     for i,pos,dd in groups[l]:
      p=[n+j for j in pos];h[i,p]=(h[i,p].float()+torch.as_tensor(dd,device=h.device)).to(h.dtype)
     return o
    return fn
   try:
    if not plain:
     for l in groups:hooks.append(mod.model.layers[l].register_forward_hook(hook(l)))
    with torch.inference_mode():y=mod.generate(**inp,generation_config=cfg,logits_to_keep=1)
   finally:
    for h in hooks:h.remove()
   if not plain:assert seen==set(groups)
   return [A.trim_generated(g,es) for g in y[:,n:].cpu().tolist()]
  pending.sort(key=lambda r:(len(recs[r['id']]['prompt_ids']),r['layer']))
  probes=[pending[0],pending[len(pending)//2],pending[-1]];parity=[]
  for r in probes:
   a=gen([r],plain=True);b=gen([r],zero=True);assert a==b
   parity.append({'id':r['id'],'zero_equal':a==b,'baseline_equal':a[0]==recs[r['id']]['generation_ids']})
  mixed=pending[:4];single=[gen([r])[0] for r in mixed];bat=gen(mixed);parity.append({'batch_equal':[a==b for a,b in zip(single,bat)]})
  (out/'Parity.json').write_text(json.dumps(parity,indent=2));print('PARITY',parity,flush=True)
  ctl=A.AdaptiveBatch(initial=4,maximum=maximum);i=0;start=time.monotonic();logs=[]
  while i<len(pending):
   batch=pending[i:i+ctl.cap];low=len(recs[batch[0]['id']]['prompt_ids']);batch=[r for r in batch if len(recs[r['id']]['prompt_ids'])<=low*1.25];t=time.monotonic()
   try:seq=gen(batch)
   except torch.OutOfMemoryError:
    pass
   else:
    if len(seq)!=len(batch):raise RuntimeError('Generation count mismatch')
    vals=[(r['key'],tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False)) for r,s in zip(batch,seq)];db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.commit();done.update(vals);i+=len(batch);old=ctl.cap;ctl.success(len(batch));rate=i/max(time.monotonic()-start,1e-6)
    if i%100<len(batch) or i==len(pending) or old!=ctl.cap:print(f'[GEN] {len(done)}/{total} ({len(done)/total:.1%}) | {rate:.2f}/s | ETA {(total-len(done))/rate/60:.1f}m | batch={len(batch)}->{ctl.cap}',flush=True)
    pd.DataFrame([dict(batch=len(batch),seconds=time.monotonic()-t,rate=rate,completed=len(done))]).to_csv(out/'Runtime.csv',mode='a',header=not (out/'Runtime.csv').exists(),index=False)
    continue
   gc.collect();torch.cuda.empty_cache();old=ctl.cap;ctl.oom(len(batch));print(f'[OOM] {old}->{ctl.cap}',flush=True);continue
  del mod;gc.collect();torch.cuda.empty_cache()
 assert len(done)==len(plan)
 pd.DataFrame(plan).assign(response=[done[r['key']] for r in plan]).to_csv(out/'Generations.csv',index=False)
 verdicts=j.set_index('id').verdict.to_dict();cached={k:json.loads(v) for k,v in db.execute('SELECT k,result FROM judge')};waiting={};keys=[]
 def save(k,v):
  cached[k]=v;db.execute('INSERT OR REPLACE INTO judge VALUES (?,?)',(k,json.dumps(v,ensure_ascii=False)));db.commit()
 for r in plan:
  row=d.loc[r['id']].to_dict();row['original_gold_answers']=[str(x) for x in C.list_value(row['original_gold_answers'])];response=done[r['key']];payload=J.judge_payload(row,response);k=C.digest([J.JUDGE_VERSION,J.JUDGE,J.SYSTEM,payload]);keys.append(k)
  if k in cached:continue
  if response==row['response']:
   v=verdicts[r['id']];save(k,dict(verdict=v,method='baseline_reuse'))
  elif (v:=J.exact(row,response)):save(k,dict(verdict=v,method='python_exact'))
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
  b=d.loc[r['id']];v=cached[k];o=J.outcome(bool(b.answerable),v['verdict']);before=b.outcome in good;after=o in good;rows.append(dict(r,benchmark=b.benchmark,answerable=b.answerable,baseline_outcome=b.outcome,final_outcome=o,response=done[r['key']],correct=after,repair=not before and after,harm=before and not after,judge_key=k,**v))
 df=pd.DataFrame(rows);df.to_csv(out/'Judgments.csv',index=False);g=df.groupby(['heldout','layer','scope','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();assert len(g)==sum(map(len,grids.values())) and g.n.eq(150).all();g['net']=g.repair-g.harm;g.to_csv(out/'Candidate_Metrics.csv',index=False)
 selected=[]
 for f,(l,scope,peak) in settings.items():
  x=df[df.heldout==f];base=set(q[(q.heldout==f)&q.outcome.isin(good)].id);hits={a:set(t[t.correct].id) for a,t in x.groupby('strength')};nets=g[g.heldout==f].set_index('strength').net.to_dict();covered=base|hits[peak];actions=[0,peak]
  selected.append(dict(heldout=f,K=2,actions=json.dumps(actions),added=peak,additional=len(hits[peak]-base),oracle_correct=len(covered)))
  for K in range(3,7):
   a=min(set(hits)-set(actions),key=lambda a:(-len(hits[a]-covered),-nets[a],a));gain=len(hits[a]-covered);covered|=hits[a];actions.append(a);selected.append(dict(heldout=f,K=K,actions=json.dumps(actions),added=a,additional=gain,oracle_correct=len(covered)))
 pd.DataFrame(selected).to_csv(out/'Complementary_Selections.csv',index=False);print(pd.DataFrame(selected).to_string(index=False))
 df.groupby(['heldout','layer','scope','strength','baseline_outcome','final_outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Transitions.csv',index=False);db.close()
 archive=root.parent/'Qwen3_8B_10_Complement_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):z.write(p,p.name)
  z.write(__file__,'src/qwen_large_complementary_search.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)
