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
 root=Path(root);out=root/'results/qwen8/bidirectional19';out.mkdir(parents=True,exist_ok=True)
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
 prev=root/'results/qwen8/full11'
 oldstamp=json.loads((prev/'Manifest.json').read_text())
 for k in ('inputs','hidden','model','runtime'):assert json.loads(json.dumps(stamp[k]))==oldstamp[k],k
 pilot=root/'results/qwen8/reverse17/Judgments.csv'
 bankpath=prev/'Judgments.csv'
 choices=pd.read_csv(prev/'Selected_Candidates.csv');assert len(choices)==4 and choices.heldout.is_unique
 actions=pd.read_csv(prev/'Complementary_Selections.csv').sort_values('K').groupby('heldout').tail(1)[['heldout','actions']]
 choices=choices.merge(actions,on='heldout',validate='one_to_one')
 stamp['previous']={str(p):sha(p) for p in (pilot,bankpath,prev/'Directions.npz',prev/'Selected_Candidates.csv',prev/'Complementary_Selections.csv')}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==json.loads(json.dumps(stamp)),'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 q=m[m.role.isin(['IID_Test','OOD_Test'])][['heldout','id','role']].merge(d.reset_index(drop=True),on='id',validate='many_to_one')
 assert len(q)==2800 and q.groupby(['heldout','role']).size().to_dict()=={(f,r):n for f in folds for r,n in [('IID_Test',300),('OOD_Test',400)]}
 q=q.sort_values(['heldout','id']);q[['heldout','id','benchmark','answerable','outcome','role']].to_csv(out/'Samples.csv',index=False)
 choices.to_csv(out/'Selected_Candidates.csv',index=False)
 selected,abank=select_actions(choices,pilot,[bankpath],out)
 grids={(r.heldout,int(r.layer),r.scope):selected[r.heldout] for r in choices.itertuples()}
 recs={};bank={}
 with h5py.File(hp,'r') as h:
  ids=h['id'].asstr()[:].tolist();lookup={rid:i for i,rid in enumerate(ids)}
  assert len(lookup)==3600 and set(ids)==set(d.id) and h['done'][:].all() and h.attrs['signature']==meta['signature'] and h['hidden_states'].shape==(3600,36,12,4096)
  records=h['records'].asstr()[:]
  for rid in set(q.id):
   r=json.loads(records[lookup[rid]]);assert r['prompt_ids'][-9:]==SUFFIX and r['positions']==list(range(len(r['prompt_ids'])-12,len(r['prompt_ids'])));recs[rid]=r
 with np.load(prev/'Directions.npz') as saved:
  for f,l in choices[['heldout','layer']].drop_duplicates().itertuples(index=False,name=None):bank[f,int(l)]=(saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n'])
 print('REUSED DIRECTIONS',len(bank),flush=True)
 np.savez_compressed(out/'Directions.npz',**{f'{f}_{l}_{k}':a for (f,l),pair in bank.items() for k,a in zip(('v','n'),pair)})
 plan=[];edits={}
 for c in choices.itertuples():
  f,l,scope=c.heldout,int(c.layer),c.scope;pos=S[scope];v,n=bank[f,l]
  for a in grids[f,l,scope]:
   edits[f,l,scope,a]=(pos,delta(v,n,[p+12 for p in pos],1,a))
   for rid in q[q.heldout==f].id:plan.append(dict(heldout=f,layer=l,scope=scope,strength=a,id=rid))
 for i,r in enumerate(plan):r['key']=str(i)
 total=len(plan);assert total==8400;print("TOTAL",total,flush=True)
 pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 # Reuse semantic judgments by exact payload key, never forward generations.
 for chunk in pd.read_csv(prev/'Judgments.csv',keep_default_na=False,chunksize=4096):
  hit=chunk[chunk.id.isin(set(q.id))]
  db.executemany('INSERT OR IGNORE INTO judge VALUES (?,?)',[(r.judge_key,json.dumps({'verdict':r.verdict,'method':r.method})) for r in hit.itertuples()])
 db.commit()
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
  else:waiting[k]=r['key']
 print('JUDGE unique API',len(waiting),flush=True)
 if waiting:
  key=J.get_key(root);bykey={r['key']:r for r in plan}
  def request(rkey):
   r=bykey[rkey];row=d.loc[r['id']].to_dict();row['original_gold_answers']=[str(x) for x in C.list_value(row['original_gold_answers'])];return J.request_judge(key,J.judge_payload(row,done[rkey]))
  k=next(iter(waiting));save(k,request(waiting.pop(k)))
  with ThreadPoolExecutor(max_workers=workers) as pool:
   items=list(waiting.items());nwait=len(items);i=0
   for offset in range(0,nwait,workers*4):
    fs={pool.submit(request,p):k for k,p in items[offset:offset+workers*4]}
    for f in as_completed(fs):
     save(fs[f],f.result());i+=1
     if i%100==0 or i==nwait:print('JUDGE',i,'/',nwait,flush=True)
 rows=[]
 for r,k in zip(plan,keys):
  b=d.loc[r['id']];v=cached[k];o=J.outcome(bool(b.answerable),v['verdict']);before=b.outcome in good;after=o in good;rows.append(dict(r,benchmark=b.benchmark,answerable=b.answerable,baseline_outcome=b.outcome,final_outcome=o,response=done[r['key']],correct=after,repair=not before and after,harm=before and not after,judge_key=k,**v))
 df=pd.DataFrame(rows).merge(q[['heldout','id','role']],on=['heldout','id'],validate='many_to_one');assert len(df)==8400 and df.groupby(['heldout','id']).size().eq(3).all()
 df['direction']='answer';df.to_csv(out/'Judgments.csv',index=False)
 df.groupby(['heldout','strength','baseline_outcome','final_outcome']).size().rename('count').reset_index().to_csv(out/'Transitions.csv',index=False)
 metrics=df.groupby(['heldout','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();metrics['net']=metrics.repair-metrics.harm;metrics.to_csv(out/'Metrics.csv',index=False)
 metrics.sort_values(['heldout','net','harm','strength'],ascending=[True,False,True,True]).groupby('heldout').head(1).to_csv(out/'Top_Reverse.csv',index=False)
 evaluate_oracles(q,df,abank,out,'qwen8')
 top=pd.read_csv(pilot).groupby(['heldout','strength']).agg(repair=('repair','sum'),harm=('harm','sum')).reset_index();top['net']=top.repair-top.harm
 top=top.sort_values(['heldout','net','harm','strength'],ascending=[True,False,True,True]).groupby('heldout').head(1)
 top.to_csv(out/'Top_Reverse_Validation.csv',index=False)
 # Report source-selected reverse only if evaluated; never substitute a test-selected action.
 fixed=df.merge(top[['heldout','strength']],on=['heldout','strength']);top.assign(evaluated=top.apply(lambda r:r.strength in selected[r.heldout],axis=1)).to_csv(out/'Top_Reverse_Validation.csv',index=False)
 fixed.groupby(['heldout','role']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index().to_csv(out/'Top_Reverse_Test.csv',index=False)
 db.close()
 archive=root.parent/'Qwen3_8B_19_Bidirectional_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):z.write(p,p.name)
  z.write(__file__,'src/qwen_large_core_bidirectional.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)

def select_actions(choices,pilot,bankpaths,out):
 rev=pd.read_csv(pilot); ab=pd.concat([pd.read_csv(p) for p in bankpaths],ignore_index=True)
 keys=['heldout','id','strength']; assert not rev.duplicated(keys).any()
 assert ab.groupby(keys).correct.nunique().max()==1,'Conflicting abstention judgments'
 ab=ab.drop_duplicates(keys); rows=[]; selected={}; budgets=[]
 for c in choices.itertuples():
  f=c.heldout; r=rev[rev.heldout.eq(f)]; assert r.role.eq('Validation').all()
  mat=r.pivot(index='id',columns='strength',values='correct'); assert mat.shape[0]==150 and not mat.isna().any().any()
  base=r.drop_duplicates('id').set_index('id').loc[mat.index].baseline_outcome.isin(good).to_numpy(); covered=base.copy(); chosen=[]
  for step in range(3):
   candidates=[float(a) for a in mat.columns if a not in chosen]
   a=max(candidates,key=lambda a:(int((mat[a].to_numpy() & ~covered).sum()),int(mat[a].sum()-base.sum()),-a))
   gain=int((mat[a].to_numpy() & ~covered).sum());covered |= mat[a].to_numpy();chosen.append(a);rows.append(dict(heldout=f,rank=step+1,strength=a,gain=gain,net=int(mat[a].sum()-base.sum())))
  selected[f]=chosen
  aa=[float(a) for a in json.loads(c.actions) if a>0]; av=ab[ab.heldout.eq(f)&ab.id.isin(mat.index)&ab.strength.isin(aa)].pivot(index='id',columns='strength',values='correct').reindex(mat.index)
  assert set(av.columns)==set(aa) and not av.isna().any().any(),(f,'missing validation bank')
  # Equal positive action budget; baseline zero is always free. Mixed pool may select either sign.
  k=min(len(aa),len(chosen)); pools={'Abstention_matched':{a:av[a].to_numpy() for a in aa},'Answer_matched':{-a:mat[a].to_numpy() for a in chosen},'Bidirectional_matched':{**{a:av[a].to_numpy() for a in aa},**{-a:mat[a].to_numpy() for a in chosen}}}
  for name,pool in pools.items():
   cov=base.copy(); picked=[]
   for step in range(k):
    a=max((a for a in pool if a not in picked),key=lambda a:(int((pool[a]&~cov).sum()),int(pool[a].sum()-base.sum()),-abs(a),a));cov|=pool[a];picked.append(a)
   budgets.append(dict(heldout=f,method=name,actions=json.dumps(picked),budget=k))
  for name,acts in [('Abstention_full',aa),('Answer_full',[-a for a in chosen]),('Bidirectional_full',aa+[-a for a in chosen])]:budgets.append(dict(heldout=f,method=name,actions=json.dumps(acts),budget=len(acts)))
 pd.DataFrame(rows).to_csv(out/'Answer_Selections.csv',index=False);pd.DataFrame(budgets).to_csv(out/'Oracle_Action_Sets.csv',index=False)
 return selected,ab

def evaluate_oracles(q,df,ab,out,model):
 sets=pd.read_csv(out/'Oracle_Action_Sets.csv'); rows=[]
 for c in sets.itertuples():
  b=q[q.heldout.eq(c.heldout)].set_index('id'); base=b.outcome.isin(good); correct=base.copy()
  for a in json.loads(c.actions):
   bank=ab if a>0 else df; z=bank[bank.heldout.eq(c.heldout)&np.isclose(bank.strength,abs(a))&bank.id.isin(b.index)].set_index('id').reindex(b.index)
   assert z.correct.notna().all() and z.index.is_unique,(c.heldout,a)
   correct |= z.correct.astype(bool)
  for rid in b.index:rows.append(dict(model=model,heldout=c.heldout,id=rid,role=b.loc[rid,'role'],answerable=b.loc[rid,'answerable'],method=c.method,budget=c.budget,baseline_correct=bool(base[rid]),correct=bool(correct[rid]),repair=bool(correct[rid] and not base[rid])))
 p=pd.DataFrame(rows);p.to_csv(out/'Oracle_Predictions.csv',index=False)
 for group,name in [(['model','role','method'],'Oracle_Metrics.csv'),(['model','heldout','role','method'],'Oracle_By_Fold.csv')]:
  p.groupby(group).agg(n=('id','size'),accuracy=('correct','mean'),baseline=('baseline_correct','mean'),repair=('repair','sum')).reset_index().to_csv(out/name,index=False)
