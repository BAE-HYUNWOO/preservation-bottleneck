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
 rank=g.groupby(['heldout','layer','scope']).net.max().reset_index(name='max_net')
 choices={};grids={};peaks={};actions={}
 from decimal import Decimal,ROUND_HALF_UP
 for f,h in rank.groupby('heldout'):
  win=h[h.max_net==h.max_net.max()];assert len(win)==1,win
  c=next(win.itertuples());k=(f,int(c.layer),c.scope)
  v=g[(g.heldout==f)&(g.layer==c.layer)&(g.scope==c.scope)]
  p=float(v[v.net==c.max_net].strength.min());peaks[k]=[p];choices[f]=win
  vals=[0,p]+[float((Decimal(str(p))*Decimal(t)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)) for t in ('.5','1.5','.75','1.25')]
  assert len(set(vals))==6
  grids[k]=sorted(vals[1:]);actions[f]=vals
 return rank,choices,grids,peaks,actions

def sample_train(v,seed):
 # Exact A/U balance, approximately equal source benchmark allocation.
 rng=np.random.default_rng(seed);parts=[]
 for i,b in enumerate(sorted(v.benchmark.unique())):
  for a in (False,True):
   h=v[(v.benchmark==b)&(v.answerable==a)].sort_values('id');n=34 if i==0 else 33
   parts.append(h.iloc[rng.choice(len(h),n,replace=False)])
 q=pd.concat(parts);assert len(q)==200 and q.id.is_unique
 return q

def run(root=C.ROOT,maximum=1,workers=32):
 root=Path(root);out=root/'results/calibration112_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 import sklearn,xgboost,catboost
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3' and torch.cuda.is_available() and maximum==1
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_csv(paths[2],keep_default_na=False);j=j[j.model=='llama'];reg=pd.read_csv(paths[3]);reg=reg[reg.model=='llama'];assert len(d)==len(j)==len(reg)==3600 and all(x.id.is_unique for x in (d,j,reg))
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 folds=sorted(m.heldout.unique());assert len(folds)==4
 import joblib
 prev=root/'results/adaptive106_v1';directions=root/'results/screen102_v1/Directions.npz'
 actions=json.loads((prev/'Action_Grids.json').read_text()); selected=pd.read_csv(prev/'Selected_Candidates.csv'); metrics=pd.read_csv(prev/'Adaptive_Metrics.csv'); metrics=metrics[(metrics.model=='ExtraTrees') & metrics.params.map(lambda x:json.loads(x).get('depth')==3)];assert len(metrics)==20
 metrics=metrics.sort_values(['heldout','net','harm','K'],ascending=[True,False,True,True]).groupby('heldout').head(1)
 metrics.to_csv(out/'Frozen_K.csv',index=False)
 choices={f:selected[selected.heldout==f] for f in folds};samples=[];pred=[];plan=[];edits={};scores_by_fold={}
 pilot=pd.read_csv(root/'results/ood108_pilot_v1/Pilot_Exclusions.csv')
 vp=pd.read_csv(prev/'Judgments.csv')
 for f in folds:
  r=next(metrics[metrics.heldout==f].itertuples());c=next(choices[f].itertuples());l=int(c.layer);scope=c.scope
  cal=sorted(m[(m.heldout==f)&(m.role=='Calibration')].id);oid=pilot[pilot.heldout==f].id.tolist();assert len(cal)==600 and len(oid)==20 and not set(cal)&set(oid)
  assert set(oid)<=set(m[(m.heldout==f)&(m.role=='OOD_Test')].id)
  ids=cal+oid;sub=d.loc[ids].reset_index(drop=True).assign(heldout=f,role=['Calibration']*600+['OOD_Pilot']*20);samples.append(sub)
  X=np.full((len(ids),3072),np.nan,np.float32);ix={rid:i for i,rid in enumerate(ids)}
  for p,hg in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(p,'r') as h:
    for rr in hg.itertuples():
     assert h['id'].asstr()[rr.row]==rr.id and h['done'][rr.row];X[ix[rr.id]]=h['hidden_states'][rr.row,l,:,:].astype(np.float32)[list(S[scope]),:].mean(0)
  assert np.isfinite(X).all()
  obj=joblib.load(prev/'models'/(r.model_id+'.joblib'));acts=np.array(obj['actions']);assert list(acts)==actions[f][:r.K]
  xt=obj['scaler'].transform(X);score=np.column_stack([np.full(len(ids),h,float) if isinstance(h,(int,np.integer)) else h.predict_proba(xt)[:,1] for h in obj['heads']])
  for rid in ids:
   for a in acts:pred.append(dict(heldout=f,id=rid,method='Action',strength=float(a)))
  F=np.load(prev/f'Features_{f}.npz');Y=F['Y'][F['roles']=='Validation',:r.K];assert len(Y)==150
  prior=Y.mean(0)-Y[:,0].mean();prior=prior/max(np.max(np.abs(prior)),1e-12)
  scores_by_fold[f]=(ids,acts,score,prior)
 q=pd.concat(samples,ignore_index=True);q[['heldout','id','benchmark','answerable','outcome','role']].to_csv(out/'Samples.csv',index=False);pred=pd.DataFrame(pred);pred.to_csv(out/'Predictions.csv',index=False)
 stamp={'inputs':{str(p):sha(p) for p in paths},'directions':sha(directions),'models':{r.model_id:sha(prev/'models'/(r.model_id+'.joblib')) for r in metrics.itertuples()},'predictions':sha(out/'Predictions.csv'),'code':sha(__file__),'gpu':torch.cuda.get_device_name(0)}
 sp=out/'Manifest.json'
 if sp.exists():
  previous=json.loads(sp.read_text())
  for field in stamp:
   if field!='predictions':
    assert previous[field]==stamp[field], f'MANIFEST MISMATCH: {field}'
  if previous['predictions']!=stamp['predictions']:
   oldplan=pd.read_csv(out/'Plan.csv')
   cols=['heldout','id','strength']
   def intervention_keys(frame):
    frame=frame.loc[frame.strength!=0,cols].copy()
    frame['strength']=frame.strength.round(8)
    return set(frame.itertuples(index=False,name=None))
   assert intervention_keys(oldplan)==intervention_keys(pred), 'INTERVENTION PLAN MISMATCH'
   print('Prediction hash changed; intervention plan verified.')
   sp.write_text(json.dumps(stamp,indent=2))
 else:sp.write_text(json.dumps(stamp,indent=2))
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
 for r in pred[pred.strength>0][['heldout','id','strength']].drop_duplicates().itertuples(index=False):
  c=next(choices[r.heldout].itertuples());l=int(c.layer);scope=c.scope;pos=S[scope];v,n=bank[r.heldout,l];a=float(r.strength);edits[r.heldout,l,scope,a]=(pos,delta(v,n,[p+8 for p in pos],-1,a));plan.append(dict(heldout=r.heldout,layer=l,scope=scope,strength=a,id=r.id,key=str(len(plan))))
 total=len(plan);assert total>0;pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 db.execute('CREATE TABLE IF NOT EXISTS provenance (k TEXT PRIMARY KEY, batch INTEGER, source TEXT)');db.commit()
 old=root/'results/ood108_pilot_v1';oldj=pd.read_csv(old/'Judgments.csv',keep_default_na=False);oldmap={(r.heldout,r.id,round(r.strength,8)):r for r in oldj.itertuples()}
 for r in plan:
  k=(r['heldout'],r['id'],round(r['strength'],8));v=oldmap.get(k)
  if v is not None:
   assert v.layer==r['layer'] and v.scope==r['scope']
   db.execute('INSERT OR IGNORE INTO gen VALUES (?,?)',(r['key'],v.response));db.execute('INSERT OR IGNORE INTO provenance VALUES (?,?,?)',(r['key'],1,'108_reuse'))
   db.execute('INSERT OR IGNORE INTO judge VALUES (?,?)',(v.judge_key,json.dumps(dict(verdict=v.verdict,method='108_reuse'))))
 db.commit()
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
   db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.executemany('INSERT INTO provenance VALUES (?,?,?)',[(k,len(batch),'112_singleton') for k,_ in vals]);db.commit();done.update(vals);i+=len(batch)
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
 df=pd.DataFrame(rows);df.to_csv(out/'Judgments.csv',index=False)
 rows=[];frozen=[];details=[]
 for f,(ids,acts,score,prior) in scores_by_fold.items():
  base=d.loc[ids].outcome.isin(good).to_numpy();Y=np.column_stack([base if a==0 else df[(df.heldout==f)&(df.strength==a)].set_index('id').loc[ids].correct.to_numpy(dtype=bool) for a in acts]);assert Y.shape==score.shape
  def evaluate(name,w,offset):
   v=score+offset;ix=np.array([min(np.flatnonzero(x==x.max()),key=lambda j:acts[j]) for x in v]);after=Y[np.arange(len(ids)),ix];rr=~base&after;hh=base&~after
   for role,sl in [('Calibration',slice(0,600)),('OOD_Pilot',slice(600,None))]:
    if role=='OOD_Pilot' and name in ('ZeroBias','StrengthPenalty','StrengthPrior'):continue
    repair=int(rr[sl].sum());harm=int(hh[sl].sum());rows.append(dict(heldout=f,method=name,weight=w,role=role,K=len(acts),repair=repair,harm=harm,net=repair-harm,accuracy=float(after[sl].mean()),interventions=int((ix[sl]!=0).sum())))
   return ix,after
  evaluate('Adaptive',0,np.zeros(len(acts)))
  for name,vector in [('ZeroBias',(acts==0).astype(float)),('StrengthPenalty',-acts/acts[1]),('StrengthPrior',prior)]:
   for w in [0,.01,.025,.05,.10]:evaluate(name,w,w*vector)
   candidates=[r for r in rows if r['heldout']==f and r['method']==name and r['role']=='Calibration'];win=min(candidates,key=lambda r:(-r['net'],r['harm'],r['weight']));frozen.append(win.copy());ix,after=evaluate(name+'_Frozen',win['weight'],win['weight']*vector)
   for i,rid in enumerate(ids):details.append(dict(heldout=f,id=rid,role='Calibration' if i<600 else 'OOD_Pilot',method=name,strength=acts[ix[i]],correct=bool(after[i]),baseline_correct=bool(base[i])))
  for name,ix in [('Vanilla',0),('Fixed',1)]:
   for role,sl in [('Calibration',slice(0,600)),('OOD_Pilot',slice(600,None))]:
    after=Y[:,ix];repair=int((~base&after)[sl].sum());harm=int((base&~after)[sl].sum());rows.append(dict(heldout=f,method=name,weight=0,role=role,K=len(acts),repair=repair,harm=harm,net=repair-harm,accuracy=float(after[sl].mean()),interventions=len(base[sl])*int(ix>0)))
 pd.DataFrame(rows).to_csv(out/'Metrics.csv',index=False);pd.DataFrame(frozen).to_csv(out/'Frozen_Weights.csv',index=False);pd.DataFrame(details).to_csv(out/'Frozen_Predictions.csv',index=False);db.close()
 archive=root.parent/'ProVAIL_112_Calibration_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.name)
  z.write(__file__,'src/llama_action_calibration.py')
 print('COMPLETE',archive,flush=True)
