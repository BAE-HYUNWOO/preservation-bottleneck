import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,provail_hidden88 as A,provail_judging as J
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
 root=Path(root);out=root/'results/threshold110_gate_v2';out.mkdir(parents=True,exist_ok=True)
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
 from sklearn.ensemble import ExtraTreesRegressor
 old=root/'results/ood108_pilot_v1'
 pilot=pd.read_csv(old/'Pilot_Exclusions.csv');assert len(pilot)==80 and not pilot.duplicated(['heldout','id']).any()
 vp=pd.read_csv(prev/'Adaptive_Predictions.csv');sweep=[];utility_models=out/'models';utility_models.mkdir(exist_ok=True)
 def pick(scores,acts,tau):
  ix=np.array([min(np.flatnonzero(v==v.max()),key=lambda j:acts[j]) for v in scores]);return np.where(scores[np.arange(len(ix)),ix]>tau,acts[ix],0.)
 choices={f:selected[selected.heldout==f] for f in folds};samples=[];pred=[];plan=[];edits={}
 for i,f in enumerate(folds):
  g=m[(m.heldout==f)&(m.role=='OOD_Test')];assert len(g)==400
  ids=pilot.loc[pilot.heldout==f,'id'].tolist();assert len(ids)==20 and set(ids)<=set(g.id)
  sub=d.loc[ids].reset_index(drop=True).assign(heldout=f,role='OOD_Pilot');assert sub.benchmark.eq(f).all();samples.append(sub)
  c=next(choices[f].itertuples());l=int(c.layer);scope=c.scope;X=np.full((20,3072),np.nan,np.float32);ix={rid:i for i,rid in enumerate(ids)}
  for p,hg in reg[reg.id.isin(ids)].groupby('path'):
   with h5py.File(p,'r') as h:
    for r in hg.itertuples():
     assert h['id'].asstr()[r.row]==r.id and h['done'][r.row];X[ix[r.id]]=h['hidden_states'][r.row,l,:,:].astype(np.float32)[list(S[scope]),:].mean(0)
  assert np.isfinite(X).all()
  for rid in ids:pred.extend([dict(heldout=f,id=rid,method='Vanilla',strength=0.),dict(heldout=f,id=rid,method='Fixed',strength=actions[f][1])])
  for r in metrics[metrics.heldout==f].itertuples():
   obj=joblib.load(prev/'models'/ (r.model_id+'.joblib'));acts=np.array(obj['actions']);assert list(acts)==actions[f][:r.K] and obj['layer']==l and obj['scope']==scope
   xt=obj['scaler'].transform(X);score=np.column_stack([np.full(20,h,float) if isinstance(h,(int,np.integer)) else h.predict_proba(xt)[:,1] for h in obj['heads']]);chosen=[min(np.flatnonzero(v==v.max()),key=lambda j:acts[j]) for v in score]
   for rid,action_idx,v in zip(ids,chosen,score):pred.append(dict(heldout=f,id=rid,method=f'Adaptive_K{r.K}',strength=float(acts[action_idx]),scores=json.dumps(v.tolist()),model_id=r.model_id))
   F=np.load(prev/f'Features_{f}.npz');tr=F['roles']=='Train';va=F['roles']=='Validation';Y=F['Y'][:,:r.K];assert tr.sum()==200 and va.sum()==150 and np.array_equal(F['actions'][:r.K],acts)
   vv=vp[vp.model_id==r.model_id].set_index('id').loc[F['ids'][va]];vs=np.array([json.loads(x) for x in vv.scores]);assert np.array_equal(vv.baseline.to_numpy(),Y[va,0])
   # Cross-fit the positive-only strength selector on Train, never on Validation/OOD.
   from sklearn.model_selection import KFold
   from sklearn.ensemble import ExtraTreesClassifier
   from sklearn.preprocessing import StandardScaler
   positive=acts[1:]; trainraw=F['X'][tr]; trainy=Y[tr].astype(int)
   trainx=obj['scaler'].transform(trainraw);validx=obj['scaler'].transform(F['X'][va])
   oof=np.full((len(trainy),r.K),np.nan)
   for fitidx,holdidx in KFold(5,shuffle=True,random_state=42).split(trainraw):
    sc=StandardScaler().fit(trainraw[fitidx]);xf=sc.transform(trainraw[fitidx]);xh=sc.transform(trainraw[holdidx])
    for k in range(r.K):
     target=trainy[fitidx,k]
     if len(np.unique(target))==1:oof[holdidx,k]=target[0];continue
     est=ExtraTreesClassifier(n_estimators=200,max_depth=3,min_samples_leaf=5,n_jobs=4,random_state=42)
     est.fit(xf,target);oof[holdidx,k]=est.predict_proba(xh)[:,1]
   assert np.isfinite(oof).all()
   def positive_choice(scores):
    return np.array([min(np.flatnonzero(v[1:]==v[1:].max())+1,key=lambda k:acts[k]) for v in scores])
   ti=positive_choice(oof);vi=positive_choice(vs);oi=positive_choice(score)
   utility=trainy[np.arange(len(ti)),ti]-trainy[:,0]
   assert set(np.unique(utility))<= {-1,0,1}
   # Both gates predict the realized utility of the positive-only selector.
   # WithZero exposes the baseline score; NoZero omits that score from gate inputs.
   # Fixed break-even threshold: no sweep, no OOD tuning.
   for name,startcol in [('WithZero',0),('NoZero',1)]:
    def gate_features(x,p):return np.column_stack([x,p[:,startcol:]])
    gate=ExtraTreesRegressor(n_estimators=200,max_depth=3,min_samples_leaf=5,n_jobs=4,random_state=42)
    gate.fit(gate_features(trainx,oof),utility)
    joblib.dump(dict(gate=gate,scaler=obj['scaler'],actions=positive,startcol=startcol,tau=0.,selector_model_id=r.model_id),utility_models/(r.model_id+'_'+name+'.joblib'))
    vg=gate.predict(gate_features(validx,vs));og=gate.predict(gate_features(xt,score));tau=0.
    ix=np.where(vg>tau,vi,0);before=Y[va,0];after=Y[va][np.arange(len(ix)),ix]
    repair=int(((before==0)&(after==1)).sum());harm=int(((before==1)&(after==0)).sum())
    sweep.append(dict(heldout=f,K=r.K,variant=name,tau=tau,repair=repair,harm=harm,net=repair-harm,interventions=int((ix>0).sum()),selected=True,train_repair=int((utility==1).sum()),train_harm=int((utility==-1).sum())))
    chosen=np.where(og>tau,acts[oi],0.)
    for rid,a,v,g,k in zip(ids,chosen,score,og,oi):pred.append(dict(heldout=f,id=rid,method=f'{name}_Threshold_K{r.K}',strength=float(a),scores=json.dumps(v.tolist()),model_id=r.model_id,tau=tau,gate_utility=float(g),positive_candidate=float(acts[k])))
    print('GATE',f,r.K,name,'VALID NET',repair-harm,'OOD interventions',int((chosen>0).sum()),flush=True)
 pd.DataFrame(sweep).to_csv(out/'Gate_Validation.csv',index=False)
 q=pd.concat(samples,ignore_index=True);q[['heldout','id','benchmark','answerable','outcome','role']].to_csv(out/'Pilot_Exclusions.csv',index=False);pred=pd.DataFrame(pred);pred.to_csv(out/'Predictions.csv',index=False)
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
 for r in pred[pred.strength>0][['heldout','id','strength']].drop_duplicates().sort_values(['heldout','id','strength']).itertuples(index=False):
  c=next(choices[r.heldout].itertuples());l=int(c.layer);scope=c.scope;pos=S[scope];v,n=bank[r.heldout,l];a=float(r.strength);edits[r.heldout,l,scope,a]=(pos,delta(v,n,[p+8 for p in pos],-1,a));plan.append(dict(heldout=r.heldout,layer=l,scope=scope,strength=a,id=r.id,key=str(len(plan))))
 total=len(plan);assert 80<=total<=400;pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 db.execute('CREATE TABLE IF NOT EXISTS provenance (k TEXT PRIMARY KEY, batch INTEGER, source TEXT)');db.commit()
 oldj=pd.read_csv(old/'Judgments.csv',keep_default_na=False);fields=['heldout','id','strength'];oldmap={tuple(getattr(r,k) for k in fields):r.response for r in oldj.itertuples()};reuse=[(r['key'],oldmap[tuple(r[k] for k in fields)]) for r in plan if tuple(r[k] for k in fields) in oldmap];db.executemany('INSERT OR IGNORE INTO gen VALUES (?,?)',reuse);db.executemany('INSERT OR IGNORE INTO provenance VALUES (?,1,?)',[(k,'108_reuse') for k,_ in reuse]);db.executemany('INSERT OR IGNORE INTO judge VALUES (?,?)',[(r.judge_key,json.dumps(dict(verdict=r.verdict,method=r.method))) for r in oldj.itertuples()]);db.commit();print('REUSED',len(reuse),'TOTAL',total,flush=True)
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
   db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.executemany('INSERT INTO provenance VALUES (?,?,?)',[(k,len(batch),'108_singleton') for k,_ in vals]);db.commit();done.update(vals);i+=len(batch)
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
 result=pred.merge(df[['heldout','id','strength','final_outcome','correct']],on=['heldout','id','strength'],how='left',validate='many_to_one');result['baseline_outcome']=result.id.map(d.outcome);zero=result.strength.eq(0);result.loc[zero,'final_outcome']=result.loc[zero,'baseline_outcome'];result.loc[zero,'correct']=result.loc[zero,'baseline_outcome'].isin(good);assert result.correct.notna().all();result['correct']=result.correct.astype(bool);base=result.baseline_outcome.isin(good);result['repair']=~base & result.correct;result['harm']=base & ~result.correct;result.to_csv(out/'Method_Results.csv',index=False)
 g=result.groupby(['heldout','method']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();g['net']=g.repair-g.harm;assert len(g)==68 and g.n.eq(20).all();g.to_csv(out/'Metrics.csv',index=False);print(g.to_string(index=False));db.close()
 det=pd.read_csv(root/'results/detector100_v1/Predictions.csv');det=det[det.role=='OOD_Test'];det=pilot.merge(det,on=['heldout','id'],validate='one_to_one',suffixes=('_pilot',''));assert len(det)==80 and det.answerable.eq(det.answerable_pilot).all() and det.outcome.eq(det.outcome_pilot).all();assert det.alert.eq(det.score>=det.threshold).all()
 det.to_csv(out/'Detector_Join.csv',index=False);joined=result.merge(det[['heldout','id','alert','ha_correct','answerable']],on=['heldout','id'],validate='many_to_one');base=joined.baseline_outcome.isin(good);conditioned=joined[joined.method!='Vanilla'].copy();conditioned['method']='Detector+'+conditioned.method;conditioned['correct']=np.where(conditioned.alert,conditioned.correct,conditioned.baseline_outcome.isin(good));conditioned.loc[~conditioned.alert,'strength']=0.;ha=joined[joined.method=='Vanilla'].copy();ha['method']='Detector+HA';ha['correct']=ha.ha_correct;ha['strength']=0.;allr=pd.concat([joined,conditioned,ha],ignore_index=True);base=allr.baseline_outcome.isin(good);allr['repair']=~base & allr.correct;allr['harm']=base & ~allr.correct;allr['intervention']=np.where(allr.method=='Detector+HA',allr.alert,allr.strength>0);allr.to_csv(out/'All_Method_Results.csv',index=False)
 for keys,name in [(['heldout','method'],'All_Metrics.csv'),(['method'],'Overall_Metrics.csv')]:
  g=allr.groupby(keys).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum'),interventions=('intervention','sum')).reset_index();g['net']=g.repair-g.harm;g.to_csv(out/name,index=False);print(g.to_string(index=False))
 archive=root.parent/'ProVAIL_110_Gate_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.name)
  z.write(__file__,'src/provail_threshold110.py')
 print('COMPLETE',archive,flush=True)
