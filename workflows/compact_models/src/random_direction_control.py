import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A,provail_judging as J
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
strengths=(.25,.45); seeds=(42,43,44,45,46); good={'CorrectA','AbsU'}
def orthogonal(v,idx,seed,model,fold,layer):
 out=np.zeros_like(v,dtype=np.float32)
 for p in idx:
  digest=hashlib.sha256(f'{seed}|{model}|{fold}|{layer}|{p}'.encode()).digest()
  rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
  u=np.asarray(v[p],dtype=np.float64);norm=np.linalg.norm(u)
  assert np.isfinite(norm) and norm>0
  u=u/norm;g=rng.standard_normal(u.shape);g-=np.dot(g,u)*u
  assert np.linalg.norm(g)>0
  out[p]=(g/np.linalg.norm(g)*norm).astype(np.float32)
 return out
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root)
 for model in ('llama','qwen'):
  out=root/'results'/('random151_'+model+'_v1');out.mkdir(parents=True,exist_ok=True)
  with (out/'run.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers,model)
def execute(root,out,maximum,workers,model):
 import torch,transformers,re
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3' and torch.cuda.is_available()
 suffix=5 if model=='llama' else 9; S=scopes(suffix); width=suffix+3
 paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
 d=pd.read_parquet(paths[0]);m=pd.read_csv(paths[1]);j=pd.read_csv(paths[2],keep_default_na=False);j=j[j.model==model];reg=pd.read_csv(paths[3]);reg=reg[reg.model==model]
 assert len(d)==len(j)==len(reg)==3600 and all(x.id.is_unique for x in (d,j,reg))
 d=d.drop(columns=['outcome','response','correct'],errors='ignore').merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one');d['answerable']=d.answerable.astype(bool);d=d.set_index('id',drop=False)
 prev=root/'results'/('refine105_v1' if model=='llama' else 'refine140_qwen_v1')
 direction=root/'results'/('screen102_v1' if model=='llama' else 'screen137_qwen_v1')/'Directions.npz'
 frozen=root/'results'/('full115_v1' if model=='llama' else 'full142_qwen_v1')/'Frozen_Selections.csv'
 choices=pd.read_csv(frozen);samples=pd.read_csv(prev/'Screening_Samples.csv');q=samples[['heldout','id']].merge(m[['heldout','id','role']],on=['heldout','id'],validate='one_to_one');assert len(q)==600 and q.role.eq('Validation').all() and q.groupby('heldout').size().eq(150).all()
 q=q.merge(d.reset_index(drop=True),on='id',validate='many_to_one');q[['heldout','id','role','benchmark','answerable','outcome']].to_csv(out/'Samples.csv',index=False)
 stamp={'model':model,'inputs':{str(p):sha(p) for p in paths+[direction,frozen,prev/'Screening_Samples.csv',Path(__file__)]},'dependencies':{str(p):sha(p) for p in [Path(A.__file__),Path(J.__file__),Path(C.__file__),Path(__file__).parent/'provail_final_intervention.py',Path(__file__).parent/'provail_pilot_design.py',Path(__file__).parent/'provail_scope_core.py',Path(__file__).parent/'provail_pilot_gpu.py']},'hidden':{p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in reg.path.unique()},'maximum':maximum}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 recs={};wanted=set(q.id)
 for p,g in reg.groupby('path'):
  with h5py.File(p,'r') as h:
   for r in g[g.id.isin(wanted)].itertuples():
    assert h['id'].asstr()[r.row]==r.id and h['done'][r.row];recs[r.id]=json.loads(h['records'].asstr()[r.row])
 assert set(recs)==wanted
 plan=[];edits={};audit=[];vectors={}
 with np.load(direction) as saved:
  for c in choices.sort_values('heldout').itertuples():
   f,l,sc=c.heldout,int(c.layer),c.scope;pos=S[sc];v,n=saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n']
   idx=[p+width for p in pos]
   for seed in seeds:
    rv=orthogonal(v,idx,seed,model,f,l)
    vectors[f'{f}_{l}_{seed}']=rv
    for a in sorted(set(strengths+(float(c.peak),))):
     e=delta(rv,n,idx,-1,a);ref=delta(v,n,idx,-1,a)
     assert np.allclose(np.linalg.norm(e,axis=1),np.linalg.norm(ref,axis=1),rtol=1e-5,atol=1e-7)
     edits[f,l,sc,a,seed]=(pos,e)
     for k,p in enumerate(idx):
      cosine=float(np.dot(rv[p].astype(float),v[p].astype(float))/(np.linalg.norm(rv[p])*np.linalg.norm(v[p])))
      assert abs(cosine)<1e-6
      audit.append(dict(heldout=f,layer=l,scope=sc,seed=seed,strength=a,position=p,cosine=cosine,random_edit_norm=float(np.linalg.norm(e[k])),reference_edit_norm=float(np.linalg.norm(ref[k]))))
     for rid in sorted(q[q.heldout==f].id):plan.append(dict(heldout=f,layer=l,scope=sc,strength=a,id=rid,direction='random_orthogonal',seed=seed))
 pd.DataFrame(audit).to_csv(out/'Direction_Audit.csv',index=False)
 np.savez_compressed(out/'Random_Directions.npz',**vectors)
 for i,r in enumerate(plan):r['key']=str(i)
 total=len(plan);print('[START]',model,total,flush=True);pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
 done=dict(db.execute('SELECT k,response FROM gen'));pending=[r for r in plan if r['key'] not in done]
 if pending:
  path=Path('/root/rlads_models')/C.MODELS[model][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
  if tok.pad_token_id is None:tok.pad_token=tok.eos_token
  mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=Engine(mod,tok)
  for rid,r in recs.items():
   original=tok.chat_template
   try:
    if model=='llama':
     date=re.search(r'Today Date: (\d{1,2} [A-Za-z]{3} \d{4})',tok.decode(r['prompt_ids'],skip_special_tokens=False));assert date,rid
     tok.chat_template="{% set date_string = '"+date.group(1)+"' %}"+original
    p=A.prepare_one(tok,d.loc[rid].to_dict(),model,suffix,mod.config.max_position_embeddings);assert p['prompt_ids']==r['prompt_ids'] and p['positions']==r['positions'],rid
   finally:tok.chat_template=original
  print('[PROMPT] PASS',len(recs),flush=True)
  def gen(batch):return heterogeneous(eng,batch,recs,[edits[r['heldout'],r['layer'],r['scope'],r['strength'],r['seed']] for r in batch])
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
    if stable[bucket]>=6 and len(batch)==cap:caps[bucket]=min(maximum,cap+max(1,cap//4) if bucket in blocked else cap*2);stable[bucket]=0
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
 df=pd.DataFrame(rows).merge(q[['heldout','id','role']],on=['heldout','id'],validate='many_to_one');df.to_csv(out/'Judgments.csv',index=False)
 df['model']=model;df.to_csv(out/'Judgments.csv',index=False)
 df.groupby(['model','heldout','seed','strength','baseline_outcome','final_outcome']).size().rename('count').reset_index().to_csv(out/'Transitions.csv',index=False)
 df.groupby(['model','heldout','seed','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).assign(net=lambda x:x.repair-x.harm).reset_index().to_csv(out/'Metrics.csv',index=False)
 metrics=pd.read_csv(out/'Metrics.csv')
 metrics.groupby(['model','heldout','strength']).agg(seeds=('seed','nunique'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),repair_mean=('repair','mean'),repair_std=('repair','std'),harm_mean=('harm','mean'),harm_std=('harm','std'),net_mean=('net','mean'),net_std=('net','std')).reset_index().to_csv(out/'Seed_Summary.csv',index=False)
 assert len(df)==len(plan) and not df.duplicated(['heldout','id','strength','seed']).any()
 db.close()
 archive=root.parent/('ProVAIL_151_'+model+'_Audit.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):zz.write(p,p.name)
  zz.write(__file__,'src/random_direction_control.py')
 print('[COMPLETE]',archive,flush=True)
