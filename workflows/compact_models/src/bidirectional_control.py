import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A,provail_judging as J
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
strengths=(.15,.25,.35,.45,.55); good={'CorrectA','AbsU'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root)
 for model in ('llama','qwen'):
  out=root/'results'/('bidirectional152_'+model+'_v1');out.mkdir(parents=True,exist_ok=True)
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
 choices=pd.read_csv(frozen)
 combined=root/'results'/('full116_pilot_v1' if model=='llama' else 'full142_qwen_v1')/'Combined_Predictions.csv'
 q=pd.read_csv(combined);q=q[q.method.eq('Vanilla')][['heldout','id','role']];assert len(q)==2800 and not q.duplicated(['heldout','id']).any()
 assert q.groupby(['heldout','role']).size().to_dict()=={(f,r):n for f in choices.heldout for r,n in [('IID_Test',300),('OOD_Test',400)]}
 q=q.merge(m[['heldout','id','role']],on=['heldout','id','role'],validate='one_to_one')
 q=q.merge(d.reset_index(drop=True),on='id',validate='many_to_one');q[['heldout','id','role','benchmark','answerable','outcome']].to_csv(out/'Samples.csv',index=False)
 pilot=root/'results'/('reverse150_'+model+'_v1')/'Judgments.csv'
 bankpaths=[root/'results'/('full115_v1' if model=='llama' else 'full142_qwen_v1')/'Judgments.csv']
 if model=='llama':bankpaths.append(root/'results/full116_pilot_v1/Judgments.csv')
 selected,abank=select_actions(choices,pilot,bankpaths,out)

 stamp={'model':model,'inputs':{str(p):sha(p) for p in paths+[direction,frozen,combined,pilot,*bankpaths,Path(__file__)]},'dependencies':{str(p):sha(p) for p in [Path(A.__file__),Path(J.__file__),Path(C.__file__),Path(__file__).parent/'provail_final_intervention.py',Path(__file__).parent/'provail_pilot_design.py',Path(__file__).parent/'provail_scope_core.py',Path(__file__).parent/'provail_pilot_gpu.py']},'hidden':{p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in reg.path.unique()},'maximum':maximum}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 recs={};wanted=set(q.id)
 for p,g in reg.groupby('path'):
  with h5py.File(p,'r') as h:
   for r in g[g.id.isin(wanted)].itertuples():
    assert h['id'].asstr()[r.row]==r.id and h['done'][r.row];recs[r.id]=json.loads(h['records'].asstr()[r.row])
 assert set(recs)==wanted
 plan=[];edits={}
 with np.load(direction) as saved:
  for c in choices.sort_values('heldout').itertuples():
   f,l,sc=c.heldout,int(c.layer),c.scope;pos=S[sc];v,n=saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n']
   for a in selected[f]:
    edits[f,l,sc,a]=(pos,delta(v,n,[p+width for p in pos],1,a))
    for rid in sorted(q[q.heldout==f].id):plan.append(dict(heldout=f,layer=l,scope=sc,strength=a,id=rid,direction='answer'))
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
 df.groupby(['model','heldout','strength','baseline_outcome','final_outcome']).size().rename('count').reset_index().to_csv(out/'Transitions.csv',index=False)
 df.groupby(['model','heldout','strength']).agg(n=('id','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).assign(net=lambda x:x.repair-x.harm).reset_index().to_csv(out/'Metrics.csv',index=False)
 db.close()
 evaluate_oracles(q,df,abank,out,model)
 archive=root.parent/('ProVAIL_152_'+model+'_Audit.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zz:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json'):zz.write(p,p.name)
  zz.write(__file__,'src/bidirectional_control.py')
 print('[COMPLETE]',archive,flush=True)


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
