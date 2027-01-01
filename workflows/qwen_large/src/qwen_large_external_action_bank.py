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
def run(root=C.ROOT,maximum=512,workers=32):
 root=Path(root);out=root/'results/qwen8/external_bank24';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,maximum,workers)
def execute(root,out,maximum,workers):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
 prev=root/'results/qwen8/full11'; src=root/'data/activations/qwen8_external'
 paths=[root/'data/external/Dataset.parquet',root/'data/banks/qwen8_external/baseline.parquet',src/'complete.json',prev/'Selected_Candidates.csv',prev/'Complementary_Selections.csv',prev/'Directions.npz']
 d=pd.read_parquet(paths[0]);j=pd.read_parquet(paths[1]);meta=json.loads(paths[2].read_text())
 assert sha(paths[0])==meta['dataset_sha256'] and len(d)==len(j)==800 and d.id.is_unique and j.id.is_unique and set(d.id)==set(j.id)
 assert j.baseline_signature.eq(meta['signature']).all()
 d['original_gold_answers']=d.gold_answers.map(C.list_value);d['gold_answer']=[a[0] if y else 'ABSTAIN' for a,y in zip(d.original_gold_answers,d.answerable)]
 d=d.merge(j[['id','outcome','response','correct']],on='id',validate='one_to_one').set_index('id',drop=False)
 choices=pd.read_csv(paths[3]);actions=pd.read_csv(paths[4]);actions=actions[actions.K==6];assert len(choices)==len(actions)==4 and choices.heldout.is_unique and actions.heldout.is_unique
 stamp={'inputs':{str(p):sha(p) for p in paths},'code':sha(__file__),'signature':meta['signature'],'model':[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(MODEL.iterdir()) if p.is_file()],'runtime':[str(torch.__version__),transformers.__version__]}
 sp=out/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==json.loads(json.dumps(stamp)),'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 q=pd.concat([d.reset_index(drop=True).assign(heldout=f,role='External') for f in sorted(choices.heldout)],ignore_index=True).sort_values(['heldout','id']);assert len(q)==3200
 recs={};bank={}
 with h5py.File(src/'hidden_states.h5','r') as h:
  ids=h['id'].asstr()[:].tolist();assert len(ids)==800 and set(ids)==set(d.id) and h['done'][:].all() and h.attrs['signature']==meta['signature']
  for rid,raw in zip(ids,h['records'].asstr()[:]):
   r=json.loads(raw);assert r['prompt_ids'][-9:]==SUFFIX and r['positions']==list(range(len(r['prompt_ids'])-12,len(r['prompt_ids'])));recs[rid]=r
 with np.load(paths[5]) as saved:
  for f,l in choices[['heldout','layer']].itertuples(index=False,name=None):bank[f,int(l)]=(saved[f'{f}_{l}_v'],saved[f'{f}_{l}_n'])
 plan=[];edits={}
 for c in choices.itertuples():
  f,l,scope=c.heldout,int(c.layer),c.scope;pos=S[scope];v,n=bank[f,l]
  aa=[float(a) for a in json.loads(actions.loc[actions.heldout==f,'actions'].iloc[0])];assert len(set(aa))==6 and 0 in aa
  for a in aa:
   if a==0:continue
   edits[f,l,scope,a]=(pos,delta(v,n,[p+12 for p in pos],-1,a))
   for rid in sorted(d.id):plan.append(dict(heldout=f,layer=l,scope=scope,strength=a,id=rid,key=str(len(plan))))
 total=len(plan);assert total==16000
 choices.to_csv(out/'Selected_Candidates.csv',index=False);actions.to_csv(out/'Complementary_Selections.csv',index=False)
 pd.DataFrame(plan).to_csv(out/'Plan.csv',index=False)
 db=sqlite3.connect(out/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY,response TEXT)');db.execute('CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY,result TEXT)');db.commit()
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
 df=pd.DataFrame(rows).merge(q[['heldout','id','role']],on=['heldout','id'],validate='many_to_one');assert len(df)==16000 and df.groupby(['heldout','id']).size().eq(5).all()
 df.to_csv(out/'Judgments.csv',index=False)
 base=q[['heldout','id','role','benchmark','answerable','outcome','response']].copy();base['strength']=0.;base['correct']=base.outcome.isin(good);base['final_outcome']=base.outcome
 bankdf=pd.concat([base.drop(columns='outcome'),df[['heldout','id','role','benchmark','answerable','response','strength','correct','final_outcome']]],ignore_index=True)
 assert len(bankdf)==19200 and not bankdf.duplicated(['heldout','id','strength']).any()
 bankdf.to_parquet(out/'Action_Bank.parquet',index=False)
 oracle=bankdf.groupby(['heldout','role','id']).correct.max().rename('oracle_correct').reset_index().merge(base[['heldout','id','correct']],on=['heldout','id'],validate='one_to_one');oracle['repair']=~oracle.correct & oracle.oracle_correct
 oracle.groupby(['heldout','role']).agg(n=('id','size'),direct=('correct','mean'),full_oracle=('oracle_correct','mean'),repair=('repair','sum')).reset_index().to_csv(out/'Full_Oracle.csv',index=False)
 db.close()
 archive=root.parent/'Qwen3_8B_24_External_Bank_Audit.zip';tmp=archive.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.json','.npz'):z.write(p,p.name)
  z.write(__file__,'src/qwen_large_external_action_bank.py')
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(archive);print('COMPLETE',archive,flush=True)
