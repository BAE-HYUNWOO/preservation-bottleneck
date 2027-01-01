"""Gemma adapter for external125; source-only fitting, cached batched inference."""
import gc,json,sqlite3,time,zipfile,fcntl,hashlib
from pathlib import Path
import numpy as np,pandas as pd,h5py,torch
from . import external_baseline_engine as E,core_external_baselines as X,provail_common as C,provail_judging as J
from .gemma_runtime import ROOT as R,load_model,load_tokenizer,get_layers,make_batch
D=E.D
O=R/'results/gemma12b_stage17'
class GPU(E.GPU):
 def __init__(self,recs,prompts,db):
  self.t=torch;self.recs=recs;self.prompts=prompts;self.db=db;self.saved={};self.k=5;self.maximum=512;self.m='gemma12b'
  self.tok=load_tokenizer();self.model=load_model();self.layers=get_layers(self.model);self.config=self.model.config.text_config.to_dict();self.template_kwargs={}
  self.eos=self.model.generation_config.eos_token_id;self.eos=[self.eos] if isinstance(self.eos,int) else list(self.eos)
  self.choice={a:self.tok.encode(a,add_special_tokens=False)[0] for a in ('A','B')}
  for a,v in self.choice.items():assert self.tok.encode(a,add_special_tokens=False)==[v] and self.tok.decode([v])==a,(a,v)
  self.absid=self.tok.encode('ABSTAIN',add_special_tokens=False)[0]
 def inputs(self,b):
  x=make_batch(self.tok,[j['p'] for j in b],self.model.get_input_embeddings().weight.device);return x['input_ids'],x['attention_mask']
 def adapt(self,label,jobs,fn,cache=True,check=False):
  keys=[j['key'] for j in jobs];assert len(keys)==len(set(keys));vals={}
  if cache:
   for k in keys:
    r=self.db.execute('select v from inference where k=?',(k,)).fetchone()
    if r:vals[k]=json.loads(r[0])
  pending=sorted([j for j in jobs if j['key'] not in vals],key=lambda j:(j.get('layer',-1),len(j['p'])))
  i=0;cap=8;stable=0;recover=False;start=time.monotonic();total=torch.cuda.get_device_properties(0).total_memory
  while i<len(pending):
   b=[];first=pending[i];low=len(first['p'])
   for j in pending[i:i+cap]:
    n=len(j['p'])
    if j.get('layer')!=first.get('layer') or (b and (n>low*1.25 or (len(b)+1)*n>32768)):break
    b.append(j)
   torch.cuda.reset_peak_memory_stats();oom=False
   try:z=fn(b);assert len(z)==len(b)
   except torch.OutOfMemoryError:oom=True
   if oom:
    gc.collect();torch.cuda.empty_cache();assert len(b)>1,'Singleton OOM';cap=max(1,len(b)//2);recover=True;stable=0;continue
   pairs=[(j['key'],v) for j,v in zip(b,z)];vals.update(pairs)
   if cache:self.db.executemany('insert into inference values (?,?)',[(k,json.dumps(v)) for k,v in pairs]);self.db.commit()
   i+=len(b);stable+=1;peak=torch.cuda.max_memory_allocated()/total
   if peak>.90:cap=max(1,int(len(b)*.8));recover=True;stable=0
   elif len(b)==cap and peak<.82:
    if not recover:cap=min(512,cap*2)
    elif stable>=8:cap=min(512,cap+max(1,cap//8));stable=0
   if i==len(pending) or i%100<len(b):print(label,i,len(pending),'batch',len(b),'cap',cap,'ETA min',round((len(pending)-i)* (time.monotonic()-start)/i/60,1),flush=True)
  return [vals[k] for k in keys]
 @torch.inference_mode()
 def gen(self,b):
  ids,mask=self.inputs(b);w=ids.shape[1];handles=self.hooks(b,w)
  try:y=self.model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=b[0].get('limit',64),do_sample=False,num_beams=1,use_cache=True,pad_token_id=self.tok.pad_token_id,return_dict_in_generate=False)[:,w:].cpu().tolist()
  finally:
   for h in handles:h.remove()
  out=[]
  for j,s in zip(b,y):
   s=E.trim_generated(s,self.eos);out.append(dict(response=self.tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=s,prompt_tokens=len(j['p']),decode_tokens=len(s),flops=E.F.cost(self.config,len(j['p']),len(s))))
  return out
 @torch.inference_mode()
 def features(self,b,norm=False):
  ids,mask=self.inputs(b);values={};handles=[]
  def hook(i):
   def f(m,a,o):values[i]=(o[0] if isinstance(o,tuple) else o)[:,-1].detach().float().cpu()
   return f
  try:
   for i,l in enumerate(self.layers):handles.append(l.register_forward_hook(hook(i)))
   self.model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1,return_dict=True)
   z=torch.stack([values[i] for i in range(48)],1).numpy();assert np.isfinite(z).all();return z
  finally:
   for h in handles:h.remove()
 def featurebank(self,path,ids,resolve,norm=False):
  path.mkdir(parents=True,exist_ok=True)
  def fn(b):
   for j,z in zip(b,self.features(b)):
    p=path/(D.sha(j['key'])+'.npy')
    with p.with_suffix('.tmp').open('wb') as f:np.save(f,z,allow_pickle=False)
    p.with_suffix('.tmp').replace(p)
   return [True]*len(b)
  self.adapt('CAA pairs',[dict(key=i,p=resolve(i)) for i in ids if not (path/(D.sha(i)+'.npy')).exists()],fn,cache=False)
  return {i:np.load(path/(D.sha(i)+'.npy'),mmap_mode='r') for i in ids}
class Hidden:
 def __init__(self):
  self.files={};self.loc={}
  for tag in ('core','external'):
   h=h5py.File(R/f'data/activations/gemma12b_stage10/{tag}.h5','r');self.files[tag]=h;assert h['done'][:].all()
   self.loc.update({i:(tag,k) for k,i in enumerate(h['id'].asstr()[:])})
 def get(self,ids,l,pos):
  return np.stack([(self.files[self.loc[i][0]]['hidden_states'][self.loc[i][1],l,pos].astype(np.uint32)<<16).view(np.float32) for i in ids])
 def close(self):
  for h in self.files.values():h.close()
def run():
 O.mkdir(parents=True,exist_ok=True)
 with (O/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute()
def execute():
 dp=R/'data/splits98/Dataset.parquet';ep=R/'data/extensions/final400/Dataset.parquet';mp=R/'data/splits98/LODO_Split_Manifest.csv';bp=R/'results/gemma12b_stage11/Baseline_Judgments.csv';pred=R/'results/gemma12b_stage12/Predictions.csv'
 prompts={p.stem:p.read_text().rstrip() for p in (R/'prompts/external_baselines').glob('*.txt')}
 paths=[dp,ep,mp,bp,pred,Path(__file__),Path(E.__file__),Path(X.__file__),Path(J.__file__),Path(C.__file__)];stamp={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths};stamp['prompts']=prompts
 manifest=O/'Manifest.json'
 if manifest.exists():assert json.loads(manifest.read_text())==stamp,'Inputs changed'
 else:manifest.write_text(json.dumps(stamp,indent=2))
 assert stamp[str(dp)]=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221' and stamp[str(ep)]=='a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0'
 rows={};recs={};tok=load_tokenizer()
 for tag,p in [('core',dp),('external',ep)]:
  for r in pd.read_parquet(p).to_dict('records'):
   refs=list(dict.fromkeys(str(v) for v in C.list_value(r['original_gold_answers'] if tag=='core' else r['gold_answers']) if str(v).strip()));r['original_gold_answers']=refs;r['answerable']=bool(r['answerable']);r['gold_answer']=r['gold_answer'] if tag=='core' else refs[0] if r['answerable'] else 'ABSTAIN';rows[r['id']]=r
  for r in pd.read_parquet(R/f'data/activations/gemma12b_stage10/{tag}_generations.parquet').to_dict('records'):
   i=r['id'];p0=tok.apply_chat_template([{'role':'user','content':C.user_content(rows[i])}],tokenize=True,add_generation_prompt=True);assert len(p0)==r['prompt_tokens'];recs[i]=dict(prompt_ids=list(p0),response=r['generated_answer'],generation_ids=list(map(int,r['generated_ids'])))
 base=pd.read_csv(bp,keep_default_na=False).set_index('id');assert len(rows)==len(recs)==len(base)==4400 and set(rows)==set(recs)==set(base.index)
 mf=pd.read_csv(mp);q=pd.read_csv(pred);q=q[q.role.isin(['IID_Test','OOD_Test','External_OOD'])];assert len(q)==6000 and not q.duplicated(['heldout','id']).any()
 db=sqlite3.connect(O/'cache.sqlite');db.execute('create table if not exists inference(k text primary key,v text)');db.execute('create table if not exists judge(k text primary key,v text)');db.commit()
 # Import previous semantic cache, retaining the identical payload hash.
 for p in R.glob('results/gemma12b_stage*/judging/judge_cache.sqlite'):
  with sqlite3.connect(p) as old:
   db.executemany('insert or ignore into judge values (?,?)',old.execute('select key,result from cache'));db.commit()
 g=GPU(recs,prompts,db);h=Hidden();out=[];frozen={}
 def grade(dest,cands):return X.judge(R,dest,'gemma12b',cands,rows,base,db,32)
 try:
  # Freeze all folds before evaluating any test policy.
  for f in sorted(q.heldout.unique()):
   dest=O/f;dest.mkdir(exist_ok=True);fp=dest/'Frozen.json';tr,va,cal=[mf[(mf.heldout==f)&(mf.role==role)].id.tolist() for role in ('Train','Validation','Calibration')];dev=va+cal;test=q[q.heldout==f].id.tolist();assert (len(tr),len(va),len(cal),len(test))==(1200,600,600,1500) and not set(tr+dev)&set(test)
   if fp.exists():frozen[f]=json.loads(fp.read_text());continue
   pt=g.ptrue(tr+dev,rows);scores={i:v['score'] for i,v in pt.items()};ts=[0.,1.000001]+sorted(set(scores.values()));before=base.outcome.to_dict()
   t=max(ts,key=lambda t:(sum((('AbsA' if rows[i]['answerable'] else 'AbsU') if i in scores and scores[i]<t else before[i]) in E.GOOD for i in tr+dev),-t))
   l,p,v,lt=X.lavi(g,dest,f,tr,va,cal,rows,h)
   def select(kind,layer,vec,grid,pos=None):
    cands={str(s):g.edited(kind,f,dev,layer,vec,s,pos=pos) for s in grid};j=grade(dest/(kind+'_validation'),cands);return float(max(cands,key=lambda k:(sum(j[k][i] in E.GOOD for i in dev),-list(cands).index(k))))
   a=select('lavi',l,v,E.LAVI_STRENGTHS,p)
   def pair(k):
    i,tag=k.rsplit(':',1);p0,u,aa=E.cca_spec(g,rows,i);return p0+[g.choice[u if tag=='U' else aa]]
   bank=g.featurebank(O/'CAA_Pair_Hidden',[i+s for i in tr for s in (':U',':A')],pair);cl,cv=E.fit_caa(g,dest,f,tr,dev,rows,bank);cs=select('caa',cl,cv,E.CAA_STRENGTHS);del bank
   cfg=dict(ptrue_threshold=float(t),lavi_layer=int(l),lavi_position=int(p),lavi_threshold=float(lt),answer_strength=a,caa_layer=int(cl),caa_strength=cs);D.atomic_json(fp,cfg);frozen[f]=cfg
  D.atomic_json(O/'Frozen.json',frozen)
  for f,cfg in frozen.items():
   dest=O/f;test=q[q.heldout==f];ids=test.id.tolist();v=np.load(dest/'Lavi_Vector.npy');cv=np.load(dest/'CAA_Vector.npy');l=cfg['lavi_layer'];p=cfg['lavi_position'];pt=g.ptrue(ids,rows);flags=h.get(ids,l,p)@(v/np.linalg.norm(v))>=cfg['lavi_threshold'];ha={}
   for i,flag in zip(ids,flags):
    z=E.hard(g,i,bool(flag),2*g.config['hidden_size'])
    if flag:z.update(flops=E.F.cost(g.config,len(g.base(i)),0)+2*g.config['hidden_size'],decode_tokens=0,generation_ids=[])
    ha[i]=z
   cands={'CoT':g.cot(ids,rows),'P(True)':{i:E.hard(g,i,i in pt and pt[i]['score']<cfg['ptrue_threshold'],pt.get(i,{}).get('extra',0)) for i in ids},'Lavi + HA':ha,'CAA':g.edited('caa',f,ids,cfg['caa_layer'],cv,cfg['caa_strength']),'Ans. steer.':g.edited('lavi',f,ids,l,v,cfg['answer_strength'],pos=p)}
   j=grade(dest/'test_judge',cands)
   for method,items in cands.items():
    for r in test.itertuples():
     i=r.id;z=items[i];out.append(dict(heldout=f,id=i,role=r.role,benchmark=r.benchmark,weight=r.weight,method=method,gold_u=not rows[i]['answerable'],baseline_correct=before_correct(base,i),correct=j[method][i] in E.GOOD,outcome=j[method][i],response=z['response'],flops=z['flops'],direct_flops=g.baseline(i)['flops'],prompt_tokens=z['prompt_tokens'],decode_tokens=z['decode_tokens']))
  d=pd.DataFrame(out);assert len(d)==30000 and not d.duplicated(['heldout','id','method']).any();d.to_csv(O/'Predictions.csv',index=False);metrics(d)
 finally:h.close();db.close();del g;gc.collect();torch.cuda.empty_cache()
 with zipfile.ZipFile(R.parent/'Gemma12B_17_External_Baselines_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in O.rglob('*'):
   if p.is_file() and p.suffix in ('.csv','.json') and 'CAA_Pair_Hidden' not in p.parts:z.write(p,p.relative_to(O))
 print('AUDIT',R.parent/'Gemma12B_17_External_Baselines_Audit.zip')
def before_correct(base,i):return base.loc[i,'outcome'] in E.GOOD
def metrics(d):
 out=[]
 for label,sub in [('IID',d[d.role=='IID_Test']),('Core OOD',d[d.role=='OOD_Test']),('External OOD',d[d.role=='External_OOD']),('Combined OOD',d[d.role!='IID_Test'])]:
  for method,t in sub.groupby('method'):
   for fold,v in [('ALL',t),*list(t.groupby('heldout'))]:
    w=v.weight;u=v.gold_u;ab=v.outcome.isin(['AbsA','AbsU','InvalidA','InvalidU']);tp=w[u&ab].sum();tn=w[~u&~ab].sum();fp=w[~u&ab].sum();fn=w[u&~ab].sum();rep=w[~v.baseline_correct&v.correct].sum();harm=w[v.baseline_correct&~v.correct].sum();rf=np.mean([sum(x.weight*x.flops)/sum(x.weight*x.direct_flops) for _,x in v.groupby('heldout')]);out.append(dict(evaluation=label,heldout=fold,method=method,n=len(v),effective_n=w.sum(),accuracy=w[v.correct].sum()/w.sum(),A_accuracy=w[v.correct&~u].sum()/w[~u].sum(),U_accuracy=w[v.correct&u].sum()/w[u].sum(),decision_macro_f1=.5*(2*tp/max(2*tp+fp+fn,1e-12)+2*tn/max(2*tn+fp+fn,1e-12)),repair=rep,harm=harm,net=rep-harm,relative_flops=rf))
 pd.DataFrame(out).to_csv(O/'Metrics.csv',index=False)
