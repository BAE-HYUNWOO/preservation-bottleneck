from pathlib import Path
import hashlib,json,sqlite3,time,gc,zipfile,fcntl
import numpy as np,pandas as pd,torch
from .gemma_runtime import load_model,load_tokenizer,get_layers,encode_prompt,make_batch
from .provail_common import user_content
R=Path('/root/autodl-tmp/preservation-bottleneck')
S={**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8)),**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 o=R/'results/gemma12b_stage18c';o.mkdir(parents=True,exist_ok=True)
 with (o/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(o)
def execute(o):
 b=R/'results/gemma12b_stage13b'; dp=R/'data/splits98/Dataset.parquet';mp=R/'data/splits98/LODO_Split_Manifest.csv';jp=R/'results/gemma12b_stage11/Baseline_Judgments.csv'
 prev=R/'results/gemma12b_stage14a'; frozen=R/'results/gemma12b_stage14d_adaptive'
 sel=pd.read_csv(frozen/'Provisional_Selections.csv'); actions=json.loads((frozen/'Actions.json').read_text())
 assert len(sel)==4 and sel.heldout.is_unique and sel.model.eq('ExtraTrees').all()
 paths=[dp,mp,jp,R/'data/extensions/final400/Dataset.parquet',R/'results/gemma12b_stage12/Predictions.csv',R/'results/gemma12b_stage15_penalty/Frozen_Weights.csv',b/'Directions.npz',prev/'Selected_Candidates.csv',frozen/'Provisional_Selections.csv',frozen/'Actions.json',Path(__file__),Path(__file__).with_name('gemma_runtime.py')]+[frozen/'models'/(v+'.joblib') for v in sel.model_id]
 paths.extend([R/'results/gemma12b_stage18b_judging/Judgments.csv',R/'results/gemma12b_stage14c_judging/Judgments.csv',R/'results/gemma12b_stage16/Actions.json']);stamp={str(p):sha(p) for p in paths};sp=o/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 assert sha(dp)=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
 ep=R/'data/extensions/final400/Dataset.parquet';assert sha(ep)=='a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0'
 d=pd.concat([pd.read_parquet(dp),pd.read_parquet(ep)],ignore_index=True).set_index('id',drop=False);assert d.index.is_unique
 m=pd.read_csv(R/'results/gemma12b_stage12/Predictions.csv');bank=dict(np.load(b/'Directions.npz'))
 q=m.loc[m['role'].isin(['IID_Test','OOD_Test','External_OOD']),['heldout','id','role','weight']].copy();assert len(q)==6000 and not q.duplicated(['heldout','id']).any()
 choices=pd.read_csv(prev/'Selected_Candidates.csv');assert len(choices)==4
 rev=pd.read_csv(R/'results/gemma12b_stage18b_judging/Judgments.csv');fw=pd.read_csv(R/'results/gemma12b_stage14c_judging/Judgments.csv');fw=fw[fw.role.eq('Validation')]
 acts=json.loads((R/'results/gemma12b_stage16/Actions.json').read_text());sets=[];grids={}
 for f in sorted(acts):
  r=rev[rev.heldout.eq(f)];mat=r.pivot(index='id',columns='strength',values='correct');assert len(mat)==150 and not mat.isna().any().any()
  base=r.drop_duplicates('id').set_index('id').loc[mat.index].baseline_correct.to_numpy(dtype=bool)
  aa=acts[f];av=fw[fw.heldout.eq(f)&fw.strength.isin(aa)].pivot(index='id',columns='strength',values='correct').reindex(mat.index);assert set(av.columns)==set(aa) and not av.isna().any().any()
  def pick(pool,k):
   cov=base.copy();chosen=[]
   for _ in range(k):
    a=max((a for a in pool if a not in chosen),key=lambda a:(int((pool[a]&~cov).sum()),int(pool[a].sum()-base.sum()),-abs(a),a));cov|=pool[a];chosen.append(a)
   return chosen
  rp={-float(a):mat[a].to_numpy(dtype=bool) for a in mat};rr=pick(rp,3);rp={a:rp[a] for a in rr};fp={float(a):av[a].to_numpy(dtype=bool) for a in aa};k=min(len(fp),3);grids[f]=[-a for a in rr]
  for name,ac in [('Abstention_matched',pick(fp,k)),('Answer_matched',pick(rp,k)),('Bidirectional_matched',pick({**fp,**rp},k)),('Abstention_full',list(fp)),('Answer_full',rr),('Bidirectional_full',list(fp)+rr)]:sets.append(dict(heldout=f,method=name,actions=json.dumps(ac),budget=len(ac)))
 pd.DataFrame(sets).to_csv(o/'Oracle_Action_Sets.csv',index=False)
 q.to_csv(o/'Screening_Samples.csv',index=False);choices.to_csv(o/'Selected_Candidates.csv',index=False)
 tok=load_tokenizer();ids={i:encode_prompt(tok,user_content(d.loc[i])) for i in q.id.unique()};plan=[]
 for c in choices.itertuples():
  f=c.heldout
  for a in grids[f]:
   for i in sorted(q[q.heldout.eq(f)].id):plan.append(dict(key=len(plan),heldout=f,layer=int(c.layer),scope=c.scope,strength=a,id=i))
 total_records=len(plan);assert total_records==18000;pd.DataFrame(plan).to_csv(o/'Plan.csv',index=False)
 (o/'Actions.json').write_text(json.dumps(grids,indent=2))
 db=sqlite3.connect(o/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen(k INTEGER PRIMARY KEY,response TEXT NOT NULL)');done=dict(db.execute('SELECT k,response FROM gen'));assert set(done)<=set(range(len(plan)))
 reuse=[]
 reused={k for k,v in reuse}
 pd.DataFrame([dict(key=r['key'],source='prior_reuse' if r['key'] in reused else 'reverse_new') for r in plan]).to_csv(o/'Generation_Provenance.csv',index=False)
 print('[REUSED]',len(reuse),'[NEW TOTAL]',len(plan)-len(reuse),flush=True)
 pending=sorted((r for r in plan if r['key'] not in done),key=lambda r:(r['layer'],len(ids[r['id']]),r['key']))
 if pending:
  model=load_model();device=model.get_input_embeddings().weight.device;total=torch.cuda.get_device_properties(device).total_memory
  @torch.inference_mode()
  def gen(rows):
   batch=make_batch(tok,[ids[r['id']] for r in rows],device);w=batch['input_ids'].shape[1];a=np.zeros((len(rows),8,3840),np.float32)
   for i,r in enumerate(rows):
    p=S[r['scope']];k=f"{r['heldout']}_{r['layer']}";a[i,p]=r['strength']*bank[k+'_v'][p]*bank[k+'_n'][p,None]/np.sqrt(len(p))
   delta=torch.from_numpy(a).to(device);calls=0
   def hook(mod,args,out):
    nonlocal calls
    calls+=1
    if calls!=1:return out
    h=out[0] if isinstance(out,tuple) else out;assert h.shape[1]==w and h.dtype==torch.bfloat16
    x=h.clone();v=(h[:,-8:].float()+delta).to(h.dtype);assert torch.isfinite(v).all();x[:,-8:]=v
    return (x,*out[1:]) if isinstance(out,tuple) else x
   handle=get_layers(model)[rows[0]['layer']].register_forward_hook(hook)
   try:y=model.generate(**batch,max_new_tokens=64,do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id,return_dict_in_generate=False,output_hidden_states=False,output_scores=False)
   finally:handle.remove()
   assert calls>=1
   return tok.batch_decode(y[:,w:].cpu(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
  i=0;cap=8;stable=0;recover=False;start=time.monotonic();initial=len(done)
  while i<len(pending):
   first=pending[i];low=len(ids[first['id']]);rows=[]
   for r in pending[i:i+cap]:
    n=len(ids[r['id']]);
    if r['layer']!=first['layer'] or n>low*1.25 or (len(rows)+1)*n>32768 and rows:break
    rows.append(r)
   torch.cuda.reset_peak_memory_stats();t=time.monotonic();oom=False
   try:answers=gen(rows)
   except torch.OutOfMemoryError:oom=True
   if oom:
    gc.collect();torch.cuda.empty_cache();assert len(rows)>1,'Singleton OOM';cap=max(1,len(rows)//2);recover=True;stable=0;continue
   peak=torch.cuda.max_memory_allocated()/total;vals=[(r['key'],a) for r,a in zip(rows,answers)];db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.commit();done.update(vals);i+=len(rows);stable+=1
   if peak>.90:cap=max(1,int(len(rows)*.8));recover=True;stable=0
   elif len(rows)==cap and peak<.82:
    if not recover:cap=min(512,cap*2)
    elif stable>=8:cap=min(512,cap+max(1,cap//8));stable=0
   rate=(len(done)-initial)/max(time.monotonic()-start,1e-6)
   with (o/'Runtime.jsonl').open('a') as f:f.write(json.dumps(dict(completed=len(done),batch=len(rows),cap=cap,peak_allocated=peak,seconds=time.monotonic()-t))+'\n')
   print(f'GEN {len(done)}/{total_records} ({len(done)/total_records:.1%}) {rate:.2f}/s ETA {(total_records-len(done))/rate/60:.1f} min batch={len(rows)} cap={cap}',flush=True)
 assert len(done)==len(plan);pd.DataFrame(plan).assign(response=[done[r['key']] for r in plan]).to_csv(o/'Generations.csv',index=False);db.close()
 (o/'Summary.json').write_text(json.dumps(dict(status='GENERATION_COMPLETE',items=len(done),judging_complete=False,reused=len(reuse),new=total_records-len(reuse)),indent=2))
 with zipfile.ZipFile(R.parent/'Gemma12B_18C_Generation_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.name)
