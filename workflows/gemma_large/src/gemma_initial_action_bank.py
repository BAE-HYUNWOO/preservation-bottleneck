from pathlib import Path
import hashlib,json,sqlite3,time,gc,zipfile,fcntl
import numpy as np,pandas as pd,torch
from .gemma_runtime import load_model,load_tokenizer,get_layers,encode_prompt,make_batch
from .provail_common import user_content
R=Path('/root/autodl-tmp/preservation-bottleneck')
S={**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8)),**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 o=R/'results/gemma12b_stage14a';o.mkdir(parents=True,exist_ok=True)
 with (o/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(o)
def execute(o):
 b=R/'results/gemma12b_stage13b'; dp=R/'data/splits98/Dataset.parquet';mp=R/'data/splits98/LODO_Split_Manifest.csv';jp=R/'results/gemma12b_stage11/Baseline_Judgments.csv'
 paths=[dp,mp,jp,b/'Directions.npz',R/'results/gemma12b_stage13h/Screening_Samples.csv',R/'results/gemma12b_stage13h_judging/Candidate_Metrics.csv',R/'results/gemma12b_stage13h/Generations.csv',Path(__file__).with_name('llama_extended_refinement.py'),Path(__file__),Path(__file__).with_name('gemma_runtime.py')]
 stamp={str(p):sha(p) for p in paths}; sp=o/'Manifest.json'
 if sp.exists():assert json.loads(sp.read_text())==stamp,'Input changed'
 else:sp.write_text(json.dumps(stamp,indent=2))
 d=pd.read_parquet(dp).set_index('id',drop=False);q=pd.read_csv(R/'results/gemma12b_stage13h/Screening_Samples.csv');m=pd.read_csv(mp);j=pd.read_csv(jp);j=j[j.dataset=='core'].set_index('id');bank=dict(np.load(b/'Directions.npz'));assert len(q)==600 and len(S)==11
 from .llama_extended_refinement import sample_train,select_candidates
 metrics=pd.read_csv(R/'results/gemma12b_stage13h_judging/Candidate_Metrics.csv')
 assert len(metrics)==10 and metrics.n.eq(150).all()
 rank,selected,grids,peaks,actions=select_candidates(metrics)
 choices=pd.concat(selected.values());assert len(choices)==4 and sum(map(len,grids.values()))==20
 choices['strength_grid']=[json.dumps(grids[r.heldout,int(r.layer),r.scope]) for r in choices.itertuples()]
 (o/'Actions.json').write_text(json.dumps(actions,indent=2));rank.to_csv(o/'Layer_Scope_Ranking.csv',index=False);choices.to_csv(o/'Selected_Candidates.csv',index=False)
 samples=[]
 for i,(f,old) in enumerate(q.groupby('heldout')):
  va=m[(m.heldout==f)&(m.role=='Validation')].id
  assert len(va)==600 and set(old.id)<=set(va)
  v=j.loc[va].reset_index();assert not v.benchmark.eq(f).any()
  tr=m[(m.heldout==f)&(m.role=='Train')].id
  assert len(tr)==1200 and not set(tr)&set(va)
  x=j.loc[old.id].reset_index().assign(heldout=f,role='Validation')
  y=sample_train(j.loc[tr].reset_index(),10642+i).assign(heldout=f,role='Train')
  assert len(x)==150 and len(y)==200 and not set(x.id)&set(y.id)
  samples.extend([x,y])
 q=pd.concat(samples);q[['heldout','id','benchmark','answerable','outcome','role']].to_csv(o/'Screening_Samples.csv',index=False)
 q.groupby(['heldout','benchmark','answerable','outcome']).size().rename('n').reset_index().to_csv(o/'Sampling_Balance.csv',index=False)
 tok=load_tokenizer();ids={i:encode_prompt(tok,user_content(d.loc[i])) for i in q.id.unique()};plan=[]
 for f,g in q.groupby('heldout'):
  for c in choices[choices.heldout==f].itertuples():
   for a in grids[f,int(c.layer),c.scope]:
    for i in sorted(g.id):plan.append(dict(key=len(plan),heldout=f,layer=int(c.layer),scope=c.scope,strength=a,id=i))
 assert len(plan)==7000;pd.DataFrame(plan).to_csv(o/'Plan.csv',index=False)
 db=sqlite3.connect(o/'cache.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen(k INTEGER PRIMARY KEY,response TEXT NOT NULL)');done=dict(db.execute('SELECT k,response FROM gen'));assert set(done)<=set(range(len(plan)))
 old=pd.read_csv(R/'results/gemma12b_stage13h/Generations.csv',keep_default_na=False)
 fields=['heldout','layer','scope','strength','id']
 assert not old.duplicated(fields).any()
 oldmap={tuple(getattr(r,k) for k in fields):r.response for r in old.itertuples()}
 reuse=[(r['key'],oldmap[tuple(r[k] for k in fields)]) for r in plan if tuple(r[k] for k in fields) in oldmap]
 assert len(reuse)==600
 for k,v in reuse:
  if k in done:assert done[k]==v
 db.executemany('INSERT OR IGNORE INTO gen VALUES (?,?)',reuse);db.commit();done.update(reuse)
 reused={k for k,v in reuse}
 pd.DataFrame([dict(key=r['key'],source='13H_reuse' if r['key'] in reused else '14A_new') for r in plan]).to_csv(o/'Generation_Provenance.csv',index=False)
 print('[REUSED]',len(reuse),'[NEW TOTAL]',len(plan)-len(reuse),flush=True)
 pending=sorted((r for r in plan if r['key'] not in done),key=lambda r:(r['layer'],len(ids[r['id']]),r['key']))
 if pending:
  model=load_model();device=model.get_input_embeddings().weight.device;total=torch.cuda.get_device_properties(device).total_memory
  @torch.inference_mode()
  def gen(rows):
   batch=make_batch(tok,[ids[r['id']] for r in rows],device);w=batch['input_ids'].shape[1];a=np.zeros((len(rows),8,3840),np.float32)
   for i,r in enumerate(rows):
    p=S[r['scope']];k=f"{r['heldout']}_{r['layer']}";a[i,p]=-r['strength']*bank[k+'_v'][p]*bank[k+'_n'][p,None]/np.sqrt(len(p))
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
   print(f'GEN {len(done)}/7000 ({len(done)/7000:.1%}) {rate:.2f}/s ETA {(7000-len(done))/rate/60:.1f} min batch={len(rows)} cap={cap}',flush=True)
 assert len(done)==len(plan);pd.DataFrame(plan).assign(response=[done[r['key']] for r in plan]).to_csv(o/'Generations.csv',index=False);db.close()
 (o/'Summary.json').write_text(json.dumps(dict(status='GENERATION_COMPLETE',items=len(done),judging_complete=False,reused=600,new=6400),indent=2))
 with zipfile.ZipFile(R.parent/'Gemma12B_14A_Generation_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.name)
