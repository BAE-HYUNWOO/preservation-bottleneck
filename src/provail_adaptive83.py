from pathlib import Path
import time,json,sqlite3,gc,zipfile,fcntl,traceback
import numpy as np,pandas as pd,h5py,joblib
from threadpoolctl import threadpool_limits
from . import provail_validation77 as V
from .provail_final73 import judge_partial
A=V.A;D=V.D;P=V.P;B=V.B
GOOD=V.GOOD

def run(root,maximum=512):
 root=Path(root);out=root/'results/adaptive83_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,min(512,maximum))

def execute(root,out,maximum):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 assert transformers.__version__=='4.57.3'
 start=time.monotonic();errors=[];runtime=[];status={};plans=[]
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 c=pd.read_csv(root/'audit/83_Candidate_Sets.csv');assert len(c)==32
 D.atomic_csv(out/'Candidate_Sets.csv',c)
 def publish():
  for name in ('Validation_Summary','Validation_Predictions','Frozen_Selections','Bank_Audit'):
   files=list(out.glob(f'*/*/{name}.csv'))
   if files:D.atomic_csv(out/(name+'.csv'),pd.concat([pd.read_csv(f) for f in files],ignore_index=True))
  D.atomic_json(out/'Runtime.json',dict(elapsed_seconds=time.monotonic()-start,folds=runtime));D.atomic_json(out/'Errors.json',errors);D.atomic_json(out/'Status.json',status)
  target=root.parent/'ProVAIL_83_Validation_Results.zip';tmp=target.with_suffix('.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for f in out.rglob('*'):
    if f.suffix in ('.csv','.json','.joblib'):z.write(f,f.relative_to(out))
  tmp.replace(target)
 for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
  hp,recs,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[j+k+3 for j in pos]
  eng=mod=tok=None
  for h in B.FOLDS:
   tag=m+'/'+h;dest=out/m/h;dest.mkdir(parents=True,exist_ok=True);t0=time.monotonic()
   try:
    q=pd.concat([md.iloc[parts[h][r]].assign(role=r) for r in ('Train','Validation')]).sort_values('id');assert len(q)==1200 and q.id.is_unique
    tr=q.role.eq('Train').to_numpy();va=~tr;assert not set(q[tr].group_id)&set(q[va].group_id)
    grids={int(r.k):[float(s) for s in r.strengths.split(';')] for r in c[(c.model==m)&(c.heldout==h)].itertuples()};S=np.array(grids[6]);assert len(S)==6 and S[0]==0 and all(len(grids[j])==j and set(grids[j])<=set(grids[j+1]) for j in (3,4,5))
    vp=root/'results/refine81_peak_v1'/m/h/'Validation_Bank.csv';valid=pd.read_csv(vp,keep_default_na=False);assert valid.role.eq('Validation').all() and set(valid.id)==set(q[va].id)
    fixed=float(json.loads((vp.parent/'Selection.json').read_text())['selected']['strength']);assert all(fixed in a for a in grids.values())
    v,n=A.bank(root,m,h,l);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};assert all(np.isfinite(d).all() for d in ds.values())
    rows=[]
    for r in q[tr].itertuples():
     for j,s in enumerate(S):
      rows.append(dict(id=r.id,model=m,heldout=h,benchmark=r.benchmark,role='Train',protocol='Train',group_id=r.group_id,layer=l,scope=scope,strength=s,action_id=j,action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=D.edit_key(m,l,r.id,pos,ds[s]) if s else 'noop:'+r.id))
    p=pd.DataFrame(rows);D.atomic_csv(dest/'Policy_Plan.csv',p)
    src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv' if m=='llama' and h in B.FOLDS[:2] else root/'results/final73_v1'/m/h/'train/Judgments.csv'
    old=pd.read_csv(src,keep_default_na=False);old=old[old.role.eq('Train')];assert set(old.id)==set(q[tr].id)
    # Authoritative same-fold judged rows, including repaired bank, take priority.
    old=old[['id','edit_key','response','final_outcome']].drop_duplicates();assert not old.duplicated(['id','edit_key']).any()
    reused=p.merge(old,on=['id','edit_key'],how='inner');missing=p[~p.edit_key.isin(reused.edit_key)].copy();assert missing.strength.ne(0).all()
    bankfile=dest/'Train_Bank.csv';signature=D.sha([D.filehash(dest/'Policy_Plan.csv'),D.filehash(src),D.filehash(vp),D.filehash(Path(__file__))]);manifest=dest/'Bank_Manifest.json'
    if bankfile.exists() and manifest.exists() and json.loads(manifest.read_text())['signature']==signature:
     train=pd.read_csv(bankfile,keep_default_na=False);assert len(train)==len(p)
    else:
     wanted=set(missing.edit_key);cache={};conflicts=set()
     def add(key,response):
      if key not in wanted or not isinstance(response,str):return
      if key in cache and cache[key]!=response:conflicts.add(key)
      else:cache[key]=response
     # Restrict CSV reuse to training/validation rows; no test result files.
     for f in (root/'results').rglob('*.csv'):
      if out in f.parents or f.name not in ('Acquisition.csv','Judgments.csv','Labels.csv','Action_Bank.csv','Validation_Bank.csv') or any('test' in a.lower() for a in f.relative_to(root/'results').parts[:-1]):continue
      cols=set(pd.read_csv(f,nrows=0).columns);role='role' if 'role' in cols else 'protocol' if 'protocol' in cols else None
      if not role or not {'edit_key','response'}<=cols:continue
      for chunk in pd.read_csv(f,usecols=['edit_key','response',role],keep_default_na=False,chunksize=50000):
       for r in chunk[chunk[role].isin(['Train','Validation'])&chunk.edit_key.isin(wanted)].itertuples():add(r.edit_key,r.response)
     for key in conflicts:cache.pop(key,None)
     db=D.DB(dest/'generation.sqlite',signature)
     try:
      done=db.read('edits');reuse=[(key,dict(response=value)) for key,value in cache.items() if key not in done];db.commit(reuse,[]);done.update(reuse)
      pending=missing[~missing.edit_key.isin(done)].to_dict('records');pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));print(tag,'NEW GENERATION',len(pending),'REUSED JUDGED',len(reused),'CACHE',len(reuse),'CONFLICTS',len(conflicts),flush=True)
      if pending:
       if eng is None:
        path=Path('/root/rlads_models')/A.MODELS[m][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok)
       def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])
       probe=pending[:2]+pending[-2:];single=[gen([r])[0] for r in probe]
       try:fast=gen(probe)==single
       except torch.cuda.OutOfMemoryError:fast=False;torch.cuda.empty_cache()
       D.atomic_json(dest/'Parity.json',dict(passed=fast));cap=4 if fast else 1;last=1;oom=False;streak=0;i=0;gs=time.monotonic()
       while i<len(pending):
        batch=pending[i:i+cap]
        try:
         seq=gen(batch);assert len(seq)==len(batch);vals=[(r['edit_key'],dict(response=tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False))) for r,t in zip(batch,seq)];db.commit(vals,[]);done.update(vals);i+=len(batch);last=len(batch);streak+=1
         if fast and streak>=4:cap=min(maximum,cap+2 if oom else cap*2);streak=0
        except torch.cuda.OutOfMemoryError:
         gc.collect();torch.cuda.empty_cache()
         if len(batch)==1:raise
         cap=max(1,min(last,len(batch)-1) if not oom else len(batch)-2);oom=True;streak=0;continue
        D.progress(tag,i,len(pending),gs,0,f'batch={len(batch)} cap={cap}')
     finally:db.close()
     if len(missing):
      jd=dest/'judge';jd.mkdir(exist_ok=True);D.atomic_csv(jd/'Policy_Plan.csv',missing);j=judge_partial(root,jd,missing,done)
      if len(j)!=len(missing):j=judge_partial(root,jd,missing,done)
      assert len(j)==len(missing),'Pending judge rows; rerun to resume'
      train=pd.concat([reused,j[reused.columns]],ignore_index=True)
     else:train=reused
     assert len(train)==len(p) and not train.duplicated(['id','strength']).any();D.atomic_csv(bankfile,train);D.atomic_json(manifest,dict(signature=signature));D.atomic_csv(dest/'Bank_Audit.csv',pd.DataFrame([dict(model=m,heldout=h,rows=len(p),judged_reuse=len(reused),response_reuse=len(reuse),new_generation=len(pending),conflicts=len(conflicts))]))
    valid=valid[valid.strength.isin(S)].copy();assert len(valid)==int(va.sum())*6
    j=pd.concat([train,valid],ignore_index=True).sort_values(['id','strength']);assert len(j)==7200 and not j.duplicated(['id','strength']).any();assert np.array_equal(j.id.to_numpy(),np.repeat(q.id.to_numpy(),6));assert np.allclose(j.strength,np.tile(S,len(q)));assert set(j.final_outcome)<=set(V.LABELS)
    y=j.final_outcome.isin(GOOD).to_numpy().reshape(len(q),6).astype(int);labels=j[j.strength.eq(0)].final_outcome.to_numpy();ix,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
    with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
    train_policy(dest,m,h,q,x,y,labels,tr,S,grids,fixed,signature)
    status[tag]='complete'
   except Exception as e:
    errors.append(dict(fold=tag,error=repr(e),traceback=traceback.format_exc()));status[tag]='failed';print(errors[-1],flush=True)
   runtime.append(dict(fold=tag,seconds=time.monotonic()-t0));publish()
  eng=mod=tok=None;gc.collect();torch.cuda.empty_cache()
 publish();print('TOTAL ELAPSED MINUTES',round((time.monotonic()-start)/60,2),flush=True)
 assert len(status)==8 and all(s=='complete' for s in status.values()),'Incomplete folds; inspect Errors.json and rerun'

def train_policy(dest,m,h,q,x,y,labels,tr,S,grids,fixed,signature):
 va=~tr;xt,yt,gt=x[tr],y[tr],q.benchmark.to_numpy()[tr];xv,yv,gv=x[va],y[va],q.benchmark.to_numpy()[va];assert len(set(gt))==3
 V.S=S;V.GRIDS={k:[int(np.flatnonzero(S==s)[0]) for s in a] for k,a in grids.items()}
 # Same previously frozen method-specific OOF criteria; validation selects K and PCA/C.
 criteria={'Binary':('Balanced',2.5,0.),'Multiclass':('WeightedNet',1.5,0.)}
 V.CRIT=list(criteria.values());rows=[];preds=[];packs={};fixedstats=V.stats(yv,np.full(len(yv),int(np.flatnonzero(S==fixed)[0])),gv)[0]
 for dim,c in [(16,.01),(32,.001),(32,.01),(32,.1),(64,.01)]:
  ck=dest/f'Fit_{dim}_{c}.joblib'
  if ck.exists():
   saved=joblib.load(ck);assert saved['signature']==signature;b,oof,vp=saved['b'],saved['oof'],saved['vp']
  else:
   with threadpool_limits(limits=4):
    oof=[np.zeros_like(yt,float),np.zeros_like(yt,float),np.zeros(len(yt)),np.zeros(len(yt))]
    for group in sorted(set(gt)):
     mask=gt==group;b=V.fit(xt[~mask],yt[~mask],labels[tr][~mask],dim,c)
     for dst,val in zip(oof,B.predict_parts(b,xt[mask])):dst[mask]=val
    b=V.fit(xt,yt,labels[tr],dim,c);vp=B.predict_parts(b,xv)
   tmp=ck.with_suffix('.tmp');joblib.dump(dict(signature=signature,b=b,oof=oof,vp=vp),tmp);tmp.replace(ck)
  packs[(dim,c)]=b
  for method,criterion in criteria.items():
   for k in grids:
    rank,params,ts=V.search(oof,yt,gt,method,k)[criterion];z=V.choose(vp,method,k,params);a,_=V.stats(yv,z,gv)
    rec=dict(model=m,heldout=h,method=method,k=k,dim=dim,C=c,params=json.dumps(params),oof_score=rank[0],fixed_strength=fixed,fixed_accuracy=fixedstats['accuracy'],**a);rows.append(rec)
    preds.append(pd.DataFrame(dict(model=m,heldout=h,method=method,k=k,dim=dim,C=c,id=q.id[va].to_numpy(),strength=S[z],before=yv[:,0],after=yv[np.arange(len(z)),z])))
    print(m,h,method,k,dim,c,'VALID',a['accuracy'],flush=True)
 f=pd.DataFrame(rows);assert len(f)==40
 ranked=f.sort_values(['accuracy','harm','k','dim','C'],ascending=[False,True,True,True,True]);summary=ranked.groupby(['method','k'],sort=False).head(1);selected=ranked.groupby('method',sort=False).head(1);assert len(summary)==8 and len(selected)==2
 D.atomic_csv(dest/'Validation_Candidates.csv',f);D.atomic_csv(dest/'Validation_Summary.csv',summary);D.atomic_csv(dest/'Frozen_Selections.csv',selected)
 pred=pd.concat(preds,ignore_index=True).merge(summary[['method','k','dim','C']],on=['method','k','dim','C']);D.atomic_csv(dest/'Validation_Predictions.csv',pred)
 for r in selected.itertuples():
  joblib.dump(dict(model=packs[(r.dim,r.C)],strengths=S,allowed=V.GRIDS[r.k],params=json.loads(r.params),method=r.method,k=r.k,feature='hidden_only',train_ids=q.id[tr].tolist(),validation_ids=q.id[va].tolist(),selection=r._asdict()),dest/f'Frozen_{r.method}.joblib')
