from pathlib import Path
import json, time, gc, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
A=P.A; D=P.D; S=P.S; GOOD={'CorrectA','AbsU'}

def run(root,maximum=512):
 import torch, transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 root=Path(root); out=root/'results/test65_v1';out.mkdir(parents=True,exist_ok=True)
 assert transformers.__version__=='4.57.3'
 report=json.loads((root/'results/repair63_v2/Report.json').read_text());assert report['repair_complete']
 hp,recs,lookup=A.load_model_inputs(root,'llama'); k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 def hidden(ids):
  ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
  with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,14],np.float32)[inv][:,idx].mean(1)
 def prob(m,x):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1]
 def fit(x,t):return float(t[0]) if len(np.unique(t))==1 else LogisticRegression(C=.1,max_iter=500).fit(x,t)
 def predict(b,x):
  x=b['scaler'].transform(x);pr=np.column_stack([prob(u,x) for u,v in b['model']]);ph=np.column_stack([prob(v,x) for u,v in b['model']]);p=np.maximum.accumulate(pr,1)-np.maximum.accumulate(ph,1) if b['kind']=='Ordinal' else pr-ph
  p[:,0]=0;p[:,~b['allowed']]=-np.inf;z=p.argmax(1);return np.where(p[np.arange(len(z)),z]>b['threshold'],z,0)
 # Freeze both policies for both folds before reading test outcomes.
 for h in ('squad2','repliqa'):
  dest=out/h;dest.mkdir(exist_ok=True);src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];n=len(q);s=len(S);assert n==1200 and len(p)==n*s and not p.duplicated(['id','action_id']).any();assert np.array_equal(p.action_id.to_numpy(),np.tile(np.arange(s),n));tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all()
  for role in ('Train','Validation'):assert set(q[q.role.eq(role)].id)==set(md.iloc[parts[h][role]].id)
  x=hidden(q.id);sc=StandardScaler().fit(x[tr]);xx=sc.transform(x);y=p.final_outcome.isin(GOOD).to_numpy().reshape(n,s).astype(int);d=y-y[:,:1];r=d>0;ha=d<0;fr=np.where(r.any(1),r.argmax(1),s);fh=np.where(ha.any(1),ha.argmax(1),s);allowed=np.r_[True,[(fr[va]==j).sum()>(fh[va]==j).sum() for j in range(1,s)]];yv=y[va];fixed=int(yv.sum(0).argmax());rows=[]
  for kind in ('Logistic','Ordinal'):
   path=dest/f'{kind}.joblib';stamp=D.sha([D.filehash(src),D.filehash(Path(__file__)),kind]);
   if path.exists():
    b=joblib.load(path);assert b['stamp']==stamp;rows.extend(b['calibration']);continue
   rr=r if kind=='Logistic' else fr[:,None]<=np.arange(s);hh=ha if kind=='Logistic' else fh[:,None]<=np.arange(s);models=[];start=time.monotonic()
   with threadpool_limits(limits=16):
    for j in range(s):
     models.append((fit(xx[tr],rr[tr,j]),fit(xx[tr],hh[tr,j])));print(h,kind,'fit',j+1,'/',s,'elapsed',round(time.monotonic()-start,1),flush=True)
   best=None;cal=[]
   for prune in (False,True):
    for t in (0,.025,.05,.1,.2,.3,.5,1):
     b=dict(kind=kind,model=models,scaler=sc,allowed=allowed if prune else np.ones(s,bool),threshold=t,fixed=fixed,stamp=stamp);z=predict(b,x[va]);dd=yv[np.arange(len(z)),z]-yv[:,0];row=dict(kind=kind,pruned=prune,threshold=t,accuracy=float((yv[:,0]+dd).mean()),repair=int((dd>0).sum()),harm=int((dd<0).sum()),net=int(dd.sum()),changed=int((z!=0).sum()));cal.append(row);key=(row['net'],-row['harm'],-row['changed']);
     if best is None or key>best[0]:best=(key,b,row)
   b=best[1];b['selection']=best[2];b['calibration']=cal;joblib.dump(b,path);rows.extend(cal);print(h,'FROZEN',best[2],flush=True)
  D.atomic_csv(dest/'Calibration.csv',pd.DataFrame(rows))
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS['llama'][0],local_files_only=True,use_fast=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 eng=None;allrows=[]
 for h in ('squad2','repliqa'):
  dest=out/h;bs={k:joblib.load(dest/f'{k}.joblib') for k in ('Logistic','Ordinal')};v,n=A.bank(root,'llama',h,14);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};jobs=[];assign=[]
  for role in ('IID_Test','OOD_Test'):
   q=md.iloc[parts[h][role]].sort_values('id');assert len(q)==(300 if role=='IID_Test' else 500);train=md.iloc[np.r_[parts[h]['Train'],parts[h]['Validation']]];assert not set(q.id)&set(train.id) and not set(q.group_id)&set(train.group_id)
   x=hidden(q.id);choices={k:predict(b,x) for k,b in bs.items()};choices['Fixed']=np.full(len(q),bs['Logistic']['fixed']);
   for method,z in choices.items():
    for r,j in zip(q.itertuples(),z):
     s=S[j];key=D.edit_key('llama',14,r.id,pos,ds[s]) if s else 'noop:'+r.id;job=dict(id=r.id,model='llama',heldout=h,benchmark=r.benchmark,role=role,protocol=role,group_id=r.group_id,layer=14,scope='Q1+T',strength=s,action_id=int(j),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key);jobs.append(job);assign.append(dict(id=r.id,protocol=role,method=method,edit_key=key,strength=s))
  plan=pd.DataFrame(jobs).drop_duplicates('edit_key').reset_index(drop=True);D.atomic_csv(dest/'Policy_Plan.csv',plan);D.atomic_csv(dest/'Assignments.csv',pd.DataFrame(assign));db=D.DB(dest/'generation.sqlite',D.sha([D.filehash(dest/'Policy_Plan.csv'),D.filehash(Path(__file__))]));done=db.read('edits')
  try:
   # Exact edit-key reuse from existing acquisitions; conflicting responses are regenerated.
   cache={}
   for f in [root/'results/overnight52_v1/full/llama_L14_Q1+T'/h/'Acquisition.csv',root/'results/main57_v1/llama'/h/'Judgments.csv']:
    if f.exists():
     for r in pd.read_csv(f,keep_default_na=False).itertuples():
      if r.edit_key in cache and cache[r.edit_key]!=r.response:cache[r.edit_key]=None
      else:cache[r.edit_key]=r.response
   reuse=[(r.edit_key,dict(response=cache[r.edit_key])) for r in plan.itertuples() if r.action=='Steering' and r.edit_key not in done and cache.get(r.edit_key) is not None];db.commit(reuse,[]);done.update(reuse)
   pending=plan[(plan.action=='Steering')&~plan.edit_key.isin(done)].to_dict('records');pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));print(h,'generation pending',len(pending),'reused',len(reuse),flush=True)
   if pending:
    if eng is None:
     mod=AutoModelForCausalLM.from_pretrained(Path('/root/rlads_models')/A.MODELS['llama'][0],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok)
    def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])
    probe=pending[:2]+pending[-2:];single=[gen([r])[0] for r in probe];fast=False
    try:fast=gen(probe)==single
    except torch.cuda.OutOfMemoryError:gc.collect();torch.cuda.empty_cache()
    D.atomic_json(dest/'Parity.json',dict(passed=fast));ctl=A.PilotBatch(initial=4,maximum=min(512,maximum));i=0;start=time.monotonic()
    while i<len(pending):
     batch=pending[i:i+(ctl.cap if fast else 1)]
     try:seq=gen(batch)
     except torch.cuda.OutOfMemoryError:
      if len(batch)==1:raise
      gc.collect();torch.cuda.empty_cache();ctl.oom(len(batch));continue
     assert len(seq)==len(batch);vals=[(r['edit_key'],dict(response=tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=t)) for r,t in zip(batch,seq)];db.commit(vals,[]);done.update(vals);i+=len(batch);ctl.success(len(batch));D.progress(h,i,len(pending),start,0,f'batch={len(batch)} cap={ctl.cap}')
  finally:db.close()
  j=A.judge(root,dest,plan,done);D.atomic_csv(dest/'Judgments.csv',j);assert j.edit_key.is_unique and set(j.edit_key)==set(plan.edit_key);j=j.set_index('edit_key')
  for role in ('IID_Test','OOD_Test'):
   q=md.iloc[parts[h][role]].sort_values('id');ids=q.id.tolist();b=base.loc[[( 'llama',i) for i in ids]];f=ref[(ref.model=='llama')&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert f.index.is_unique and set(f.index)==set(ids);flag=f.loc[ids].pred.eq('U').to_numpy();gold=q.answerable.to_numpy(bool);before=b.outcome.to_numpy()
   methods=[('Direct QA',before,b.response.to_numpy(),np.zeros(len(q))),('Detector + HA',np.where(flag,np.where(gold,'AbsA','AbsU'),before),np.where(flag,'ABSTAIN',b.response.to_numpy()),np.zeros(len(q)))]
   for method in ('Fixed','Logistic','Ordinal'):
    a=pd.DataFrame(assign);a=a[(a.protocol==role)&(a.method==method)].set_index('id').loc[ids];jj=j.loc[a.edit_key];assert np.array_equal(jj.baseline_outcome.to_numpy(),before);methods.append((method,jj.final_outcome.to_numpy(),jj.response.to_numpy(),a.strength.to_numpy()))
   for method,after,response,strength in methods:
    for i,id in enumerate(ids):allrows.append(dict(heldout=h,protocol=role,id=id,method=method,gold_a=gold[i],before=before[i],after=after[i],response=response[i],strength=strength[i]))
  D.atomic_csv(dest/'Results.csv',pd.DataFrame([r for r in allrows if r['heldout']==h]))
 frame=pd.DataFrame(allrows);D.atomic_csv(out/'Item_Results.csv',frame);rows=[]
 for key,g in frame.groupby(['heldout','protocol','method']):
  b=g.before.isin(GOOD);a=g.after.isin(GOOD);rows.append(dict(zip(['heldout','protocol','method'],key),n=len(g),accuracy=100*a.mean(),macro_f1=100*f1_score(~g.gold_a,g.after.isin({'AbsA','AbsU'}),average='macro',zero_division=0),repair=int((~b&a).sum()),harm=int((b&~a).sum()),net=int(a.sum()-b.sum())))
 f=pd.DataFrame(rows);D.atomic_csv(out/'Summary.csv',f);print(f.to_string(index=False));target=root.parent/'ProVAIL_65_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in ('.csv','.json','.joblib'):z.write(p,p.relative_to(out))
 print('SAVED',target,flush=True)
