from pathlib import Path
import json, time, gc, zipfile, warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.linear_model\._logistic")
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
A=P.A; D=P.D; S=P.S; GOOD={'CorrectA','AbsU'}

def run(root,maximum=512):
 import torch, transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 root=Path(root); out=root/'results/test68_v1';out.mkdir(parents=True,exist_ok=True)
 assert transformers.__version__=='4.57.3'
 report=json.loads((root/'results/repair63_v2/Report.json').read_text());assert report['repair_complete']
 hp,recs,lookup=A.load_model_inputs(root,'llama'); k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 def hidden(ids):
  ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
  with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,14],np.float32)[inv][:,idx].mean(1)
 def prob(m,x):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1]
 def fit(x,t,c):return 0.0 if not len(t) else float(t[0]) if len(np.unique(t))==1 else LogisticRegression(C=c,max_iter=500).fit(x,t)
 def shared(x,j):
  a=np.full((len(x),1),S[j]);return np.column_stack([x,x*a,a,a*a])
 def probabilities(b,x):
  x=b['scaler'].transform(x);x=b['pca'].transform(x) if b['pca'] is not None else x
  pw=prob(b['gate'],x)[:,None]
  if b['kind']=='Shared Logistic':
   u,v=b['model'];pr=np.column_stack([prob(u,shared(x,j)) for j in range(len(S))]);ph=np.column_stack([prob(v,shared(x,j)) for j in range(len(S))])
  else:
   pr=np.column_stack([prob(u,x) for u,v in b['model']]);ph=np.column_stack([prob(v,x) for u,v in b['model']])
  if b['kind']=='Ordinal':pr=np.maximum.accumulate(pr,1);ph=np.maximum.accumulate(ph,1)
  pr*=pw;ph*=1-pw;pr[:,0]=0;ph[:,0]=0
  assert np.isfinite(pr).all() and np.isfinite(ph).all()
  return pr,ph
 def utility(pr,ph,beta,gamma):return pr-beta*ph-gamma*np.asarray(S)[None,:]
 def choose(p,allowed,t):
  p=p.copy();p[:,0]=0;p[:,~allowed]=-np.inf;z=p.argmax(1);return np.where(p[np.arange(len(z)),z]>t,z,0)
 def predict(b,x):return choose(utility(*probabilities(b,x),b['beta'],b['gamma']),b['allowed'],b['threshold'])
 def train(x,y,kind,dim,c):
  sc=StandardScaler().fit(x);xx=sc.transform(x);pc=PCA(n_components=dim,svd_solver='randomized',random_state=66).fit(xx) if dim else None;xx=pc.transform(xx) if pc is not None else xx
  wrong=y[:,0]==0;correct=~wrong;gate=fit(xx,wrong,c)
  d=y-y[:,:1];r=d>0;ha=d<0;s=y.shape[1];fr=np.where(r.any(1),r.argmax(1),s);fh=np.where(ha.any(1),ha.argmax(1),s)
  if kind=='Shared Logistic':
   zr=np.concatenate([shared(xx[wrong],j) for j in range(1,s)]);zh=np.concatenate([shared(xx[correct],j) for j in range(1,s)])
   models=(fit(zr,r[wrong,1:].T.ravel(),c),fit(zh,ha[correct,1:].T.ravel(),c))
  else:
   rr=r if kind=='Logistic' else fr[:,None]<=np.arange(s);hh=ha if kind=='Logistic' else fh[:,None]<=np.arange(s)
   models=[(0.0,0.0)]+[(fit(xx[wrong],rr[wrong,j],c),fit(xx[correct],hh[correct,j],c)) for j in range(1,s)]
  return dict(kind=kind,scaler=sc,pca=pc,model=models,gate=gate)
 def metric(y,z):
  d=y[np.arange(len(z)),z]-y[:,0];return dict(net=int(d.sum()),repair=int((d>0).sum()),harm=int((d<0).sum()),changed=int((z!=0).sum()),accuracy=float((y[:,0]+d).mean()))
 kinds=('Logistic','Ordinal','Shared Logistic');dims=(16,32,64,128,None);cs=(.001,.01,.1,1.);start=time.monotonic();total=2*len(kinds)*len(dims)*len(cs);counter=0
 for h in ('squad2','repliqa'):
  dest=out/h;dest.mkdir(exist_ok=True);src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];n=len(q);s=len(S);assert n==1200 and len(p)==n*s and not p.duplicated(['id','action_id']).any();assert np.array_equal(p.action_id.to_numpy(),np.tile(np.arange(s),n));tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all()
  for role in ('Train','Validation'):assert set(q[q.role.eq(role)].id)==set(md.iloc[parts[h][role]].id)
  x=hidden(q.id);y=p.final_outcome.isin(GOOD).to_numpy().reshape(n,s).astype(int);xt=x[tr];yt=y[tr];yv=y[va];groups=q.benchmark.to_numpy()[tr];assert len(set(groups))==3;fixed=int(yv.sum(0).argmax());rows=[]
  for kind in kinds:
   path=dest/f'{kind}.joblib';oldpath=root/'results/test66_v1'/h/f'{kind}.joblib';stamp=D.sha([D.filehash(src),D.filehash(oldpath),D.filehash(Path(__file__))]);best=None
   if path.exists():
    b=joblib.load(path);assert b['stamp']==stamp;rows.extend(b['calibration']);continue
   old=joblib.load(oldpath);sel=old['selection'];dim=sel['dim'] or None;c=sel['C'];print(h,kind,'conditional training',sel,flush=True)
   with threadpool_limits(limits=16):b=train(xt,yt,kind,dim,c)
   checkpoint=dest/f'OOF_{kind}.joblib'
   if checkpoint.exists():
    saved=joblib.load(checkpoint);assert saved['stamp']==stamp;pr,ph=saved['pr'],saved['ph']
   else:
    pr=np.empty_like(yt,dtype=float);ph=np.empty_like(yt,dtype=float)
    with threadpool_limits(limits=16):
     for i,g in enumerate(sorted(set(groups))):
      mask=groups==g;tmp=train(xt[~mask],yt[~mask],kind,dim,c);pr[mask],ph[mask]=probabilities(tmp,xt[mask]);print(h,kind,'OOF',i+1,'/3','elapsed',round(time.monotonic()-start,1),'s',flush=True)
    joblib.dump(dict(stamp=stamp,pr=pr,ph=ph),checkpoint)
   pv,hv=probabilities(b,x[va]);cal=[];allowed=np.asarray(S)<=sel['cap']
   for beta in (1.,1.25,1.5,2.,3.):
    for gamma in (0.,.05,.10,.20):
     for t in (0.,.025,.05,.10):
      z=choose(utility(pr,ph,beta,gamma),allowed,t);om=metric(yt,z);worst=min(metric(yt[groups==g],z[groups==g])['net']/sum(groups==g) for g in set(groups));m=metric(yv,choose(utility(pv,hv,beta,gamma),allowed,t));row=dict(kind=kind,dim=dim or 0,C=c,cap=sel['cap'],beta=beta,gamma=gamma,threshold=t,oof_net=om['net'],oof_worst=worst,**m);cal.append(row)
      # Choose on source-held-out training predictions only; validation is reported, not optimized again.
      key=(worst,om['net'],-om['harm'],-om['changed']);candidate=dict(b,allowed=allowed,threshold=t,beta=beta,gamma=gamma,fixed=fixed,stamp=stamp,selection=row)
      if best is None or key>best[0]:best=(key,candidate)
   rows.extend(cal);b=best[1];b['calibration']=cal;joblib.dump(b,path);print(h,'FROZEN',b['selection'],flush=True)
  D.atomic_csv(dest/'Calibration.csv',pd.DataFrame(rows))
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS['llama'][0],local_files_only=True,use_fast=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 eng=None;allrows=[]
 for h in ('squad2','repliqa'):
  dest=out/h;bs={k:joblib.load(dest/f'{k}.joblib') for k in kinds};v,n=A.bank(root,'llama',h,14);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};jobs=[];assign=[]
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
   for f in [root/'results/overnight52_v1/full/llama_L14_Q1+T'/h/'Acquisition.csv',root/'results/main57_v1/llama'/h/'Judgments.csv',root/'results/test65_v1'/h/'Judgments.csv',root/'results/test66_v1'/h/'Judgments.csv',root/'results/test67_v1'/h/'Judgments.csv']:
    if f.exists():
     for r in pd.read_csv(f,keep_default_na=False).itertuples():
      if r.edit_key in cache and cache[r.edit_key]!=r.response:cache[r.edit_key]=None
      elif r.edit_key not in cache:cache[r.edit_key]=r.response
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
   for method in ('Fixed',*kinds):
    a=pd.DataFrame(assign);a=a[(a.protocol==role)&(a.method==method)].set_index('id').loc[ids];jj=j.loc[a.edit_key];assert np.array_equal(jj.baseline_outcome.to_numpy(),before);methods.append((method,jj.final_outcome.to_numpy(),jj.response.to_numpy(),a.strength.to_numpy()))
   for method,after,response,strength in methods:
    for i,id in enumerate(ids):allrows.append(dict(heldout=h,protocol=role,id=id,method=method,gold_a=gold[i],before=before[i],after=after[i],response=response[i],strength=strength[i]))
  D.atomic_csv(dest/'Results.csv',pd.DataFrame([r for r in allrows if r['heldout']==h]))
 frame=pd.DataFrame(allrows);D.atomic_csv(out/'Item_Results.csv',frame);rows=[]
 for key,g in frame.groupby(['heldout','protocol','method']):
  b=g.before.isin(GOOD);a=g.after.isin(GOOD);rows.append(dict(zip(['heldout','protocol','method'],key),n=len(g),accuracy=100*a.mean(),macro_f1=100*f1_score(~g.gold_a,g.after.isin({'AbsA','AbsU'}),average='macro',zero_division=0),repair=int((~b&a).sum()),harm=int((b&~a).sum()),net=int(a.sum()-b.sum())))
 f=pd.DataFrame(rows);D.atomic_csv(out/'Summary.csv',f);print(f.to_string(index=False));target=root.parent/'ProVAIL_68_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in ('.csv','.json','.joblib') and not p.name.startswith(('grid_','OOF_')):z.write(p,p.relative_to(out))
 print('SAVED',target,flush=True)
