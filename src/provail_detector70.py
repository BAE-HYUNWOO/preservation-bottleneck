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
 root=Path(root); out=root/'results/test70_v1';out.mkdir(parents=True,exist_ok=True)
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
 from sklearn.neural_network import MLPClassifier
 from sklearn.metrics import roc_auc_score, brier_score_loss
 from sklearn.isotonic import IsotonicRegression
 from scipy.special import logit
 from .provail_gate70 import Gate, fit_gate, calibrate
 kinds=('Logistic',); start=time.monotonic()
 for h in ('squad2','repliqa'):
  dest=out/h;dest.mkdir(exist_ok=True);src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  oldpath=root/'results/test68_v1'/h/'Logistic.joblib';old=joblib.load(oldpath);stamp=D.sha([D.filehash(src),D.filehash(oldpath),D.filehash(Path(__file__)),D.filehash(Path(__file__).with_name('provail_gate70.py'))]);path=dest/'Logistic.joblib'
  if path.exists():
   assert joblib.load(path)['stamp']==stamp;continue
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];n=len(q);assert n==1200 and len(p)==n*len(S) and not p.duplicated(['id','action_id']).any();assert np.array_equal(p.action_id.to_numpy(),np.tile(np.arange(len(S)),n));tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all()
  for role in ('Train','Validation'):assert set(q[q.role.eq(role)].id)==set(md.iloc[parts[h][role]].id)
  y=p.final_outcome.isin(GOOD).to_numpy().reshape(n,len(S)).astype(int);w=1-y[:,0];groups=q.benchmark.to_numpy()[tr];assert len(set(groups))==3
  x=hidden(q.id);xx=old['scaler'].transform(x);xx=old['pca'].transform(xx) if old['pca'] is not None else xx
  pr=np.column_stack([prob(u,xx[va]) for u,v in old['model']]);ph=np.column_stack([prob(v,xx[va]) for u,v in old['model']]);allowed=old['allowed'];yv=y[va]
  def evaluate(pw):return metric(yv,choose(utility(pw[:,None]*pr,(1-pw[:,None])*ph,old['beta'],old['gamma']),allowed,old['threshold']))
  rows=[];baseline=prob(old['gate'],xx[va]);bm=evaluate(baseline);rows.append(dict(stage='baseline',layer=14,scope='Q1+T',kind='Logistic',dim=-1,calibration='None',auroc=roc_auc_score(w[va],baseline),brier=brier_score_loss(w[va],baseline),**bm));best=((bm['net'],-bm['harm'],roc_auc_score(w[va],baseline)),None)
  def features(layer,scope):
   ix,inv=np.unique([lookup[i] for i in q.id],return_inverse=True);ii=[j+k+3 for j in A.scopes(k)[scope]]
   with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,layer],np.float32)[inv][:,ii].mean(1)
  screening=[]
  with threadpool_limits(limits=16):
   for layer in range(28):
    for scope in ('T1','Q1+T','Q3+T'):
     xg=features(layer,scope);g=fit_gate(xg[tr],w[tr],'Logistic',None);pv=g.predict(xg[va]);auc=roc_auc_score(w[va],pv);m=evaluate(pv);row=dict(stage='screen',layer=layer,scope=scope,kind='Logistic',dim=0,calibration='None',auroc=auc,brier=brier_score_loss(w[va],pv),**m);rows.append(row);screening.append((auc,layer,scope));key=(m['net'],-m['harm'],auc)
     if key>best[0]:best=(key,(layer,scope,g))
     print(h,'screen',len(screening),'/84','elapsed',round(time.monotonic()-start,1),flush=True)
   shortlist=[(l,sc) for _,l,sc in sorted(screening,reverse=True)[:3]]
   count=0
   for layer,scope in shortlist:
    xg=features(layer,scope)
    for kind in ('Logistic','MLP64'):
     for dim in (16,32,64,128,None):
      g=fit_gate(xg[tr],w[tr],kind,dim);pv=g.predict(xg[va]);oof=np.empty(sum(tr));xt=xg[tr];wt=w[tr]
      for group in sorted(set(groups)):
       mask=groups==group;tmp=fit_gate(xt[~mask],wt[~mask],kind,dim);oof[mask]=tmp.predict(xt[mask])
      for mode in ('None','Platt','Isotonic'):
       cal=calibrate(oof,wt,mode);g2=Gate(g.scaler,g.pca,g.model,cal,mode);pp=g2.predict(xg[va]);m=evaluate(pp);auc=roc_auc_score(w[va],pp);rows.append(dict(stage='refine',layer=layer,scope=scope,kind=kind,dim=dim or 0,calibration=mode,auroc=auc,brier=brier_score_loss(w[va],pp),**m));key=(m['net'],-m['harm'],auc)
       if key>best[0]:best=(key,(layer,scope,g2))
      count+=1;print(h,'refine',count,'/30','elapsed',round(time.monotonic()-start,1),flush=True)
  old['stamp']=stamp;old['new_gate']=best[1];old['gate_selection_key']=best[0];joblib.dump(old,path);D.atomic_csv(dest/'Gate_Search.csv',pd.DataFrame(rows));print(h,'selected',best[0],flush=True)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS['llama'][0],local_files_only=True,use_fast=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 eng=None;allrows=[]
 for h in ('squad2','repliqa'):
  dest=out/h;bs={k:joblib.load(dest/f'{k}.joblib') for k in kinds};v,n=A.bank(root,'llama',h,14);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};jobs=[];assign=[]
  for role in ('IID_Test','OOD_Test'):
   q=md.iloc[parts[h][role]].sort_values('id');assert len(q)==(300 if role=='IID_Test' else 500);train=md.iloc[np.r_[parts[h]['Train'],parts[h]['Validation']]];assert not set(q.id)&set(train.id) and not set(q.group_id)&set(train.group_id)
   x=hidden(q.id);choices={name:predict(b,x) for name,b in bs.items()};
   for name,b in bs.items():
    if b['new_gate'] is not None:
     layer,scope,g=b['new_gate'];ii=[j+k+3 for j in A.scopes(k)[scope]];ix,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
     with h5py.File(hp,'r') as f:xg=np.asarray(f['hidden_states'][ix,layer],np.float32)[inv][:,ii].mean(1)
     xx=b['scaler'].transform(x);xx=b['pca'].transform(xx) if b['pca'] is not None else xx;pw=g.predict(xg)[:,None];pr=np.column_stack([prob(u,xx) for u,v in b['model']]);ph=np.column_stack([prob(v,xx) for u,v in b['model']]);choices[name]=choose(utility(pw*pr,(1-pw)*ph,b['beta'],b['gamma']),b['allowed'],b['threshold'])
   choices['Fixed']=np.full(len(q),bs['Logistic']['fixed']);
   for method,z in choices.items():
    for r,j in zip(q.itertuples(),z):
     s=S[j];key=D.edit_key('llama',14,r.id,pos,ds[s]) if s else 'noop:'+r.id;job=dict(id=r.id,model='llama',heldout=h,benchmark=r.benchmark,role=role,protocol=role,group_id=r.group_id,layer=14,scope='Q1+T',strength=s,action_id=int(j),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key);jobs.append(job);assign.append(dict(id=r.id,protocol=role,method=method,edit_key=key,strength=s))
  plan=pd.DataFrame(jobs).drop_duplicates('edit_key').reset_index(drop=True);D.atomic_csv(dest/'Policy_Plan.csv',plan);D.atomic_csv(dest/'Assignments.csv',pd.DataFrame(assign));db=D.DB(dest/'generation.sqlite',D.sha([D.filehash(dest/'Policy_Plan.csv'),D.filehash(Path(__file__))]));done=db.read('edits')
  try:
   # Exact edit-key reuse from existing acquisitions; conflicting responses are regenerated.
   cache={}
   for f in [root/'results/overnight52_v1/full/llama_L14_Q1+T'/h/'Acquisition.csv',root/'results/main57_v1/llama'/h/'Judgments.csv',root/'results/test65_v1'/h/'Judgments.csv',root/'results/test66_v1'/h/'Judgments.csv',root/'results/test67_v1'/h/'Judgments.csv',root/'results/test68_v1'/h/'Judgments.csv']:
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
 f=pd.DataFrame(rows);D.atomic_csv(out/'Summary.csv',f);print(f.to_string(index=False));target=root.parent/'ProVAIL_70_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in ('.csv','.json','.joblib') and not p.name.startswith(('grid_','OOF_')):z.write(p,p.relative_to(out))
 print('SAVED',target,flush=True)
