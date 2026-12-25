import builtins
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
 root=Path(root); out=root/'results/test72_v1';out.mkdir(parents=True,exist_ok=True)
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
 from . import provail_detector71 as G
 from .provail_gate70 import fit_gate
 from scipy.special import expit, logit
 def features(ids,loc):
  if not isinstance(loc[0],int):return np.column_stack([features(ids,v) for v in loc])
  l,scope=loc;ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True);ii=[j+k+3 for j in A.scopes(k)[scope]]
  with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,ii].mean(1)
 def raw(b,ids,spec):
  if spec is None:
   x=hidden(ids);x=b['scaler'].transform(x);x=b['pca'].transform(x) if b['pca'] is not None else x;return prob(b['gate'],x)
  loc,m,cal,mode=spec;x=features(ids,loc);return G.calpred(m.predict(x),cal,mode)
 cache={}
 def policy(b,ids,spec,a,bias):
  key=(builtins.id(b),builtins.id(spec),tuple(ids))
  if key not in cache:
   x=hidden(ids);x=b['scaler'].transform(x);x=b['pca'].transform(x) if b['pca'] is not None else x
   r=np.column_stack([prob(u,x) for u,v in b['model']]);h=np.column_stack([prob(v,x) for u,v in b['model']]);cache[key]=(r,h,raw(b,ids,spec))
  r,h,p0=cache[key];p=expit(a*logit(np.clip(p0,1e-6,1-1e-6))+bias)[:,None]
  return choose(utility(p*r,(1-p)*h,b['beta'],b['gamma']),b['allowed'],b['threshold'])
 def metric(y,z):
  d=y[np.arange(len(z)),z]-y[:,0];return dict(net=int(d.sum()),repair=int((d>0).sum()),harm=int((d<0).sum()),changed=int((z!=0).sum()),accuracy=float((y[:,0]+d).mean()))
 for h in ('squad2','repliqa'):
  dest=out/h;dest.mkdir(exist_ok=True);src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];assert len(q)==1200 and np.array_equal(p.action_id,np.tile(np.arange(len(S)),len(q))) and not p.duplicated(['id','action_id']).any()
  tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all()
  for role in ('Train','Validation'):assert set(q[q.role.eq(role)].id)==set(md.iloc[parts[h][role]].id)
  y=p.final_outcome.isin(GOOD).to_numpy().reshape(len(q),len(S)).astype(int);ids=q.id.to_numpy();g=q.benchmark.to_numpy()[tr];labels=q.final_outcome.to_numpy()[tr];xt=hidden(ids[tr]);yt=y[tr]
  b=joblib.load(root/'results/test68_v1'/h/'Logistic.joblib');ng=joblib.load(root/'results/test70_v1'/h/'Logistic.joblib')['new_gate'];saved=joblib.load(root/'results/detector71_v1'/h/'Frozen_Candidates.joblib');specs={'68':None,'70':((ng[0],ng[1]),ng[2],ng[2].cal,ng[2].mode) if ng else None}
  # Gate70.predict already applies its calibrator.
  if ng:specs['70']=((ng[0],ng[1]),ng[2],None,'None')
  for name,(_,v) in saved.items():specs[name]=(v['loc'],v['model'],v['cal'],v['mode'])
  assert len(specs)==5
  # Refit conditional experts and gates on source-excluded training subsets.
  rr=np.zeros_like(yt,float);hh=rr.copy();raws={name:np.zeros(len(yt)) for name in specs};dim=b['selection']['dim'] or None;c=b['selection']['C']
  with threadpool_limits(limits=8):
   for group in sorted(set(g)):
    m=g==group;tmp=train(xt[~m],yt[~m],'Logistic',dim,c);z=tmp['scaler'].transform(xt[m]);z=tmp['pca'].transform(z) if tmp['pca'] is not None else z
    rr[m]=np.column_stack([prob(u,z) for u,v in tmp['model']]);hh[m]=np.column_stack([prob(v,z) for u,v in tmp['model']]);raws['68'][m]=prob(tmp['gate'],z)
    for name,spec in specs.items():
     if name=='68':continue
     if spec is None:raws[name][m]=raws['68'][m];continue
     loc,model,cal,mode=spec;xx=features(ids[tr],loc)
     if name=='70':
      kind='MLP' if model.model.__class__.__name__=='MLPClassifier' else 'Logistic';d=model.pca.n_components if model.pca is not None else None;mm=fit_gate(xx[~m],1-yt[~m,0],kind,d)
     else:
      row=saved[name][1]['row'];mm=G.Gate71(xx[~m],labels[~m],row['kind'],row['C'],row['dim'] or None,row['norm'],row['mlp'])
     raws[name][m]=mm.predict(xx[m])
    print(h,'OOF source',group,flush=True)
  cache.clear();rows=[];frozen={};best=None
  for name,spec in specs.items():
   # OOF raw scores are uncalibrated; selection on validation uses the actual frozen calibrated gate.
   local=[]
   for a in (.5,.75,1.,1.5,2.):
    for bias in (-1.,-.5,0.,.5,1.,1.5,2.):
     pp=expit(a*logit(np.clip(raws[name],1e-6,1-1e-6))+bias)[:,None];j=choose(utility(pp*rr,(1-pp)*hh,b['beta'],b['gamma']),b['allowed'],b['threshold']);d=yt[np.arange(len(j)),j]-yt[:,0];rates=np.array([d[g==v].mean() for v in sorted(set(g))]);score=float(rates.mean()-.5*rates.std());v=metric(y[va],policy(b,ids[va],spec,a,bias));row=dict(detector=name,scale=a,bias=bias,oof_score=score,oof_net=int(d.sum()),**v);rows.append(row);local.append(( (score,int(d.sum()),v['net'],-v['harm']),a,bias))
   key,a,bias=max(local);frozen[name+' transformed']=(b,spec,a,bias);frozen[name+' raw']=(b,spec,1.,0.)
   if best is None or key>best[0]:best=(key,name,a,bias)
  frozen['Selected']=(b,specs[best[1]],best[2],best[3]);D.atomic_csv(dest/'Search.csv',pd.DataFrame(rows));joblib.dump(frozen,dest/'Frozen.joblib');print(h,'SELECTED',best,flush=True)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS['llama'][0],local_files_only=True,use_fast=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 eng=None;allrows=[]
 for h in ('squad2','repliqa'):
  cache.clear();dest=out/h;bs=joblib.load(dest/'Frozen.joblib');v,n=A.bank(root,'llama',h,14);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};jobs=[];assign=[]
  for role in ('IID_Test','OOD_Test'):
   q=md.iloc[parts[h][role]].sort_values('id');assert len(q)==(300 if role=='IID_Test' else 500);train=md.iloc[np.r_[parts[h]['Train'],parts[h]['Validation']]];assert not set(q.id)&set(train.id) and not set(q.group_id)&set(train.group_id)
   x=hidden(q.id);choices={name:policy(b, q.id, spec, a, bias) for name,(b,spec,a,bias) in bs.items()};choices['Fixed']=np.full(len(q),bs['68 raw'][0]['fixed']);
   for method,z in choices.items():
    for r,j in zip(q.itertuples(),z):
     s=S[j];key=D.edit_key('llama',14,r.id,pos,ds[s]) if s else 'noop:'+r.id;job=dict(id=r.id,model='llama',heldout=h,benchmark=r.benchmark,role=role,protocol=role,group_id=r.group_id,layer=14,scope='Q1+T',strength=s,action_id=int(j),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key);jobs.append(job);assign.append(dict(id=r.id,protocol=role,method=method,edit_key=key,strength=s))
  plan=pd.DataFrame(jobs).drop_duplicates('edit_key').reset_index(drop=True);D.atomic_csv(dest/'Policy_Plan.csv',plan);D.atomic_csv(dest/'Assignments.csv',pd.DataFrame(assign));db=D.DB(dest/'generation.sqlite',D.sha([D.filehash(dest/'Policy_Plan.csv'),D.filehash(Path(__file__))]));done=db.read('edits')
  try:
   # Exact edit-key reuse from existing acquisitions; conflicting responses are regenerated.
   cache={}
   for f in [root/'results/overnight52_v1/full/llama_L14_Q1+T'/h/'Acquisition.csv',root/'results/main57_v1/llama'/h/'Judgments.csv',root/'results/test65_v1'/h/'Judgments.csv',root/'results/test66_v1'/h/'Judgments.csv',root/'results/test67_v1'/h/'Judgments.csv',root/'results/test68_v1'/h/'Judgments.csv',root/'results/test70_v1'/h/'Judgments.csv']:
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
   for method in ('Fixed',*bs):
    a=pd.DataFrame(assign);a=a[(a.protocol==role)&(a.method==method)].set_index('id').loc[ids];jj=j.loc[a.edit_key];assert np.array_equal(jj.baseline_outcome.to_numpy(),before);methods.append((method,jj.final_outcome.to_numpy(),jj.response.to_numpy(),a.strength.to_numpy()))
   for method,after,response,strength in methods:
    for i,id in enumerate(ids):allrows.append(dict(heldout=h,protocol=role,id=id,method=method,gold_a=gold[i],before=before[i],after=after[i],response=response[i],strength=strength[i]))
  D.atomic_csv(dest/'Results.csv',pd.DataFrame([r for r in allrows if r['heldout']==h]))
 frame=pd.DataFrame(allrows);D.atomic_csv(out/'Item_Results.csv',frame);rows=[]
 for key,g in frame.groupby(['heldout','protocol','method']):
  b=g.before.isin(GOOD);a=g.after.isin(GOOD);rows.append(dict(zip(['heldout','protocol','method'],key),n=len(g),accuracy=100*a.mean(),macro_f1=100*f1_score(~g.gold_a,g.after.isin({'AbsA','AbsU'}),average='macro',zero_division=0),repair=int((~b&a).sum()),harm=int((b&~a).sum()),net=int(a.sum()-b.sum())))
 f=pd.DataFrame(rows);D.atomic_csv(out/'Summary.csv',f);print(f.to_string(index=False));target=root.parent/'ProVAIL_72_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in ('.csv','.json','.joblib') and not p.name.startswith(('grid_','OOF_')):z.write(p,p.relative_to(out))
 print('SAVED',target,flush=True)
