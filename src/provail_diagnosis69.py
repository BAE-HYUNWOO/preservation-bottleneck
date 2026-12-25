from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr
from . import provail_training62 as P
A=P.A; D=P.D; S=np.asarray(P.S); GOOD={'CorrectA','AbsU'}

def run(root):
 root=Path(root); out=root/'results/diagnosis69_v1';out.mkdir(parents=True,exist_ok=True)
 report=json.loads((root/'results/repair63_v2/Report.json').read_text());assert report['repair_complete']
 hp,recs,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];idx=[p+k+3 for p in A.scopes(k)['Q1+T']]
 metrics=[];oracle=[];items=[]
 def prob(m,x):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1]
 def scores(h,g,component,s,t,p):
  t=np.asarray(t);p=np.asarray(p);both=len(np.unique(t))==2
  metrics.append(dict(heldout=h,benchmark=g,component=component,strength=s,n=len(t),positive=int(t.sum()),auroc=roc_auc_score(t,p) if both else np.nan,auprc=average_precision_score(t,p) if both else np.nan,brier=brier_score_loss(t,p) if len(t) else np.nan))
 for h in ('squad2','repliqa'):
  src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  modelpath=root/'results/test68_v1'/h/'Logistic.joblib';b=joblib.load(modelpath);assert b['kind']=='Logistic'
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)].copy();n=len(q);assert n==1200 and len(p)==n*len(S) and not p.duplicated(['id','action_id']).any();assert np.array_equal(p.action_id.to_numpy(),np.tile(np.arange(len(S)),n))
  y=p.final_outcome.isin(GOOD).to_numpy().reshape(n,len(S)).astype(int);mask=q.role.eq('Validation').to_numpy();assert not set(q[mask].group_id)&set(q[~mask].group_id);q=q[mask].reset_index(drop=True);y=y[mask]
  ix,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
  with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][ix,14],np.float32)[inv][:,idx].mean(1)
  x=b['scaler'].transform(x);x=b['pca'].transform(x) if b['pca'] is not None else x
  w=y[:,0]==0;d=y-y[:,:1];r=d>0;ha=d<0;pw=prob(b['gate'],x);pr=np.column_stack([prob(u,x) for u,v in b['model']]);ph=np.column_stack([prob(v,x) for u,v in b['model']]);pr[:,0]=ph[:,0]=0
  assert np.isfinite(pr).all() and np.isfinite(ph).all() and np.isfinite(pw).all()
  for g in ['ALL',*sorted(q.benchmark.unique())]:
   m=np.ones(len(q),bool) if g=='ALL' else q.benchmark.eq(g).to_numpy()
   scores(h,g,'Correctness (wrong)',0,w[m],pw[m])
   for j in range(1,len(S)):
    a=m&w;c=m&~w;scores(h,g,'Repair',S[j],r[a,j],pr[a,j]);scores(h,g,'Harm',S[j],ha[c,j],ph[c,j])
  # Expert oracle only substitutes labels on the expert's eligible population.
  # Off-population predictions are retained, avoiding accidental disclosure of correctness.
  rr=np.where(w[:,None],r,pr);hh=np.where(~w[:,None],ha,ph)
  allowed=np.asarray(b['allowed'],bool);assert allowed[0]
  policies={'Current':(pw,pr,ph),'Oracle-C':(w,pr,ph),'Oracle-R':(pw,rr,ph),'Oracle-H':(pw,pr,hh),'Oracle-C+R':(w,rr,ph),'Oracle-C+H':(w,pr,hh),'Oracle-All (frozen penalties)':(w,rr,hh)}
  raw=pw[:,None]*pr-(1-pw[:,None])*ph
  for name,(g,a,c) in policies.items():
   u=g[:,None]*a-b['beta']*(1-g[:,None])*c-b['gamma']*S;u[:,0]=0;u[:,~allowed]=-np.inf;z=u.argmax(1);z=np.where(u[np.arange(len(z)),z]>b['threshold'],z,0)
   if name=='Current':assert int(d[np.arange(len(z)),z].sum())==b['selection']['net']
   for i,j in enumerate(z):items.append(dict(heldout=h,id=q.id[i],benchmark=q.benchmark[i],method=name,strength=S[j],before=int(y[i,0]),after=int(y[i,j]),delta=int(d[i,j])))
  for name,z in [('Fixed',np.full(len(q),b['fixed'])),('Full Oracle (allowed)',np.where(allowed,y,-1).argmax(1)),('Full Oracle (all)',y.argmax(1))]:
   for i,j in enumerate(z):items.append(dict(heldout=h,id=q.id[i],benchmark=q.benchmark[i],method=name,strength=S[j],before=int(y[i,0]),after=int(y[i,j]),delta=int(d[i,j])))
  for j in range(1,len(S)):
   metrics.append(dict(heldout=h,benchmark='ALL',component='Utility',strength=S[j],n=len(q),mae=np.abs(raw[:,j]-d[:,j]).mean(),spearman=spearmanr(raw[:,j],d[:,j]).statistic))
  print(h,'diagnosis complete',flush=True)
 f=pd.DataFrame(items);assert not f.duplicated(['heldout','id','method']).any()
 for (h,m),g in f.groupby(['heldout','method']):
  oracle.append(dict(heldout=h,method=m,n=len(g),accuracy=g.after.mean(),repair=int((g.delta>0).sum()),harm=int((g.delta<0).sum()),net=int(g.delta.sum())))
 for name,rows in [('Component_Metrics',metrics),('Oracle_Summary',oracle),('Oracle_Items',items)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 print(pd.DataFrame(oracle).to_string(index=False));target=root.parent/'ProVAIL_69_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.glob('*.csv'):z.write(f,f.name)
 print('SAVED',target,flush=True)
