from pathlib import Path
import time, json, zipfile, warnings
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
CONVERGENCE_WARNINGS = 0
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
from .provail_gate70 import calibrate
from scipy.special import logit
A=P.A; D=P.D; S=np.asarray(P.S); GOOD={'CorrectA','AbsU'}
LABELS = ('CorrectA', 'AbsU', 'WrongA', 'AbsA', 'AnsU', 'InvalidA', 'InvalidU')
warnings.filterwarnings('ignore',category=FutureWarning,module=r'sklearn\.linear_model\._logistic')

def fit(x,y,c=.01,mlp=False):
 if not len(y):return 0.0
 if len(np.unique(y))==1:return float(y[0])
 m=MLPClassifier(hidden_layer_sizes=(64,),alpha=1,max_iter=150,random_state=71) if mlp else LogisticRegression(C=c,max_iter=500)
 global CONVERGENCE_WARNINGS
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always', ConvergenceWarning)
  result=m.fit(x,y)
 for warning in caught:
  if issubclass(warning.category, ConvergenceWarning):
   CONVERGENCE_WARNINGS += 1
  else:
   warnings.warn_explicit(
    warning.message, warning.category,
    warning.filename, warning.lineno)
 return result
def prob(m,x):
 return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,list(m.classes_).index(1)]
class Gate71:
 def __init__(self,x,y,kind,c,dim,norm,mlp=False):
  self.kind=kind;self.sc=Normalizer() if norm=='L2' else StandardScaler();z=self.sc.fit_transform(x);self.pc=PCA(n_components=min(dim,len(x)-1,x.shape[1]),svd_solver='randomized',random_state=71) if dim else None
  if self.pc is not None:z=self.pc.fit_transform(z)
  w=~np.isin(y,LABELS[:2]);self.models=[]
  if kind=='Binary':self.models=[fit(z,w.astype(int),c,mlp)]
  elif kind=='Multiclass':self.models=[fit(z,(y==v).astype(int),c,mlp) for v in LABELS]
  else:
   # Invalid is explicitly wrong; factorize valid outcomes into answerability, abstention and correctness.
   valid=~np.isin(y,['InvalidA','InvalidU']);a=np.isin(y,['CorrectA','WrongA','AbsA']);ab=np.isin(y,['AbsA','AbsU']);answered=valid&a&~ab
   self.models=[fit(z,(~valid).astype(int),c,mlp),fit(z[valid],a[valid].astype(int),c,mlp),fit(z[valid&a],ab[valid&a].astype(int),c,mlp),fit(z[valid&~a],ab[valid&~a].astype(int),c,mlp),fit(z[answered],(y[answered]=='CorrectA').astype(int),c,mlp)]
 def predict(self,x):
  z=self.sc.transform(x);z=self.pc.transform(z) if self.pc is not None else z
  p=np.column_stack([prob(m,z) for m in self.models]);
  if self.kind=='Binary':return p[:,0]
  if self.kind=='Multiclass':return p[:,2:].sum(1)/np.maximum(p.sum(1),1e-12)
  i,a,ba,bu,c=p.T;return 1-(1-i)*(a*(1-ba)*c+(1-a)*bu)
def calpred(p,cal,mode):
 if mode=='Platt':return cal.predict_proba(logit(np.clip(p,1e-6,1-1e-6))[:,None])[:,1]
 if mode=='Isotonic':return cal.predict(p)
 if mode=='Temperature':return 1/(1+np.exp(-logit(np.clip(p,1e-6,1-1e-6))/cal))
 return p
def getcal(p,y,mode):
 if mode=='Temperature':return min((.5,.75,1.,1.5,2.,3.),key=lambda t:np.mean((calpred(p,t,mode)-y)**2))
 return calibrate(p,y,mode)
def metrics(y,p):
 return dict(auroc=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,auprc=average_precision_score(y,p) if y.sum() else np.nan,brier=brier_score_loss(y,p),mean_p=float(p.mean()),prevalence=float(y.mean()))
def run(root):
 root=Path(root);out=root/'results/detector71_v1';out.mkdir(parents=True,exist_ok=True);hp,recs,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md);base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);report=json.loads((root/'results/repair63_v2/Report.json').read_text());assert report['repair_complete'];start=time.monotonic()
 def features(ids,l,scope):
  ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True);ii=[j+k+3 for j in A.scopes(k)[scope]]
  with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,ii].mean(1)
 for h in ('squad2','repliqa'):
  dest=out/h;dest.mkdir(exist_ok=True);src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv';assert D.filehash(src)==report['judgment_hashes'][h]
  p=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];assert len(q)==1200 and not p.duplicated(['id','action_id']).any() and np.array_equal(p.action_id,np.tile(np.arange(len(S)),len(q)))
  tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all();
  for role in ('Train','Validation'):assert set(q[q.role.eq(role)].id)==set(md.iloc[parts[h][role]].id)
  labels=q.final_outcome.to_numpy();assert set(labels)<=set(LABELS),set(labels);y=p.final_outcome.isin(GOOD).to_numpy().reshape(len(q),len(S)).astype(int);w=1-y[:,0];g=q.benchmark.to_numpy()[tr];groups=sorted(set(g));assert len(groups)==3
  old=joblib.load(root/'results/test68_v1'/h/'Logistic.joblib');new=joblib.load(root/'results/test70_v1'/h/'Logistic.joblib');x=features(q.id,14,'Q1+T');xx=old['scaler'].transform(x);xx=old['pca'].transform(xx) if old['pca'] is not None else xx
  pr=np.column_stack([prob(u,xx) for u,v in old['model']]);ph=np.column_stack([prob(v,xx) for u,v in old['model']]);pr[:,0]=ph[:,0]=0
  # Refit experts within each source fold: no in-sample expert predictions in OOF utility.
  oo_r=np.zeros_like(y[tr],float);oo_h=oo_r.copy();xt=x[tr];yt=y[tr];c0=old['selection']['C'];dim0=old['selection']['dim']
  for group in groups:
   m=g==group;sc=StandardScaler().fit(xt[~m]);z=sc.transform(xt);pc=PCA(n_components=dim0,svd_solver='randomized',random_state=66).fit(z[~m]) if dim0 else None;z=pc.transform(z) if pc is not None else z;wr=(yt[:,0]==0)&~m;co=(yt[:,0]==1)&~m
   for j in range(1,len(S)):
    oo_r[m,j]=prob(fit(z[wr],yt[wr,j],c0),z[m]);oo_h[m,j]=prob(fit(z[co],1-yt[co,j],c0),z[m])
  def utility(p,r,ha,yy):
   u=p[:,None]*r-old['beta']*(1-p[:,None])*ha-old['gamma']*S;u[:,0]=0;u[:,~old['allowed']]=-np.inf;j=u.argmax(1);j=np.where(u[np.arange(len(j)),j]>old['threshold'],j,0);return yy[np.arange(len(j)),j]-yy[:,0]
  rows=[];best={};short=[];counter=0
  resume=(dest/'Search.csv').exists() and (dest/'Frozen_Candidates.joblib').exists()
  if resume:
   import ast
   previous=pd.read_csv(dest/'Search.csv')
   saved=joblib.load(dest/'Frozen_Candidates.joblib')
   assert {'Binary','Multiclass'} <= set(saved)
   assert len(previous)>=84
   screening=previous.iloc[:84]
   assert screening.kind.eq('Binary').all()
   assert screening.layer.nunique()==84
   short=[(float(r.score),ast.literal_eval(r.layer)) for r in screening.itertuples()]
   rows=previous[previous.kind.ne('Factorized')].to_dict('records')
   best={k:v for k,v in saved.items() if k!='Factorized'}
   print(h,'RESUME: retained',len(rows),'search rows; refitting Factorized only',flush=True)
  def candidate(xg,spec,refine=False):
   nonlocal counter
   kind,c,dim,norm,mlp=spec;raw=np.empty(sum(tr));models=[]
   for group in groups:
    m=g==group;model=Gate71(xg[tr][~m],labels[tr][~m],kind,c,dim,norm,mlp);raw[m]=model.predict(xg[tr][m]);models.append(model)
   full=Gate71(xg[tr],labels[tr],kind,c,dim,norm,mlp);pv=full.predict(xg[va]);return record(raw,pv,full,spec,refine)
  def record(raw,pv,full,spec,refine):
   nonlocal counter
   top=-np.inf
   for mode in ('None','Platt','Isotonic','Temperature') if refine else ('None',):
    # Cross-fit calibration across source OOF predictions; final calibrator uses all training OOF.
    pp=raw.copy()
    for group in groups:
     m=g==group;pp[m]=calpred(raw[m],getcal(raw[~m],w[tr][~m],mode),mode)
    cal=getcal(raw,w[tr],mode);vv=calpred(pv,cal,mode);d=utility(pp,oo_r,oo_h,y[tr]);rates=np.array([d[g==a].mean() for a in groups]);score=float(rates.mean()-.5*rates.std());dv=utility(vv,pr[va],ph[va],y[va]);row=dict(layer=str(loc),kind=spec[0],C=spec[1],dim=spec[2] or 0,norm=spec[3],mlp=spec[4],calibration=mode,score=score,oof_net=int(d.sum()),worst=float(rates.min()),val_net=int(dv.sum()),**metrics(w[va],vv));rows.append(row);key=(score,int(d.sum()),-float(np.mean((pp-w[tr])**2)));family=spec[0]
    if family not in best or key>best[family][0]:best[family]=(key,dict(loc=loc,model=full,cal=cal,mode=mode,row=row))
    top=max(top,score)
   counter+=1;print(h,counter,'candidate',loc,spec,'elapsed',round(time.monotonic()-start),flush=True);return top
  with threadpool_limits(limits=8):
   if not resume:
    for l in range(28):
     for scope in ('T1','Q1+T','Q3+T'):
      loc=(l,scope);score=candidate(features(q.id,*loc),('Binary',.01,None,'Standard',False));short.append((score,loc))
   shortlist=[v for _,v in sorted(short,reverse=True)[:3]];shortlist=list(dict.fromkeys(shortlist+[(14,'Q1+T')]))
   for loc in shortlist:
    xg=features(q.id,*loc)
    for kind in (('Factorized',) if resume else ('Binary','Multiclass','Factorized')):
     for c in (.0001,.001,.01,.1,1.):
      for dim in (16,32,64,128,None):candidate(xg,(kind,c,dim,'Standard',False),True)
     candidate(xg,(kind,.01,32,'L2',False),True);candidate(xg,(kind,.01,32,'Standard',True),True)
   if not resume:
    loc=tuple(shortlist[:3]);xg=np.column_stack([features(q.id,*v) for v in loc]);candidate(xg,('Binary',.01,64,'Standard',False),True)
  D.atomic_csv(dest/'Search.csv',pd.DataFrame(rows));joblib.dump(best,dest/'Frozen_Candidates.joblib');diag=[];items=[]
  for role in ('Validation','IID_Test','OOD_Test'):
   t=md.iloc[parts[h][role]].sort_values('id');assert role=='Validation' or not set(t.id)&set(q.id);lab=base.loc[[('llama',i) for i in t.id],'outcome'].to_numpy();ww=(~np.isin(lab,list(GOOD))).astype(int);z=features(t.id,14,'Q1+T');z=old['scaler'].transform(z);z=old['pca'].transform(z) if old['pca'] is not None else z;pred={'68':prob(old['gate'],z)};ng=new['new_gate'];pred['70']=ng[2].predict(features(t.id,ng[0],ng[1])) if ng is not None else pred['68']
   for name,(_,b) in best.items():
    ll=b['loc'];zz=features(t.id,*ll) if isinstance(ll[0],int) else np.column_stack([features(t.id,*v) for v in ll]);pred[name]=calpred(b['model'].predict(zz),b['cal'],b['mode'])
   for name,pp in pred.items():
    diag.append(dict(role=role,method=name,**metrics(ww,pp)))
    for i,lb,pw in zip(t.id,lab,pp):items.append(dict(role=role,method=name,id=i,outcome=lb,p_wrong=pw))
  D.atomic_csv(dest/'Diagnostics.csv',pd.DataFrame(diag));D.atomic_csv(dest/'Predictions.csv',pd.DataFrame(items));print(pd.DataFrame(diag).to_string(index=False),flush=True)
 (out/'Convergence.json').write_text(json.dumps({
  'warnings_this_run':CONVERGENCE_WARNINGS
 },indent=2))
 print('MLP convergence warnings:',CONVERGENCE_WARNINGS,flush=True)
 with zipfile.ZipFile(root.parent/'ProVAIL_71_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file():z.write(p,p.relative_to(out))
