from pathlib import Path
import json,zipfile,time,traceback
import numpy as np
import pandas as pd
import h5py,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from . import provail_reduced74 as B
A=B.A; P=B.P; D=B.D; G=B.G; S=B.S; GOOD=B.GOOD
LABELS=('CorrectA','AbsU','WrongA','AbsA','AnsU','InvalidA','InvalidU')
GRIDS={2:[0,8],9:[0,1,2,3,4,5,6,7,8],7:[0,2,4,5,6,7,8],5:[0,4,6,7,8],4:[0,6,7,8],3:[0,6,8]}
BETAS=(.5,.75,1.,1.25,1.5,2.,3.,4.,5.,6.,8.)
CRIT=[('WeightedNet',b,0.) for b in (1.,1.5,2.)]+[('Balanced',b,0.) for b in (2.5,2.75,3.,3.25,3.5)]

def fit(x,y,labels,dim,c):
 sc=StandardScaler().fit(x); z=sc.transform(x); pc=PCA(n_components=dim,svd_solver='randomized',random_state=66).fit(z); z=pc.transform(z); w=y[:,0]==0
 return dict(sc=sc,pc=pc,gate=G.fit(z,w.astype(int),c),multi=[G.fit(z,(labels==v).astype(int),c) for v in LABELS],experts=[(0.,0.)]+[(G.fit(z[w],y[w,j],c),G.fit(z[~w],1-y[~w,j],c)) for j in range(1,len(S))])
def stats(y,z,g):
 d=y[np.arange(len(z)),z]-y[:,0]; r=d>0; h=d<0; w=y[:,0]==0
 def one(mask):
  n=mask.sum(); nw=(mask&w).sum(); nc=n-nw; R=(mask&r).sum(); H=(mask&h).sum()
  assert nw and nc
  return dict(n=int(n),wrong=int(nw),correct=int(nc),repair=int(R),harm=int(H),net=int(R-H),rr=R/nw,hr=H/nc,accuracy=(nc+R-H)/n)
 return one(np.ones(len(z),bool)),{str(v):one(g==v) for v in sorted(set(g))}
def score(st,criterion):
 a,groups=st;k,b,g=criterion; u=np.array([v['rr']-b*v['hr'] for v in groups.values()]);
 if k in ('Net','WeightedNet'):return (a['repair']-b*a['harm'])/a['n']
 if k=='Balanced':return a['rr']-b*a['hr']
 if k=='Macro':return u.mean()
 if k=='Worst':return u.min()
 if k=='Robust':return u.mean()-g*u.std()
 if k=='Constrained':return a['rr'] if a['hr']<=g else -1-a['hr']
 raise ValueError(k)
def choose(parts,method,grid,params):
 r,h,p,pm=parts; beta,gamma,t,a,b=params; p=p if method=='Binary' else B.transform(pm,a,b)
 u=p[:,None]*r-beta*(1-p[:,None])*h-gamma*S;u[:,0]=0;u[:,~np.isin(np.arange(len(S)),GRIDS[grid])]=-np.inf;j=u.argmax(1);return np.where(u[np.arange(len(j)),j]>t,j,0)
def search(parts,y,g,method,grid):
 # Vectorized scoring of all criteria; deduplicate identical action vectors.
 best={}; seen=set()
 for beta in BETAS:
  for gamma in (0.,.05,.1,.2):
   for t in (0.,.025,.05,.1):
    for a,b in ([(1.,0.)] if method=='Binary' else [(a,b) for a in (.5,1.,1.5,2.) for b in (-1.,-.5,0.,.5,1.,2.)]):
     params=(beta,gamma,t,a,b); z=choose(parts,method,grid,params); key=z.tobytes()
     if key in seen:continue
     seen.add(key); st=stats(y,z,g); q,groups=st
     u=np.array([v['rr'] for v in groups.values()]); v=np.array([v['hr'] for v in groups.values()]);
     for cr in CRIT:
      k,bb,gg=cr
      if k in ('Net','WeightedNet'):s=(q['repair']-bb*q['harm'])/q['n']
      elif k=='Balanced':s=q['rr']-bb*q['hr']
      elif k=='Constrained':s=q['rr'] if q['hr']<=gg else -1-q['hr']
      else:
       a1=u-bb*v;s=a1.mean() if k=='Macro' else a1.min() if k=='Worst' else a1.mean()-gg*a1.std()
      rank=(s,q['net'],-q['harm'],-int((z!=0).sum()))
      if cr not in best or rank>best[cr][0]:best[cr]=(rank,params,q)
 return best

def run(root):
 root=Path(root);out=root/'results/validation77_v1';out.mkdir(parents=True,exist_ok=True); md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md); rows=[]; selected=[]; sources=[]; errors=[]
 def publish():
  for name,data in [('Validation_Candidates',rows),('Validation_Selected',selected),('Validation_Source',sources)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
  (out/'Errors.json').write_text(json.dumps(errors,indent=2));target=root.parent/'ProVAIL_77_Validation_Results.zip';tmp=target.with_suffix('.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for p in out.rglob('*'):
    if p.is_file():z.write(p,p.relative_to(out))
  tmp.replace(target)
 for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
  hp,_,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];idx=[p+k+3 for p in A.scopes(k)[scope]]
  for h in B.FOLDS:
   try:
    start=time.monotonic(); dest=out/m/h;dest.mkdir(parents=True,exist_ok=True)
    q=pd.concat([md.iloc[parts[h][r]].assign(role=r) for r in ('Train','Validation')]).sort_values('id');assert len(q)==1200 and q.id.is_unique
    src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv' if m=='llama' and h in B.FOLDS[:2] else root/'results/final73_v1'/m/h/'train/Judgments.csv'
    j=pd.read_csv(src,keep_default_na=False).sort_values(['id','action_id']);assert len(j)==len(q)*len(S) and not j.duplicated(['id','action_id']).any();assert np.array_equal(j.id.to_numpy(),np.repeat(q.id.to_numpy(),len(S)));assert np.array_equal(j.action_id,np.tile(np.arange(len(S)),len(q)));assert np.allclose(j.strength,S[j.action_id.to_numpy(int)]);assert set(j.final_outcome)<=set(LABELS)
    y=j.final_outcome.isin(GOOD).to_numpy().reshape(len(q),len(S)).astype(int);labels=j[j.action_id.eq(0)].final_outcome.to_numpy();tr=q.role.eq('Train').to_numpy();va=~tr;g=q.benchmark.to_numpy();ix,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
    with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
    xt,yt,gt=x[tr],y[tr],g[tr]; xv,yv,gv=x[va],y[va],g[va]; assert len(set(gt))==3
    fixed=int(yv.sum(0).argmax()); GRIDS[2]=[0, int(yv[:,1:].sum(0).argmax())+1]; fixedstats=stats(yv,np.full(len(yv),fixed),gv)[0];print(m,h,'VALID',len(yv),'wrong',int((yv[:,0]==0).sum()),'FIXED',fixedstats,flush=True)
    foldrows=[]; packs={}
    for dim,c in [(16,.01),(32,.001),(32,.01),(32,.1),(64,.01)]:
     with threadpool_limits(limits=4):
      oof=[np.zeros_like(yt,float),np.zeros_like(yt,float),np.zeros(len(yt)),np.zeros(len(yt))]
      for group in sorted(set(gt)):
       mask=gt==group; b=fit(xt[~mask],yt[~mask],labels[tr][~mask],dim,c)
       for dst,val in zip(oof,B.predict_parts(b,xt[mask])):dst[mask]=val
      b=fit(xt,yt,labels[tr],dim,c);vp=B.predict_parts(b,xv)
     packs[(dim,c)]=b
     cache= root/'results/validation77_predictions'/m/h;cache.mkdir(parents=True,exist_ok=True)
     np.savez_compressed(cache/f'PCA{dim}_C{c}.npz',**{f'oof_{i}':v for i,v in enumerate(oof)},**{f'valid_{i}':v for i,v in enumerate(vp)},yt=yt,yv=yv,gt=gt.astype(str),gv=gv.astype(str),train_ids=q.id[tr].to_numpy().astype(str),valid_ids=q.id[va].to_numpy().astype(str))
     for method in ('Binary','Multiclass'):
      for grid in GRIDS:
       best=search(oof,yt,gt,method,grid)
       for cr,(rank,params,trainstats) in best.items():
        z=choose(vp,method,grid,params); st=stats(yv,z,gv);a,by=st; k1,b1,g1=cr
        rec=dict(model=m,heldout=h,method=method,grid=grid,dim=dim,C=c,criterion=k1,weight=b1,penalty=g1,params=json.dumps(params),oof_score=rank[0],oof_net=trainstats['net'],valid_score=score(st,cr),**a,interventions=int((z!=0).sum()),strength_counts=json.dumps(np.bincount(z,minlength=len(S)).tolist()),fixed_accuracy=fixedstats['accuracy'],fixed_net=fixedstats['net'])
        foldrows.append(rec)
        for source,v in by.items():sources.append(dict(**{k:rec[k] for k in ('model','heldout','method','grid','dim','C','criterion','weight','penalty')},source=source,**v))
       print(m,h,dim,c,method,grid,'DONE',round(time.monotonic()-start,1),'s',flush=True)
    f=pd.DataFrame(foldrows);w=f.sort_values(['valid_score','net','harm','grid','dim','C'],ascending=[False,False,True,True,True,True]).groupby(['method','criterion','weight','penalty'],sort=False).head(1); rows.extend(foldrows);selected.extend(w.to_dict('records'));joblib.dump(dict(models=packs,selected=w.to_dict('records'),grids=GRIDS,train_ids=q.id[tr].tolist(),valid_ids=q.id[va].tolist()),dest/'Frozen_Candidates.joblib');print(m,h,'COMPLETE',flush=True)
   except Exception as e:errors.append(dict(model=m,heldout=h,error=repr(e),traceback=traceback.format_exc()));print(errors[-1],flush=True)
   publish()
 if len(selected):
  f=pd.DataFrame(selected);f.groupby(['method','criterion','weight','penalty']).agg(folds=('net','size'),n=('n','sum'),wrong=('wrong','sum'),correct=('correct','sum'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),accuracy=('accuracy','mean'),fixed_accuracy=('fixed_accuracy','mean'),mean_grid=('grid','mean')).reset_index().to_csv(out/'Validation_Aggregate.csv',index=False)
 publish()

 # Compare common validation criterion across runs, without accessing test files.
 comparisons=[]
 current=pd.DataFrame(selected)
 for tag,folder in [('75','validation75_grid2_v1'),('76','validation76_v1')]:
  path=root/'results'/folder/'Validation_Selected.csv'
  if not path.exists() or current.empty:continue
  old=pd.read_csv(path); keys=['model','heldout','method','criterion','weight','penalty']
  fields=keys+['grid','dim','C','params','net','repair','harm','accuracy','valid_score','oof_score']
  merged=current[fields].merge(old[fields],on=keys,suffixes=('_77','_prior'));merged['prior_run']=tag
  comparisons.append(merged)
 if comparisons:pd.concat(comparisons,ignore_index=True).to_csv(out/'Reproducibility.csv',index=False)
 publish()
