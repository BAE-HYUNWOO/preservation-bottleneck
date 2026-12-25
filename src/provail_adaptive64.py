from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
from . import provail_training62 as P

def run(root):
    root=Path(root); out=root/'results/adaptive64_v2';out.mkdir(parents=True,exist_ok=True)
    report=json.loads((root/'results/repair63_v2/Report.json').read_text()); assert report['repair_complete']
    for h,digest in report['judgment_hashes'].items():assert P.D.filehash(root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv')==digest
    A=P.A; hp,_,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];idx=[v+k+3 for v in A.scopes(k)['Q1+T']]; allrows=[]
    for h in ('squad2','repliqa'):
        dest=out/h;dest.mkdir(exist_ok=True);p=pd.read_csv(root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv',keep_default_na=False).sort_values(['id','action_id']);q=p[p.action_id.eq(0)];ids=q.id.tolist();n=len(q);s=len(P.S);assert n==1200 and len(p)==n*s and not p.duplicated(['id','action_id']).any();tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all() and not set(q.loc[tr,'group_id'])&set(q.loc[va,'group_id'])
        y=p.final_outcome.isin(['CorrectA','AbsU']).to_numpy().reshape(n,s).astype(float);d=y-y[:,:1];a=p[['logp','margin']].to_numpy(float).reshape(n,s,2);assert np.isfinite(a).all();ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
        with h5py.File(hp,'r') as hf: hidden=np.asarray(hf['hidden_states'][ix,14],np.float32)[inv][:,idx].mean(1)
        r=d>0;harm=d<0;first=lambda b:np.where(b.any(1),b.argmax(1),s);fr,fh=first(r),first(harm);inc=np.array([(fr[va]==j).sum()-(fh[va]==j).sum() for j in range(s)]);allowed=np.r_[True,inc[1:]>0];pd.DataFrame(dict(strength=P.S,incremental_net=inc,allowed=allowed)).to_csv(dest/'Candidates.csv',index=False)
        rows=[];best={};yv=y[va];base=yv[:,0];fixed=int(yv.sum(0).argmax())
        def record(name,z,**kw):
            dd=yv[np.arange(len(z)),z]-base;row=dict(fold=h,method=name,accuracy=float((base+dd).mean()),repair=int((dd>0).sum()),harm=int((dd<0).sum()),net=int(dd.sum()),changed=int((z!=0).sum()),**kw);rows.append(row);return (row['net'],-row['harm'],-row['changed'])
        record('Vanilla',np.zeros(len(base),int));record('Fixed',np.full(len(base),fixed));record('Oracle',yv.argmax(1))
        def binary_fit(x,t,kind):
            if len(np.unique(t))==1:return float(t[0])
            if kind=='Logistic':return LogisticRegression(C=.1,max_iter=500).fit(x,t)
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=150,depth=4,learning_rate=.05,verbose=False,thread_count=4,random_seed=64,allow_writing_files=False).fit(x,t)
        def prob(m,x):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1]
        with threadpool_limits(limits=4):
            for feature,x in {'X1':hidden,'X2':a[:,0],'X3':np.column_stack([hidden,a[:,0]]),'X4':np.column_stack([hidden,a.reshape(n,-1),(a[:,1:]-a[:,:1]).reshape(n,-1)])}.items():
                sc=StandardScaler().fit(x[tr]);x=sc.transform(x)
                for kind in ('Ridge','Logistic','CatBoost','Ordinal','MLP'):
                    print(h,feature,kind,flush=True)
                    if kind=='Ridge': model=Ridge(alpha=100).fit(x[tr],d[tr]);pred=model.predict(x[va])
                    elif kind=='MLP':model=MLPRegressor(hidden_layer_sizes=(32,),alpha=1,max_iter=100,random_state=64).fit(x[tr],d[tr]);pred=model.predict(x[va])
                    else:
                        rr=r if kind!='Ordinal' else fr[:,None]<=np.arange(s);hh=harm if kind!='Ordinal' else fh[:,None]<=np.arange(s); typ='CatBoost' if kind=='CatBoost' else 'Logistic';model=[(binary_fit(x[tr],rr[tr,j],typ),binary_fit(x[tr],hh[tr,j],typ)) for j in range(s)];pr=np.column_stack([prob(u,x[va]) for u,v in model]);ph=np.column_stack([prob(v,x[va]) for u,v in model]);pred=np.maximum.accumulate(pr,axis=1)-np.maximum.accumulate(ph,axis=1) if kind=='Ordinal' else pr-ph
                    for prune in (False,True):
                        pp=pred.copy();pp[:,0]=0
                        if prune:pp[:,~allowed]=-np.inf
                        z=pp.argmax(1)
                        for t in (0,.025,.05,.1,.2,.3,.5,1):
                            zz=np.where(pp[np.arange(len(z)),z]>t,z,0);key=record(kind,zz,feature=feature,pruned=prune,threshold=t);group='probe' if feature=='X4' else 'baseline'
                            if group not in best or key>best[group][0]:best[group]=(key,dict(model=model,scaler=sc,kind=kind,feature=feature,allowed=allowed if prune else np.ones(s,bool),threshold=t,strengths=P.S,fixed=fixed),zz.copy())
        for group,(_,bundle,z) in best.items():joblib.dump(bundle,dest/f'Policy_{group}.joblib');pd.DataFrame(dict(id=q.id[va],action_id=z,strength=np.array(P.S)[z])).to_csv(dest/f'Validation_{group}.csv',index=False)
        pd.DataFrame(rows).to_csv(dest/'Calibration.csv',index=False);allrows.extend(rows)
    pd.DataFrame(allrows).to_csv(out/'Summary.csv',index=False)
    with zipfile.ZipFile(root.parent/'ProVAIL_64_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in (out,root/'results/repair63_v2'):
            for p in folder.rglob('*'):
                if p.suffix in ('.csv','.json','.joblib'):z.write(p,p.relative_to(root/'results'))
