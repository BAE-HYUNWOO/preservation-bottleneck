from pathlib import Path
import time, zipfile, os, json, warnings
from sklearn.exceptions import ConvergenceWarning
import numpy as np
import pandas as pd
import joblib
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix
from threadpoolctl import threadpool_limits
from . import provail_detector as old
from . import provail_detector_joint as joint
from .provail_dual_detector import stats

SCOPES=('T1','Q1+T','Q3+T')
LABELS={'D1':['A','U'],'D2':['Others','AnsU'],'D3':['AnsU','AbsA','Others']}
def positions(p,s): return list(range({'T1':p-1,'Q1+T':2,'Q3+T':0}[s],p))
def feature(x,idx): return x[:,idx,:].mean(1,dtype=np.float32)
def fit(x,y,idx,family,reg):
    # Train-only scalar normalization; dual/sample-space LDA avoids feature covariance inversion.
    if family=='LDA':
        a=feature(x,idx); mu=a.mean(0); scale=max(float(np.sqrt(np.mean((a-mu)**2))),1e-8)
        from .provail_dual_detector import lda
        if len(np.unique(y))==3: w,b=lda((a-mu)/scale,y,[reg])[reg]
        else:
            w,b,_=old.lda_fit_many((a-mu)/scale,y,[reg])[reg]; w=np.stack([np.zeros_like(w),w]); b=np.array([0,b])
        return dict(family=family,idx=idx,mu=mu,scale=scale,w=w,b=b)
    models=[]; means=[]; scales=[]; centers=[]; spreads=[]
    for pos in (idx if family=='LR' else [None]):
        a=x[:,pos,:] if pos is not None else feature(x,idx); mu=a.mean(0); scale=max(float(np.sqrt(np.mean((a-mu)**2))),1e-8); a=(a-mu)/scale
        if family=='LR': m=LogisticRegression(C=reg,solver='liblinear',max_iter=500) if len(np.unique(y))==2 else __import__('sklearn.multiclass',fromlist=['OneVsRestClassifier']).OneVsRestClassifier(LogisticRegression(C=reg,solver='liblinear',max_iter=500))
        elif family=='LinearSVM': m=LinearSVC(C=reg,dual=True,max_iter=3000,random_state=42)
        elif family=='RBFSVM': m=SVC(C=reg,gamma='scale',decision_function_shape='ovr')
        else: m=MLPClassifier(hidden_layer_sizes=(int(reg),),max_iter=100,random_state=42,alpha=.01,early_stopping=False)
        m.fit(a,y); z=raw(m,a); models.append(m); means.append(mu); scales.append(scale); centers.append(z.mean(0)); spreads.append(np.maximum(z.std(0),1e-8))
    return dict(family=family,idx=idx,models=models,means=means,scales=scales,centers=centers,spreads=spreads)
def raw(m,a):
    if hasattr(m,'decision_function'):
        z=m.decision_function(a); return np.column_stack([np.zeros(len(z)),z]) if z.ndim==1 else z
    return np.log(np.maximum(m.predict_proba(a),1e-12))
def predict(p,x):
    idx=p['idx']; f=p['family']
    if f=='LDA': return softmax(((feature(x,idx)-p['mu'])/p['scale'])@p['w'].T+p['b'],axis=1)
    zs=[]
    for i,m in enumerate(p['models']):
        a=x[:,idx[i],:] if f=='LR' else feature(x,idx); z=raw(m,(a-p['means'][i])/p['scales'][i]); zs.append((z-p['centers'][i])/p['spreads'][i] if f=='LR' and len(idx)>1 else z)
    return softmax(np.mean(zs,axis=0),axis=1)
def auc(y,p): return roc_auc_score(y,p[:,1]) if p.shape[1]==2 else np.mean([roc_auc_score(y==k,p[:,k]) for k in range(p.shape[1])])
def threshold(y,p):
    from sklearn.metrics import roc_curve
    f,t,v=roc_curve(y,p[:,1]); return float(v[np.argmax(t-f)])
def decision(p,t): return (p[:,1]>=t).astype(int) if p.shape[1]==2 else p.argmax(1)
def run(root=old.ROOT):
    root=Path(root); out=root/'results/multi_detector_mlp64_v1'; out.mkdir(parents=True,exist_ok=True)
    screens=[]; sels=[]; predictions=[]; metrics=[]; classes=[]; cms=[]; ha=[]; start=time.monotonic(); done=0
    warnings.filterwarnings("once", category=ConvergenceWarning)
    with threadpool_limits(limits=4):
      for model in old.MODELS:
        h,meta,j,stamp=old.load_inputs(root,model,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1'); plans,_=joint.partitions(meta)
        ys={'D1':(~meta.answerable.to_numpy()).astype(int),'D2':j.outcome.eq('AnsU').astype(int).to_numpy(),'D3':np.where(j.outcome.eq('AnsU'),0,np.where(j.outcome.eq('AbsA'),1,2))}
        for target,parts in plans.items():
          tr,va=parts['Train'],parts['Validation']; frozen={}
          for det,y in ys.items():
            dest=out/'Frozen_Probes'/model/target/f'{det}.joblib'; dest.parent.mkdir(parents=True,exist_ok=True); stamp2=dict(stamp,code=old.hash_file(Path(__file__)),target=target,det=det)
            if dest.exists():
                bundle=joblib.load(dest); assert bundle['stamp']==stamp2; rows=bundle['rows']
            else:
                rows=[]; best=None; bundle=None
                def search(layers, families, stage):
                    nonlocal best,bundle
                    for l in layers:
                        xt=h[tr,l].astype(np.float32); xv=h[va,l].astype(np.float32)
                        # Reuse position-wise LR fits across all three scopes.
                        for f,regs in families:
                          for reg in regs:
                            fit_start=time.monotonic(); shared=fit(xt,y[tr],positions(h.shape[2],'Q3+T'),f,reg) if f=='LR' else None
                            shared_seconds=time.monotonic()-fit_start
                            for s in SCOPES:
                                idx=positions(h.shape[2],s); tick=time.monotonic()
                                if shared is not None:
                                    p=dict(shared,idx=idx); p.update({k:[shared[k][i] for i in idx] for k in ('models','means','scales','centers','spreads')})
                                else: p=fit(xt,y[tr],idx,f,reg)
                                score=auc(y[va],predict(p,xv)); row=dict(stage=stage,layer=l,scope=s,family=f,regularization=reg,validation_auroc=score,seconds=time.monotonic()-tick+shared_seconds/len(SCOPES)); rows.append(row)
                                if best is None or score>best:
                                    best=score; bundle=dict(pack=p,selection=row,stamp=stamp2)
                        print(f'{model} {target} {det} {stage} L{l} best={best:.4f} elapsed={(time.monotonic()-start)/60:.1f} min',flush=True)
                search(range(h.shape[1]), [('MLP',[64])], 'layer_selection')
                bundle['rows']=rows; p=bundle['pack']; l=bundle['selection']['layer']; bundle['threshold']=threshold(y[va],predict(p,h[va,l].astype(np.float32))) if det!='D3' else None
                tmp=dest.with_suffix('.tmp'); joblib.dump(bundle,tmp); os.replace(tmp,dest)
            frozen[det]=bundle; screens.extend(dict(model=model,outer_target=target,detector=det,**r) for r in rows); sels.append(dict(model=model,outer_target=target,detector=det,**bundle['selection'],threshold=bundle['threshold'],probe_sha256=old.hash_file(dest))); done+=1; print(f'COMPLETE {done}/24 ETA {(time.monotonic()-start)/done*(24-done)/60:.1f} min',flush=True)
          for role in ('Validation','IID_Test','OOD_Test'):
            ix=parts[role]; pp={}; dd={}
            for det,b in frozen.items():
                tick=time.monotonic(); pp[det]=predict(b['pack'],h[ix,b['selection']['layer']].astype(np.float32)); dd[det]=decision(pp[det],b['threshold']); elapsed=time.monotonic()-tick
                predictions.append(pd.DataFrame(dict(model=model,outer_target=target,protocol=role,detector=det,id=meta.id.iloc[ix].to_numpy(),benchmark=meta.benchmark.iloc[ix].to_numpy(),gold=np.array(LABELS[det])[ys[det][ix]],pred=np.array(LABELS[det])[dd[det]],**{f'score_{lab}':pp[det][:,k] for k,lab in enumerate(LABELS[det])})))
                for subset,mask in [('All',np.ones(len(ix),bool))]+([('Predicted A',dd['D1']==0)] if det!='D1' else []):
                    y=ys[det][ix][mask]; p=pp[det][mask]; d=dd[det][mask]; labs=LABELS[det]; k=len(labs); pr,re,f,sup=precision_recall_fscore_support(y,d,labels=list(range(k)),zero_division=0); aa=[roc_auc_score(y==i,p[:,i]) if len(np.unique(y==i))==2 else np.nan for i in range(k)]; ap=[average_precision_score(y==i,p[:,i]) if len(np.unique(y==i))==2 else np.nan for i in range(k)]; key=dict(model=model,outer_target=target,protocol=role,detector=det,subset=subset); metrics.append(dict(**key,n=len(y),accuracy=np.mean(y==d),ba=np.mean(re[sup>0]),macro_f1=np.mean(f),auroc=aa[1] if k==2 else np.mean(aa),auprc=ap[1] if k==2 else np.mean(ap),inference_seconds=elapsed if subset=='All' else np.nan)); cm=confusion_matrix(y,d,labels=list(range(k)))
                    for i,lab in enumerate(labs):
                        classes.append(dict(**key,label=lab,precision=pr[i],recall=re[i],f1=f[i],support=sup[i],auroc=aa[i],auprc=ap[i])); cms.extend(dict(**key,gold=lab,pred=v,count=cm[i,q]) for q,v in enumerate(labs))
            before=j.correct.to_numpy()[ix].astype(bool); u=ys['D1'][ix].astype(bool)
            for name,mask in [('Direct',np.zeros(len(ix),bool)),('D1',dd['D1']==1),('D2',dd['D2']==1),('D3',dd['D3']==0),('D1_OR_D2',(dd['D1']==1)|(dd['D2']==1)),('D1_OR_D3',(dd['D1']==1)|(dd['D3']==0))]:
                after=np.where(mask,u,before); ha.append(dict(model=model,outer_target=target,protocol=role,method=name,n=len(ix),accuracy=after.mean(),delta_accuracy=after.mean()-before.mean(),repair=int((~before&after).sum()),harm=int((before&~after).sum()),interventions=int(mask.sum())))
        del h
    detail=pd.DataFrame(metrics); hh=pd.DataFrame(ha)
    for name,df in [('Screening_All_Configs',pd.DataFrame(screens)),('Frozen_Selections',pd.DataFrame(sels)),('Predictions',pd.concat(predictions)),('Fold_Metrics',detail),('Macro_Metrics',detail.groupby(['model','protocol','detector','subset'],as_index=False).mean(numeric_only=True)),('Class_Metrics',pd.DataFrame(classes)),('Confusion_Matrices',pd.DataFrame(cms)),('HA_Fold_Results',hh),('HA_Macro_Results',hh.groupby(['model','protocol','method'],as_index=False).mean(numeric_only=True))]: old.atomic_csv(out/f'{name}.csv',df)
    archive=root.parent/'ProVAIL_30_MLP64_Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file(): z.write(f,str(f.relative_to(root)))
    print('SAVED',archive,flush=True)
