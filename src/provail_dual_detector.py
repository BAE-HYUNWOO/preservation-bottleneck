from pathlib import Path
import json,time,zipfile,os
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.linalg import cho_factor,cho_solve
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_fscore_support,confusion_matrix
from threadpoolctl import threadpool_limits
from . import provail_detector as old
from . import provail_detector_joint as joint
CLASSES=['AnsU','AbsA','Others']

def lda(x,y,regs):
    x=np.asarray(x,dtype=np.float64); n,d=x.shape
    means=np.stack([x[y==k].mean(0) for k in range(3)])
    z=(x-means[y])/np.sqrt(n); G=z@z.T; mu=np.trace(G)/d
    if mu<=0: raise ValueError('Degenerate covariance')
    ms=np.square(G).sum()/d**2; den=(n+1)*(ms-mu**2/d)
    oas=1. if den<=0 else np.clip((ms+mu**2)/den,1e-6,1.)
    out={}
    for reg in regs:
        a=oas if reg=='OAS' else float(reg); lam=a*mu; k=(1-a)/lam
        M=G*k; M.flat[::n+1]+=1
        w=(means.T-k*z.T@cho_solve(cho_factor(M,lower=True,check_finite=False),z@means.T,check_finite=False))/lam
        b=-.5*np.sum(means*w.T,axis=1)+np.log(np.bincount(y,minlength=3)/n)
        out[reg]=(w.T,b)
    return out

def scores(pack,x):
    idx=pack['positions']; w=pack['weights']; b=pack['biases']
    if pack['family']=='Mean LDA': return softmax(x[:,idx,:].mean(1,dtype=np.float64)@w[0].T+b[0],axis=1)
    s=np.stack([x[:,p,:]@w[i].T+b[i] for i,p in enumerate(idx)],axis=1)
    if pack['family']=='ScoreMean LR': s=(s-pack['score_means'])/pack['score_stds']
    return softmax(s.mean(1),axis=1)

def stats(y,p,k):
    pred=p.argmax(1); pr,re,f,s=precision_recall_fscore_support(y,pred,labels=range(k),zero_division=0)
    auc=[]; ap=[]
    for c in range(k):
        yy=y==c; valid=yy.any() and (~yy).any()
        auc.append(roc_auc_score(yy,p[:,c]) if valid else np.nan); ap.append(average_precision_score(yy,p[:,c]) if valid else np.nan)
    use=[1] if k==2 else list(range(k))
    return dict(n=len(y),accuracy=float((y==pred).mean()) if len(y) else np.nan,ba=float(re[s>0].mean()) if len(y) else np.nan,macro_f1=float(f.mean()),auroc=float(np.mean(np.array(auc)[use])),auprc=float(np.mean(np.array(ap)[use]))),pr,re,f,s,auc,ap

def block(xt,xv,yt,yv,cfgs,gpu):
    keys=sorted({(p,c.reg) for c in cfgs if c.family!='Mean LDA' for p in c.positions}); fits=[]
    for k in range(3):
        yy=(yt==k).astype(int)
        if gpu:
            from .provail_detector_gpu import lr_many
            fits.append(lr_many(xt,yy,keys,old.lr_fit))
        else: fits.append({(p,c):old.lr_fit(xt[:,p,:],yy,c) for p,c in keys})
    ld={}; rows=[]; best=None; bp=None
    for c in cfgs:
        if c.family=='Mean LDA':
            if c.positions not in ld: ld[c.positions]=lda(xt[:,c.positions,:].mean(1),yt,old.SHRINKS)
            w,b=ld[c.positions][c.reg]; pack=dict(**c.record(),weights=w[None],biases=b[None],score_means=np.zeros((1,3)),score_stds=np.ones((1,3)))
        else:
            a=[[fits[k][p,c.reg] for k in range(3)] for p in c.positions]
            pack=dict(**c.record(),weights=np.array([[v[0] for v in row] for row in a]),biases=np.array([[v[1] for v in row] for row in a]),score_means=np.array([[v[2] for v in row] for row in a]),score_stds=np.array([[v[3] for v in row] for row in a]))
        m=stats(yv,scores(pack,xv),3)[0]; rows.append(dict(**c.record(),**m)); rank=(-m['auroc'],c.key)
        if best is None or rank<best: best=rank; bp=pack
    return pd.DataFrame(rows),bp

def run(root=old.ROOT):
    import torch
    root=Path(root); out=root/'results/dual_detector_lodo_v1'; out.mkdir(parents=True,exist_ok=True)
    prior=root/'results/detector_v4_joint'; sel=pd.read_csv(prior/'Frozen_Selections.csv'); priorpred=pd.read_csv(prior/'Frozen_Test_Predictions.csv',dtype={'id':str}); assert len(sel)==8 and len(priorpred)==6400
    allrows=[]; selections=[]; preds=[]; metrics=[]; classes=[]; cms=[]; gpu=torch.cuda.is_available()
    with threadpool_limits(limits=8):
      for model in old.MODELS:
        hidden,meta,j,stamp=old.load_inputs(root,model,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1'); plans,_=joint.partitions(meta)
        y=np.where(j.outcome.eq('AnsU'),0,np.where(j.outcome.eq('AbsA'),1,2)); ya=(~meta.answerable.to_numpy()).astype(int); cfgs=list(old.configs(hidden.shape[2])); start=time.monotonic()
        for fi,(target,parts) in enumerate(plans.items()):
            tr,va=parts['Train'],parts['Validation']; assert set(y[tr])==set(y[va])=={0,1,2}
            cache=out/'blocks'/model/target; cache.mkdir(parents=True,exist_ok=True)
            stamp2=dict(stamp,code=old.hash_file(Path(__file__)),gpu=gpu,target=target)
            mp=cache/'manifest.json'
            if mp.exists(): assert json.loads(mp.read_text())==stamp2,'Checkpoint mismatch'
            else: old.atomic_json(mp,stamp2)
            rows=[]
            for l in range(hidden.shape[1]):
                csv=cache/f'L{l}.csv'; npz=cache/f'L{l}.npz'
                if not(csv.exists() and npz.exists()):
                    r,bp=block(hidden[tr,l].astype('float32'),hidden[va,l].astype('float32'),y[tr],y[va],cfgs,gpu)
                    old.save_probe(npz,bp,l,0,{'decision_rule':'argmax','classes':CLASSES}); old.atomic_csv(csv,r)
                r=pd.read_csv(csv); assert len(r)==len(cfgs); rows.append(r.assign(layer=l)); done=fi*hidden.shape[1]+l+1; total=4*hidden.shape[1]
                print(f'{model} {done}/{total} ({100*done/total:.1f}%) {target} L{l} ETA {(time.monotonic()-start)/done*(total-done)/60:.1f} min',flush=True)
            r=pd.concat(rows).sort_values(['auroc','layer','key'],ascending=[False,True,True]); allrows.append(r.assign(model=model,outer_target=target)); win=r.iloc[0]; p=old.load_probe(cache/f'L{int(win.layer)}.npz'); assert p['key']==win.key
            dest=out/'Frozen_Probes'/model/f'{target}_outcome.npz'; old.save_probe(dest,p if False else {k:v for k,v in p.items() if k not in ('layer','threshold')},int(win.layer),0,{})
            assert abs(stats(y[va],scores(p,hidden[va,p['layer']].astype('float32')),3)[0]['auroc']-win.auroc)<1e-9
            selections.append(dict(model=model,outer_target=target,detector='Outcome',layer=p['layer'],family=p['family'],scope=p['scope'],regularization=p['regularization'],threshold=np.nan,validation_auroc=win.auroc,probe_sha256=old.hash_file(dest)))
            apath=prior/'Frozen_Probes'/model/f'{target}.npz'; a=old.load_probe(apath); s=sel[(sel.model==model)&(sel.outer_target==target)].iloc[0]; assert old.hash_file(apath)==s.probe_sha256
            selections.append(dict(model=model,outer_target=target,detector='Answerability',layer=a['layer'],family=a['family'],scope=a['scope'],regularization=a['regularization'],threshold=a['threshold'],validation_auroc=s.validation_auroc,probe_sha256=s.probe_sha256))
            for role in ['Validation','IID_Test','OOD_Test']:
                idx=parts[role]; sc=old.predict(a,hidden[idx,a['layer']].astype('float32')); alert=sc>=a['threshold']; prob=scores(p,hidden[idx,p['layer']].astype('float32'))
                if role!='Validation':
                    pp=priorpred[(priorpred.model==model)&(priorpred.outer_target==target)&(priorpred.protocol==role)].set_index('id').loc[meta.id.iloc[idx]]; assert np.array_equal(alert,pp.alert.to_numpy()) and np.allclose(sc,pp.score,rtol=1e-6,atol=1e-6)
                preds.append(pd.DataFrame(dict(model=model,outer_target=target,protocol=role,id=meta.id.iloc[idx].to_numpy(),benchmark=meta.benchmark.iloc[idx].to_numpy(),gold_answerability=ya[idx],pred_answerability=alert.astype(int),answerability_score=sc,gold_outcome=np.array(CLASSES)[y[idx]],pred_outcome=np.array(CLASSES)[prob.argmax(1)],p_AnsU=prob[:,0],p_AbsA=prob[:,1],p_Others=prob[:,2])))
                for det,subset,yy,ss,labels,decision in [('Answerability','All',ya[idx],np.column_stack([-sc,sc]),['A','U'],alert.astype(int)),('Outcome','All',y[idx],prob,CLASSES,prob.argmax(1)),('Outcome','Predicted A',y[idx][~alert],prob[~alert],CLASSES,prob[~alert].argmax(1))]:
                    m,pr,re,f,sup,auc,aupr=stats(yy,ss,len(labels)); pr,re,f,sup=precision_recall_fscore_support(yy,decision,labels=range(len(labels)),zero_division=0); m.update(accuracy=float((yy==decision).mean()) if len(yy) else np.nan,ba=float(re[sup>0].mean()) if len(yy) else np.nan,macro_f1=float(f.mean())); key=dict(model=model,outer_target=target,protocol=role,detector=det,subset=subset); metrics.append(dict(**key,**m)); cm=confusion_matrix(yy,decision,labels=range(len(labels)))
                    for i,label in enumerate(labels):
                        classes.append(dict(**key,label=label,precision=pr[i],recall=re[i],f1=f[i],support=sup[i],auroc=auc[i],auprc=aupr[i])); cms.extend(dict(**key,gold=label,pred=lab,count=int(cm[i,k])) for k,lab in enumerate(labels))
        del hidden
    detail=pd.DataFrame(metrics); macro=detail.groupby(['model','protocol','detector','subset'],as_index=False).mean(numeric_only=True); pred=pd.concat(preds,ignore_index=True); assert len(pred)==8806 and not pred.duplicated(['model','outer_target','protocol','id']).any()
    for name,df in [('Frozen_Selections',pd.DataFrame(selections)),('Screening_All_Configs',pd.concat(allrows)),('Predictions',pred),('Fold_Metrics',detail),('Macro_Metrics',macro),('Class_Metrics',pd.DataFrame(classes)),('Confusion_Matrices',pd.DataFrame(cms))]: old.atomic_csv(out/f'{name}.csv',df)
    archive=root.parent/'ProVAIL_29_Dual_Detector_Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and 'blocks' not in f.parts: z.write(f,str(f.relative_to(root)))
    print(macro.to_string(index=False)); print('SAVED',archive)
