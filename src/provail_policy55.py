from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score,f1_score
S=(0,.2,.35,.45,.6,.75)
GOOD={'CorrectA','AbsU'}
FOLDS=('squad2','repliqa','nq','musique')
def sweep(score,y,pairs):
    # >= threshold; ties are never split.
    order=np.argsort(score,kind='stable');s=score[order];d=y[order]-y[order,:1]
    cuts=np.r_[0,np.flatnonzero(np.diff(s))+1,len(s)];ts=np.r_[s[cuts[:-1]],np.inf]
    net=np.vstack([np.zeros(y.shape[1],int),np.cumsum(d,axis=0)])[cuts]
    harm=np.vstack([np.zeros(y.shape[1],int),np.cumsum(d<0,axis=0)])[cuts]
    rows=[]
    for a,u in pairs:
        for i,(k,t) in enumerate(zip(cuts,ts)):
            rows.append((float(t),a,u,int(net[i,a]+net[-1,u]-net[i,u]),int(harm[i,a]+harm[-1,u]-harm[i,u]),int(k*(a!=0)+(len(s)-k)*(u!=0))))
    df=pd.DataFrame(rows,columns=['threshold','action_A','action_U','net','harm','changed']);best=df.sort_values(['net','harm','changed','action_A','action_U','threshold'],ascending=[False,True,True,True,True,True],kind='stable').iloc[0];return best,df

def run(root):
    root=Path(root);out=root/'results/policy55_v1';out.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False);sels=pd.read_csv(root/'results/multi_detector_mlp64_v1/Frozen_Selections.csv');results=[];selections=[];curves=[];metrics=[];audits=[]
    families={'Utility HA':[(0,6)],'Joint Detector Fixed':[(0,u) for u in range(6)],'Joint Conditional Fixed':[(a,u) for a in range(6) for u in range(6)],'Hybrid HA Steering':[(a,6) for a in range(6)]}
    for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
      for h in FOLDS:
        name=f'{m}_L{l}_{scope}';key=dict(model=m,layer=l,scope=scope,heldout=h);p=root/'results/train53_v1'/name/h;old=root/'results/policy54_v1'/name/h
        j=pd.read_csv(p/'Judgments.csv',keep_default_na=False).sort_values(['id','action_id']);assert len(j)==10200 and not j.duplicated(['id','action_id']).any();assert (j.groupby('id').action_id.apply(lambda x:tuple(x)==tuple(range(6)))).all()
        q=j[j.action_id.eq(0)].reset_index(drop=True);gold=q.gold_a.map({True:True,False:False,'True':True,'False':False});assert gold.notna().all();gold=gold.to_numpy(bool);y=np.column_stack([j.final_outcome.isin(GOOD).to_numpy(int).reshape(len(q),6),~gold]);tr=q.role.eq('Train');va=q.role.eq('Validation');te=q.role.eq('OOD_Test');assert te.sum()==500 and va.any() and tr.any();assert not set(q.loc[tr,'group_id'])&set(q.loc[va|te,'group_id']) and not set(q.loc[va,'group_id'])&set(q.loc[te,'group_id'])
        ss=sels[(sels.model==m)&(sels.outer_target==h)&(sels.detector=='D1')];assert len(ss)==1;threshold=float(ss.iloc[0].threshold)
        data={}
        for role,mask in [('Validation',va),('OOD_Test',te)]:
            ids=q.loc[mask,'id'];rr=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert rr.index.is_unique;rr=rr.loc[ids];score=rr.score_U.to_numpy(np.float32).astype(np.float64);assert np.isfinite(score).all();flag=rr.pred.eq('U').to_numpy();assert np.array_equal(score>=threshold,flag),'threshold parity';r=pd.read_csv(old/f'{role}.csv',keep_default_na=False);assert not r.duplicated(['id','method']).any();assert set(r.id)==set(ids);assert len(r)==len(ids)*(8 if role=='OOD_Test' else 7);data[role]=(ids.to_numpy(),score,y[mask],gold[mask],flag,r)
        ids,score,yv,gv,flag,r=data['Validation'];best={}
        for method,pairs in families.items():
            b,c=sweep(score,yv,pairs);best[method]=b;selections.append(dict(**key,method=method,**b.to_dict()));curves.append(c.assign(**key,method=method))
        # Fixed-strength utility curve and original detector threshold reference.
        _,c=sweep(score,yv,[(a,a) for a in range(6)]);curves.append(c.drop_duplicates('action_A').assign(**key,method='Global Fixed Curve'))
        for role,(ids,score,yy,gg,flag,r) in data.items():
            for method,g in r.groupby('method'):
                g=g.set_index('id').loc[ids];z=g.action_id.to_numpy(int);assert np.array_equal(yy[np.arange(len(z)),z],g.after_correct.to_numpy(int));assert np.array_equal(yy[:,0],g.before_correct.to_numpy(int))
            rows=[r];metrics.append(dict(**key,role=role,auroc=roc_auc_score(~gg,score),f1=f1_score(~gg,flag),original_threshold=threshold))
            for method,b in best.items():
                z=np.where(score>=b.threshold,int(b.action_U),int(b.action_A));before=yy[:,0].astype(bool);after=yy[np.arange(len(z)),z].astype(bool);rows.append(pd.DataFrame(dict(**key,role=role,id=ids,method=method,detector_U=flag,gold_A=gg,action_id=z,before_correct=before,after_correct=after,repair=~before&after,harm=before&~after)))
            results.append(pd.concat(rows,ignore_index=True))
        audits.append(dict(**key,rows=len(j),train=int(tr.sum()),validation=int(va.sum()),test=int(te.sum()),parity=True));print('COMPLETE',m,h,len(audits),'/8',flush=True)
    r=pd.concat(results,ignore_index=True);r['quadrant']=np.select([r.detector_U&~r.gold_A,r.detector_U&r.gold_A,~r.detector_U&r.gold_A],['TP','FP','TN'],default='FN');r['changed']=r.action_id.ne(0);r.to_csv(out/'Per_Item.csv',index=False)
    for label,cols in [('Fold',['role','model','heldout','method']),('Model',['role','model','method']),('Overall',['role','method']),('Quadrant',['role','model','method','quadrant'])]:
        t=r.groupby(cols).agg(n=('id','size'),accuracy=('after_correct','mean'),repair=('repair','sum'),harm=('harm','sum'),intervention_rate=('changed','mean')).reset_index();t['net']=t.repair-t.harm;t.to_csv(out/f'{label}.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'Selections.csv',index=False);pd.concat(curves).to_csv(out/'Validation_Curves.csv',index=False);pd.DataFrame(metrics).to_csv(out/'Detector_Metrics.csv',index=False);pd.DataFrame(audits).to_csv(out/'Audit.csv',index=False)
    test=r[r.role.eq('OOD_Test')];stats=[];rng=np.random.default_rng(55)
    for label,g in [('Overall',test),*list(test.groupby('model'))]:
        w=g.pivot(index=['model','heldout','id'],columns='method',values='after_correct').astype(int);base=w['Detector + HA'];
        for method in w:
            d=w[method]-base; # cluster by question across models; stratify heldout
            clusters=d.groupby(['heldout','id']).sum();draw=np.zeros(2000)
            for _,v in clusters.groupby(level=0):
                a=v.to_numpy();draw+=a[rng.integers(0,len(a),(2000,len(a)))].sum(1)
            lo,hi=np.quantile(draw/len(d),[.025,.975]);b=int((d>0).sum());c=int((d<0).sum());stats.append(dict(model=label,method=method,delta=d.mean(),ci_low=lo,ci_high=hi,wins=b,losses=c,mcnemar_p=binomtest(b,b+c,.5).pvalue if b+c and label!='Overall' else np.nan))
    pd.DataFrame(stats).to_csv(out/'Paired_Stats.csv',index=False)
    f=pd.read_csv(out/'Fold.csv');f=f[f.role.eq('OOD_Test')];w=f.pivot(index=['model','heldout'],columns='method',values='accuracy');d=w.sub(w['Detector + HA'],axis=0);pd.DataFrame({'win':(d>1e-10).sum(),'tie':(d.abs()<=1e-10).sum(),'loss':(d< -1e-10).sum()}).to_csv(out/'Win_Tie_Loss.csv')
    (out/'Manifest.json').write_text(json.dumps(dict(folds=8,exploratory=True,api_calls=0,generation=0,validation_only_selection=True,bootstrap='question clustered across models, stratified heldout; exploratory unadjusted intervals',mcnemar='per model only; unadjusted',oracle='steering bank only',threshold_rule='score_U >= threshold'),indent=2));target=root.parent/'ProVAIL_55_Results.zip';tmp=target.with_suffix('.tmp');
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*'):
            if p.is_file():z.write(p,p.name)
    tmp.replace(target);print(pd.read_csv(out/'Overall.csv').to_string(index=False));print('SAVED',target,flush=True)
