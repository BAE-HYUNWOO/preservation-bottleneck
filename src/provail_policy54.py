from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from . import provail_overnight52 as O
from . import provail_multi_detector as M
A=O.A; D=A.D; GOOD={'CorrectA','AbsU'}
TH=(0.,.025,.05,.1,.2,.3,.5,1.,float('inf'))
def choose(p,t):
    p=p.copy();p[:,0]=0;z=p.argmax(1);return np.where(p[np.arange(len(z)),z]>t,z,0)
def utility(y,z):
    d=y[np.arange(len(z)),z]-y[:,0];return (int(d.sum()),-int((d<0).sum()),-int((z!=0).sum()))
def fixed(y):
    return max(range(y.shape[1]),key=lambda a:utility(y,np.full(len(y),a))) if len(y) else 0
def fit(x,y,tr,va):
    assert tr.any() and va.any()
    sc=StandardScaler().fit(x[tr]);xt=sc.transform(x[tr]);xv=sc.transform(x[va]);best=None
    for alpha in (10.,100.,1000.):
        r=Ridge(alpha=alpha).fit(xt,y[tr]-y[tr,:1]);p=r.predict(xv)
        for t in TH:
            key=utility(y[va],choose(p,t))
            if best is None or key>best[0]:best=(key,r,t,alpha)
    return dict(scaler=sc,model=best[1],threshold=best[2],alpha=best[3])
def predict(b,x):return choose(b['model'].predict(b['scaler'].transform(x)),b['threshold']) if len(x) else np.zeros(0,int)
def run(root):
    root=Path(root);out=root/'results/policy54_v1';out.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False);allres=[];allsel=[];allval=[];inputs={}
    with threadpool_limits(limits=4):
      for m,l,s in O.CONFIGS[:2]:
        hp,_,lookup=A.load_model_inputs(root,m)
        for h in O.FOLDS:
          name=f'{m}_L{l}_{s}';src=root/'results/overnight52_v1/full'/name/h;prev=root/'results/train53_v1'/name/h;dest=out/name/h;dest.mkdir(parents=True,exist_ok=True)
          assert (prev/'Done.json').exists(),str(prev)
          p=pd.read_csv(src/'Acquisition.csv',keep_default_na=False);j=pd.read_csv(prev/'Judgments.csv',keep_default_na=False);assert len(p)==len(j)==10200 and not p.duplicated(['id','action_id']).any() and not j.duplicated(['id','action_id']).any()
          p=p.sort_values(['id','action_id']).reset_index(drop=True);j=j.sort_values(['id','action_id']).reset_index(drop=True)
          for c in ('id','action_id','edit_key','response','role'):assert p[c].equals(j[c]),c
          q=p[p.action_id.eq(0)].reset_index(drop=True);ids=q.id.tolist();tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();te=q.role.eq('OOD_Test').to_numpy();assert (tr|va|te).all() and te.sum()==500 and not set(q.loc[tr,'group_id'])&set(q.loc[va|te,'group_id']) and not set(q.loc[va,'group_id'])&set(q.loc[te,'group_id'])
          y=j.final_outcome.isin(GOOD).to_numpy(float).reshape(len(q),6);gold=j[j.action_id.eq(0)].gold_a.map({True:True,False:False,'True':True,'False':False});assert gold.notna().all();gold=gold.to_numpy(bool)
          a=p[['logp','margin']].to_numpy(float).reshape(len(q),6,2);assert np.isfinite(a).all();f=np.column_stack([j[j.action_id.eq(0)].baseline_outcome.isin(['AbsA','AbsU']).to_numpy(),a.reshape(len(q),-1),(a[:,1:]-a[:,:1]).reshape(len(q),-1)])
          b=joblib.load(root/'results/multi_detector_mlp64_v1/Frozen_Probes'/m/h/'D1.joblib');k=A.MODELS[m][3];idx=[v+k+3 for v in A.scopes(k)[s]];ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
          with h5py.File(hp,'r') as hf:
            hidden=np.asarray(hf['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1);dh=np.asarray(hf['hidden_states'][ix,b['selection']['layer']],np.float32)[inv]
          flag=M.decision(M.predict(b['pack'],dh),b['threshold']).astype(bool);del dh
          for role,mask in [('Validation',va),('OOD_Test',te)]:
            rr=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert rr.index.is_unique and np.array_equal(flag[mask],rr.loc[q.loc[mask,'id']].pred.eq('U').to_numpy()),'frozen detector mismatch'
          x=np.column_stack([f,hidden]);g=fit(x,y,tr,va);gf=int(np.argmax(y[va].sum(0)));af=fixed(y[va&~flag]);uf=fixed(y[va&flag]);branches={}
          for u in (False,True):branches[u]=fit(x,y,tr&(flag==u),va&(flag==u)) if (tr&(flag==u)).any() and (va&(flag==u)).any() else g
          def policies(mask):
            fl=flag[mask];xx=x[mask];n=len(xx);ad=np.zeros(n,int)
            for u in (False,True):ad[fl==u]=predict(branches[u],xx[fl==u])
            return {'Vanilla':np.zeros(n,int),'Detector + HA':np.where(fl,6,0),'Global Fixed':np.full(n,gf),'Global Adaptive':predict(g,xx),'Detector + Fixed':np.where(fl,uf,0),'Detector-conditioned Fixed':np.where(fl,uf,af),'Detector-conditioned Adaptive':ad}
          # HA is an external baseline, never a steering candidate.
          yy=np.column_stack([y,~gold]);key=dict(model=m,layer=l,scope=s,heldout=h)
          sel=dict(**key,global_strength=O.S[gf],A_strength=O.S[af],U_strength=O.S[uf],train_A=int((tr&~flag).sum()),train_U=int((tr&flag).sum()),val_A=int((va&~flag).sum()),val_U=int((va&flag).sum()),global_alpha=g['alpha'],global_threshold=str(g['threshold']),A_alpha=branches[False]['alpha'],A_threshold=str(branches[False]['threshold']),U_alpha=branches[True]['alpha'],U_threshold=str(branches[True]['threshold']))
          allsel.append(sel);joblib.dump(dict(global_policy=g,branches=branches,global_fixed=gf,A_fixed=af,U_fixed=uf),dest/'Policy.joblib')
          for role,mask in [('Validation',va),('OOD_Test',te)]:
            pol=policies(mask);zq=q[mask];yv=yy[mask];fl=flag[mask];rows=[]
            if role=='OOD_Test':pol['Oracle']=yv[:,:6].argmax(1)
            for method,z in pol.items():
              after=yv[np.arange(len(z)),z].astype(bool);before=yv[:,0].astype(bool)
              rows.append(pd.DataFrame(dict(**key,role=role,id=zq.id.to_numpy(),method=method,detector_U=fl,gold_A=gold[mask],action_id=z,before_correct=before,after_correct=after,repair=~before&after,harm=before&~after)))
            r=pd.concat(rows,ignore_index=True);D.atomic_csv(dest/f'{role}.csv',r);(allres if role=='OOD_Test' else allval).append(r)
          print(name,h,sel,flush=True)
    r=pd.concat(allres,ignore_index=True);v=pd.concat(allval,ignore_index=True);D.atomic_csv(out/'Selections.csv',pd.DataFrame(allsel))
    for label,df in [('Test',r),('Validation',v)]:
      for suffix,cols in [('Fold',['model','heldout','method']),('Model',['model','method']),('Overall',['method']),('Branch',['model','method','detector_U'])]:
        t=df.groupby(cols).agg(n=('id','size'),accuracy=('after_correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index();t['net']=t.repair-t.harm;D.atomic_csv(out/f'{label}_{suffix}.csv',t)
        if label=='Test' and suffix=='Overall':print(t.to_string(index=False),flush=True)
    D.atomic_json(out/'Manifest.json',dict(folds=8,exploratory=True,api_calls=0,generation=0,train_only_fit=True,validation_only_selection=True,detector_train_predictions='frozen probe in-sample; validation/test parity checked'))
    target=root.parent/'ProVAIL_54_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
      for p in out.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(out))
    print('SAVED',target,flush=True)
