from pathlib import Path
import json, zipfile, traceback
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from . import provail_overnight52 as O
A=O.A; D=A.D; GOOD={'CorrectA','AbsU'}
def run(root):
    root=Path(root); out=root/'results/train53_v1';out.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']); assert base.index.is_unique
    ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
    inputs={}; errors=[]
    for m,l,scope in O.CONFIGS:
        for h in O.FOLDS:
            src=root/'results/overnight52_v1/full'/f'{m}_L{l}_{scope}'/h
            if not (src/'Complete.json').exists():continue
            meta=json.loads((src/'Complete.json').read_text())
            if meta['missing'] or meta['rows']!=10200:continue
            dest=out/f'{m}_L{l}_{scope}'/h;dest.mkdir(parents=True,exist_ok=True)
            if (dest/'Done.json').exists():continue
            try:
                p=pd.read_csv(src/'Acquisition.csv',keep_default_na=False);assert len(p)==10200 and not p.duplicated(['id','action_id']).any();assert set(p.action_id)==set(range(6));assert np.isfinite(p[['logp','margin']].to_numpy(float)).all()
                p['action']=np.where(p.action_id.eq(0),'NOOP','Steering');p['alert']=False;p['protocol']=p.role;p['direction']='D1';p['sign']=-1
                D.atomic_csv(dest/'Policy_Plan.csv',p.drop(columns=['response','logp','margin']));gen={r.edit_key:{'response':r.response} for r in p[p.action_id.ne(0)].itertuples()}
                print('JUDGING',m,l,scope,h,flush=True);j=A.judge(root,dest,p.drop(columns=['response','logp','margin']),gen);assert len(j)==len(p);D.atomic_csv(dest/'Judgments.csv',j)
                q=p[p.action_id.eq(0)].sort_values('id').reset_index(drop=True); ids=q.id.tolist(); tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();te=q.role.eq('OOD_Test').to_numpy();assert (tr|va|te).all() and te.sum()==500 and tr.any() and va.any();assert not set(q.loc[tr,'group_id'])&set(q.loc[va|te,'group_id']) and not set(q.loc[va,'group_id'])&set(q.loc[te,'group_id'])
                y=j.assign(correct=j.final_outcome.isin(GOOD)).pivot(index='id',columns='action_id',values='correct').loc[ids,range(6)].to_numpy(float)
                b=base.loc[[(m,i) for i in ids]];assert np.array_equal(y[:,0],b.outcome.isin(GOOD).to_numpy());assert q.response.tolist()==b.response.tolist()
                a=p.sort_values(['id','action_id'])[['logp','margin']].to_numpy(float).reshape(len(q),6,2);f=np.column_stack([b.outcome.isin(['AbsA','AbsU']).to_numpy(),a.reshape(len(q),-1),(a[:,1:]-a[:,:1]).reshape(len(q),-1)])
                if m not in inputs:inputs[m]=A.load_model_inputs(root,m)
                hp,_,lookup=inputs[m];k=A.MODELS[m][3];idx=[v+k+3 for v in A.scopes(k)[scope]];ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
                with h5py.File(hp,'r') as hf:hidden=np.asarray(hf['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
                x=np.column_stack([f,hidden]);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);target=y-y[:,:1];best=None;cal=[]
                def choose(pr,t):
                    pr=pr.copy();pr[:,0]=0;z=pr.argmax(1);return np.where(pr[np.arange(len(z)),z]>t,z,0)
                with threadpool_limits(limits=4):
                    for alpha in (10.,100.,1000.):
                        reg=Ridge(alpha=alpha).fit(x[tr],target[tr]);pv=reg.predict(x[va]);yv=y[va]
                        for t in (0.,.025,.05,.1,.2,.3,.5,1.,float('inf')):
                            z=choose(pv,t);d=yv[np.arange(len(z)),z]-yv[:,0];key=(d.sum(),-int((d<0).sum()),-int((z!=0).sum()));cal.append(dict(alpha=alpha,threshold=t,net=key[0],harm=-key[1],changed=-key[2]))
                            if best is None or key>best[0]:best=(key,reg,t,alpha)
                _,reg,t,alpha=best;fixed=int(np.argmax(y[va].sum(0)));yt=y[te];qt=q[te];n=len(qt); rr=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol=='OOD_Test')].set_index('id');assert rr.index.is_unique and len(rr)==n;flag=rr.loc[qt.id].pred.eq('U').to_numpy(); gold=j[j.action_id.eq(0)].set_index('id').loc[qt.id].gold_a.to_numpy(bool)
                policies={'Vanilla':np.zeros(n,int),'Fixed':np.full(n,fixed),'Ours':choose(reg.predict(x[te]),t),'Oracle':yt.argmax(1)};res=[]
                for name,z in policies.items():
                    for i,act in enumerate(z):res.append(dict(id=qt.id.iloc[i],method=name,action_id=int(act),before_correct=bool(yt[i,0]),after_correct=bool(yt[i,act])))
                for i in range(n):res.append(dict(id=qt.id.iloc[i],method='Hard Abstention',action_id=-1 if flag[i] else 0,before_correct=bool(yt[i,0]),after_correct=bool(not gold[i] if flag[i] else yt[i,0])))
                r=pd.DataFrame(res);r['repair']=~r.before_correct&r.after_correct;r['harm']=r.before_correct&~r.after_correct;summary=r.groupby('method').agg(accuracy=('after_correct','mean'),repair=('repair','sum'),harm=('harm','sum'));summary['net']=summary.repair-summary.harm;summary=summary.reset_index().assign(model=m,layer=l,scope=scope,heldout=h);D.atomic_csv(dest/'Summary.csv',summary);D.atomic_csv(dest/'Test_Results.csv',r);D.atomic_csv(dest/'Calibration.csv',pd.DataFrame(cal));joblib.dump(dict(model=reg,scaler=sc,threshold=t,alpha=alpha,fixed=fixed,strengths=O.S),dest/'Policy.joblib');D.atomic_json(dest/'Done.json',dict(fixed=fixed,alpha=alpha,threshold=str(t),train=int(tr.sum()),validation=int(va.sum()),test=n));print(summary.to_string(index=False),flush=True)
            except Exception as e:errors.append(dict(config=str((m,l,scope)),heldout=h,error=repr(e),traceback=traceback.format_exc()));print('ERROR',m,l,scope,h,repr(e),flush=True)
    D.atomic_json(out/'Errors.json',errors); summaries=[pd.read_csv(p) for p in out.glob('*/*/Summary.csv') if (p.parent/'Done.json').exists()]
    if summaries:D.atomic_csv(out/'Summary.csv',pd.concat(summaries,ignore_index=True))
    target=root.parent/'ProVAIL_53_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json','.joblib'):z.write(p,p.relative_to(out))
    print('SAVED',target,'completed',len(summaries),'/20',flush=True)
