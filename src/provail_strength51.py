from pathlib import Path
import fcntl, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from . import provail_action39 as A
from .provail_likelihood51 import extract
S=(.2,.45,.6,.75,.9)
OLD=(0.,.2,.3,.35,.4,.45,.5,.6,.75,.9)
GOOD={'CorrectA','AbsU'}
def run(root,maximum=512):
    root=Path(root);out=root/'results/strength51_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock,threadpool_limits(limits=4):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,min(512,maximum))
def execute(root,out,maximum):
    D=A.D;hp,recs,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False);base=base[base.model.eq('llama')].set_index('id');assert base.index.is_unique
    samples=[];cache={}
    for flag,folder in [(True,'strength46_v1'),(False,'strength47_v2')]:
        p=root/'results'/folder;s=pd.read_csv(p/'Samples.csv',keep_default_na=False);samples.append(s[s.flag.eq(flag)])
        for file in ('Labels.csv','Test_Results.csv'):
            t=pd.read_csv(p/file,keep_default_na=False)
            for r in t[t.action.eq('Steering')].itertuples():
                v=(r.response,r.final_outcome);assert r.edit_key not in cache or cache[r.edit_key]==v;cache[r.edit_key]=v
    for folder in ('strength48_v1','strength49_v1','strength50_v1'):
        t=pd.read_csv(root/'results'/folder/'Test_Results.csv',keep_default_na=False)
        for r in t[t.action.eq('Steering')].itertuples():
            v=(r.response,r.final_outcome);assert r.edit_key not in cache or cache[r.edit_key]==v;cache[r.edit_key]=v
    q=pd.concat(samples,ignore_index=True).sort_values(['heldout','id']).reset_index(drop=True);assert not q.duplicated(['heldout','id']).any();assert len(q)==3161,len(q)
    D.atomic_csv(out/'Samples.csv',q);banks={h:A.bank(root,'llama',h,14) for h in q.heldout.unique()};plans=[]
    for r in q.itertuples():
        v,n=banks[r.heldout]
        for j in range(1,11):
            sign=-1 if j<=5 else 1;s=S[(j-1)%5];key=D.edit_key('llama',14,r.id,pos,D.delta(v[0],n,idx,sign,s));plans.append(dict(model='llama',heldout=r.heldout,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='Steering',layer=14,scope='Q1+T',direction='D1',sign=sign,strength=s,action_id=j,edit_key=key))
    p=pd.DataFrame(plans);D.atomic_csv(out/'Policy_Plan.csv',p);missing=p[~p.edit_key.isin(cache)].drop_duplicates('edit_key');print('BANK missing by sign',missing.groupby('sign').size().to_dict(),flush=True)
    if len(missing):
        dest=out/'acquisition';gen=A.acquire(root,dest,missing,recs,maximum);j=A.judge(root,dest,missing,gen)
        for r in j.itertuples():cache[r.edit_key]=(r.response,r.final_outcome)
    p['response']=[cache[k][0] for k in p.edit_key];p['final_outcome']=[cache[k][1] for k in p.edit_key];p['baseline_outcome']=p.id.map(base.outcome);
    allowed = {'CorrectA','WrongA','AbsA','AnsU','AbsU','InvalidU','InvalidA'}
    bad = p[~p.final_outcome.isin(allowed)].copy()
    print('\nALL OUTCOMES:', flush=True)
    print(p.final_outcome.value_counts(dropna=False), flush=True)
    print('\nOUTCOMES BY SIGN:', flush=True)
    print(pd.crosstab(p.sign, p.final_outcome, dropna=False), flush=True)
    if len(bad):
        D.atomic_csv(out/'Invalid_Outcomes_Audit.csv', bad)
        print('\nINVALID OUTCOMES:', len(bad), flush=True)
        print(bad.final_outcome.value_counts(dropna=False), flush=True)
        print(bad[['id','sign','strength','final_outcome','response']].head(20).to_string(index=False), flush=True)
        raise RuntimeError('Unexpected outcome labels; inspect Invalid_Outcomes_Audit.csv')
    D.atomic_csv(out/'Action_Bank.csv',p)
    old=pd.read_csv(root/'results/strength49_v1/Likelihood.csv',keep_default_na=False);old=old[old.action_id.isin([0]+[OLD.index(s) for s in S])].copy();old['action_id']=old.action_id.map({0:0,**{OLD.index(s):i+1 for i,s in enumerate(S)}})
    dest=out/'answer_likelihood';dest.mkdir(exist_ok=True);new=extract(root,dest,{'all':q},recs,maximum,S);new['action_id']+=6
    ll=pd.concat([old,new],ignore_index=True);assert len(ll)==len(q)*11 and not ll.duplicated(['heldout','id','action_id']).any();D.atomic_csv(out/'Likelihood.csv',ll)
    feats={}
    for key,g in ll.groupby(['heldout','id']):
        g=g.sort_values('action_id');assert g.action_id.tolist()==list(range(11));a=g[['logp','margin']].to_numpy(float);assert np.isfinite(a).all();feats[key]=np.r_[a.ravel(),(a[1:]-a[0]).ravel()]
    results=[];cal=[]
    for h,g in q.groupby('heldout'):
        g=g.reset_index(drop=True);tr=g.role.eq('Train').to_numpy();va=g.role.eq('Validation').to_numpy();te=g.role.eq('OOD_Test').to_numpy();assert te.sum()==500 and (tr|va|te).all();assert not set(g.loc[tr,'group_id'])&set(g.loc[va|te,'group_id']) and not set(g.loc[va,'group_id'])&set(g.loc[te,'group_id'])
        b=g.id.map(base.outcome).isin(GOOD).to_numpy();ha=~g.answerable.to_numpy(bool);pp=p[p.heldout.eq(h)];y=np.column_stack([b,pp.assign(c=pp.final_outcome.isin(GOOD)).pivot(index='id',columns='action_id',values='c').loc[g.id,range(1,11)].to_numpy(),ha]).astype(float)
        ids,inv=np.unique([lookup[i] for i in g.id],return_inverse=True)
        with h5py.File(hp,'r') as f: hidden=np.asarray(f['hidden_states'][ids,14],np.float32)[inv][:,idx].mean(1)
        x=np.column_stack([g.id.map(base.outcome).isin(['AbsA','AbsU']),np.stack([feats[(h,i)] for i in g.id]),hidden]);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);target=y-y[:,0,None];yv=y[va];best=None
        def choose(pr,t):
            pr=pr.copy();pr[:,0]=0;j=pr.argmax(1);return np.where(pr[np.arange(len(j)),j]>t,j,0)
        for alpha in (10.,100.,1000.):
            m=Ridge(alpha=alpha).fit(x[tr],target[tr]);pv=m.predict(x[va])
            for t in (0.,.025,.05,.1,.2,.3,.5,1.,float('inf')):
                j=choose(pv,t);d=yv[np.arange(len(j)),j]-yv[:,0];key=(d.sum(),-int((d<0).sum()),-int((j!=0).sum()));cal.append(dict(heldout=h,alpha=alpha,threshold=t,net=key[0],harm=-key[1],changed=-key[2]))
                if best is None or key>best[0]:best=(key,m,t,alpha)
        _,m,t,alpha=best;joblib.dump(dict(scaler=sc,model=m,threshold=t,alpha=alpha,strengths=S),out/f'{h}_ours.joblib');z=g[te];yt=y[te];j=choose(m.predict(x[te]),t);fixed=int(np.argmax(yv[:,:6].sum(0)));policies={'Vanilla':np.zeros(len(z),int),'Hard Abstention':np.where(z.flag,11,0),'Fixed Abstain':np.where(z.flag,fixed,0),'Ours':j};print(h,'Ours actions',np.bincount(j,minlength=12),flush=True)
        for name,js in policies.items():
            for i,(r,a) in enumerate(zip(z.itertuples(),js)):
                before=bool(yt[i,0]);after=bool(yt[i,a]);results.append(dict(heldout=h,id=r.id,method=name,action_id=int(a),before_correct=before,after_correct=after,repair=not before and after,harm=before and not after))
    r=pd.DataFrame(results);D.atomic_csv(out/'Test_Results.csv',r);D.atomic_csv(out/'Calibration.csv',pd.DataFrame(cal));summary=r.groupby(['heldout','method']).agg(accuracy=('after_correct','mean'),repair=('repair','sum'),harm=('harm','sum'));summary['net']=summary.repair-summary.harm;summary.to_csv(out/'Summary.csv');print(summary,flush=True)
    D.atomic_json(out/'Manifest.json',dict(strengths=S,actions=['NOOP']+[f'Abstain {s}' for s in S]+[f'Answer {s}' for s in S]+['HA'],routing=False,mode='M0 NoScoreHidden',test_bank_acquired=True,test_labels_used_for_fit=False,exploratory=True))
    target=root.parent/'ProVAIL_51_Strength_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json','.joblib'):z.write(f,f.relative_to(out))
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    print('SAVED',target,flush=True)
