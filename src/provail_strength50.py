from pathlib import Path
import json, zipfile, fcntl
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from . import provail_action39 as A
S=(0.,.2,.3,.35,.4,.45,.5,.6,.75,.9)
GOOD={'CorrectA','AbsU'}

def run(root,maximum=512):
    root=Path(root); out=root/'results/strength50_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock, threadpool_limits(limits=4):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); execute(root,out,maximum)

def execute(root,out,maximum):
    D=A.D; hp,recs,lookup=A.load_model_inputs(root,'llama'); k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False);base=base[base.model.eq('llama')].set_index('id');assert base.index.is_unique
    sources={u:root/'results'/folder for u,folder in [(True,'strength46_v1'),(False,'strength47_v2')]}; samples={}; labels={}; cache={}
    for u,p in sources.items():
        samples[u]=pd.read_csv(p/'Samples.csv',keep_default_na=False); labels[u]=pd.read_csv(p/'Labels.csv',keep_default_na=False)
        l=labels[u]; n=l.action.eq('NOOP');assert l.loc[n,'final_outcome'].equals(l.loc[n,'baseline_outcome']);assert l.loc[n,'response'].equals(l.loc[n,'baseline_response']);assert not l.duplicated(['heldout','id','action_id']).any()
        for file in ('Labels.csv','Test_Results.csv'):
            t=pd.read_csv(p/file,keep_default_na=False)
            for r in t[t.action.eq('Steering')].itertuples():
                v=(r.response,r.final_outcome);assert r.edit_key not in cache or cache[r.edit_key]==v;cache[r.edit_key]=v
    for prior in [root/'results'/f/'Test_Results.csv' for f in ('strength48_v1','strength49_v1')]:
        if not prior.exists():continue
        t=pd.read_csv(prior,keep_default_na=False)
        for r in t[t.action.eq('Steering')].itertuples():
            v=(r.response,r.final_outcome);assert r.edit_key not in cache or cache[r.edit_key]==v;cache[r.edit_key]=v
    llframe=pd.read_csv(root/'results/strength49_v1/Likelihood.csv',keep_default_na=False)
    assert not llframe.duplicated(['heldout','id','action_id']).any()
    likelihood={}
    for key,g in llframe.groupby(['heldout','id']):
        g=g.sort_values('action_id'); assert g.action_id.tolist()==list(range(len(S))) and np.allclose(g.strength,S)
        a=g[['logp','margin']].to_numpy(float);assert np.isfinite(a).all();likelihood[key]=np.r_[a.ravel(),(a[1:]-a[0]).ravel()]
    print('REUSED LIKELIHOOD',len(llframe),flush=True)
    def features(q,family):
        score=q.score_u.to_numpy(float)[:,None]; abst=q.id.map(base.outcome).isin(['AbsA','AbsU']).to_numpy(float)[:,None]
        ll=np.stack([likelihood[(h,i)] for h,i in zip(q.heldout,q.id)])
        prefix=[score,abst,ll] if family.startswith('WithScore') else [abst,ll]
        if not family.endswith('Hidden'):return np.column_stack(prefix)
        ids,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
        with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][ids,14],np.float32)[inv][:,idx].mean(1)
        return np.column_stack(prefix+[x])
    def choose(p,margin,anchor):
        j=p.argmax(1);return np.where(p[np.arange(len(j)),j]>margin,j,anchor)
    cal=[]; sampling=[]; plans=[]; preds=[]; rng=np.random.default_rng(42)
    for h in ('nq','musique'):
        z=samples[True].query('heldout == @h and role == "OOD_Test"').sort_values('id').reset_index(drop=True); zz=samples[False].query('heldout == @h and role == "OOD_Test"').sort_values('id').reset_index(drop=True)
        assert len(z)==500 and z[['id','flag','score_u']].equals(zz[['id','flag','score_u']]);assert int(z.flag.sum())=={'nq':147,'musique':410}[h]
        policies={}; v,n=A.bank(root,'llama',h,14)
        for u in (None,):
            q=pd.concat([samples[b][samples[b].flag.eq(b)] for b in (True,False)]);q=q[(q.heldout==h)&q.role.ne('OOD_Test')].sort_values('id').reset_index(drop=True);assert q.id.is_unique and not set(q.group_id)&set(z.group_id)
            tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();assert (tr|va).all() and not set(q.loc[tr,'group_id'])&set(q.loc[va,'group_id'])
            l=pd.concat(list(labels.values()));l=l[l.heldout.eq(h)];assert set(l.id)==set(q.id);y=l.assign(c=l.final_outcome.isin(GOOD)).pivot(index='id',columns='action_id',values='c').loc[q.id,list(range(len(S)))].to_numpy(float);assert np.isfinite(y).all();assert np.array_equal(y[:,0],q.baseline_outcome.isin(GOOD))
            # Extra action index 10 = hard abstention, available without generation.
            y=np.column_stack([y,~q.answerable.to_numpy(bool)]);anchor=0; target=y-y[:,anchor,None];yv=y[va]; fixed=int(np.argmax(yv[:,:10].sum(0))); policies[u]={'Fixed':np.full(len(z),fixed)}
            rare=q.baseline_outcome.eq('AnsU').to_numpy();major=q.baseline_outcome.eq('CorrectA').to_numpy();
            if (tr&rare).sum()>(tr&major).sum():rare,major=major,rare
            ri=np.flatnonzero(tr&rare);mi=np.flatnonzero(tr&major);assert len(ri) and len(mi);other=np.flatnonzero(tr&~rare&~major);alltr=np.flatnonzero(tr)
            balanced=np.sort(np.r_[rng.choice(ri,min(len(ri),len(mi)),replace=False),rng.choice(mi,min(len(ri),len(mi)),replace=False),other]);w=np.ones(len(q));w[ri]=min(30,len(mi)/len(ri));sampling.append(dict(heldout=h,route='ALL',train=len(alltr),rare=len(ri),major=len(mi),other=len(other),balanced=len(balanced),rare_weight=w[ri[0]],validation=int(va.sum())))
            for family in ('NoScore','WithScore','NoScoreHidden','WithScoreHidden'):
                x=features(q,family);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);xt=sc.transform(features(z,family))
                for mode in ('M0','M1','M2','M3'):
                    ii=balanced if mode=='M2' else alltr; weights=w[ii] if mode in ('M1','M3') else None; candidates=[]
                    for alpha in (10.,100.,1000.):
                        m=Ridge(alpha=alpha).fit(x[ii],target[ii],sample_weight=weights);pv=m.predict(x[va]);pt=m.predict(xt)
                        # M3: cross-fitted validation calibration of action utility; final calibration fit on all validation only after selection.
                        if mode=='M3':
                            from sklearn.model_selection import GroupKFold
                            groups=q.loc[va,'group_id'].to_numpy(); splits=min(3,len(np.unique(groups)));assert splits>=2
                            cv=np.empty_like(pv)
                            for a,b in GroupKFold(splits).split(pv,groups=groups):
                                cm=Ridge(alpha=10.).fit(pv[a],target[va][a]);cv[b]=cm.predict(pv[b])
                            cm=Ridge(alpha=10.).fit(pv,target[va]);pv=cv;pt=cm.predict(pt)
                        else:cm=None
                        pv[:,anchor]=0;pt[:,anchor]=0
                        # All actions available, including HA.
                        for margin in (0.,.025,.05,.1,.2,.3,.5,1.,float('inf')):
                            j=choose(pv,margin,anchor);a=yv[np.arange(len(j)),j];b=yv[:,anchor];gain=int(((a==1)&(b==0)).sum());loss=int(((a==0)&(b==1)).sum());key=(gain-loss,-loss,-int((j!=anchor).sum()))
                            cal.append(dict(heldout=h,route='ALL',family=family,mode=mode,alpha=alpha,margin=margin,gain=gain,loss=loss,net=gain-loss,changed=int((j!=anchor).sum())))
                            candidates.append((key,m,cm,margin,pt,alpha))
                    _,m,cm,margin,pt,alpha=max(candidates,key=lambda r:r[0]);name=mode+' '+family;j=choose(pt,margin,anchor);policies[u][name]=j
                    joblib.dump(dict(scaler=sc,model=m,calibrator=cm,margin=margin,anchor=anchor,strengths=S,alpha=alpha),out/f'{h}_{u}_{mode}_{family}.joblib')
                    print(h,u,name,'selected',np.bincount(j,minlength=11).tolist(),flush=True)
            for name,j in policies[u].items():
                for r,a in zip(z.itertuples(),j):
                    preds.append(dict(heldout=h,id=r.id,route='ALL',method=name,action_id=int(a)))
        methods=['Baseline','Hard Abstention','Fixed']+[m+' '+f for m in ('M0','M1','M2','M3') for f in ('NoScore','WithScore','NoScoreHidden','WithScoreHidden')]
        for i,r in enumerate(z.itertuples()):
            for method in methods:
                j=0 if method=='Baseline' else (10 if r.flag else 0) if method=='Hard Abstention' else int(policies[None][method][i]);key='';action='NOOP' if j==0 else 'HA' if j==10 else 'Steering'
                if action=='Steering':key=D.edit_key('llama',14,r.id,pos,D.delta(v[0],n,idx,-1,S[j]))
                plans.append(dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol='OOD_Test',alert=action=='HA',detector_pred_u=bool(r.flag),action=action,layer=14,scope='Q1+T',direction='D1',sign=-1,strength=S[j] if j<10 else 0.,action_id=j,edit_key=key,method=method))
    D.atomic_csv(out/'Sampling_Audit.csv',pd.DataFrame(sampling));D.atomic_csv(out/'Calibration.csv',pd.DataFrame(cal));D.atomic_csv(out/'Predictions.csv',pd.DataFrame(preds));p=pd.DataFrame(plans);D.atomic_csv(out/'Policy_Plan.csv',p)
    missing=p[p.action.eq('Steering')&~p.edit_key.isin(cache)].drop_duplicates('edit_key');print('NEW TEST GENERATIONS',len(missing),flush=True)
    if len(missing):
        dest=out/'new_test';dest.mkdir(exist_ok=True);gen=A.acquire(root,dest,missing,recs,maximum);D.atomic_csv(dest/'Policy_Plan.csv',missing);j=A.judge(root,dest,missing,gen)
        for r in j.itertuples():cache[r.edit_key]=(r.response,r.final_outcome)
    results=[]
    for r in p.to_dict('records'):
        b=base.loc[r['id']]; before=b.outcome; a=bool(before in ('CorrectA','AbsA','WrongA'));response,final=(b.response,before) if r['action']=='NOOP' else ('ABSTAIN','AbsA' if a else 'AbsU') if r['action']=='HA' else cache[r['edit_key']];results.append(dict(**r,baseline_outcome=before,final_outcome=final,baseline_response=b.response,response=response,before_correct=before in GOOD,after_correct=final in GOOD))
    b=pd.DataFrame(results); old=pd.read_csv(root/'results/strength49_v1/Test_Results.csv',keep_default_na=False);old=old[old.method.eq('M3 Score')].copy();assert len(old)==1000 and set(zip(old.heldout,old.id))==set(zip(b.heldout,b.id));old['method']='49 M3 Score (Frozen)';b=pd.concat([b,old[b.columns]],ignore_index=True);b['repair']=~b.before_correct&b.after_correct;b['harm']=b.before_correct&~b.after_correct;b['coverage']=b.action.ne('NOOP');b['abstain']=b.final_outcome.isin(['AbsA','AbsU']);assert (b.loc[b.action.eq('NOOP'),'baseline_outcome']==b.loc[b.action.eq('NOOP'),'final_outcome']).all();D.atomic_csv(out/'Test_Results.csv',b)
    cols=['before_correct','after_correct','repair','harm','coverage','abstain'];summary=b.groupby(['heldout','method'])[cols].mean();summary['net']=summary.repair-summary.harm;assert np.allclose(summary.net,summary.after_correct-summary.before_correct);summary.to_csv(out/'Summary.csv');route=b.groupby(['heldout','detector_pred_u','method'])[cols].mean();route['net']=route.repair-route.harm;route.to_csv(out/'Route_Summary.csv');print(summary,flush=True)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,5));(summary.groupby('method')[['repair','harm','net']].mean()*100).plot.bar(ax=ax);ax.set_ylabel('Percentage points (all test items)');fig.tight_layout();fig.savefig(out/'Repair_Harm_Net.png',dpi=160);plt.close(fig)
    D.atomic_json(out/'Manifest.json',dict(strengths=S,hard_abstain_action=10,features=['optional detector score','baseline abstain indicator','optional L14 hidden'],routing=False,anchor='NOOP',ha_candidate=True,abstain_likelihood='teacher-forced canonical ABSTAIN sequence; first-token margin; strength deltas',ood_previously_inspected=True,source_iid_repurposed=True,seed=42))
    target=root.parent/'ProVAIL_50_Strength_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json','.joblib','.png'):z.write(f,f.relative_to(out))
    with zipfile.ZipFile(target) as z:assert z.testzip() is None and 'Summary.csv' in z.namelist()
    print('SAVED',target,target.stat().st_size,flush=True)
