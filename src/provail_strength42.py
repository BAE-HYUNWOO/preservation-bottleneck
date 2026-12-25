from pathlib import Path
import json, zipfile, fcntl
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import provail_action39 as A
from . import provail_multi_detector as M
from .provail_detector_joint import partitions
S=(0.,.75,1.5,2.)

def run(root,maximum=512):
    root=Path(root); out=root/'results/strength42_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _run(root,out,maximum)

def _run(root,out,maximum):
    D=A.D; old=root/'results/strength41_v1'; assert (old/'Labels.csv').is_file(), 'Run 41 results required'
    prev=pd.read_csv(old/'Samples.csv'); prior=pd.concat([pd.read_csv(old/'Labels.csv',keep_default_na=False),pd.read_csv(old/'Test_Results.csv',keep_default_na=False)],ignore_index=True)
    cached={}
    for r in prior[prior.action.eq('Steering')].itertuples():
        if r.edit_key in cached: assert cached[r.edit_key]['response']==r.response
        cached[r.edit_key]={'response':str(r.response) if pd.notna(r.response) else ''}
    def acquire_reuse(dest,plan):
        dest.mkdir(parents=True,exist_ok=True)
        missing=plan[plan.action.eq('Steering') & ~plan.edit_key.isin(cached)].copy()
        print('REUSE',plan.loc[plan.action.eq('Steering'),'edit_key'].nunique()-missing.edit_key.nunique(),'NEW',missing.edit_key.nunique(),flush=True)
        gen=dict(cached)
        if len(missing):gen.update(A.acquire(root,dest/'new',missing,recs,maximum))
        D.atomic_csv(dest/'Policy_Plan.csv',plan)
        return A.judge(root,dest,plan,gen)
    sampling=[]; hp,recs,lookup=A.load_model_inputs(root,'llama'); md=pd.DataFrame(A.load_rows(root)); parts,_=partitions(md)
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv');base=base[base.model.eq('llama')].set_index('id');md['baseline_outcome']=md.id.map(base.outcome);assert md.baseline_outcome.notna().all()
    det=root/'results/multi_detector_mlp64_v1'; frozen=pd.read_csv(det/'Frozen_Selections.csv'); ref=pd.read_csv(det/'Predictions.csv'); k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]; samples=[]; plans=[]; audit=[]
    def hidden(q,l):
        u,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
        with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][u,l],np.float32)[inv]
    def action(h,r,j,d='D1',sign=-1):
        row=dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='Steering' if j else 'NOOP',layer=14,scope='Q1+T',direction=d,sign=sign,strength=S[j],action_id=j,edit_key='')
        if j:
            v,n=A.bank(root,'llama',h,14);delta=D.delta(v[int(d[1:])-1],n,idx,sign,S[j]);row['edit_key']=D.edit_key('llama',14,r.id,pos,delta)
        return row
    for h in ('nq','musique'):
        path=det/'Frozen_Probes/llama'/h/'D1.joblib'; b=joblib.load(path); sel=frozen[(frozen.model=='llama')&(frozen.outer_target==h)&(frozen.detector=='D1')];assert len(sel)==1 and D.filehash(path)==sel.iloc[0].probe_sha256
        for role in ('Train','Validation','OOD_Test'):
            q=md.iloc[parts[h][role]].sort_values('id').copy();q['role']=role;q['heldout']=h
            prob=M.predict(b['pack'],hidden(q,int(b['selection']['layer'])));q['score_u']=prob[:,1];q['flag']=M.decision(prob,b['threshold']).astype(bool)
            if role!='Train':
                rr=ref[(ref.model=='llama')&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert len(rr)==len(q);assert np.array_equal(q.flag.to_numpy(),rr.loc[q.id].pred.eq('U').to_numpy())
            audit.append(dict(heldout=h,role=role,n=len(q),flagged=int(q.flag.sum()),probe_sha256=D.filehash(path)))
            if role=='Train':
                pool=q[q.flag].copy(); tp=pool[~pool.answerable]; fp=pool[pool.answerable]
                oldids=prev[(prev.heldout==h)&prev.role.eq('Train')].id
                keep=tp[tp.id.isin(oldids)]; assert len(keep)==40, (h,'old TP mismatch',len(keep))
                f=fp.sample(min(40,len(fp)),random_state=42); f=f.assign(training_source='Train')
                n_native=len(f); n_iid=0
                if len(f)<40:
                    extra=md.iloc[parts[h]['IID_Test']].sort_values('id').copy()
                    prob2=M.predict(b['pack'],hidden(extra,int(b['selection']['layer'])))
                    extra['score_u']=prob2[:,1];extra['flag']=M.decision(prob2,b['threshold']).astype(bool)
                    extra=extra[extra.flag & extra.answerable].copy()
                    rr=ref[(ref.model=='llama')&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol=='IID_Test')].set_index('id')
                    assert rr.loc[extra.id].pred.eq('U').all()
                    extra=extra.sample(min(40-len(f),len(extra)),random_state=42).assign(role='Train',heldout=h,training_source='IID_Test_repurposed')
                    n_iid=len(extra);f=pd.concat([f,extra])
                sampling.append(dict(heldout=h,available_train_tp=len(tp),available_train_fp=len(fp),selected_tp=len(keep),selected_fp=len(f),fp_native=n_native,fp_iid=n_iid))
                print(sampling[-1],flush=True)
                assert len(f)>0, (h,'No FP even in source IID partition; stop before generation')
                q=pd.concat([keep.assign(training_source='Train'),f]);assert q.id.is_unique and q.flag.all()
            else:
                ids=prev[(prev.heldout==h)&prev.role.eq(role)].id.tolist();q=q.set_index('id',drop=False).loc[ids].reset_index(drop=True)
                assert len(q)==len(ids)
            samples.append(q)
            if role!='OOD_Test':
                for r in q[q.flag].itertuples():
                    plans.append(action(h,r,0))
                    # Fixed direction D1 negative, answerability axis; no test-based selection.
                    plans.extend(action(h,r,j) for j in range(1,4))
    s=pd.concat(samples,ignore_index=True)
    for h in ('nq','musique'):
        z=s[s.heldout.eq(h)];assert z.id.is_unique
        for role in ('Train','Validation','OOD_Test'):
            a=z[z.role.eq(role)];other=z[~z.role.eq(role)];assert not set(a.group_id)&set(other.group_id)
    D.atomic_csv(out/'Sampling_Audit.csv',pd.DataFrame(sampling));D.atomic_csv(out/'Samples.csv',s);D.atomic_csv(out/'Detector_Audit.csv',pd.DataFrame(audit));p=pd.DataFrame(plans);labels=acquire_reuse(out/'label',p);labels['correct']=labels.final_outcome.isin(A.GOOD);D.atomic_csv(out/'Labels.csv',labels)
    test=[];pred=[];cal=[]
    for h in ('nq','musique'):
        q=s[(s.heldout==h)&s.flag&s.role.ne('OOD_Test')]; y=labels[labels.heldout.eq(h)].pivot(index='id',columns='action_id',values='correct').loc[q.id,list(range(4))].to_numpy(int);tr=q.role.eq('Train').to_numpy();va=~tr;assert tr.any() and va.any()
        def features(q):return np.column_stack([hidden(q,14)[:,idx].mean(1),q.score_u.to_numpy()])
        x=features(q);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);models=[]
        for j in range(4):
            z=y[tr,j];models.append(float(z[0]) if np.unique(z).size==1 else LogisticRegression(C=.01,max_iter=500,random_state=42).fit(x[tr],z))
        def predict(x):return np.column_stack([np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1] for m in models])
        def choose(pr,t):
            j=pr[:,1:].argmax(1)+1;return np.where(pr[np.arange(len(j)),j]-pr[:,0]>t,j,0)
        pv=predict(x[va]);yv=y[va];scores=[]
        for t in (0,.025,.05,.1,.2,.3,1.):
            j=choose(pv,t);a=yv[np.arange(len(j)),j];scores.append((int(a.sum()),-int((j>0).sum()),t));cal.append(dict(heldout=h,margin=t,correct=int(a.sum()),repair=int(((yv[:,0]==0)&(a==1)).sum()),harm=int(((yv[:,0]==1)&(a==0)).sum()),coverage=float((j>0).mean())))
        t=max(scores)[2];fixed=int(np.argmax(yv[:,1:].sum(0)))+1;joblib.dump(dict(scaler=sc,models=models,margin=t,fixed=fixed,strengths=S),out/f'{h}_policy.joblib')
        z=s[(s.heldout==h)&s.role.eq('OOD_Test')];pr=predict(sc.transform(features(z)));js=choose(pr,t)
        for r,j,prob in zip(z.itertuples(),js,pr):
            pred.append(dict(heldout=h,id=r.id,flag=r.flag,selected_strength=S[j] if r.flag else 0,probabilities=json.dumps(prob.tolist())))
            for method,a in [('Baseline',0),('Hard Abstention',0),('Fixed Steering',fixed),('Adaptive Steering',int(j))]:
                row=action(h,r,a if r.flag else 0);row['method']=method
                if method=='Hard Abstention' and r.flag:row.update(action='HA',alert=True)
                test.append(row)
    D.atomic_csv(out/'Calibration.csv',pd.DataFrame(cal));D.atomic_csv(out/'Predictions.csv',pd.DataFrame(pred));p=pd.DataFrame(test);b=acquire_reuse(out/'test',p);b['before_correct']=b.baseline_outcome.isin(A.GOOD);b['after_correct']=b.final_outcome.isin(A.GOOD);b['repair']=~b.before_correct&b.after_correct;b['harm']=b.before_correct&~b.after_correct;b['abstain']=b.final_outcome.isin(['AbsA','AbsU']);b['coverage']=b.action.ne('NOOP');D.atomic_csv(out/'Test_Results.csv',b);summary=b.groupby(['heldout','method'])[['before_correct','after_correct','repair','harm','abstain','coverage']].mean();summary.to_csv(out/'Summary.csv');print(summary);D.atomic_json(out/'Manifest.json',dict(detector='multi_detector_mlp64_v1/D1',direction='D1 negative',layer=14,scope='Q1+T',strengths=S,seed=42,fp_source='Train then repurposed source IID_Test',iid_evaluation_valid=False))
    with zipfile.ZipFile(root.parent/'ProVAIL_42_Strength_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json'):z.write(f,f.relative_to(out))
