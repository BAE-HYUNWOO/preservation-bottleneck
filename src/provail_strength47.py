from pathlib import Path
import json, zipfile, fcntl
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from . import provail_action39 as A
from . import provail_multi_detector as M
from .provail_detector_joint import partitions
S=(0.,.2,.3,.35,.4,.45,.5,.6,.75,.9)

def run(root,maximum=512):
    root=Path(root); out=root/'results/strength47_v2';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _run(root,out,maximum)

def _run(root,out,maximum):
    D=A.D; cached={}; history=[]
    for folder in ('strength41_v1','strength42_v1','strength43_v1','strength44_v1','strength45_v1','strength46_v1'):
        for name in ('Labels.csv','Test_Results.csv'):
            path=root/'results'/folder/name
            if not path.exists():continue
            d=pd.read_csv(path,keep_default_na=False)
            if not {'action','final_outcome','baseline_outcome','response','baseline_response'}.issubset(d.columns):continue
            n=d.action.eq('NOOP'); ha=d.action.eq('HA'); st=d.action.eq('Steering')
            history.append(dict(folder=folder,file=name,noop=int(n.sum()),noop_outcome_errors=int((n & d.final_outcome.ne(d.baseline_outcome)).sum()),noop_response_errors=int((n & d.response.ne(d.baseline_response)).sum()),ha_errors=int((ha & d.final_outcome.ne(d.ha_outcome)).sum()),steering=int(st.sum())))
    D.atomic_csv(out/'Historical_Label_Audit.csv',pd.DataFrame(history))
    for folder in ('strength41_v1','strength42_v1','strength43_v1','strength44_v1','strength45_v1','strength46_v1'):
        for name in ('Labels.csv','Test_Results.csv'):
            path=root/'results'/folder/name
            if not path.exists():continue
            prior=pd.read_csv(path,keep_default_na=False)
            for r in prior[prior.action.eq('Steering')].itertuples():
                if r.edit_key in cached:assert cached[r.edit_key]['response']==r.response
                cached[r.edit_key]={'response':r.response}
    def acquire_reuse(dest,plan):
        dest.mkdir(parents=True,exist_ok=True)
        missing=plan[plan.action.eq('Steering') & ~plan.edit_key.isin(cached)].copy()
        print('REUSE',plan.loc[plan.action.eq('Steering'),'edit_key'].nunique()-missing.edit_key.nunique(),'NEW',missing.edit_key.nunique(),flush=True)
        gen=dict(cached)
        if len(missing):gen.update(A.acquire(root,dest/'new',missing,recs,maximum))
        D.atomic_csv(dest/'Policy_Plan.csv',plan)
        # Legacy judge uses alert to derive HA for every non-steering action.
        # Preserve detector flag as metadata, but disable it for NOOP during judging.
        jp=plan.copy(); n=jp.action.eq('NOOP'); jp.loc[n,'alert']=False
        assert jp.loc[jp.action.eq('HA'),'alert'].all()
        D.atomic_csv(dest/'Policy_Plan.csv',jp)
        result=A.judge(root,dest,jp,gen)
        assert len(result)==len(plan)
        assert result[['id','action','action_id']].reset_index(drop=True).equals(plan[['id','action','action_id']].reset_index(drop=True))
        n=result.action.eq('NOOP'); ha=result.action.eq('HA'); st=result.action.eq('Steering')
        assert (result.loc[n,'final_outcome']==result.loc[n,'baseline_outcome']).all()
        assert (result.loc[n,'response']==result.loc[n,'baseline_response']).all()
        assert (result.loc[ha,'response']=='ABSTAIN').all()
        assert (result.loc[ha,'final_outcome']==np.where(result.loc[ha,'gold_a'],'AbsA','AbsU')).all()
        assert (result.loc[st,'strength']>0).all()
        result['alert']=plan.alert.to_numpy(); result['detector_pred_u']=~result.alert; result['target_detector_a']=result.alert
        result['ha_outcome']=np.where(result.alert,np.where(result.gold_a,'AbsA','AbsU'),result.baseline_outcome)
        return result
    sampling=[]; hp,recs,lookup=A.load_model_inputs(root,'llama'); md=pd.DataFrame(A.load_rows(root)); parts,_=partitions(md)
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False);base=base[base.model.eq('llama')].set_index('id');md['baseline_outcome']=md.id.map(base.outcome);assert md.baseline_outcome.notna().all()
    det=root/'results/multi_detector_mlp64_v1'; frozen=pd.read_csv(det/'Frozen_Selections.csv'); ref=pd.read_csv(det/'Predictions.csv'); k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]; samples=[]; plans=[]; audit=[]
    def hidden(q,l):
        u,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
        with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][u,l],np.float32)[inv]
    def action(h,r,j,d='D1',sign=-1):
        row=dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=not bool(r.flag),action='Steering' if j else 'NOOP',layer=14,scope='Q1+T',direction=d,sign=sign,strength=S[j],action_id=j,edit_key='')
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
                extra=md.iloc[parts[h]['IID_Test']].sort_values('id').copy()
                prob2=M.predict(b['pack'],hidden(extra,int(b['selection']['layer'])))
                extra['score_u']=prob2[:,1];extra['flag']=M.decision(prob2,b['threshold']).astype(bool)
                rr=ref[(ref.model=='llama')&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol=='IID_Test')].set_index('id')
                assert np.array_equal(extra.flag.to_numpy(),rr.loc[extra.id].pred.eq('U').to_numpy())
                pool=pd.concat([q.assign(training_source='Train'),extra.assign(role='Train',heldout=h,training_source='IID_Test_repurposed')]);pool=pool[~pool.flag]
                a=pool[pool.baseline_outcome.eq('AnsU')]; c=pool[pool.baseline_outcome.eq('CorrectA')]
                assert len(pool)>0
                q=pool.sort_values('id')
                sampling.append(dict(heldout=h,available_AnsU=len(a),available_CorrectA=len(c),selected_AnsU=len(a),selected_CorrectA=len(c),selected_total=len(q)));print(sampling[-1],flush=True)
            elif role=='Validation':
                q=q.sample(min(200,len(q)),random_state=42).sort_values('id')
            samples.append(q)
            if role!='OOD_Test':
                for r in q[~q.flag].itertuples():
                    plans.append(action(h,r,0))
                    # Fixed direction D1 negative, answerability axis; no test-based selection.
                    plans.extend(action(h,r,j) for j in range(1,len(S)))
    s=pd.concat(samples,ignore_index=True)
    for h,expected in [('nq',353),('musique',90)]:
        zz=s[(s.heldout==h)&s.role.eq('OOD_Test')]
        assert len(zz)==500 and int((~zz.flag).sum())==expected, (h,len(zz),int((~zz.flag).sum()))
        print('DETECTOR A ROUTING',h,expected,flush=True)
    assert not s.loc[s.role.eq('Train'),'flag'].any()
    assert all(r['alert'] for r in plans)
    print('47 A-only label plan',len(plans),flush=True)
    for h in ('nq','musique'):
        z=s[s.heldout.eq(h)];assert z.id.is_unique
        for role in ('Train','Validation','OOD_Test'):
            a=z[z.role.eq(role)];other=z[~z.role.eq(role)];assert not set(a.group_id)&set(other.group_id)
    D.atomic_csv(out/'Sampling_Audit.csv',pd.DataFrame(sampling));D.atomic_csv(out/'Samples.csv',s);D.atomic_csv(out/'Detector_Audit.csv',pd.DataFrame(audit));p=pd.DataFrame(plans);labels=acquire_reuse(out/'label',p);labels['correct']=labels.final_outcome.isin(A.GOOD);D.atomic_csv(out/'Labels.csv',labels)
    for r in labels[labels.action.eq('Steering')].itertuples():cached[r.edit_key]={'response':r.response}
    test=[];pred=[];cal=[];sweep=[]
    for h in ('nq','musique'):
        q=s[(s.heldout==h)&~s.flag&s.role.ne('OOD_Test')]; y=labels[labels.heldout.eq(h)].pivot(index='id',columns='action_id',values='correct').loc[q.id,list(range(len(S)))].to_numpy(int);tr=q.role.eq('Train').to_numpy();va=~tr;assert tr.any() and va.any()
        yv=y[va]; fixed=int(np.argmax(yv.sum(0))); cal.append(dict(heldout=h,family='Oracle',correct=int(yv.max(1).sum()),n=len(yv)))
        for role,mask in [('Train',tr),('Validation',va)]:
            yy=y[mask];base=yy[:,0].astype(bool)
            for j,t in enumerate(S):
                a=yy[:,j].astype(bool);sweep.append(dict(heldout=h,role=role,strength=t,n=len(a),correct=int(a.sum()),repair=int((~base&a).sum()),harm=int((base&~a).sum())))
        z=s[(s.heldout==h)&s.role.eq('OOD_Test')]; selected={}
        for family in ('Score','Hidden'):
            def features(q):
                score=q.score_u.to_numpy()[:,None]
                return score if family=='Score' else np.column_stack([hidden(q,14)[:,idx].mean(1),score])
            x=features(q);sc=StandardScaler().fit(x[tr]);x=sc.transform(x)
            anchor=0
            target=y[tr].astype(float)-y[tr,anchor,None]
            # Paired utility regression; each row is one question, not one action.
            models=[]; candidates=[]
            for alpha in (1.,10.,100.,1000.):
                m=Ridge(alpha=alpha).fit(x[tr],target)
                def choose(pr,t):
                    j=pr[:,1:].argmax(1)+1
                    return np.where(pr[np.arange(len(j)),j]>t,j,anchor)
                pv=m.predict(x[va])
                for t in (0.,.025,.05,.1,.2,.3,.5,1.,float('inf')):
                    j=choose(pv,t);a=yv[np.arange(len(j)),j];base=yv[:,anchor]
                    gain=int(((base==0)&(a==1)).sum());loss=int(((base==1)&(a==0)).sum())
                    cal.append(dict(heldout=h,family=family,alpha=alpha,margin=t,correct=int(a.sum()),gain_vs_anchor=gain,loss_vs_anchor=loss,changed=int((j!=anchor).sum())))
                    candidates.append(((int(a.sum()),-loss,-int((j!=anchor).sum())),m,t,alpha))
            _,m,t,alpha=max(candidates,key=lambda v:v[0])
            joblib.dump(dict(scaler=sc,model=m,margin=t,alpha=alpha,anchor=anchor,fixed=fixed,strengths=S),out/f'{h}_{family}_policy.joblib')
            pr=m.predict(sc.transform(features(z)));selected[family]=choose(pr,t)
            for r,j,prob in zip(z.itertuples(),selected[family],pr):pred.append(dict(heldout=h,id=r.id,family=family,flag=r.flag,selected_strength=S[j] if not r.flag else 0,utilities=json.dumps(prob.tolist())))
        for i,r in enumerate(z.itertuples()):
            for method,a in [('Baseline',0),('Hard Abstention',0),('Fixed Steering',fixed),('Fixed 0.90',len(S)-1),('Adaptive Score',int(selected['Score'][i])),('Adaptive Hidden',int(selected['Hidden'][i]))]:
                row=action(h,r,a if not r.flag else 0);row['method']=method
                if method=='Hard Abstention' and not r.flag:row.update(action='HA',alert=True)
                test.append(row)
    sw=pd.DataFrame(sweep);sw['net']=sw.repair-sw.harm;sw['net_pp']=100*sw.net/sw.n;D.atomic_csv(out/'Strength_Sweep.csv',sw)
    import matplotlib.pyplot as plt
    for role,g in sw.groupby('role'):
        g=g.groupby('strength')[['repair','harm','net','n']].sum()
        fig,ax=plt.subplots();
        for col in ('repair','harm','net'):ax.plot(g.index,100*g[col]/g.n,marker='o',label=col)
        ax.axhline(0,color='gray',linewidth=.7);ax.set(xlabel='Strength',ylabel='Percentage points (all selected items)',title=role);ax.legend();fig.tight_layout();fig.savefig(out/f'Sweep_{role}.png',dpi=160);plt.close(fig)
    D.atomic_csv(out/'Calibration.csv',pd.DataFrame(cal));D.atomic_csv(out/'Predictions.csv',pd.DataFrame(pred));p=pd.DataFrame(test);assert p.loc[p.action.ne('NOOP'),'alert'].all();assert not p.loc[~p.alert,'action'].ne('NOOP').any();assert p.loc[p.method.eq('Hard Abstention') & p.action.eq('HA')].groupby('heldout').size().to_dict()=={'musique':90,'nq':353};b=acquire_reuse(out/'test',p);b['before_correct']=b.baseline_outcome.isin(A.GOOD);b['after_correct']=b.final_outcome.isin(A.GOOD);b['repair']=~b.before_correct&b.after_correct;b['harm']=b.before_correct&~b.after_correct;b['abstain']=b.final_outcome.isin(['AbsA','AbsU']);b['coverage']=b.action.ne('NOOP');D.atomic_csv(out/'Test_Results.csv',b);summary=b.groupby(['heldout','method'])[['before_correct','after_correct','repair','harm','abstain','coverage']].mean();summary['net']=summary.repair-summary.harm;assert np.allclose(summary.net,summary.after_correct-summary.before_correct);assert np.allclose(summary.xs('Baseline',level='method').net,0);summary.to_csv(out/'Summary.csv');print(summary)
    fig,ax=plt.subplots(figsize=(10,5));(summary.groupby('method')[['repair','harm','net']].mean()*100).plot.bar(ax=ax);ax.set_ylabel('Percentage points (all test items)');fig.tight_layout();fig.savefig(out/'Test_Repair_Harm_Net.png',dpi=160);plt.close(fig);D.atomic_json(out/'Manifest.json',dict(detector='multi_detector_mlp64_v1/D1',direction='D1 negative',layer=14,scope='Q1+T',strengths=S,seed=42,fp_source='Train plus repurposed source IID_Test',utility='paired correctness difference versus baseline',target='detector A only',ood_previously_inspected=True,iid_evaluation_valid=False))
    target=root.parent/'ProVAIL_47_Strength_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json','.joblib','.png'):z.write(f,f.relative_to(out))

    with zipfile.ZipFile(target) as z: assert z.testzip() is None and 'Summary.csv' in z.namelist()
    print('SAVED',target,target.stat().st_size,flush=True)
