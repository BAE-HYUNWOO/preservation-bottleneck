from pathlib import Path
import fcntl, zipfile
import numpy as np
import pandas as pd
from . import provail_action39 as A
S=(0.,.4,.6,.75,.9)

def run(root,maximum=512):
    root=Path(root); out=root/'results/strength43_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out,maximum)

def execute(root,out,maximum):
    D=A.D; old=root/'results/strength42_v1'; s=pd.read_csv(old/'Samples.csv'); prior=pd.read_csv(old/'Labels.csv',keep_default_na=False)
    assert s.flag.isin([True,False]).all()
    s=s[s.flag & s.role.isin(['Train','Validation']) & s.baseline_outcome.isin(['AnsU','CorrectA'])].copy()
    selected=[];audit=[]
    for (h,role),q in s.groupby(['heldout','role']):
        a=q[q.baseline_outcome.eq('AnsU')];b=q[q.baseline_outcome.eq('CorrectA')];n=min(len(a),len(b));assert n>0
        selected.extend([a.sort_values('id').sample(n,random_state=42),b.sort_values('id').sample(n,random_state=42)])
        audit.append(dict(heldout=h,role=role,available_AnsU=len(a),available_CorrectA=len(b),selected_each=n))
    s=pd.concat(selected).sort_values(['heldout','role','id']);assert len(audit)==4
    D.atomic_csv(out/'Sampling_Audit.csv',pd.DataFrame(audit));D.atomic_csv(out/'Samples.csv',s);print(pd.DataFrame(audit),flush=True)
    _,recs,_=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos];plans=[]
    for h,q in s.groupby('heldout'):
        assert q.id.is_unique;v,n=A.bank(root,'llama',h,14)
        for r in q.itertuples():
            for j,t in enumerate(S):
                key=D.edit_key('llama',14,r.id,pos,D.delta(v[0],n,idx,-1,t)) if j else ''
                plans.append(dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='Steering' if j else 'NOOP',layer=14,scope='Q1+T',direction='D1',sign=-1,strength=t,action_id=j,edit_key=key))
    p=pd.DataFrame(plans);D.atomic_csv(out/'Policy_Plan.csv',p)
    cache={}
    for r in prior[prior.action.eq('Steering')].itertuples():
        if r.edit_key in cache:assert cache[r.edit_key]['response']==r.response
        cache[r.edit_key]={'response':r.response}
    assert p.loc[p.strength.eq(.75),'edit_key'].isin(cache).all(),'Existing .75 cache mismatch'
    missing=p[p.action.eq('Steering') & ~p.edit_key.isin(cache)].copy();print('NEW',missing.edit_key.nunique(),'REUSE',p.loc[p.action.eq('Steering'),'edit_key'].nunique()-missing.edit_key.nunique(),flush=True)
    if len(missing):cache.update(A.acquire(root,out/'new',missing,recs,maximum))
    b=A.judge(root,out,p,cache);b['correct']=b.final_outcome.isin(A.GOOD);assert len(b)==len(p);assert not b.duplicated(['heldout','id','action_id']).any();D.atomic_csv(out/'Labels.csv',b)
    summary=[];oracle=[]
    for (h,role),q in b.groupby(['heldout','protocol']):
        y=q.pivot(index='id',columns='action_id',values='correct').loc[:,list(range(len(S)))].to_numpy(bool);base=y[:,0];n=len(y);assert base.sum()*2==n
        def stats(name,a):
            repair=int((~base&a).sum());harm=int((base&~a).sum());return dict(heldout=h,role=role,method=name,n=n,correct=int(a.sum()),accuracy=float(a.mean()),repair=repair,harm=harm,repair_rate=repair/int((~base).sum()),harm_rate=harm/int(base.sum()),net_gain=repair-harm)
        for j,t in enumerate(S):summary.append(stats(str(t),y[:,j]))
        ha=~base;summary.append(stats('Hard Abstention',ha));summary.append(stats('Oracle',y.any(1)))
        ids=q.pivot(index='id',columns='action_id',values='correct').index
        for i,row in zip(ids,y):oracle.append(dict(heldout=h,role=role,id=i,best_strength=S[int(row.argmax())] if row.any() else 0,oracle_correct=bool(row.any())))
    D.atomic_csv(out/'Summary.csv',pd.DataFrame(summary));D.atomic_csv(out/'Oracle.csv',pd.DataFrame(oracle));print(pd.DataFrame(summary).to_string(index=False),flush=True)
    D.atomic_json(out/'Manifest.json',dict(strengths=S,layer=14,direction='D1-',scope='Q1+T',detector='42 frozen flags',seed=42,test_used=False,balanced=True,source='strength42_v1',iid_repurposed=True))
    with zipfile.ZipFile(root.parent/'ProVAIL_43_Strength_Sweep_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json'):z.write(f,f.relative_to(out))
