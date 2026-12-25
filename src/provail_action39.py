from pathlib import Path
import json, gc, time, zipfile, fcntl
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import provail_pilot_design as D
from .provail_llama_repair_screening import judge, ALLOWED
from .provail_shared18_pregen_val_acquisition import load_model_inputs, bank, edit, heterogeneous
from .provail_common import load_rows
from .provail_shared18_mll_training import MODELS
from .provail_scope_core import scopes
from .provail_pilot_gpu import Engine
from .provail_pilot_acquisition import PilotBatch
ACTIONS=[None]+[(d,s,t) for o in ('AnsU','AbsA') for d,s in ALLOWED[o] for t in (.75,1.75,3.75)]
GOOD={'CorrectA','AbsU'}
STATES=['AnsU','AbsA','WrongA','AbsU','CorrectA']

def acquire(root,out,plan,recs,maximum):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    out.mkdir(parents=True,exist_ok=True); D.atomic_csv(out/'Policy_Plan.csv',plan)
    unique=plan[plan.action.eq('Steering')].drop_duplicates('edit_key')
    db=D.DB(out/'generation.sqlite',D.sha([D.filehash(out/'Policy_Plan.csv'),D.filehash(Path(__file__))])); done=db.read('edits')
    try:
        old=root/'results/llama_repair_screening_v1/Final_Judgments.csv'
        if old.exists():
            oldplan=root/'results/llama_repair_screening_v1/Screening_Manifest.json'
            manifest=json.loads(oldplan.read_text()); assert all(D.filehash(Path(p))==v for p,v in manifest['banks'].items())
            import sqlite3
            with sqlite3.connect((old.parent/'generation.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as c:
                reuse=[(k,json.loads(v)) for k,v in c.execute('SELECT key,result FROM edits') if k in set(unique.edit_key) and k not in done]
            db.commit(reuse,[]);done.update(reuse)
        pending=unique[~unique.edit_key.isin(done)].to_dict('records'); print('cached',len(done),'pending',len(pending),flush=True)
        if not pending:return done
        assert transformers.__version__=='4.57.3'
        path=Path('/root/rlads_models')/MODELS['llama'][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=Engine(mod,tok)
        groups={}
        for r in pending:groups.setdefault(r['id'],[]).append(r)
        groups=list(groups.values()); checks=[]; modes=['heterogeneous','full','kv']; passed={m:True for m in modes}
        def execute(a,mode):
            es=[edit(root,'llama',r) for r in a]; rec=recs[a[0]['id']]
            if mode=='heterogeneous':return heterogeneous(eng,a,recs,es)
            cut=len(rec['prompt_ids'])+min(es[0][0]) if mode=='kv' else 0
            return [x['generation_ids'] for x in eng.score(rec,14,es,cut,(mode,))]
        for g in [groups[0],groups[len(groups)//2],groups[-1]]:
            a=g[:4]; ref=[execute([r],'full')[0] for r in a]
            for mode in modes:
                try: ok=execute(a,mode)==ref
                except (RuntimeError,ValueError,TypeError,AttributeError) as e:ok=False;print(mode,str(e)[:200]);gc.collect();torch.cuda.empty_cache()
                passed[mode]&=ok;checks.append(dict(mode=mode,passed=ok,n=len(a)))
        # Cross-item parity, not just same-prompt parity.
        a=[g[0] for g in groups[:4]];ref=[execute([r],'full')[0] for r in a]
        try:passed['heterogeneous'] &= execute(a,'heterogeneous')==ref
        except RuntimeError:passed['heterogeneous']=False
        mode=next((m for m in modes if passed[m]),'singleton');D.atomic_json(out/'Parity.json',dict(checks=checks,passed=passed,selected=mode));print('mode',mode,flush=True)
        ctl=PilotBatch(initial=4,maximum=maximum); start=time.monotonic();initial=len(done)
        if mode=='heterogeneous':groups=[sorted(pending,key=lambda r:len(recs[r['id']]['prompt_ids']))]
        for g in groups:
            i=0
            while i<len(g):
                a=g[i:i+(1 if mode=='singleton' else ctl.cap)]
                try:seq=execute(a,'full' if mode=='singleton' else mode)
                except torch.cuda.OutOfMemoryError:
                    if len(a)==1:raise
                    gc.collect();torch.cuda.empty_cache();ctl.oom(len(a));continue
                vals=[(r['edit_key'],dict(generation_ids=s,response=tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),gen_mode=mode)) for r,s in zip(a,seq)]
                assert len(vals)==len(a);db.commit(vals,[]);done.update(vals);i+=len(a);ctl.success(len(a));D.progress('GEN',len(done),len(unique),start,initial,f'batch={len(a)} cap={ctl.cap} VRAM={torch.cuda.memory_allocated()/2**30:.2f}GiB')
        return done
    finally:db.close()

def run(root,maximum=512,folds=('nq','musique')):
    from .provail_detector_joint import partitions
    root=Path(root);out=root/'results/action39_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hp,recs,lookup=load_model_inputs(root,'llama');md=pd.DataFrame(load_rows(root));parts,_=partitions(md)
        base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False);base=base[base.model.eq('llama')].set_index('id');assert base.index.is_unique
        md['baseline_outcome']=md.id.map(base.outcome);assert md.baseline_outcome.notna().all()
        k=MODELS['llama'][3];pos=scopes(k)['Q1+T'];idx=[p+k+3 for p in pos];samples=[];plans=[]
        def action(h,r,j):
            d,s,t=ACTIONS[j];v,n=bank(root,'llama',h,14);delta=D.delta(v[int(d[1:])-1],n,idx,s,t)
            return dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='Steering',layer=14,scope='Q1+T',direction=d,sign=s,strength=t,action_id=j,edit_key=D.edit_key('llama',14,r.id,pos,delta))
        for h in folds:
            for role in ('Train','Validation','OOD_Test'):
                q=md.iloc[parts[h][role]].sort_values('id');q=q.assign(role=role,heldout=h)
                if role=='Train':q=pd.concat([g.sample(n=min(40,len(g)),random_state=42) for o in STATES for g in [q[q.baseline_outcome.eq(o)]]])
                else:q=q.sample(n=min(100,len(q)),random_state=42)
                samples.append(q)
                if role!='OOD_Test':
                    for r in q.itertuples():
                        js=range(1,16) if r.baseline_outcome=='AnsU' else range(16,31) if r.baseline_outcome in ('AbsA','WrongA') else []
                        plans.extend(action(h,r,j) for j in js)
        s=pd.concat(samples,ignore_index=True);D.atomic_csv(out/'Samples.csv',s[['heldout','role','id','benchmark','baseline_outcome']]);p=pd.DataFrame(plans)
        g=acquire(root,out/'label',p,recs,maximum);b=judge(root,out/'label',p,g);D.atomic_csv(out/'Label_Judgments.csv',b)
        obs={(r.heldout,r.id,r.action_id):int(r.final_outcome in GOOD) for r in b.itertuples()};labels=[];testplans=[];predictions=[]
        def features(q):
            ix=np.array([lookup[i] for i in q.id]);u,inv=np.unique(ix,return_inverse=True)
            with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][u,14],np.float32)[inv][:,idx]
            return x.reshape(len(q),-1)
        for h in folds:
            q=s[(s.heldout==h)&s.role.ne('OOD_Test')];y=np.zeros((len(q),31),np.int8)
            for i,r in enumerate(q.itertuples()):
                y[i,0]=r.baseline_outcome in GOOD
                for j in range(31):
                    key=(h,r.id,j);source='observed' if key in obs else 'noop' if j==0 else 'assigned_negative';y[i,j]=obs.get(key,y[i,j]);labels.append(dict(heldout=h,id=r.id,role=r.role,action_id=j,label=int(y[i,j]),label_source=source))
            tr=q.role.eq('Train').to_numpy();va=~tr;x=features(q);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);models=[]
            for j in range(31):
                z=y[tr,j];models.append(float(z[0]) if np.unique(z).size==1 else LogisticRegression(C=.01,max_iter=300,random_state=42).fit(x[tr],z))
            def predict(x):return np.column_stack([np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x)[:,1] for m in models])
            def choose(pr,t):
                j=pr[:,1:].argmax(1)+1;return np.where((pr[np.arange(len(j)),j]>=t)&(pr[np.arange(len(j)),j]>pr[:,0]),j,0)
            pv=predict(x[va]);yv=y[va];scores=[]
            for t in [0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.01]:
                j=choose(pv,t);scores.append((float(yv[np.arange(len(j)),j].mean()),t))
            _,t=max(scores);joblib.dump(dict(scaler=sc,models=models,threshold=t,actions=ACTIONS),out/f'{h}_policy.joblib')
            z=s[(s.heldout==h)&s.role.eq('OOD_Test')];pr=predict(sc.transform(features(z)));js=choose(pr,t)
            for r,j,prob in zip(z.itertuples(),js,pr):
                predictions.append(dict(heldout=h,id=r.id,action_id=int(j),threshold=t,probabilities=json.dumps(prob.tolist())))
                if j:testplans.append(action(h,r,int(j)))
                else:testplans.append(dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='NOOP',action_id=0,edit_key=''))
        D.atomic_csv(out/'Labels.csv',pd.DataFrame(labels));D.atomic_csv(out/'Predictions.csv',pd.DataFrame(predictions));p=pd.DataFrame(testplans);g=acquire(root,out/'test',p,recs,maximum);b=judge(root,out/'test',p,g);b['before_correct']=b.baseline_outcome.isin(GOOD);b['after_correct']=b.final_outcome.isin(GOOD);b['repair']=~b.before_correct&b.after_correct;b['harm']=b.before_correct&~b.after_correct;D.atomic_csv(out/'Test_Results.csv',b);summary=b.groupby('heldout')[['before_correct','after_correct','repair','harm']].mean();print(summary);summary.to_csv(out/'Summary.csv');D.atomic_json(out/'Manifest.json',dict(folds=folds,actions=ACTIONS,layer=14,scope='Q1+T',detector=False,validation='assigned-label proxy',test='OOD only'))
        with zipfile.ZipFile(root.parent/'ProVAIL_39_Action_Supervision_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob('*'):
                if f.suffix in ('.csv','.json'):z.write(f,f.relative_to(out))
