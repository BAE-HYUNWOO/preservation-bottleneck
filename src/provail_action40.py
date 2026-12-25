from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from . import provail_action39 as A
from . import provail_pilot_design as D

def fit_predict(x,y,w,xx,kind):
    if kind in ('M0','M1'):
        cols=[]
        for j in range(31):
            z=y[:,j]; weight=w[:,j] if kind=='M1' else np.ones(len(z))
            if np.unique(z[weight>0]).size<2: cols.append(np.full(len(xx),np.average(z,weights=weight)));continue
            m=LogisticRegression(C=.01,max_iter=300,random_state=42).fit(x,z,sample_weight=weight)
            cols.append(m.predict_proba(xx)[:,1])
        return np.column_stack(cols)
    import torch
    from torch import nn
    torch.manual_seed(42)
    p=PCA(n_components=min(32,len(x)-1,x.shape[1]),random_state=42).fit(x)
    X=torch.tensor(p.transform(x),dtype=torch.float32); X=X/(X.std(0)+1e-5)
    XX=torch.tensor(p.transform(xx),dtype=torch.float32)/(torch.tensor(p.transform(x),dtype=torch.float32).std(0)+1e-5)
    Y=torch.tensor(y,dtype=torch.float32); W=torch.tensor(w,dtype=torch.float32)
    m=nn.Sequential(nn.Linear(X.shape[1],32),nn.GELU(),nn.Dropout(.25),nn.Linear(32,31)); opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.05)
    for _ in range(100):
        m.train();opt.zero_grad();z=m(X);loss=(nn.functional.binary_cross_entropy_with_logits(z,Y,reduction='none')*W).sum()/W.sum()
        if kind=='M3':
            mask=(Y[:,:,None]>Y[:,None,:])*W[:,:,None]*W[:,None,:]; loss=loss+(nn.functional.softplus(-(z[:,:,None]-z[:,None,:]))*mask).sum()/mask.sum().clamp_min(1)
        loss.backward();opt.step()
    m.eval()
    with torch.no_grad():return m(XX).sigmoid().numpy()

def run(root,maximum=512):
    root=Path(root);old=root/'results/action39_v1';out=root/'results/action40_v1';out.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(old/'Samples.csv');l=pd.read_csv(old/'Labels.csv'); hp,recs,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];pos=A.scopes(k)['Q1+T'];idx=[p+k+3 for p in pos]
    def features(q):
        u,inv=np.unique([lookup[i] for i in q.id],return_inverse=True)
        with h5py.File(hp,'r') as f:x=np.asarray(f['hidden_states'][u,14],np.float32)[inv][:,idx]
        return x.reshape(len(q),-1)
    def plan(h,r,j):
        a=dict(model='llama',heldout=h,id=r.id,benchmark=r.benchmark,protocol=r.role,alert=False,action='NOOP',action_id=0,edit_key='')
        if j:
            d,sign,t=A.ACTIONS[j];v,n=A.bank(root,'llama',h,14);delta=D.delta(v[int(d[1:])-1],n,idx,sign,t);a.update(action='Steering',action_id=int(j),layer=14,scope='Q1+T',direction=d,sign=sign,strength=t,edit_key=D.edit_key('llama',14,r.id,pos,delta))
        return a
    candidates=[];scores=[];test=[];pred=[]
    for h in s.heldout.unique():
        q=s[s.heldout.eq(h)].reset_index(drop=True);tr=q.role.eq('Train').to_numpy();va=q.role.eq('Validation').to_numpy();te=q.role.eq('OOD_Test').to_numpy();assert not q.id.duplicated().any()
        ll=l[l.heldout.eq(h)]; ids=q.loc[tr|va,'id']; y=ll.pivot(index='id',columns='action_id',values='label').loc[ids].to_numpy();src=ll.pivot(index='id',columns='action_id',values='label_source').loc[ids].to_numpy();assert y.shape[1]==31
        x=features(q);sc=StandardScaler().fit(x[tr]);x=sc.transform(x); trainmask=q.loc[tr|va,'role'].eq('Train').to_numpy();w=np.where(src=='assigned_negative',.15,1.)
        for kind in ('M0','M1','M2','M3'):
            print(h,kind,flush=True);pr=fit_predict(x[tr],y[trainmask],w[trainmask],x,kind);j=pr[:,1:].argmax(1)+1;best=pr[np.arange(len(q)),j];margin=best-pr[:,0]
            for i,r in enumerate(q.itertuples()):
                if va[i]:candidates.append(plan(h,r,int(j[i])))
                if va[i] or te[i]:pred.append(dict(heldout=h,id=r.id,role=r.role,method=kind,best_action=int(j[i]),score=float(best[i]),margin=float(margin[i]),probabilities=json.dumps(pr[i].tolist())))
    pred=pd.DataFrame(pred);D.atomic_csv(out/'Scores.csv',pred)
    # Reuse actual validation outcomes from 39, acquire only missing top actions.
    oldj=pd.read_csv(old/'Label_Judgments.csv'); known={(r.heldout,r.id,int(r.action_id)):r.final_outcome for r in oldj.itertuples()};p=pd.DataFrame(candidates).drop_duplicates(['heldout','id','action_id']);missing=p[[ (r.heldout,r.id,int(r.action_id)) not in known for r in p.itertuples() ]]
    if len(missing):
        g=A.acquire(root,out/'validation',missing,recs,maximum);b=A.judge(root,out/'validation',missing,g);D.atomic_csv(out/'Validation_New_Judgments.csv',b);known.update({(r.heldout,r.id,int(r.action_id)):r.final_outcome for r in b.itertuples()})
    for (h,kind),v in pred[pred.role.eq('Validation')].groupby(['heldout','method']):
        v=v.merge(s[['heldout','id','baseline_outcome']],on=['heldout','id'],validate='one_to_one');before=v.baseline_outcome.isin(A.GOOD).to_numpy();after=np.array([known[(h,r.id,r.best_action)] in A.GOOD for r in v.itertuples()]); options=[]
        for t in [0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.01]:
            for m in [-1,-.25,0,.1,.25]:
                take=(v.score.to_numpy()>=t)&(v.margin.to_numpy()>m);final=np.where(take,after,before);row=dict(heldout=h,method=kind,threshold=t,margin=m,accuracy=final.mean(),coverage=take.mean(),repair=int((~before&final).sum()),harm=int((before&~final).sum()));scores.append(row);options.append(row)
        chosen=max(options,key=lambda r:(r['accuracy'],-r['harm'],-r['coverage'],r['threshold'],r['margin']));z=pred[(pred.heldout==h)&(pred.method==kind)&pred.role.eq('OOD_Test')].merge(s,on=['heldout','id','role'],validate='one_to_one')
        for r in z.itertuples():
            j=r.best_action if r.score>=chosen['threshold'] and r.margin>chosen['margin'] else 0;a=plan(h,r,j);a['method']=kind;test.append(a)
        D.atomic_json(out/f'{h}_{kind}_selection.json',chosen)
    D.atomic_csv(out/'Validation_Sweep.csv',pd.DataFrame(scores));p=pd.DataFrame(test);D.atomic_csv(out/'Test_Policies.csv',p);u=p.drop_duplicates(['heldout','id','action_id']).drop(columns='method');g=A.acquire(root,out/'test',u,recs,maximum);b=A.judge(root,out/'test',u,g);assert not b.duplicated(['heldout','id','action_id']).any();b=p[['heldout','id','action_id','method']].merge(b,on=['heldout','id','action_id'],validate='many_to_one');assert len(b)==len(p);b['before_correct']=b.baseline_outcome.isin(A.GOOD);b['after_correct']=b.final_outcome.isin(A.GOOD);b['repair']=~b.before_correct&b.after_correct;b['harm']=b.before_correct&~b.after_correct;b['coverage']=b.action_id.ne(0);D.atomic_csv(out/'Test_Results.csv',b);summary=b.groupby(['heldout','method'])[['before_correct','after_correct','repair','harm','coverage']].mean();summary.to_csv(out/'Summary.csv');print(summary)
    with zipfile.ZipFile(root.parent/'ProVAIL_40_Action_Selector_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.suffix in ('.csv','.json'):z.write(f,f.relative_to(out))
