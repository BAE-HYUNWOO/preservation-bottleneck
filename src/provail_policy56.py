from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import h5py, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from . import provail_action39 as A
from . import provail_multi_detector as M
S=(.2,.45,.6,.75,.9)
GOOD=['CorrectA','AbsU']; ACTIONS={False:[0,6,7,8,9,10],True:[0,1,2,3,4,5,11]}
TH=(0,.025,.05,.1,.2,.3,.5,1,np.inf)
def utility(y,z):
 d=y[np.arange(len(z)),z]-y[:,0];return (int(d.sum()),-int((d<0).sum()),-int((z!=0).sum()))
def choose(p,t,acts):
 p=p.copy();p[:,0]=0;j=p.argmax(1);return np.where(p[np.arange(len(j)),j]>t,np.asarray(acts)[j],0)
def run(root):
 with threadpool_limits(limits=4): execute(Path(root))
def execute(root):
 src=root/'results/strength51_v1';out=root/'results/policy56_v1';out.mkdir(parents=True,exist_ok=True)
 q=pd.read_csv(src/'Samples.csv',keep_default_na=False);p=pd.read_csv(src/'Action_Bank.csv',keep_default_na=False);ll=pd.read_csv(src/'Likelihood.csv',keep_default_na=False)
 assert len(q)==3161 and len(p)==len(q)*10 and len(ll)==len(q)*11
 for d,keys in [(q,['heldout','id']),(p,['heldout','id','action_id']),(ll,['heldout','id','action_id'])]:assert not d.duplicated(keys).any()
 hp,_,lookup=A.load_model_inputs(root,'llama');k=A.MODELS['llama'][3];idx=[v+k+3 for v in A.scopes(k)['Q1+T']]
 base=root/'results/multi_detector_mlp64_v1';ref=pd.read_csv(base/'Predictions.csv');rows=[];sels=[]
 for h in ['nq','musique']:
  g=q[q.heldout.eq(h)].sort_values('id').reset_index(drop=True);ids=g.id.tolist();tr=g.role.eq('Train').to_numpy();va=g.role.eq('Validation').to_numpy();te=g.role.eq('OOD_Test').to_numpy();assert te.sum()==500 and (tr|va|te).all()
  assert not set(g.loc[tr,'group_id'])&set(g.loc[va|te,'group_id']) and not set(g.loc[va,'group_id'])&set(g.loc[te,'group_id'])
  pp=p[p.heldout.eq(h)];assert set(pp.id)==set(ids) and pp.groupby('id').action_id.nunique().eq(10).all()
  for j in range(1,11):
   a=pp[pp.action_id.eq(j)];assert a.sign.eq(-1 if j<=5 else 1).all() and np.allclose(a.strength,S[(j-1)%5]);assert a.protocol.eq(a.id.map(g.set_index('id').role)).all()
  gold=g.answerable.map({True:True,False:False,'True':True,'False':False});assert gold.notna().all();gold=gold.to_numpy(bool)
  outcomes=np.column_stack([g.baseline_outcome,pp.pivot(index='id',columns='action_id',values='final_outcome').loc[ids,range(1,11)],np.where(gold,'AbsA','AbsU')]);assert np.isin(outcomes,GOOD+['WrongA','AbsA','AnsU','InvalidA','InvalidU']).all();y=np.isin(outcomes,GOOD).astype(int)
  l=ll[ll.heldout.eq(h)].set_index(['id','action_id']).loc[pd.MultiIndex.from_product([ids,range(11)])];a=l[['logp','margin']].to_numpy(float).reshape(len(g),11,2);assert np.isfinite(a).all()
  b=joblib.load(base/'Frozen_Probes/llama'/h/'D1.joblib');ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
  with h5py.File(hp,'r') as f:
   hidden=np.asarray(f['hidden_states'][ix,14],np.float32)[inv][:,idx].mean(1);dh=np.asarray(f['hidden_states'][ix,b['selection']['layer']],np.float32)[inv]
  score=M.predict(b['pack'],dh)[:,1].astype(np.float32).astype(float);del dh
  frozen=float(np.float32(b['threshold']));flag=score>=frozen
  for role,mask in [('Validation',va),('OOD_Test',te)]:
   r=ref[(ref.model=='llama')&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert r.index.is_unique, f'{h} {role}: duplicate detector IDs'; print(f'AUDIT {h} {role}: bank={mask.sum()} detector={len(r)} bank_only={len(set(g.loc[mask,"id"])-set(r.index))} detector_only={len(set(r.index)-set(g.loc[mask,"id"]))}',flush=True); assert set(g.loc[mask,'id']).issubset(set(r.index)), f'{h} {role}: ID mismatch';r=r.loc[g.loc[mask,'id']];s=r.score_U.to_numpy(np.float32).astype(float);print(f'AUDIT {h} {role}: CSV parity mismatch={np.sum((s>=frozen)!=r.pred.eq("U").to_numpy())} probe parity mismatch={np.sum(flag[mask]!=r.pred.eq("U").to_numpy())}',flush=True); assert np.array_equal(s>=frozen,r.pred.eq('U')), f'{h} {role}: CSV parity mismatch'; assert np.array_equal(flag[mask],r.pred.eq('U')), f'{h} {role}: recomputed probe parity mismatch';score[mask]=s
  x=np.column_stack([np.isin(outcomes[:,0],['AbsA','AbsU']),a.reshape(len(g),-1),(a[:,1:]-a[:,:1]).reshape(len(g),-1),hidden]);assert np.isfinite(x).all()
  # Adaptive experts trained once on frozen detector branches; utility routing threshold selected on validation.
  experts={};preds={}
  for u,acts in ACTIONS.items():
   mask=tr&(flag==u);assert mask.any();sc=StandardScaler().fit(x[mask]);xt=sc.transform(x[mask]);xx=sc.transform(x);experts[u]={};preds[u]={}
   for alpha in (10.,100.,1000.):
    model=Ridge(alpha=alpha).fit(xt,(y-y[:,:1])[mask][:,acts]);experts[u][alpha]=(sc,model);pr=model.predict(xx);preds[u][alpha]=np.stack([choose(pr,t,acts) for t in TH])
  thresholds=np.unique(np.r_[score[va],np.nextafter(score[va].max(),np.inf),frozen]);vi=np.flatnonzero(va);best={}
  for mode,ts in [('Frozen',[frozen]),('Utility',thresholds)]:
   for tau in ts:
    fl=score[vi]>=tau
    for kind in ['Fixed','Adaptive']:
     z=np.zeros(len(vi),int);params={}
     for u,acts in ACTIONS.items():
      mask=fl==u;ii=vi[mask];yy=y[ii]
      if kind=='Fixed':
       j=max(acts,key=lambda j:utility(yy,np.full(len(ii),j)));z[mask]=j;params[str(u)]=int(j)
      else:
       alpha,ti=max(((al,t) for al in preds[u] for t in range(len(TH))),key=lambda at:utility(yy,preds[u][at[0]][at[1],ii]));z[mask]=preds[u][alpha][ti,ii];params[str(u)]=(alpha,ti)
     key=utility(y[vi],z);name=mode+' '+kind
     if name not in best or key>best[name][0]:best[name]=(key,float(tau),params)
  policies={'Vanilla':np.zeros(len(g),int),'Detector + HA':np.where(flag,11,0),'Global Fixed (51 bank)':np.full(len(g),max(range(6),key=lambda j:utility(y[va],np.full(va.sum(),j))))}
  routing={name:flag for name in policies}
  for name,(key,tau,params) in best.items():
   fl=score>=tau;z=np.zeros(len(g),int)
   for u in ACTIONS:
    mask=fl==u;v=params[str(u)];z[mask]=v if name.endswith('Fixed') else preds[u][v[0]][v[1],mask];assert np.isin(z[mask],ACTIONS[u]).all()
   policies[name]=z;routing[name]=fl;sels.append(dict(heldout=h,method=name,threshold=tau,params=json.dumps(params),validation_net=key[0],validation_harm=-key[1]))
  joblib.dump(dict(experts=experts,selections=best,action_spaces=ACTIONS),out/f'{h}_policy.joblib')
  for role,mask in [('Validation',va),('OOD_Test',te)]:
   for name,z in policies.items():
    ii=np.flatnonzero(mask);after=outcomes[ii,z[ii]];before=outcomes[ii,0];bc=y[ii,0].astype(bool);ac=y[ii,z[ii]].astype(bool)
    rows.append(pd.DataFrame(dict(heldout=h,role=role,id=g.id.iloc[ii].to_numpy(),method=name,detector_U=routing[name][ii],frozen_U=flag[ii],gold_A=gold[ii],action_id=z[ii],before_outcome=before,after_outcome=after,before_correct=bc,after_correct=ac,repair=~bc&ac,harm=bc&~ac,absA=before=='AbsA',absA_answer=(before=='AbsA')&np.isin(after,['CorrectA','WrongA']),absA_correct=(before=='AbsA')&(after=='CorrectA'))))
  print('COMPLETE',h,flush=True)
 r=pd.concat(rows,ignore_index=True);r.to_csv(out/'Per_Item.csv',index=False);pd.DataFrame(sels).to_csv(out/'Selections.csv',index=False)
 for name,cols in [('Overall',['role','method']),('Fold',['role','heldout','method']),('Branch',['role','heldout','method','detector_U'])]:
  t=r.groupby(cols).agg(n=('id','size'),accuracy=('after_correct','mean'),repair=('repair','sum'),harm=('harm','sum'),absA=('absA','sum'),absA_answer=('absA_answer','sum'),absA_correct=('absA_correct','sum')).reset_index();t['net']=t.repair-t.harm;t['answer_induction']=t.absA_answer/t.absA.replace(0,np.nan);t['conditional_correctness']=t.absA_correct/t.absA_answer.replace(0,np.nan);t.to_csv(out/f'{name}.csv',index=False)
  if name=='Overall':print(t.to_string(index=False),flush=True)
 (out/'Manifest.json').write_text(json.dumps(dict(exploratory=True,generation=0,api_calls=0,adaptive_experts='trained on frozen routing, utility threshold changes routing only',bank='51',strengths=S,folds=2),indent=2))
 target=root.parent/'ProVAIL_56_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,f.name)
 print('SAVED',target,flush=True)
