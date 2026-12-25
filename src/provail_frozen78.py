from pathlib import Path
import gc,json,time,traceback,sqlite3,zipfile,fcntl
import numpy as np
import pandas as pd
import h5py,joblib
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from . import provail_training62 as P
from . import provail_detector71 as G
from . import provail_llama_repair_screening as J
A=P.A;D=P.D;S=np.array(P.S);GOOD={'CorrectA','AbsU'}
FOLDS=('squad2','repliqa','nq','musique')
METHODS={'68 raw':'Conditional Logistic','Multiclass transformed':'Conditional Multiclass Transformed','Fixed':'Fixed','Direct QA':'Direct QA','Detector + HA':'Detector + HA'}

def run(root,maximum=512):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 root=Path(root);out=root/'results/frozen78_v1';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert transformers.__version__=='4.57.3'
  execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM)

def execute(root,out,maximum,torch,AutoTokenizer,AutoModelForCausalLM):
 md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
 ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 errors=[];status={};results=[];cache={};conflicts=set()
 def error(stage,m,h,e):
  errors.append(dict(stage=stage,model=m,heldout=h,error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('ERROR',stage,m,h,repr(e),flush=True)
 def add(k,v):
  if not isinstance(v,str) or str(k).startswith('noop:'):return
  if k in cache and cache[k]!=v:conflicts.add(k)
  else:cache[k]=v
 # Exact edit keys include model, layer, position and delta bytes. Conflicts are regenerated.
 for p in (root/'results').rglob('*.csv'):
  if out in p.parents or p.name not in ('Acquisition.csv','Judgments.csv','Labels.csv','Test_Results.csv','Action_Bank.csv'):continue
  try:
   cols=pd.read_csv(p,nrows=0).columns
   if {'edit_key','response'}<=set(cols):
    for r in pd.read_csv(p,usecols=['edit_key','response'],keep_default_na=False).itertuples():add(r.edit_key,r.response)
  except Exception as e:error('cache','all',str(p),e)
 for k in conflicts:cache.pop(k,None)
 print('CACHE',len(cache),'conflicts',len(conflicts),flush=True)
 def publish():
  f=pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=['model','heldout','protocol','method','before','after']);D.atomic_csv(out/'Item_Results.csv',f);rows=[]
  for key,g in f.groupby(['model','heldout','protocol','method']):
   b=g.before.isin(GOOD);a=g.after.isin(GOOD);expected=300 if key[2]=='IID_Test' else 500
   rows.append(dict(zip(['model','heldout','protocol','method'],key),n=len(g),expected=expected,complete=len(g)==expected,accuracy=100*a.mean() if len(g)==expected else None,macro_f1=100*f1_score(g.gold_a.astype(bool),~g.after.isin(['AbsA','AbsU']),average='macro',labels=[False,True],zero_division=0) if len(g)==expected else None,repair=int((~b&a).sum()),harm=int((b&~a).sum()),net=int(a.sum()-b.sum())))
  D.atomic_csv(out/'Summary.csv',pd.DataFrame(rows));D.atomic_json(out/'Status.json',status)
  target=root.parent/'ProVAIL_78_Results.zip';tmp=target.with_suffix('.tmp')
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for p in out.rglob('*'):
    if p.suffix in ('.csv','.json','.joblib'):z.write(p,p.relative_to(out))
  tmp.replace(target)
 for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
  eng=None;mod=None
  try:
   hp,recs,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[p+k+3 for p in pos]
   def hidden(ids):
    ix,inv=np.unique([lookup[i] for i in ids],return_inverse=True)
    with h5py.File(hp,'r') as f:return np.asarray(f['hidden_states'][ix,l],np.float32)[inv][:,idx].mean(1)
   tok=AutoTokenizer.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,use_fast=True)
   if tok.pad_token_id is None:tok.pad_token=tok.eos_token
   mod=AutoModelForCausalLM.from_pretrained(Path('/root/rlads_models')/A.MODELS[m][0],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok)
   for h in FOLDS:
    dest=out/m/h;dest.mkdir(parents=True,exist_ok=True);tag=m+'/'+h
    try:
     v,n=A.bank(root,m,h,l);ds={s:D.delta(v[0],n,idx,-1,s) for s in S if s};assert all(np.isfinite(d).all() for d in ds.values())
     def plan(q,actions):
      rows=[]
      for r,js in zip(q.itertuples(),actions):
       for j in js:
        s=S[j];key=D.edit_key(m,l,r.id,pos,ds[s]) if s else 'noop:'+r.id
        rows.append(dict(id=r.id,model=m,heldout=h,benchmark=r.benchmark,role=r.role,protocol=r.role,group_id=r.group_id,layer=l,scope=scope,strength=s,action_id=int(j),action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=key))
      return pd.DataFrame(rows)
     def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,ds[r['strength']]) for r in batch])
     def acquire(p,d,smoke=False):
      d.mkdir(exist_ok=True);D.atomic_csv(d/'Policy_Plan.csv',p);db=D.DB(d/'generation.sqlite',D.sha([D.filehash(d/'Policy_Plan.csv'),D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
      try:
       done=db.read('edits');unique=p[p.action.eq('Steering')].drop_duplicates('edit_key');reuse=[(r.edit_key,dict(response=cache[r.edit_key])) for r in unique.itertuples() if not smoke and r.edit_key in cache and r.edit_key not in done];db.commit(reuse,[]);done.update(reuse)
       pending=unique[~unique.edit_key.isin(done)].to_dict('records');pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']));fast=True
       if pending:
        probe=pending[:2]+pending[-2:];single=[gen([r])[0] for r in probe]
        try:fast=gen(probe)==single
        except Exception:fast=False;gc.collect();torch.cuda.empty_cache()
       D.atomic_json(d/'Parity.json',dict(passed=fast,pending=len(pending),reused=len(reuse)))
       cap=4;last=1;oom=False;streak=0;i=0;start=time.monotonic()
       while i<len(pending):
        batch=pending[i:i+(cap if fast else 1)]
        try:
         seq=gen(batch);assert len(seq)==len(batch)
         vals=[(r['edit_key'],dict(response=tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False))) for r,t in zip(batch,seq)];db.commit(vals,[]);done.update(vals);i+=len(batch);last=len(batch);streak+=1
         if streak>=4:cap=min(maximum,cap+2 if oom else cap*2);streak=0
        except Exception as e:
         gc.collect();torch.cuda.empty_cache()
         if len(batch)>1:cap=max(1,min(last,len(batch)-1) if not oom else len(batch)-2);oom=True;streak=0;continue
         error('generation',m,h,e);i+=1
        D.progress(tag,i,len(pending),start,0,f'batch={len(batch)} cap={cap}')
       valid=p[(p.action!='Steering')|p.edit_key.isin(done)].copy();D.atomic_csv(d/'Pending_Generation.csv',p[~p.index.isin(valid.index)])
       return valid,done
      finally:db.close()
     def judged(p,d,smoke=False):
      valid,done=acquire(p,d,smoke);j=judge_partial(root,d,valid,done)
      if len(j)<len(valid):j=judge_partial(root,d,valid,done)
      D.atomic_csv(d/'Judgments.csv',j);return j
     q=pd.concat([md.iloc[parts[h][r]].assign(role=r) for r in ('Train','Validation')]).sort_values('id');assert len(q)==1200 and q.id.is_unique
     source=(root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv' if m=='llama' and h in FOLDS[:2] else root/'results/final73_v1'/m/h/'train/Judgments.csv')
     j=pd.read_csv(source,keep_default_na=False);assert len(j)==len(q)*len(S)
     assert not j.duplicated(['id','action_id']).any()
     assert set(j.id)==set(q.id)
     assert np.allclose(j.strength.to_numpy(),S[j.action_id.to_numpy(int)])
     assert set(j.final_outcome)<=set(G.LABELS)
     from . import provail_validation77 as V
     frozen=joblib.load(root/'results/validation77_v1'/m/h/'Frozen_Candidates.joblib')
     assert set(frozen['train_ids'])==set(q[q.role.eq('Train')].id)
     assert set(frozen['valid_ids'])==set(q[q.role.eq('Validation')].id)
     j=j.sort_values(['id','action_id']);assert np.array_equal(j.id.to_numpy(),np.repeat(q.id.to_numpy(),len(S)))
     y=j.final_outcome.isin(GOOD).to_numpy().reshape(len(q),len(S)).astype(int)
     va=q.role.eq('Validation').to_numpy();yv=y[va];fixed=int(yv.sum(0).argmax())
     V.GRIDS={int(k):list(v) for k,v in frozen['grids'].items()}
     assert V.GRIDS[2]==[0,int(yv[:,1:].sum(0).argmax())+1]
     selection=[];policies=[];alltest=[];assign=[]
     for method,criterion,weight in [('Binary','Balanced',2.5),('Multiclass','WeightedNet',1.5)]:
      matches=[r for r in frozen['selected'] if r['method']==method and r['criterion']==criterion and r['weight']==weight and r['penalty']==0]
      assert len(matches)==1; r=matches[0];bundle=frozen['models'][(r['dim'],r['C'])];params=json.loads(r['params']);grid=int(r['grid'])
      z=V.choose(predict_parts(bundle,hidden(q.id[va])),method,grid,params)
      st=V.stats(yv,z,q.benchmark.to_numpy()[va])[0]
      assert all(st[k]==r[k] for k in ('n','repair','harm','net')), (m,h,method,st,r)
      assert np.array_equal(np.bincount(z,minlength=len(S)),json.loads(r['strength_counts']))
      policies.append((method,grid,params,bundle));selection.append(dict(**r,allowed_strengths=S[V.GRIDS[grid]].tolist()))
     (dest/'Selection.json').write_text(json.dumps(dict(fixed_strength=float(S[fixed]),policies=selection),default=lambda x:x.item() if isinstance(x,np.generic) else str(x),indent=2))
     print(tag,'FROZEN VALIDATION REPLAY PASS',flush=True)
     for role in ('IID_Test','OOD_Test'):
      t=md.iloc[parts[h][role]].sort_values('id').assign(role=role);assert not set(t.id)&set(q.id) and not set(t.group_id)&set(q.group_id)
      xx=hidden(t.id);choices={'Fixed':np.full(len(t),fixed)}
      for method,grid,params,bundle in policies:choices['Adaptive '+method]=V.choose(predict_parts(bundle,xx),method,grid,params)
      for name,zz in choices.items():
       pp=plan(t,[[int(a)] for a in zz]);alltest.append(pp);assign.append(pp.assign(method=name))
     pp=pd.concat(alltest).drop_duplicates('edit_key');jj=judged(pp,dest/'test').set_index('edit_key');rows=[]
     for a in pd.concat(assign).itertuples():
      if a.edit_key not in jj.index:continue
      r=jj.loc[a.edit_key];rows.append(dict(model=m,heldout=h,protocol=a.role,id=a.id,method=a.method,gold_a=r.gold_a,before=r.baseline_outcome,after=r.final_outcome,response=r.response,strength=a.strength))
     for role in ('IID_Test','OOD_Test'):
      t=md.iloc[parts[h][role]].sort_values('id');f=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert f.index.is_unique and set(f.index)==set(t.id)
      for r in t.itertuples():
       b=base.loc[(m,r.id)];flag=f.loc[r.id].pred=='U'
       for method in ('Direct QA','Detector + HA'):
        abstain=flag and method=='Detector + HA';rows.append(dict(model=m,heldout=h,protocol=role,id=r.id,method=method,gold_a=r.answerable,before=b.outcome,after=('AbsA' if r.answerable else 'AbsU') if abstain else b.outcome,response='ABSTAIN' if abstain else b.response,strength=0.))
     frame=pd.DataFrame(rows);D.atomic_csv(dest/'Results.csv',frame);results.append(frame);assert not frame.duplicated(['protocol','method','id']).any();status[tag]='complete' if len(frame)==4000 else 'partial'
    except Exception as e:error('fold',m,h,e);status[tag]='failed';gc.collect();torch.cuda.empty_cache()
    publish()
  except Exception as e:error('model',m,'all',e)
  finally:eng=None;mod=None;gc.collect();torch.cuda.empty_cache()
 publish()

def fit_policy(x,y,labels,tr,g):
 # Fixed recipe for new folds; only source training OOF and validation used.
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
 def train(xx,yy,ll):
  sc=StandardScaler().fit(xx);z=sc.transform(xx);pc=PCA(n_components=32,svd_solver='randomized',random_state=66).fit(z);z=pc.transform(z);w=yy[:,0]==0
  gate=G.fit(z,w.astype(int),.01);multi=[G.fit(z,(ll==v).astype(int),.01) for v in G.LABELS]
  experts=[(0.,0.)]+[(G.fit(z[w],yy[w,j],.01),G.fit(z[~w],1-yy[~w,j],.01)) for j in range(1,len(S))]
  return dict(sc=sc,pc=pc,gate=gate,multi=multi,experts=experts)
 xt=x[tr];yt=y[tr];ll=labels[tr];r=np.zeros_like(yt,float);h=r.copy();p=np.zeros(len(yt));pm=p.copy()
 for group in sorted(set(g)):
  mask=g==group;b=train(xt[~mask],yt[~mask],ll[~mask]);r[mask],h[mask],p[mask],pm[mask]=predict_parts(b,xt[mask])
 best=None
 for beta in (1.,1.25,1.5,2.,3.):
  for gamma in (0.,.05,.1,.2):
   for t in (0.,.025,.05,.1):
    for cap in (.45,.6,.75):
     z=choose(r,h,p,beta,gamma,t,cap);d=yt[np.arange(len(z)),z]-yt[:,0];key=(min(d[g==a].mean() for a in set(g)),d.sum(),-(d<0).sum(),-(z!=0).sum())
     if best is None or key>best[0]:best=(key,(beta,gamma,t,cap))
 params=best[1];best=None
 for a in (.5,.75,1.,1.5,2.):
  for bias in (-1.,-.5,0.,.5,1.,1.5,2.):
   z=choose(r,h,transform(pm,a,bias),*params);d=yt[np.arange(len(z)),z]-yt[:,0];rates=np.array([d[g==v].mean() for v in set(g)]);key=(rates.mean()-.5*rates.std(),d.sum(),-(d<0).sum())
   if best is None or key>best[0]:best=(key,(a,bias))
 b=train(xt,yt,ll);b.update(params=params,ab=best[1],fixed=int(y[~tr].sum(0).argmax()),selection=dict(C=.01,PCA=32,params=list(params),ab=list(best[1]),fixed=int(y[~tr].sum(0).argmax()),recipe='fixed feature and classifier settings; source OOF utility selection'))
 return b

def predict_parts(b,x):
 z=b['pc'].transform(b['sc'].transform(x));r=np.column_stack([G.prob(u,z) for u,v in b['experts']]);h=np.column_stack([G.prob(v,z) for u,v in b['experts']]);p=G.prob(b['gate'],z);pp=np.column_stack([G.prob(v,z) for v in b['multi']]);return r,h,p,pp[:,2:].sum(1)/np.maximum(pp.sum(1),1e-12)
def transform(p,a,b):return expit(a*logit(np.clip(p,1e-6,1-1e-6))+b)
ALLOWED=np.arange(len(S))
def choose(r,h,p,beta,gamma,t,cap):
 u=p[:,None]*r-beta*(1-p[:,None])*h-gamma*S;u[:,0]=0;u[:,(S>cap)|~np.isin(np.arange(len(S)),ALLOWED)]=-np.inf;j=u.argmax(1);return np.where(u[np.arange(len(j)),j]>t,j,0)
def apply_policy(b,x):
 r,h,p,pm=predict_parts(b,x);return {'Fixed':np.full(len(x),b['fixed']),'Conditional Logistic':choose(r,h,p,*b['params']),'Conditional Multiclass Transformed':choose(r,h,transform(pm,*b['ab']),*b['params'])}

from pathlib import Path
import gc,json,time,sqlite3,zipfile,fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib,h5py
from sklearn.metrics import f1_score
from . import provail_pilot_design as D
from .provail_common import load_rows,digest,outcome,JUDGE
from .provail_judging import JUDGE_VERSION,SYSTEM,judge_payload,request_judge,get_key,parse_verdict
from .provail_pilot_judging import positive_exact
from .provail_shared18_pregen_val_acquisition import load_model_inputs,bank,edit,heterogeneous
from .provail_shared18_mll_training import MODELS
from .provail_scope_core import scopes
from .provail_pilot_acquisition import PilotBatch
from .provail_pilot_gpu import Engine
from .provail_acquisition import logical_flops

def judge_partial(root,out,plan,gen):
    rows={r['id']:r for r in load_rows(root)}; base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False); base=base.set_index(['model','id']); db=D.DB(out/'judge.sqlite',D.sha([JUDGE,JUDGE_VERSION,SYSTEM,D.filehash(out/'Policy_Plan.csv')])); saved=db.read('edits'); legacy={}
    for p in (root/'results').rglob('judge.sqlite'):
        if p==out/'judge.sqlite':continue
        try:
            with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as c:legacy.update({k:json.loads(v) for k,v in c.execute('SELECT key,result FROM edits')})
        except sqlite3.Error:continue
    bp=root/'results/baseline_v1/judging/judge_cache.sqlite'
    if bp.exists():
        with sqlite3.connect(bp.resolve().as_uri()+'?mode=ro',uri=True) as c:legacy.update({k:json.loads(v) for k,v in c.execute('SELECT key,result FROM cache')})
    mapping={}; pending={}
    try:
        for r in plan[plan.action.eq('Steering')].drop_duplicates('edit_key').itertuples():
            row=rows[r.id]; response=gen[r.edit_key]['response']; payload=judge_payload(row,response); k=digest([JUDGE_VERSION,JUDGE,SYSTEM,payload]); v=positive_exact(row,response); k='exact:'+k if v else k; mapping[r.edit_key]=k
            if k in saved:continue
            known={'verdict':v,'reason':'Positive exact'} if v else legacy.get(k)
            if known is not None:
                try:val=parse_verdict(json.dumps(known),row['answerable']);db.commit([(k,val)],[]);saved[k]=val
                except Exception:pending[k]=(payload,row['answerable'])
            else:pending[k]=(payload,row['answerable'])
        print('NEW API REQUESTS',len(pending),flush=True); errors=[]
        if pending:
            api=get_key(root); start=time.monotonic()
            with ThreadPoolExecutor(max_workers=32) as pool:
                futures={pool.submit(request_judge,api,v[0]):k for k,v in pending.items()}
                for i,f in enumerate(as_completed(futures),1):
                    k=futures[f]
                    try:
                        val=parse_verdict(json.dumps(f.result()),pending[k][1]);db.commit([(k,val)],[]);saved[k]=val
                    except Exception as e:errors.append(dict(key=k,error=str(e)[:300]))
                    if i%20==0 or i==len(pending):D.progress('JUDGE',i,len(pending),start)
        D.atomic_csv(out/'Judge_Errors.csv',pd.DataFrame(errors,columns=['key','error']));print('PENDING JUDGE',len(errors),flush=True)
        result=[]
        for r in plan.to_dict('records'):
            if r['action']=='Steering' and mapping[r['edit_key']] not in saved:continue
            row=rows[r['id']]; a=bool(row['answerable']); b=base.loc[(r['model'],r['id'])]; before=b.outcome; ha=('AbsA' if a else 'AbsU') if r['alert'] else before; final=outcome(a,saved[mapping[r['edit_key']]]['verdict']) if r['action']=='Steering' else ha
            result.append(dict(**r,gold_a=a,baseline_outcome=before,ha_outcome=ha,final_outcome=final,baseline_response=b.response,response=gen[r['edit_key']]['response'] if r['action']=='Steering' else 'ABSTAIN' if r['action']=='HA' else b.response))
        return pd.DataFrame(result,columns=list(plan.columns)+["gold_a","baseline_outcome","ha_outcome","final_outcome","baseline_response","response"])
    finally:db.close()

