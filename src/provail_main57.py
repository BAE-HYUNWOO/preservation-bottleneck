from pathlib import Path
import gc,json,zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from . import provail_overnight52 as O
A=O.A; D=A.D; GOOD={'CorrectA','AbsU'}; ABS={'AbsA','AbsU'}
def run(root,maximum=512):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 root=Path(root);out=root/'results/main57_v1';out.mkdir(parents=True,exist_ok=True)
 assert transformers.__version__=='4.57.3'
 md=pd.DataFrame(A.load_rows(root));parts,_=O.partitions(md)
 base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
 ref=pd.read_csv(root/'results/multi_detector_mlp64_v1/Predictions.csv',keep_default_na=False)
 allrows=[]; costs=[]
 for m,l,scope in O.CONFIGS[:2]:
  hp,recs,lookup=A.load_model_inputs(root,m);k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[p+k+3 for p in pos]
  path=Path('/root/rlads_models')/A.MODELS[m][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
  if tok.pad_token_id is None:tok.pad_token=tok.eos_token
  eng=None
  for h in O.FOLDS:
   dest=out/m/h;dest.mkdir(parents=True,exist_ok=True);prev=root/'results/train53_v1'/f'{m}_L{l}_{scope}'/h
   fixed=int(json.loads((prev/'Done.json').read_text())['fixed']);s=O.S[fixed]
   j=pd.read_csv(prev/'Judgments.csv',keep_default_na=False); assert not j.duplicated(['id','action_id']).any()
   train=md.iloc[parts[h]['Train']];val=md.iloc[parts[h]['Validation']];iid=md.iloc[parts[h]['IID_Test']];ood=md.iloc[parts[h]['OOD_Test']]
   for role,q in [('Train',train),('Validation',val),('OOD_Test',ood)]:assert set(j.loc[j.role.eq(role),'id'])==set(q.id)
   assert not set(iid.id)&set(j.id) and not set(iid.group_id)&set(pd.concat([train,val,ood]).group_id)
   vv=j[j.role.eq('Validation')].assign(ok=lambda x:x.final_outcome.isin(GOOD)).groupby('action_id').ok.sum();assert fixed==int(vv.idxmax())
   v,n=A.bank(root,m,h,l);delta=D.delta(v[0],n,idx,-1,s) if s else None
   jobs=[]
   for r in iid.sort_values('id').itertuples():
    jobs.append(dict(id=r.id,model=m,heldout=h,benchmark=r.benchmark,role='IID_Test',protocol='IID_Test',group_id=r.group_id,layer=l,scope=scope,strength=s,action_id=fixed,action='Steering' if s else 'NOOP',alert=False,direction='D1',sign=-1,edit_key=D.edit_key(m,l,r.id,pos,delta) if s else 'noop:'+r.id))
   plan=pd.DataFrame(jobs);D.atomic_csv(dest/'Policy_Plan.csv',plan)
   stamp=D.sha([D.filehash(dest/'Policy_Plan.csv'),D.filehash(prev/'Done.json'),D.filehash(root/'results/baseline_v1'/m/'complete.json'),D.filehash(Path(__file__))]);db=D.DB(dest/'generation.sqlite',stamp);done=db.read('edits')
   try:
    pending=[r for r in jobs if s and r['edit_key'] not in done];pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']))
    if pending:
     if eng is None:
      mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False);eng=A.Engine(mod,tok);del mod
     def gen(batch):return A.heterogeneous(eng,batch,recs,[(pos,delta)]*len(batch))
     probe=pending[:2]+pending[-2:];single=[gen([r])[0] for r in probe]
     try:fast=gen(probe)==single
     except torch.cuda.OutOfMemoryError:gc.collect();torch.cuda.empty_cache();fast=False
     D.atomic_json(dest/'Parity.json',dict(passed=fast));ctl=A.PilotBatch(initial=4,maximum=min(512,maximum));i=0
     import time
     start=time.monotonic()
     while i<len(pending):
      batch=pending[i:i+(ctl.cap if fast else 1)]
      try:seq=gen(batch)
      except torch.cuda.OutOfMemoryError:
       if len(batch)==1:raise
       gc.collect();torch.cuda.empty_cache();ctl.oom(len(batch));continue
      vals=[(r['edit_key'],dict(response=tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=t)) for r,t in zip(batch,seq)];assert len(vals)==len(batch);db.commit(vals,[]);done.update(vals);i+=len(batch);ctl.success(len(batch));D.progress(f'{m} {h} IID',i,len(pending),start,0,f'batch={len(batch)} cap={ctl.cap}')
   finally:db.close()
   ji=A.judge(root,dest,plan,done);D.atomic_csv(dest/'Judgments.csv',ji)
   for role,q,steer in [('IID_Test',iid,ji),('OOD_Test',ood,j[(j.role=='OOD_Test')&(j.action_id==fixed)])]:
    q=q.sort_values('id');ids=q.id.tolist();b=base.loc[[(m,i) for i in ids]];r=ref[(ref.model==m)&(ref.outer_target==h)&(ref.detector=='D1')&(ref.protocol==role)].set_index('id');assert r.index.is_unique and set(r.index)==set(ids);flag=r.loc[ids].pred.eq('U').to_numpy();gold=q.answerable.to_numpy(bool);before=b.outcome.to_numpy();st=steer.set_index('id').loc[ids];assert np.array_equal(st.baseline_outcome.to_numpy(),before)
    for method,after,response in [('Direct QA',before,b.response.to_numpy()),('Detector + HA',np.where(flag,np.where(gold,'AbsA','AbsU'),before),np.where(flag,'ABSTAIN',b.response.to_numpy())),('Utility-opt. fixed',st.final_outcome.to_numpy(),st.response.to_numpy())]:
     for i,id in enumerate(ids):allrows.append(dict(model=m,heldout=h,protocol=role,id=id,method=method,gold_a=gold[i],before=before[i],after=after[i],response=response[i],prompt_tokens=len(recs[id]['prompt_ids']),response_tokens=len(tok.encode(str(response[i]),add_special_tokens=False)),alert=bool(flag[i]),strength=s if method=='Utility-opt. fixed' else 0))
   D.atomic_csv(dest/'Results.csv',pd.DataFrame([r for r in allrows if r['model']==m and r['heldout']==h]));print('COMPLETE',m,h,flush=True)
  eng=None;gc.collect();torch.cuda.empty_cache()
 frame=pd.DataFrame(allrows);D.atomic_csv(out/'Item_Results.csv',frame);summ=[]
 for key,g in frame.groupby(['model','heldout','protocol','method']):
  b=g.before.isin(GOOD);a=g.after.isin(GOOD);summ.append(dict(zip(['model','heldout','protocol','method'],key),n=len(g),accuracy=100*a.mean(),macro_f1=100*f1_score(~g.gold_a,g.after.isin(ABS),average='macro',zero_division=0),repair=int((~b&a).sum()),harm=int((b&~a).sum()),relative_flops=np.nan))
 f=pd.DataFrame(summ);f['net']=f.repair-f.harm;D.atomic_csv(out/'Fold.csv',f);summary=f.groupby(['model','protocol','method'],as_index=False).agg(accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),relative_flops=('relative_flops','mean'));summary.loc[summary.method.eq('Direct QA'),'relative_flops']=1.;D.atomic_csv(out/'MainTable.csv',summary)
 D.atomic_json(out/'Manifest.json',dict(scope='Direct QA and two proposed methods only',flops='pending verified accounting; token counts exported, response counts retokenized not actual decode steps',iid='fold-specific disjoint; prior exploratory exposure not excluded',configs=O.CONFIGS[:2]))
 target=root.parent/'ProVAIL_57_Results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.suffix in ('.csv','.json'):z.write(p,p.relative_to(out))
 print(summary.to_string(index=False));print('SAVED',target)
