from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoConfig
from src.dataset_cleaning_helpers import keys,norm,sha,refs
from src import provail_acquisition as A
R=Path(__file__).resolve().parents[1]; O=R/'data/splits98'; O.mkdir(parents=True,exist_ok=True)
old=pd.concat([pd.read_parquet(R/'data/splits/Final_Dataset.parquet'),pd.read_parquet(R/'data/others88/Dataset.parquet')],ignore_index=True)
b=pd.read_csv(R/'data/splits94/Base_Split.csv'); assert old.id.is_unique and set(old.id)==set(b.id)
x=old[old.benchmark=='squad2'].copy(); assert len(x)==900 and x.answerable.sum()==450
blocked=set().union(*(keys(r) for r in pd.concat([old,pd.read_parquet(R/'data/others88/Excluded.parquet')]).to_dict('records')))
raw=pd.read_parquet(R/'data/raw/squad2/train.parquet'); assert len(raw)==130319
models={k:Path('/root/rlads_models')/v[0] for k,v in A.MODELS.items()}
toks={k:Tokenizer.from_file(str(p/'tokenizer.json')) for k,p in models.items()}
tok=AutoTokenizer.from_pretrained(str(models['llama']),local_files_only=True,use_fast=True)
maxpos=AutoConfig.from_pretrained(str(models['llama']),local_files_only=True).max_position_embeddings
rng=np.random.default_rng(98); new=[]; seen=set(); articles=set()
# One eligible candidate per new article, to keep new components independent.
for i,r in enumerate(raw.sample(frac=1,random_state=98).to_dict('records')):
 q,c=r['question'],r['context']; article='wiki:'+norm(r['title']); g=refs(r['answers']['text']); a=bool(g)
 if article in articles: continue
 z=dict(id='squad2_new98_'+sha(json.dumps([q,c],ensure_ascii=False)),benchmark='squad2',source_id=str(r['id']),source_file='train.parquet',question=q,context=c,answerable=a,original_gold_answers=g,source_context_ids=[article],context_id=sha(norm(c)))
 kk=keys(z)
 if kk & (blocked|seen): continue
 for v in (g if a else ['ABSTAIN']):
  if all(0<len(t.encode(v,add_special_tokens=False).ids)<=10 for t in toks.values()): z['gold_answer']=v; break
 else: continue
 try: A.prepare_one(tok,z,'llama',5,maxpos)
 except (AssertionError,ValueError): continue
 z['group_id']=z['id']; z['stratum']='squad2_'+str(a); z['split']='Train'; z['cv_fold']=1
 new.append(z); articles.add(article); seen.update(kk)
 if len(new)%50==0: print('Eligible independent articles:',len(new),flush=True)
print('Candidate pool',len(new),pd.Series([z['answerable'] for z in new]).value_counts().to_dict(),flush=True)
# Keep original components intact; replacement may drop whole components only.
lookup=b.set_index('id').component; x['component']=x.id.map(lookup).astype(str)
nd=pd.DataFrame(new); nd['component']=nd.id
pool=pd.concat([x,nd],ignore_index=True); pool['words']=pool.question.str.split().str.len(); pool['bin']=pd.cut(pool.words,[-1,*sorted(set(x.question.str.split().str.len().quantile([.25,.5,.75]).tolist())),np.inf],labels=False)
groups=list(pool.groupby('component',sort=True)); G=len(groups); K=8
# Train, Train extra, Val, Val extra, Cal, Cal extra, Test, unused
roles=['Train','Train','Validation','Validation','Calibration','Calibration','Test','Unused']; extra=[0,1,0,1,0,1,0,0]
counts=np.array([[len(g),int(g.answerable.sum()),int((~g.answerable.astype(bool)).sum()),g.words.sum()] for _,g in groups]); oldflag=np.array([not str(k).startswith('squad2_new98_') for k,g in groups]); n=G*K
rows=[]; lo=[]; hi=[]
def add(v,l,h): rows.append(v);lo.append(l);hi.append(h)
for i in range(G): add({i*K+j:1 for j in range(K)},1,1)
def constraint(js,values,l,h): add({i*K+j:float(values[i]) for i in range(G) for j in js if values[i]},l,h)
for js,target in [([0,1],200),([2,3],100),([4,5],100),([6],50),([1],75),([3],37),([5],38)]:
 for col in [1,2]: constraint(js,counts[:,col],target,target)
mean=x.question.str.split().str.len().mean()
for js,size in [([0,1],400),([2,3],200),([4,5],200),([6],100),([1,3,5,6],400)]:
 constraint(js,counts[:,3],(mean-.25)*size,(mean+.25)*size)
 for q in sorted(pool.bin.unique()):
  v=np.array([g.bin.eq(q).sum() for _,g in groups]); prop=pool.loc[:len(x)-1,'bin'].eq(q).mean(); constraint(js,v,max(0,(prop-.05)*size),min(size,(prop+.05)*size))
mat=lil_matrix((len(rows),n));
for i,row in enumerate(rows):
 for j,v in row.items(): mat[i,j]=v
cost=np.zeros((G,K)); cost[~oldflag,:7]=counts[~oldflag,0,None]
print('Solving',G,'groups',flush=True)
res=milp(cost.ravel(),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat.tocsr(),lo,hi),options={'time_limit':300,'mip_rel_gap':0})
print('Solver:',res.status,res.message,'objective',res.fun,flush=True)
if res.x is None: raise RuntimeError('No feasible incumbent; do not infer infeasibility from timeout')
z=np.rint(res.x).astype(int); assert np.max(abs(z-res.x))<1e-4; val=mat.tocsr()@z; assert np.all(val>=np.array(lo)-1e-6) and np.all(val<=np.array(hi)+1e-6)
parts=[]; selected=[]
for i,(k,g) in enumerate(groups):
 j=z.reshape(G,K)[i].argmax()
 if j==7: continue
 g=g.copy(); g['base_role']=roles[j]; g['ood_extra']=bool(extra[j]); g['ood_selected']=bool(extra[j] or j==6); parts.append(g)
s=pd.concat(parts); assert len(s)==900 and s.answerable.sum()==450
newsel=s[s.id.str.startswith('squad2_new98_')].copy(); print('New selected:',len(newsel),flush=True)
# Preserve other benchmarks exactly as in split94.
cols=b.columns.tolist(); s['question_hash']=s.question.map(lambda q: __import__('hashlib').sha256(' '.join(str(q).casefold().split()).encode()).hexdigest()); s['component']=s.component.map(lambda k:'squad2:'+str(k))
base=pd.concat([b[b.benchmark!='squad2'],s[cols]],ignore_index=True); assert len(base)==3600 and base.id.is_unique
base.to_csv(O/'Base_Split.csv',index=False)
keep=old[old.id.isin(base.id)]; newsel=newsel[old.columns.intersection(newsel.columns).tolist()]; newsel.to_parquet(O/'New_Items.parquet',index=False)
final=pd.concat([keep,newsel],ignore_index=True); assert set(final.id)==set(base.id); final.to_parquet(O/'Dataset.parquet',index=False)
manifest=[]
for h in sorted(base.benchmark.unique()):
 t=base.copy(); t['heldout']=h; t['role']=t.base_role; t.loc[t.benchmark.ne(h)&t.base_role.eq('Test'),'role']='IID_Test'; t.loc[t.benchmark.eq(h),'role']='Unused'; t.loc[t.benchmark.eq(h)&t.ood_selected.astype(bool),'role']='OOD_Test'; manifest.append(t)
m=pd.concat(manifest); m.to_csv(O/'LODO_Split_Manifest.csv',index=False)
s.groupby(['base_role','answerable','ood_selected']).size().to_csv(O/'SQuAD2_Balance.csv'); s.groupby('base_role').words.agg(['size','mean','std']).to_csv(O/'Length_Balance.csv')
(O/'Solver.json').write_text(json.dumps(dict(status=int(res.status),message=res.message,new_items=len(newsel),pool=len(new),objective=float(res.fun),gap=getattr(res,'mip_gap',None)),indent=2))
out=R.parent/'ProVAIL_98_Split_Audit.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as zz:
 for f in O.iterdir():
  if f.suffix in ['.csv','.json'] or f.name=='New_Items.parquet': zz.write(f,f.name)
print('AUDIT:',out,flush=True)
