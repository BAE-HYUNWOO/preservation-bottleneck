from pathlib import Path
import json, zipfile, hashlib, fcntl
import numpy as np, pandas as pd, h5py
from .gemma_initial_adaptive_predictors import train_models
R=Path('/root/autodl-tmp/preservation-bottleneck')
S={**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8)),**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}
def run():
 o=R/'results/gemma12b_stage14b';o.mkdir(parents=True,exist_ok=True)
 with (o/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(o)
def execute(o):
 g=R/'results/gemma12b_stage14a';j=R/'results/gemma12b_stage14a_judging/Judgments.csv';hpath=R/'data/activations/gemma12b_stage10/core.h5';mp=R/'data/splits98/LODO_Split_Manifest.csv'
 q=pd.read_csv(g/'Screening_Samples.csv');df=pd.read_csv(j,keep_default_na=False);m=pd.read_csv(mp);actions=json.loads((g/'Actions.json').read_text());c=pd.read_csv(g/'Selected_Candidates.csv');choices={f:t for f,t in c.groupby('heldout')}
 assert len(q)==1400 and len(df)==7000 and not q.duplicated(['heldout','id']).any() and not df.duplicated(['heldout','id','strength']).any()
 assert q.groupby(['heldout','role']).size().unstack().eq(pd.Series({'Train':200,'Validation':150})).all().all()
 assert len(q.merge(m[['heldout','id','role']],on=['heldout','id','role'],validate='one_to_one'))==1400
 assert df.correct.isin([True,False]).all()
 for f,aa in actions.items():
  assert len(aa)==6 and aa[0]==0 and len(set(aa))==6
  x=df[df.heldout==f];assert set(x.strength)==set(aa[1:]);assert set(x.id)==set(q[q.heldout==f].id);assert x.groupby('strength').size().eq(350).all()
  assert len(choices[f])==1 and x.layer.eq(choices[f].iloc[0].layer).all() and x.scope.eq(choices[f].iloc[0].scope).all()
 with h5py.File(hpath,'r') as h:
  assert h['hidden_states'].shape==(3600,48,8,3840) and h['hidden_states'].dtype==np.uint16 and h['done'][:].all()
  ids=h['id'].asstr()[:];assert len(set(ids))==3600
 reg=pd.DataFrame({'id':ids,'row':np.arange(len(ids)),'path':str(hpath)})
 assert set(q.id)<=set(ids)
 # Original 106 predictor sweep, preserving action order.
 train_models(R,o,None,reg,q,df,choices,actions,S)
 # Complementary selection restricted to existing action bank; expanded 114 grid is a separate generation stage.
 selected=[]
 for f,aa in actions.items():
  v=q[(q.heldout==f)&(q.role=='Validation')];x=df[(df.heldout==f)&(df.role=='Validation')];base=set(v[v.outcome.isin(['CorrectA','AbsU'])].id);hits={a:set(t[t.correct].id) for a,t in x.groupby('strength')};nets={a:len(t)-len(base) for a,t in hits.items()};peak=aa[1];covered=base|hits[peak];act=[0,peak]
  selected.append(dict(heldout=f,K=2,actions=json.dumps(act),added=peak,additional=len(hits[peak]-base),oracle_correct=len(covered)))
  for k in range(3,7):
   a=min(set(hits)-set(act),key=lambda a:(-len(hits[a]-covered),-nets[a],a));gain=len(hits[a]-covered);covered|=hits[a];act.append(a);selected.append(dict(heldout=f,K=k,actions=json.dumps(act),added=a,additional=gain,oracle_correct=len(covered)))
 pd.DataFrame(selected).to_csv(o/'Complementary_Selections.csv',index=False)
 (o/'Summary.json').write_text(json.dumps({'status':'PASS','predictor_configs':60,'complementary_configs':20,'complementary_grid':'existing 14A actions only','feature_dim':3840,'gpu_generation':0},indent=2))
 archive=R.parent/'Gemma12B_14B_Adaptive_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json'):z.write(p,p.name)
  for p in [Path(__file__),Path(__file__).with_name('gemma_initial_adaptive_predictors.py')]:z.write(p,'src/'+p.name)
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print('AUDIT',archive)
