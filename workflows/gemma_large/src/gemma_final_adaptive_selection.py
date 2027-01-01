from pathlib import Path
import json, zipfile, hashlib, fcntl
import numpy as np, pandas as pd, h5py
from .gemma_final_adaptive_predictors import train_models
R=Path('/root/autodl-tmp/preservation-bottleneck')
S={**{f'T{k}':list(range(8-k,8)) for k in range(1,5)},'T':list(range(3,8)),**{f'Q{k}+T':list(range(3-k,8)) for k in range(1,4)},**{f'Q{k}':list(range(3-k,3)) for k in range(1,4)}}
def run():
 o=R/'results/gemma12b_stage14d_adaptive';o.mkdir(parents=True,exist_ok=True)
 with (o/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(o)
def execute(o):
 g=R/'results/gemma12b_stage14a'; hpath=R/'data/activations/gemma12b_stage10/core.h5'
 q=pd.read_csv(g/'Screening_Samples.csv'); c=pd.read_csv(g/'Selected_Candidates.csv'); choices={f:t for f,t in c.groupby('heldout')}
 actions={'squad2': [0, 0.23, 0.4, 0.27, 0.26, 0.29], 'repliqa': [0, 0.34, 0.25, 0.43, 0.2, 0.55], 'nq': [0, 0.33, 0.16, 0.55, 0.6, 0.17], 'musique': [0, 0.56, 0.25, 0.2, 0.45, 0.57]}
 tr=pd.read_csv(R/'results/gemma12b_stage14d_judging/Judgments.csv',keep_default_na=False)
 va=pd.read_csv(R/'results/gemma12b_stage14c_judging/Judgments.csv',keep_default_na=False)
 df=pd.concat([tr,va],ignore_index=True); df=df[df.apply(lambda r:r.strength in actions[r.heldout][1:],axis=1)].copy()
 assert len(df)==7000 and not df.duplicated(['heldout','id','strength']).any()
 assert df.correct.isin([True,False]).all()
 m=pd.read_csv(R/'data/splits98/LODO_Split_Manifest.csv')
 assert len(q.merge(m[['heldout','id','role']],on=['heldout','id','role'],validate='one_to_one'))==1400
 for f,aa in actions.items():
  x=df[df.heldout==f]; assert set(x.strength)==set(aa[1:]); assert x.groupby(['strength','role']).size().unstack().eq(pd.Series({'Train':200,'Validation':150})).all().all()
  assert set(x.id)==set(q[q.heldout==f].id)
  assert x.layer.eq(choices[f].iloc[0].layer).all() and x.scope.eq(choices[f].iloc[0].scope).all()
 with h5py.File(hpath,'r') as h:
  assert h['hidden_states'].shape==(3600,48,8,3840) and h['hidden_states'].dtype==np.uint16 and h['done'][:].all()
  ids=h['id'].asstr()[:];assert len(set(ids))==3600
 reg=pd.DataFrame({'id':ids,'row':np.arange(len(ids)),'path':str(hpath)})
 assert set(q.id)<=set(ids)
 (o/'Actions.json').write_text(json.dumps(actions,indent=2))
 train_models(R,o,None,reg,q,df,choices,actions,S)
 (o/'Summary.json').write_text(json.dumps(dict(status='PASS',predictor_configs=60,feature_dim=3840),indent=2))
 with zipfile.ZipFile(R.parent/'Gemma12B_14D_Adaptive_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in o.iterdir():
   if p.suffix in ('.csv','.json'):z.write(p,p.name)
 print('AUDIT',R.parent/'Gemma12B_14D_Adaptive_Audit.zip')
