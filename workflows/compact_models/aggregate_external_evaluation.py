from pathlib import Path
import pandas as pd, numpy as np, zipfile, json
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
R=Path.cwd(); S=R/'results/extensions'; O=S/'final400'; T=R.parent/'trash/extension_results_excluded_400'; O.mkdir(parents=True,exist_ok=True); T.mkdir(parents=True,exist_ok=True)
ids=set(pd.read_csv(R/'data/extensions/final400/Selected_IDs.csv').id); assert len(ids)==800
paths=['baseline13/llama/baseline_review.csv','baseline13/qwen/baseline_review.csv','baseline13/registry.csv','judging14/judging/Baseline_Judgments.csv','detector15/Predictions.csv','steering17/Policy_Plan.csv','steering17/Generations.csv','judging18/Steering_Judgments.csv','evaluation19/Predictions.csv']
for rel in paths:
 d=pd.read_csv(S/rel,keep_default_na=False); mask=d.id.isin(ids)
 for folder,frame in [(O,d[mask]),(T,d[~mask])]:
  p=folder/rel;p.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(p,index=False)
 print(rel,int(mask.sum()),int((~mask).sum()))
a=pd.read_csv(O/'evaluation19/Predictions.csv'); assert len(a)==89600 and not a.duplicated(['model','heldout','id','method']).any()
assert a.groupby(['model','heldout','benchmark','method','answerable']).size().eq(200).all()
def summary(keys):
 s=a.groupby(keys).agg(n=('id','size'),accuracy=('correct','mean'),direct=('baseline_correct','mean'),repair=('repair','sum'),harm=('harm','sum'),interventions=('intervention','sum'),baseline_correct=('baseline_correct','sum'),baseline_wrong=('baseline_wrong','sum')).reset_index();s['net']=s.repair-s.harm;s['delta']=s.accuracy-s.direct;s['repair_rate']=s.repair/s.baseline_wrong.replace(0,np.nan);s['preservation_rate']=1-s.harm/s.baseline_correct.replace(0,np.nan);s['harm_rate']=1-s.preservation_rate;assert np.allclose(s.delta,s.net/s.n);return s
f=summary(['model','heldout','benchmark','method']); u=summary(['model','heldout','benchmark','answerable','method']); m=f.groupby(['model','benchmark','method']).mean(numeric_only=True).reset_index()
for name,d in [('Fold_Metrics',f),('Fold_Mean',m),('Macro_Mean',m.groupby('method').mean(numeric_only=True).reset_index()),('AU_Fold_Metrics',u),('AU_Fold_Mean',u.groupby(['model','benchmark','answerable','method']).mean(numeric_only=True).reset_index()),('Outcome_Transitions',a.groupby(['model','heldout','benchmark','method','baseline_outcome','outcome']).size().rename('n').reset_index())]: d.to_csv(O/'evaluation19'/f'{name}.csv',index=False)
d=pd.read_csv(O/'detector15/Predictions.csv');assert len(d)==6400
rows=[]
for (model,fold,b),g in d.groupby(['model','heldout','benchmark']):
 y=~g.answerable; p=g.alert;assert len(g)==400
 rows.append(dict(model=model,heldout=fold,benchmark=b,n=len(g),auroc=roc_auc_score(y,g.score),ap=average_precision_score(y,g.score),ba=balanced_accuracy_score(y,p),macro_f1=f1_score(y,p,average='macro'),tp=(y&p).sum(),fp=(~y&p).sum(),tn=(~y&~p).sum(),fn=(y&~p).sum(),direct=g.correct.mean(),ha=g.ha_correct.mean(),repair=g.repair.sum(),harm=g.harm.sum(),alert_rate=p.mean(),net=g.repair.mean()-g.harm.mean()))
f=pd.DataFrame(rows);f.to_csv(O/'detector15/Fold_Metrics.csv',index=False);f.groupby(['model','benchmark']).mean(numeric_only=True).reset_index().to_csv(O/'detector15/Fold_Mean.csv',index=False)
for stage in ['detector15','steering17']:
 p=S/stage/'Frozen_Configurations.csv';(O/stage/p.name).write_bytes(p.read_bytes())
with zipfile.ZipFile(R.parent/'Benchmark_Extension_25_Metrics.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob('*.csv'):
  if p.name not in ['Generations.csv','Steering_Judgments.csv','Baseline_Judgments.csv','baseline_review.csv','registry.csv','Policy_Plan.csv']:z.write(p,p.relative_to(O))
 for p in (R/'data/extensions/final400').glob('*.csv'):z.write(p,'sampling/'+p.name)
print('COMPLETE',O,T)
