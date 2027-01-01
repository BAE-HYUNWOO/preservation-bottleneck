import json,zipfile
import pandas as pd
from .gemma_bidirectional_control import R

def run():
 g=R/'results/gemma12b_stage18c'; j=R/'results/gemma12b_stage18c_judging'; o=R/'results/gemma12b_stage18c_metrics';o.mkdir(exist_ok=True)
 q=pd.read_csv(R/'results/gemma12b_stage16_metrics/Predictions.csv');q=q[q.method.eq('Direct')].copy();assert len(q)==6000 and not q.duplicated(['heldout','id']).any(); f=pd.read_csv(R/'results/gemma12b_stage16_judging/Judgments.csv'); r=pd.read_csv(j/'Judgments.csv');sets=pd.read_csv(g/'Oracle_Action_Sets.csv');rows=[]
 for c in sets.itertuples():
  b=q[q.heldout.eq(c.heldout)].set_index('id');base=b.baseline_correct.astype(bool);correct=base.copy()
  for a in json.loads(c.actions):
   z=f if a>0 else r;z=z[z.heldout.eq(c.heldout)&z.strength.eq(abs(a))].set_index('id').reindex(b.index);assert z.correct.notna().all();correct|=z.correct.astype(bool)
  x=b.reset_index()[['heldout','id','role','benchmark','weight','gold_u','baseline_correct']];x['correct']=correct.to_numpy();x['method']=c.method;x['budget']=c.budget;x['repair']=~x.baseline_correct & x.correct;rows.append(x)
 p=pd.concat(rows,ignore_index=True);assert len(p)==36000;p.to_csv(o/'Oracle_Predictions.csv',index=False)
 def metrics(x):
  w=x.weight;return dict(n=len(x),effective_n=w.sum(),accuracy=(w*x.correct).sum()/w.sum(),baseline=(w*x.baseline_correct).sum()/w.sum(),repair=(w*x.repair).sum())
 rows=[]
 for role,x in [('IID',p[p.role.eq('IID_Test')]),('Core OOD',p[p.role.eq('OOD_Test')]),('External OOD',p[p.role.eq('External_OOD')]),('Combined OOD',p[~p.role.eq('IID_Test')])]:
  for m,y in x.groupby('method'):rows.append(dict(role=role,method=m,**metrics(y)))
 pd.DataFrame(rows).to_csv(o/'Oracle_Metrics.csv',index=False)
 pd.DataFrame([dict(heldout=f,role=r,method=m,**metrics(x)) for (f,r,m),x in p.groupby(['heldout','role','method'])]).to_csv(o/'Oracle_By_Fold.csv',index=False)
 with zipfile.ZipFile(R.parent/'Gemma12B_18C_Oracle_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for d in [g,j,o]:
   for f in d.glob('*'):
    if f.suffix in ('.csv','.json','.jsonl'):z.write(f,str(f.relative_to(R)))
 print('[COMPLETE]',R.parent/'Gemma12B_18C_Oracle_Audit.zip',flush=True)
