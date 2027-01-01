import json,zipfile
import pandas as pd
from .gemma_expanded_oracle import R

def run():
 g=R/'results/gemma12b_stage18d';j=R/'results/gemma12b_stage18d_judging';o=R/'results/gemma12b_stage18d_metrics';o.mkdir(exist_ok=True)
 q=pd.read_csv(R/'results/gemma12b_stage16_metrics/Predictions.csv');direct=q[q.method.eq('Direct')].copy();assert len(direct)==6000 and not direct.duplicated(['heldout','id']).any()
 old=pd.read_csv(R/'results/gemma12b_stage16_judging/Judgments.csv');new=pd.read_csv(j/'Judgments.csv');bank=pd.concat([old,new]);assert not bank.duplicated(['heldout','id','strength']).any()
 full=json.loads((g/'Actions.json').read_text());matched=json.loads((R/'results/gemma12b_stage16/Actions.json').read_text());rows=[]
 for f,b in direct.groupby('heldout'):
  b=b.set_index('id');base=b.baseline_correct.astype(bool)
  for method,acts in [('Matched',matched[f]),('Expanded',full[f])]:
   correct=base.copy()
   for a in acts:
    z=bank[bank.heldout.eq(f)&bank.strength.round(6).eq(round(a,6))].set_index('id').reindex(b.index);assert z.correct.notna().all(),(f,a);correct|=z.correct.astype(bool)
   x=b.reset_index()[['heldout','id','role','benchmark','weight','gold_u','baseline_correct','outcome']];x['correct']=correct.to_numpy();x['method']=method;x['repair']=~x.baseline_correct & x.correct;rows.append(x)
 p=pd.concat(rows,ignore_index=True);assert len(p)==12000;p.to_csv(o/'Oracle_Predictions.csv',index=False)
 def metrics(x):
  w=x.weight;return dict(n=len(x),effective_n=w.sum(),accuracy=(w*x.correct).sum()/w.sum(),baseline=(w*x.baseline_correct).sum()/w.sum(),repair=(w*x.repair).sum())
 rows=[]
 for role,x in [('IID',p[p.role.eq('IID_Test')]),('Core OOD',p[p.role.eq('OOD_Test')]),('External OOD',p[p.role.eq('External_OOD')]),('Combined OOD',p[~p.role.eq('IID_Test')])]:
  for m,y in x.groupby('method'):rows.append(dict(role=role,method=m,**metrics(y)))
 pd.DataFrame(rows).to_csv(o/'Oracle_Metrics.csv',index=False)
 pd.DataFrame([dict(heldout=f,role=r,method=m,**metrics(x)) for (f,r,m),x in p.groupby(['heldout','role','method'])]).to_csv(o/'Oracle_By_Fold.csv',index=False)
 pd.DataFrame([dict(role=r,method=m,outcome=t,**metrics(x)) for (r,m,t),x in p.groupby(['role','method','outcome'])]).to_csv(o/'Outcome_Coverage.csv',index=False)
 with zipfile.ZipFile(R.parent/'Gemma12B_18D_Oracle_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for d in [g,j,o]:
   for f in d.glob('*'):
    if f.suffix in ('.csv','.json','.jsonl'):z.write(f,str(f.relative_to(R)))
 print('[COMPLETE]',R.parent/'Gemma12B_18D_Oracle_Audit.zip',flush=True)
