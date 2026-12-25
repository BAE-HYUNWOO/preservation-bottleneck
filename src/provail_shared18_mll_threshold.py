from pathlib import Path
import numpy as np
import pandas as pd
import zipfile
from . import provail_shared18_mll_threshold_acquisition as A, provail_shared18_mll_threshold_judging as J
from .provail_common import load_rows
from sklearn.metrics import f1_score

def run(root,maximum=512,workers=32):
    root=Path(root);out=root/'results/shared18_mll_threshold_v1';A.run(root,maximum)
    ev=out/'evaluation';ev.mkdir(exist_ok=True);
    if not (ev/'Complete.json').exists():J.evaluate(root,out/'acquisition',ev,workers,1)
    a=pd.read_csv(ev/'Final_Judgments.csv',keep_default_na=False);gold={r['id']:r['answerable'] for r in load_rows(root)};a['gold_a']=a.id.map(gold).astype(bool)
    summaries=[];trans=[];decisions=[]
    for tau in (0,.5,1,2,4,8,float('inf')):
        b=a.copy();drop=b.action.eq('Steering') & b.predicted_utility.le(tau);b.loc[drop,'action']='NOOP';b.loc[drop,'final_outcome']=b.loc[drop,'baseline_outcome'];b.loc[drop,'after']=b.loc[drop,'before'];b.loc[drop,'total_flops']=b.loc[drop,'baseline_flops'];b['tau']=tau
        b['reference']=np.where(b.method.eq('HA+'),b.ha_correct,b.before).astype(int);b['repair']=((b.reference==0)&(b.after==1)).astype(int);b['harm']=((b.reference==1)&(b.after==0)).astype(int)
        decisions.append(b[['model','heldout','id','method','tau','action','predicted_utility','baseline_outcome','final_outcome','reference','before','after','repair','harm']])
        for (m,h,method),g in b.groupby(['model','heldout','method']):
            st=g[g.action.eq('Steering')];n=len(g);r=int(g.repair.sum());harm=int(g.harm.sum());fail=int(st.reference.eq(0).sum());success=int(st.reference.eq(1).sum())
            summaries.append(dict(model=m,heldout=h,method=method,tau=tau,n=n,steers=len(st),steering_rate=len(st)/n,repairs=r,harms=harm,net=r-harm,repair_rate_intervened=r/fail if fail else np.nan,harm_rate_intervened=harm/success if success else np.nan,accuracy=g.after.mean(),reference_accuracy=g.reference.mean(),delta_accuracy_pp=100*(r-harm)/n,direct_delta_pp=100*(g.after-g.before).mean(),macro_f1=f1_score(g.gold_a,g.final_outcome.isin(['CorrectA','WrongA','AnsU']),average='macro',zero_division=0),relative_flops=g.total_flops.sum()/g.baseline_flops.sum()))
        trans.append(b.groupby(['model','heldout','method','tau','action','baseline_outcome','final_outcome']).size().reset_index(name='n'))
    f=pd.DataFrame(summaries);f.to_csv(out/'Threshold_Fold_Results.csv',index=False);macro=f.groupby(['model','method','tau'],as_index=False).mean(numeric_only=True);macro.to_csv(out/'Threshold_Macro_Results.csv',index=False);pd.concat(trans).to_csv(out/'Threshold_Outcome_Transitions.csv',index=False);pd.concat(decisions).to_parquet(out/'Threshold_Decisions.parquet',index=False)
    dest=root.parent/'ProVAIL_Shared18_21_22_MLL_Threshold_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('Threshold_*'):z.write(p,p.name)
        for p in (out/'acquisition').glob('*Parity.json'):z.write(p,p.name)
        for p in (out/'acquisition'/'Manifest.json',ev/'Complete.json'):z.write(p,p.name)
    print(macro[['model','method','tau','steering_rate','accuracy','delta_accuracy_pp']].to_string(index=False));print('COMPLETE',dest)
