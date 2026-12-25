from pathlib import Path
import numpy as np
import pandas as pd
from zipfile import ZipFile, ZIP_DEFLATED
from . import provail_pilot_design as D
KEY=['model','heldout','method']
def run(root):
    root=Path(root);out=root/'results/pregen_validation_v1'; records=[]
    for lam in (1,2,4):
        v=pd.read_csv(out/f'lambda_{lam}/evaluation/Final_Judgments.csv');assert len(v)==12030 and v.protocol.eq('Validation').all()
        for k,g in v.groupby(KEY):
            for tau in np.arange(11)/20:
                forced=g.method.eq('HA+') & g.alert
                stop=~forced & g.action.ne('NOOP') & (g.predicted_utility<=tau)
                action=g.action.mask(stop,'NOOP');after=g.after.mask(stop,g.before)
                cost=g.total_flops.mask(stop,g.baseline_flops)
                records.append(dict(zip(KEY,k),lambda_harm=lam,tau=tau,n=len(g),accuracy=after.mean(),repairs=int(((g.before==0)&(after==1)).sum()),harms=int(((g.before==1)&(after==0)).sum()),relative_flops=cost.sum()/g.baseline_flops.sum(),intervention_rate=action.ne('NOOP').mean(),steering_rate=action.eq('Steering').mean(),ha_rate=action.eq('HA').mean()))
    grid=pd.DataFrame(records);assert len(grid)==1320
    chosen=grid.sort_values(['accuracy','relative_flops','intervention_rate','lambda_harm','tau'],ascending=[False,True,True,True,False]).drop_duplicates(KEY);assert len(chosen)==40
    D.atomic_csv(out/'Validation_Grid.csv',grid);D.atomic_csv(out/'Frozen_Parameters.csv',chosen)
    D.atomic_json(out/'Selection_Manifest.json',dict(rule='max validation accuracy, min reference FLOPs, min intervention, min lambda, max tau',cost='full prefill reference only; selective cache implementation pending',posthoc=True,test_access=False))
    with ZipFile(root.parent/'ProVAIL_PreGen_Validation_Results.zip','w',ZIP_DEFLATED) as z:
        for name in ('Validation_Grid.csv','Frozen_Parameters.csv','Selection_Manifest.json'):z.write(out/name,name)
        for lam in (1,2,4):
            for name in ('Final_Judgments.csv','Complete.json'):
                p=out/f'lambda_{lam}/evaluation'/name;z.write(p,str(p.relative_to(out)))
    return chosen
