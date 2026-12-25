"""Validation-only threshold selection, then frozen test replay."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from zipfile import ZipFile, ZIP_DEFLATED
from . import provail_pilot_design as D
from .provail_common import load_rows
KEY=['model','heldout','method']

def replay(g,t):
    x=g.copy()
    forced=x.method.eq('HA+') & x.alert
    stop=~forced & x.action.ne('NOOP') & (x.predicted_utility<=t)
    x.loc[stop,'action']='NOOP';x.loc[stop,'final_outcome']=x.loc[stop,'baseline_outcome'];x.loc[stop,'generation_flops']=0
    x['after']=x.final_outcome.isin(['CorrectA','AbsU']).astype(int)
    x['repair']=((x.before==0)&(x.after==1)).astype(int);x['harm']=((x.before==1)&(x.after==0)).astype(int);x['utility']=x.after-x.before
    x['total_flops']=x.baseline_flops+x.generation_flops
    return x

def stats(x):
    return dict(n=len(x),accuracy=x.after.mean(),baseline_accuracy=x.before.mean(),delta_accuracy_pp=100*x.utility.mean(),repairs=int(x.repair.sum()),harms=int(x.harm.sum()),intervention_rate=x.action.ne('NOOP').mean(),steering_rate=x.action.eq('Steering').mean(),ha_rate=x.action.eq('HA').mean(),relative_flops=x.total_flops.sum()/x.baseline_flops.sum())

def run(root):
    root=Path(root);out=root/'results/validation_threshold_v1';vp=out/'evaluation/Final_Judgments.csv';assert json.loads((vp.parent/'Complete.json').read_text())['sha256']==D.filehash(vp)
    v=pd.read_csv(vp);assert len(v)==12030 and v.protocol.eq('Validation').all()
    records=[]
    for k,g in v.groupby(KEY):
        for t in np.arange(11)/20:records.append(dict(zip(KEY,k),tau=float(t),**stats(replay(g,t))))
    grid=pd.DataFrame(records);chosen=grid.sort_values(['accuracy','intervention_rate','tau'],ascending=[False,True,False]).drop_duplicates(KEY);assert len(chosen)==40
    D.atomic_csv(out/'Validation_Grid.csv',grid);D.atomic_csv(out/'Frozen_Thresholds.csv',chosen)
    D.atomic_json(out/'Threshold_Manifest.json',dict(lambda_harm=1,grid=list(np.arange(11)/20),validation_sha256=D.filehash(vp),threshold_sha256=D.filehash(out/'Frozen_Thresholds.csv'),rule='max accuracy, min intervention, max tau; forced HA+ retained; voluntary HA and steering gated; no alternative action search',posthoc=True))
    # Only now read test labels. Correct legacy HA outcome for voluntary HA at alert=0.
    tp=root/'results/final_evaluation_v1/Final_Judgments.csv';assert json.loads((tp.parent/'Complete.json').read_text())['sha256']==D.filehash(tp)
    test=pd.read_csv(tp);assert len(test)==32000
    answer={r['id']:r['answerable'] for r in load_rows(root)}
    mask=test.action.eq('HA');test.loc[mask,'final_outcome']=['AbsA' if answer[i] else 'AbsU' for i in test.loc[mask,'id']]
    test=test.merge(chosen[KEY+['tau']],on=KEY,validate='many_to_one');assert len(test)==32000
    final=pd.concat([replay(g,float(g.tau.iloc[0])) for _,g in test.groupby(KEY)],ignore_index=True)
    for name,keys in [('Test_Results',['model','protocol','method']),('Test_Fold_Results',['model','protocol','heldout','method'])]:
        D.atomic_csv(out/(name+'.csv'),pd.DataFrame([dict(zip(keys,k),**stats(g)) for k,g in final.groupby(keys)]))
    D.atomic_csv(out/'Test_Replay.csv',final)
    with ZipFile(root.parent/'ProVAIL_Threshold_Results.zip','w',ZIP_DEFLATED) as z:
        for name in ['Validation_Grid.csv','Frozen_Thresholds.csv','Threshold_Manifest.json','Test_Results.csv','Test_Fold_Results.csv']:z.write(out/name,name)
    return pd.read_csv(out/'Test_Results.csv')
