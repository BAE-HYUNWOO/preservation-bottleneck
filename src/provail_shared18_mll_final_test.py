from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from . import provail_shared18_mll_final_acquisition as A, provail_shared18_mll_final_judging as J
from . import provail_pilot_design as D
from .provail_common import load_rows

def acquire(root,maximum=512):
    root=Path(root);p=root/'results/shared18_mll_final_test_v1/acquisition';c=p/'Complete.json'
    if c.exists():
        assert json.loads(c.read_text())['sha256']==D.filehash(p/'Intervention_Acquisition.csv');print('REUSE ACQUISITION');return
    A.run(root,maximum)

def judge(root,workers=32):
    root=Path(root);out=root/'results/shared18_mll_final_test_v1';ev=out/'evaluation';ev.mkdir(exist_ok=True)
    if (ev/'Complete.json').exists():
        assert json.loads((ev/'Complete.json').read_text())['sha256']==D.filehash(ev/'Final_Judgments.csv');print('REUSE JUDGMENTS');return
    J.evaluate(root,out/'acquisition',ev,workers,1)

def aggregate(root):
    root=Path(root);out=root/'results/shared18_mll_final_test_v1';ev=out/'evaluation';p=ev/'Final_Judgments.csv'
    assert json.loads((ev/'Complete.json').read_text())['sha256']==D.filehash(p)
    a=pd.read_csv(p,keep_default_na=False);assert len(a)==32000 and not a.duplicated(['model','heldout','id','method']).any()
    gold={r['id']:r['answerable'] for r in load_rows(root)};a['gold_a']=a.id.map(gold).astype(bool)
    ref=a[a.method.eq('Independent')].copy();direct=ref.assign(method='Direct QA',action='NOOP',after=ref.before,final_outcome=ref.baseline_outcome,total_flops=ref.baseline_flops)
    ha=ref.assign(method='Detector HA',action=np.where(ref.alert,'HA','NOOP'),after=ref.ha_correct,final_outcome=ref.ha_outcome,total_flops=np.where(ref.alert,ref.prefill_flops,ref.baseline_flops))
    b=pd.concat([a,direct,ha],ignore_index=True);b['repair']=((b.before==0)&(b.after==1)).astype(int);b['harm']=((b.before==1)&(b.after==0)).astype(int)
    rows=[]
    for (m,h,protocol,method),g in b.groupby(['model','heldout','protocol','method']):
        n=len(g);assert n==(300 if protocol.upper()=='IID' else 500)
        rows.append(dict(model=m,heldout=h,protocol=protocol,method=method,n=n,accuracy=g.after.mean(),macro_f1=f1_score(g.gold_a,g.final_outcome.isin(['CorrectA','WrongA','AnsU']),average='macro',zero_division=0),repairs=g.repair.sum(),harms=g.harm.sum(),delta_pp=100*(g.after-g.before).mean(),steering_rate=g.action.eq('Steering').mean(),ha_rate=g.action.eq('HA').mean(),relative_flops=g.total_flops.sum()/g.baseline_flops.sum()))
    f=pd.DataFrame(rows);assert len(f)==112;f.to_csv(out/'Final_Fold_Results.csv',index=False)
    macro=f.groupby(['model','protocol','method'],as_index=False).mean(numeric_only=True);macro.to_csv(out/'Final_Macro_Results.csv',index=False)
    b.groupby(['model','heldout','protocol','method','action','baseline_outcome','final_outcome']).size().reset_index(name='n').to_csv(out/'Final_Transitions.csv',index=False)
    dest=root.parent/'ProVAIL_Shared18_24_MLL_Final_Test_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for x in [*out.glob('Final_*.csv'),p,ev/'Complete.json',out/'acquisition/Manifest.json',* (out/'acquisition').glob('*Parity.json')]:z.write(x,str(x.relative_to(out)))
    print(macro.to_string(index=False));print('COMPLETE',dest)
