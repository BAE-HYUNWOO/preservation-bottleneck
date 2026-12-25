from pathlib import Path
import inspect, textwrap, shutil, json
import pandas as pd
import numpy as np
from . import provail_training62 as P

def run(root):
    root=Path(root); out=root/'results/verify63_v1'; out.mkdir(parents=True,exist_ok=True)
    old=root/'results/training62_v1/full/llama_L14_Q1+T/repliqa/Acquisition.csv'
    p=pd.read_csv(old,keep_default_na=False)
    sample=p.groupby(['role','strength'],group_keys=False).sample(n=8,random_state=63)
    # Reuse exact original inference implementation, but isolate outputs and force singleton.
    src=textwrap.dedent(inspect.getsource(P.execute))
    src=src.replace("if smoke:q=q.groupby('role',group_keys=False).head(2)","q=q[q.id.isin(AUDIT_IDS)]")
    src=src.replace("for j,s in enumerate(S):","for j,s in enumerate(S):\n                    if (r.id,j) not in AUDIT_PAIRS:continue")
    src=src.replace("if not smoke:","if False:")
    src=src.replace("if not pending:continue","if not pending:continue")
    src=src.replace("ctl.cap if fast else 1","1")
    src=src[:src.index('    # All smoke tests')]+'''    eng=load('llama')
    assert fold(CONFIGS[0],'repliqa',eng,True)
    eng=None;clean()
'''
    ns=dict(P.__dict__,AUDIT_IDS=set(sample.id),AUDIT_PAIRS=set(zip(sample.id,sample.action_id)))
    exec(compile(src,P.__file__,'exec'),ns);ns['execute'](root,out,4)
    a=pd.read_csv(out/'smoke/llama_L14_Q1+T/repliqa/Acquisition.csv',keep_default_na=False)
    j=sample.merge(a,on=['id','action_id','edit_key'],suffixes=('_old','_new'),validate='one_to_one');assert len(j)==len(sample)
    j['response_match']=j.response_old.eq(j.response_new);j['lp_error']=abs(j.logp_old-j.logp_new);j['margin_error']=abs(j.margin_old-j.margin_new)
    j['passed']=j.response_match & j.lp_error.le(.15) & j.margin_error.le(.25)
    j.to_csv(out/'Audit.csv',index=False); report=dict(rows=len(j),failed=int((~j.passed).sum()),passed=bool(j.passed.all()));(out/'Report.json').write_text(json.dumps(report));print(report)
    if not report['passed']:raise RuntimeError('Singleton audit failed; inspect Audit.csv before training. Original bank unchanged.')
