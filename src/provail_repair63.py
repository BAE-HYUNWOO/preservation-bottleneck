from pathlib import Path
import inspect, textwrap, json, shutil, hashlib, fcntl
import numpy as np
import pandas as pd
from . import provail_training62 as P

def run(root):
    root=Path(root); out=root/'results/repair63_v2';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out)

def execute(root,out):
    original=root/'results/training62_v1/full/llama_L14_Q1+T'
    dest=out/'full/llama_L14_Q1+T/repliqa';dest.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(original/'repliqa/Acquisition.csv',keep_default_na=False)
    assert len(p)==10800 and not p.edit_key.duplicated().any()
    for stage in ('generation','likelihood'):
        assert json.loads((original/'repliqa'/f'{stage}_parity.json').read_text())['passed'] is False
    audit=pd.read_csv(root/'results/verify63_v1/Audit.csv',keep_default_na=False)
    assert len(audit)==144
    failed=set(audit.loc[~audit.passed,'edit_key'])
    # All legacy-eligible strengths, including baseline likelihood; plus any observed failures.
    mask=p.strength.isin([0.,.2,.45,.6,.75]) | p.edit_key.isin(failed)
    sample=p[mask].copy();pairs=set(zip(sample.id,sample.action_id))
    stamp=P.D.sha([P.D.filehash(original/'repliqa/Acquisition.csv'),P.D.filehash(root/'results/verify63_v1/Audit.csv'),P.D.filehash(Path(P.__file__)),P.D.filehash(Path(__file__))])
    manifest=out/'Repair_Input.json'
    if manifest.exists():assert json.loads(manifest.read_text())['stamp']==stamp, 'Repair input changed; use new output directory'
    else:P.D.atomic_json(manifest,dict(stamp=stamp,rows=len(sample)))
    print('REPAIR rows',len(sample),'preserved',len(p)-len(sample),flush=True)
    src=textwrap.dedent(inspect.getsource(P.execute))
    def replace(old,new):
        nonlocal src
        assert src.count(old)==1, old
        src=src.replace(old,new)
    replace("if smoke:q=q.groupby('role',group_keys=False).head(2)","q=q[q.id.isin(AUDIT_IDS)]")
    replace('for j,s in enumerate(S):','for j,s in enumerate(S):\n                    if (r.id,j) not in AUDIT_PAIRS:continue')
    # smoke path isolates repair cache and disables all legacy reuse; NOOP response stays frozen.
    replace('ctl=A.PilotBatch(initial=4,maximum=maximum)','ctl=A.PilotBatch(initial=1,maximum=1)')
    replace('ctl.cap if fast else 1','1')
    src=src[:src.index('    # All smoke tests')]+"    eng=load('llama')\n    assert fold(CONFIGS[0],'repliqa',eng,True)\n    eng=None;clean()\n"
    ns=dict(P.__dict__,AUDIT_IDS=set(sample.id),AUDIT_PAIRS=pairs)
    exec(compile(src,P.__file__,'exec'),ns);ns['execute'](root,out,1)
    a=pd.read_csv(out/'smoke/llama_L14_Q1+T/repliqa/Acquisition.csv',keep_default_na=False)
    assert len(a)==len(sample) and set(a.edit_key)==set(sample.edit_key) and a.edit_key.is_unique
    assert np.isfinite(a[['logp','margin']].to_numpy(float)).all()
    j=sample.merge(a,on=['id','action_id','edit_key'],suffixes=('_old','_new'),validate='one_to_one');assert len(j)==len(sample)
    j['response_match']=j.response_old.eq(j.response_new);j['lp_error']=abs(j.logp_old-j.logp_new);j['margin_error']=abs(j.margin_old-j.margin_new)
    P.D.atomic_csv(out/'Repair_Changes.csv',j)
    cols=['response','logp','margin'];p=p.set_index('edit_key');p.loc[a.edit_key,cols]=a.set_index('edit_key').loc[a.edit_key,cols].to_numpy();p=p.reset_index()
    assert len(p)==10800 and np.isfinite(p[['logp','margin']].to_numpy(float)).all()
    P.D.atomic_csv(dest/'Acquisition.csv',p)
    # Fresh judge DB; response-keyed legacy judgments reused, changed responses judged as needed.
    old=P.FOLDS
    try:
        P.FOLDS=('repliqa',);P.judge_all(root,out)
    finally:P.FOLDS=old
    corrected=pd.read_csv(dest/'Judgments.csv',keep_default_na=False)
    assert len(corrected)==len(p) and corrected.edit_key.tolist()==p.edit_key.tolist() and corrected.response.tolist()==p.response.tolist()
    sq=out/'full/llama_L14_Q1+T/squad2';sq.mkdir(parents=True,exist_ok=True)
    for name in ('Acquisition.csv','Judgments.csv','Summary.csv'):
        shutil.copy2(original/'squad2'/name,sq/name)
    hashes={h:P.D.filehash(out/'full/llama_L14_Q1+T'/h/'Judgments.csv') for h in ('squad2','repliqa')}
    P.D.atomic_json(out/'Report.json',dict(repair_complete=True,original_strict_parity_passed=False,rows_recomputed=len(a),rows_preserved=len(p)-len(a),response_changes=int((~j.response_match).sum()),judgment_hashes=hashes,baseline_response_frozen=True))
    print('REPAIR COMPLETE',hashes,flush=True)
