"""Gemma-only calibration/evaluation continuation; original directories are read-only."""
from pathlib import Path
import argparse, subprocess, sys, json, zipfile, fcntl, hashlib
import pandas as pd

R=Path('/root/autodl-tmp/preservation-bottleneck')
O=R/'results/gemma12b_protocol_rerun'
EXPECTED={'squad2':('squad2_4_ExtraTrees_6',4),'musique':('musique_4_ExtraTrees_52',4),'repliqa':('repliqa_6_ExtraTrees_12',6),'nq':('nq_4_ExtraTrees_22',4)}
MODULES={'cal_gen':'calibration15','cal_judge':'calibration_judge15','cal_fit':'penalty15','eval_gen':'evaluation16','eval_judge':'evaluation_judge16','eval_metrics':'metrics16'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def preflight():
    from .gemma12b_protocol_rerun import plan
    plan()
    frozen=O/'adaptive'
    import joblib
    sel=pd.read_csv(frozen/'Provisional_Selections.csv')
    assert sel.heldout.is_unique and {r.heldout:(r.model_id,r.K) for r in sel.itertuples()}==EXPECTED
    actions=json.loads((frozen/'Actions.json').read_text())
    assert actions==json.loads((O/'Actions.json').read_text())
    old=R/'results/gemma12b_stage14d_adaptive'
    for r in sel.itertuples():
        p=frozen/'models'/(r.model_id+'.joblib')
        obj=joblib.load(p)
        assert list(obj['actions'])==actions[r.heldout][:r.K]
        if r.heldout in ('musique','squad2'):assert sha(p)==sha(old/'models'/p.name)
    for stage,n in [(15,6600),(16,19500)]:
        g=R/f'results/gemma12b_stage{stage}'
        j=R/f'results/gemma12b_stage{stage}_judging'
        a=pd.read_csv(g/'Generations.csv',keep_default_na=False)
        b=pd.read_csv(j/'Judgments.csv',keep_default_na=False)
        assert len(a)==len(b)==n
        fields=['heldout','layer','scope','strength','id','response']
        assert not a.duplicated(fields).any() and not b.duplicated(fields).any()
        assert len(a[fields].merge(b[fields],on=fields,validate='one_to_one'))==n
        assert (g/'Manifest.json').is_file() and (g/'Plan.csv').is_file()
        print('[OLD CACHE PASS]',stage,n,flush=True)
    print('[PREFLIGHT PASS]',flush=True)

def audit():
    for stage,n in [(15,8400),(16,21000)]:
        g=O/f'stage{stage}';j=O/f'stage{stage}_judging'
        out=pd.read_csv(j/'Judgments.csv',keep_default_na=False)
        plan=pd.read_csv(g/'Plan.csv')
        assert len(out)==len(plan)==n and out.key.is_unique and out.correct.isin([True,False]).all()
        prior=pd.read_csv(R/f'results/gemma12b_stage{stage}_judging/Judgments.csv',keep_default_na=False)
        fields=['heldout','layer','scope','strength','id','response','correct','outcome']
        untouched=out[out.heldout.isin(['musique','squad2'])]
        assert len(untouched[fields].merge(prior[fields],on=fields,validate='one_to_one'))==len(untouched)
    p=O/'stage15_penalty';m=O/'stage16_metrics'
    weights=pd.read_csv(p/'Frozen_Weights.csv')
    assert len(weights)==4 and weights.heldout.is_unique
    original=pd.read_csv(R/'results/gemma12b_stage15_penalty/Frozen_Weights.csv')
    for f in ('musique','squad2'):
        a=weights[weights.heldout.eq(f)].iloc[0]; b=original[original.heldout.eq(f)].iloc[0]
        assert a.model_id==b.model_id and a.weight==b.weight and a.net==b.net
    pred=pd.read_csv(m/'Predictions.csv')
    assert len(pred)==6000*13 and not pred.duplicated(['heldout','id','method']).any()
    assert set(pred.heldout)==set(EXPECTED)
    dest=R.parent/'Gemma12B_Protocol_15_16_Final_Audit.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in [O/'adaptive',p,m]:
            for f in folder.iterdir():
                if f.suffix in ('.csv','.json'):z.write(f,str(f.relative_to(O)))
        for stage in (15,16):
            for name in ['Actions.json','Summary.json','Generation_Provenance.csv','Plan.csv','Manifest.json']:
                f=O/f'stage{stage}'/name;z.write(f,str(f.relative_to(O)))
            for name in ['Judgments.csv','Candidate_Metrics.csv','Outcome_Transitions.csv']:
                f=O/f'stage{stage}_judging'/name;z.write(f,str(f.relative_to(O)))
    print('[15-16 PASS] AUDIT:',dest,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['all','preflight','audit',*MODULES])
    a=ap.parse_args()
    if a.stage in MODULES:
        import importlib
        importlib.import_module('.gemma12b_protocol_'+MODULES[a.stage],__package__).run()
    elif a.stage=='preflight':preflight()
    elif a.stage=='audit':audit()
    else:
        with (O/'followup.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for s in ['preflight',*MODULES,'audit']:
                print('\n[STAGE]',s,flush=True)
                subprocess.run([sys.executable,'-u','-m','src.gemma12b_protocol_followup',s],cwd=R,check=True)
if __name__=='__main__':main()
