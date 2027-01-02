"""Gemma-only protocol repair; original results are read-only."""
from pathlib import Path
import argparse, hashlib, inspect, json, shutil, zipfile
import numpy as np
import pandas as pd

R = Path('/root/autodl-tmp/preservation-bottleneck')
RES = R/'results'
OUT = RES/'gemma12b_protocol_rerun'
OLD = RES/'gemma12b_stage14d_adaptive'
FOLDS = ('repliqa','nq')
FIXED = dict(squad2=.23, repliqa=.26, nq=.17, musique=.56)
EXPECTED = dict(squad2=[0,.23,.4,.27,.26,.29], repliqa=[0,.26,.43,.2,.55,.33],
                nq=[0,.17,.55,.23,.6,.16], musique=[0,.56,.25,.2,.45,.57])
KEY = ['heldout','layer','scope','strength','id']
def read(p):
    return pd.read_csv(p, keep_default_na=False)
def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    old=json.loads((OLD/'Actions.json').read_text())
    val=read(RES/'gemma12b_stage14c_judging/Judgments.csv')
    assert val.role.eq('Validation').all()
    assert val.correct.isin([True,False]).all() and val.baseline_correct.isin([True,False]).all()
    assert val.strength.gt(0).all() and val.strength.le(.60).all(), 'Unexpected adaptive grid; stop'
    assert not val.duplicated(KEY).any()
    q=read(RES/'gemma12b_stage14a/Screening_Samples.csv')
    choices=read(RES/'gemma12b_stage14a/Selected_Candidates.csv').set_index('heldout')
    chosen={}
    for f,ref in FIXED.items():
        g=val[val.heldout.eq(f)]
        ids=set(q[q.heldout.eq(f)&q.role.eq('Validation')].id)
        assert len(ids)==150 and g.groupby('strength').id.agg(set).map(lambda s:s==ids).all()
        assert g.layer.eq(choices.loc[f,'layer']).all() and g.scope.eq(choices.loc[f,'scope']).all()
        base=set(g[g.baseline_correct].id)
        hits={a:set(t[t.correct].id) for a,t in g.groupby('strength')}
        nets={a:len(h)-len(base) for a,h in hits.items()}
        def greedy(seed):
            seq=[0,seed]; covered=base|hits[seed]
            for _ in range(4):
                a=min(set(hits)-set(seq),key=lambda a:(-len(hits[a]-covered),-nets[a],a))
                seq.append(float(a)); covered|=hits[a]
            return seq
        assert greedy(old[f][1])==old[f],f'Original coverage not reproduced: {f}'
        chosen[f]=greedy(ref)
        assert chosen[f]==EXPECTED[f],f'Unexpected source-validation result {f}'
        print(f,'OLD',old[f],'NEW',chosen[f],flush=True)
    assert {f for f in chosen if chosen[f]!=old[f]}==set(FOLDS)
    p=OUT/'Actions.json'
    if p.exists(): assert json.loads(p.read_text())==chosen
    else: p.write_text(json.dumps(chosen,indent=2))
    print('[PLAN PASS] only RepLiQA and NQ changed; 14C grid max <=0.60',flush=True)

def train_judge():
    from . import provail_common as C, provail_judging as J
    assert C.JUDGE=='deepseek/deepseek-v4.1-flash-1017' and J.JUDGE_VERSION=='semantic-v1'
    g=read(OUT/'train_generation/Generations.csv')
    p=read(OUT/'train_generation/Plan.csv')
    assert len(g)==len(p)==2000 and g[p.columns.tolist()].equals(p)
    assert not g.duplicated(KEY).any() and set(g.heldout)==set(FOLDS)
    o=OUT/'train_judging';o.mkdir(exist_ok=True)
    # Same original judge and source-only data. Reuse exact fold/layer/scope/strength/id/response.
    fields=KEY+['response']
    lab=['verdict','outcome','correct','method']
    prior=[]
    for stage in ('14a','14d'):
        t=read(RES/f'gemma12b_stage{stage}_judging/Judgments.csv')
        t=t[t.role.eq('Train')]
        prior.append(t[fields+lab])
    old=pd.concat(prior,ignore_index=True)
    dup=old.groupby(fields,dropna=False).correct.nunique()
    assert dup.le(1).all(),'Conflicting cached correctness'
    old=old.drop_duplicates(fields,keep='last')
    m=g.merge(old,on=fields,how='left',validate='one_to_one')
    have=m[m.correct.notna()].copy()
    missing=m[m.correct.isna()][g.columns].copy()
    print('[REUSED JUDGMENTS]',len(have),'[TO JUDGE]',len(missing),flush=True)
    if len(missing):
        dp=R/'data/splits98/Dataset.parquet'
        assert hashlib.sha256(dp.read_bytes()).hexdigest()=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
        d=pd.read_parquet(dp).set_index('id',drop=False)
        u=missing[['id','response']].drop_duplicates().reset_index(drop=True)
        u['judge_id']=['screen_'+str(i) for i in range(len(u))]
        rows=[]; records=[]
        for x in u.to_dict('records'):
            r=d.loc[x['id']]
            refs=list(dict.fromkeys(str(v) for v in C.list_value(r.original_gold_answers) if str(v).strip()))
            rows.append(dict(id=x['judge_id'],benchmark=r.benchmark,context=r.context,question=r.question,answerable=bool(r.answerable),gold_answer=r.gold_answer,original_gold_answers=refs,split=str(r.split),cv_fold=int(r.cv_fold),context_id=r.context_id,group_id=r.group_id))
            records.append(dict(id=x['judge_id'],response=x['response']))
        dest=o/'gemma12b';dest.mkdir(exist_ok=True)
        (dest/'baseline.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
        (dest/'complete.json').write_text(json.dumps(dict(dataset_sha256=C.digest(rows),completed=len(rows),signature=C.digest(records))))
        original=J.load_rows
        try:
            J.load_rows=lambda *a,**k:rows
            J.run_judging(root=R,output_dir=o,workers=32,models=('gemma12b',))
        finally:
            J.load_rows=original
        j=read(o/'judging/Baseline_Judgments.csv').rename(columns={'id':'judge_id'})
        assert len(j)==len(u) and j.judge_id.is_unique
        new=missing.merge(u,on=['id','response'],validate='many_to_one').merge(j[['judge_id']+lab],on='judge_id',validate='many_to_one')
        have=pd.concat([have,new],ignore_index=True)
    assert len(have)==2000 and not have.duplicated(KEY).any() and have.correct.isin([True,False]).all()
    have['role']='Train'
    have.to_csv(o/'Judgments.csv',index=False)
    print('[JUDGE PASS]',len(have),flush=True)

def fit():
    import h5py
    from importlib.metadata import version
    from . import gemma_final_adaptive_predictors as M
    from .gemma_final_adaptive_selection import S
    actual={p:version(p) for p in ('scikit-learn','numpy')}
    assert actual==json.loads((OLD/'Training_Environment.json').read_text()),f'Environment mismatch: {actual}'
    actions=json.loads((OUT/'Actions.json').read_text())
    actions={f:actions[f] for f in FOLDS}
    q=read(RES/'gemma12b_stage14a/Screening_Samples.csv')
    q=q[q.heldout.isin(FOLDS)].copy()
    assert len(q)==700 and not q.duplicated(['heldout','id']).any()
    c=read(RES/'gemma12b_stage14a/Selected_Candidates.csv')
    choices={f:t for f,t in c.groupby('heldout') if f in FOLDS}
    tr=read(OUT/'train_judging/Judgments.csv')
    va=read(RES/'gemma12b_stage14c_judging/Judgments.csv')
    df=pd.concat([tr,va[va.heldout.isin(FOLDS)]],ignore_index=True)
    df=df[df.apply(lambda r:r.strength in actions[r.heldout][1:],axis=1)].copy()
    assert len(df)==3500 and not df.duplicated(['heldout','id','strength']).any()
    assert df.correct.isin([True,False]).all()
    for f,aa in actions.items():
        x=df[df.heldout.eq(f)]
        assert set(x.strength)==set(aa[1:]) and x.groupby(['strength','role']).size().unstack().eq(pd.Series({'Train':200,'Validation':150})).all().all()
        assert set(x.id)==set(q[q.heldout.eq(f)].id)
        assert x.layer.eq(choices[f].iloc[0].layer).all() and x.scope.eq(choices[f].iloc[0].scope).all()
    hpath=R/'data/activations/gemma12b_stage10/core.h5'
    with h5py.File(hpath,'r') as h:
        assert h['hidden_states'].shape==(3600,48,8,3840) and h['hidden_states'].dtype==np.uint16 and h['done'][:].all()
        ids=h['id'].asstr()[:];assert len(set(ids))==3600
    reg=pd.DataFrame({'id':ids,'row':np.arange(len(ids)),'path':str(hpath)})
    # Use the exact installed model trainer. Only its 4-fold count check changes.
    src=inspect.getsource(M.train_models)
    assert src.count('assert len(m)==60')==1,'Trainer version differs; stop for inspection'
    src=src.replace('assert len(m)==60','assert len(m)==15*len(actions)')
    ns=dict(vars(M));exec(compile(src,'<two_fold_trainer>','exec'),ns)
    o=OUT/'adaptive_changed';o.mkdir(exist_ok=True)
    ns['train_models'](R,o,None,reg,q,df,choices,actions,S)
    final=OUT/'adaptive';final.mkdir(exist_ok=True);(final/'models').mkdir(exist_ok=True)
    (final/'Actions.json').write_bytes((OUT/'Actions.json').read_bytes())
    for n in ['Adaptive_Metrics.csv','Adaptive_Predictions.csv','Oracle_Fixed.csv','Provisional_Selections.csv']:
        a=read(OLD/n); b=read(o/n)
        pd.concat([a[~a.heldout.isin(FOLDS)],b],ignore_index=True).to_csv(final/n,index=False)
    selected=read(final/'Provisional_Selections.csv')
    assert set(selected.heldout)==set(FIXED) and selected.heldout.is_unique
    for r in selected.itertuples():
        folder=o if r.heldout in FOLDS else OLD
        src=folder/'models'/(r.model_id+'.joblib')
        shutil.copy2(src,final/'models'/src.name)
    shutil.copy2(o/'Training_Environment.json',final/'Training_Environment.json')
    with zipfile.ZipFile(R.parent/'Gemma12B_Protocol_Adaptive_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in final.glob('*'):
            if p.suffix in ('.csv','.json'):z.write(p,p.name)
        z.write(OUT/'train_generation/Generation_Provenance.csv','Generation_Provenance.csv')
    print(selected.to_string(index=False))
    print('[ADAPTIVE PASS]',R.parent/'Gemma12B_Protocol_Adaptive_Audit.zip',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['plan','generate','judge','fit','all'])
    a=ap.parse_args()
    plan()
    if a.stage in ('generate','all'):
        from .gemma12b_protocol_gen14 import run
        run()
    if a.stage in ('judge','all'):train_judge()
    if a.stage in ('fit','all'):fit()
if __name__=='__main__':main()
