from pathlib import Path
import hashlib,json,zipfile
import pandas as pd
import numpy as np

def run(root='/root/autodl-tmp/preservation-bottleneck'):
    root=Path(root); src=root/'results/extensions'; out=src/'evaluation19';out.mkdir(parents=True,exist_ok=True)
    paths=[src/'judging14/judging/Baseline_Judgments.csv',src/'detector15/Predictions.csv',src/'steering17/Policy_Plan.csv',src/'judging18/Steering_Judgments.csv',src/'steering17/Generations.csv']
    return evaluate(paths,out,root.parent/'Benchmark_Extension_19_Audit.zip')

def evaluate(paths,out,audit):
    b,d,p,j,g=[pd.read_csv(x,keep_default_na=False) for x in paths]; out=Path(out);out.mkdir(parents=True,exist_ok=True)
    k=['model','heldout','id']; bk=['model','id']; methods=['Fixed','Adaptive','AdaptivePenalty']
    assert [len(x) for x in (b,d,p,j,g)]==[3088,12352,37056,17898,17898]
    assert not b.duplicated(bk).any() and not d.duplicated(k).any() and not p.duplicated(k+['method']).any() and j.edit_key.is_unique and g.edit_key.is_unique
    assert set(j.edit_key)==set(g.edit_key)==set(p.loc[p.strength.ne(0),'edit_key'])
    check=g.merge(j,on='edit_key',suffixes=('_g','_j'),validate='one_to_one')
    for c in ['model','heldout','id','response']: assert check[c+'_g'].eq(check[c+'_j']).all(),c
    x=d.merge(b[bk+['correct','outcome','answerable','benchmark']],on=bk,suffixes=('','_b'),validate='many_to_one')
    for c in ['correct','outcome','answerable','benchmark']: assert x[c].eq(x[c+'_b']).all(),c
    x=x[d.columns].rename(columns={'correct':'baseline_correct','outcome':'baseline_outcome'})
    assert x.ha_correct.eq(x.ha_outcome.isin(['CorrectA','AbsU'])).all()
    assert x.baseline_correct.eq(x.baseline_outcome.isin(['CorrectA','AbsU'])).all()
    assert j.correct.eq(j.outcome.isin(['CorrectA','AbsU'])).all()
    parts=[]
    def add(a,name,outcome,intervention):
        t=a[k+['benchmark','answerable','baseline_correct','baseline_outcome','alert']].copy();t['method']=name;t['outcome']=outcome;t['intervention']=intervention;t['correct']=t.outcome.isin(['CorrectA','AbsU']);t['repair']=~t.baseline_correct&t.correct;t['harm']=t.baseline_correct&~t.correct;parts.append(t)
    add(x,'Vanilla',x.baseline_outcome,False);add(x,'Detector+HA',x.ha_outcome,x.alert)
    for name in methods:
        q=p[p.method.eq(name)].merge(x,on=k,suffixes=('','_det'),validate='one_to_one');assert len(q)==len(x) and q.alert.eq(q.alert_det).all()
        q=q.merge(j[['edit_key','model','heldout','id','outcome']],on='edit_key',how='left',suffixes=('','_judge'),validate='many_to_one');active=q.strength.ne(0)
        assert q.loc[active,'outcome'].notna().all()
        for c in k: assert q.loc[active,c].eq(q.loc[active,c+'_judge']).all(),c
        o=np.where(active,q.outcome,q.baseline_outcome)
        add(q,name,o,active)
        for label,mask in [('U',q.alert),('A',~q.alert)]:add(q,name+'_'+label,np.where(mask,o,q.baseline_outcome),mask&active)
        add(q,'HA_U+'+name+'_A',np.where(q.alert,q.ha_outcome,o),q.alert|active)
    a=pd.concat(parts,ignore_index=True);assert len(a)==172928 and not a.duplicated(k+['method']).any()
    a['baseline_wrong']=~a.baseline_correct
    def summarize(cols):
        s=a.groupby(cols).agg(n=('id','size'),accuracy=('correct','mean'),direct=('baseline_correct','mean'),repair=('repair','sum'),harm=('harm','sum'),interventions=('intervention','sum'),baseline_correct=('baseline_correct','sum'),baseline_wrong=('baseline_wrong','sum')).reset_index()
        s['net']=s.repair-s.harm;s['delta']=s.accuracy-s.direct;s['repair_rate']=s.repair/s.baseline_wrong.replace(0,np.nan);s['preservation_rate']=1-s.harm/s.baseline_correct.replace(0,np.nan);s['harm_rate']=1-s.preservation_rate
        assert np.allclose(s.delta,s.net/s.n);return s
    fold=summarize(['model','heldout','benchmark','method']); mean=fold.groupby(['model','benchmark','method']).mean(numeric_only=True).reset_index(); macro=mean.groupby('method').mean(numeric_only=True).reset_index()
    au=summarize(['model','heldout','benchmark','answerable','method']); au_mean=au.groupby(['model','benchmark','answerable','method']).mean(numeric_only=True).reset_index()
    transitions=a.groupby(['model','heldout','benchmark','method','baseline_outcome','outcome']).size().rename('n').reset_index()
    for name,df in [('Predictions',a),('Fold_Metrics',fold),('Fold_Mean',mean),('Macro_Mean',macro),('AU_Fold_Metrics',au),('AU_Fold_Mean',au_mean),('Outcome_Transitions',transitions)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'complete.json').write_text(json.dumps(dict(rows=len(a),methods=sorted(a.method.unique()),aggregation='equal fold mean then equal model-benchmark macro mean',oracle=False,inputs={str(x):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in paths}),indent=2))
    with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.glob('*.csv'):z.write(f,f.name)
        z.write(out/'complete.json','complete.json')
    print(macro[['method','accuracy','delta','repair','harm','preservation_rate']].to_string(index=False));print('COMPLETE',audit)
