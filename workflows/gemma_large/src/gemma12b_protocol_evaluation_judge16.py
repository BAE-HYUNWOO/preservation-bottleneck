from pathlib import Path
import json, zipfile, sqlite3, shutil, hashlib
import pandas as pd
from . import provail_common as C, provail_judging as J
R=C.ROOT
O=R/'results/gemma12b_protocol_rerun/stage16_judging'
G=R/'results/gemma12b_protocol_rerun/stage16'
def run():
    O.mkdir(parents=True,exist_ok=True)
    assert C.JUDGE=='deepseek/deepseek-v4.1-flash-1017' and J.JUDGE_VERSION=='semantic-v1'
    g=pd.read_csv(G/'Generations.csv',keep_default_na=False)
    p=pd.read_csv(G/'Plan.csv',keep_default_na=False)
    assert len(g)==len(p) and g.key.is_unique and g[p.columns.tolist()].equals(p)
    d=pd.concat([pd.read_parquet(R/'data/splits98/Dataset.parquet'),pd.read_parquet(R/'data/extensions/final400/Dataset.parquet')],ignore_index=True).set_index('id',drop=False);assert d.index.is_unique
    assert hashlib.sha256((R/'data/splits98/Dataset.parquet').read_bytes()).hexdigest()=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
    fields=['heldout','layer','scope','strength','id','response']
    lab=['verdict','outcome','correct','method']
    oldjud=pd.read_csv(R/'results/gemma12b_stage16_judging/Judgments.csv',keep_default_na=False)
    assert not oldjud.duplicated(fields).any() and oldjud.correct.isin([True,False]).all()
    merged=g.merge(oldjud[fields+lab],on=fields,how='left',validate='one_to_one')
    reused=merged[merged.correct.notna()].copy()
    missing=merged[merged.correct.isna()][g.columns].copy()
    assert not missing.heldout.isin(['squad2','musique']).any()
    print('[REUSED JUDGMENTS]',len(reused),'[TO JUDGE]',len(missing),flush=True)
    u=missing[['id','response']].drop_duplicates().reset_index(drop=True)
    u['judge_id']=['screen_'+str(i) for i in range(len(u))]
    rows=[]; records=[]
    for x in u.to_dict('records'):
        r=d.loc[x['id']]; external=r.benchmark in ('newsqa','qasper'); refs=list(dict.fromkeys(str(v) for v in C.list_value(r.gold_answers if external else r.original_gold_answers) if str(v).strip()))
        rows.append(dict(id=x['judge_id'],benchmark=r.benchmark,context=r.context,question=r.question,answerable=bool(r.answerable),gold_answer=(refs[0] if r.answerable else "ABSTAIN") if external else r.gold_answer,original_gold_answers=refs,split=str(r.split),cv_fold=-1 if external else int(r.cv_fold),context_id=r.context_hash if external else r.context_id,group_id=r.group_id))
        records.append(dict(id=x['judge_id'],response=x['response']))
    dest=O/'gemma12b'; dest.mkdir(exist_ok=True)
    signature=C.digest(records)
    (dest/'baseline.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
    (dest/'complete.json').write_text(json.dumps(dict(dataset_sha256=C.digest(rows),completed=len(rows),signature=signature)))
    jd=O/'judging'; jd.mkdir(exist_ok=True)
    old=R/'results/gemma12b_stage15_judging/judging/judge_cache.sqlite'
    if old.exists():
        with sqlite3.connect(jd/'judge_cache.sqlite') as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL)')
            conn.execute('ATTACH DATABASE ? AS prior',(str(old),))
            conn.execute('INSERT OR IGNORE INTO cache SELECT key,result FROM prior.cache')
    for prior_cache in (R/'results/gemma12b_stage16_judging/judging/judge_cache.sqlite',R/'results/gemma12b_protocol_rerun/stage15_judging/judging/judge_cache.sqlite'):
        if prior_cache.exists():
            with sqlite3.connect(jd/'judge_cache.sqlite') as conn:
                conn.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL)')
                conn.execute('ATTACH DATABASE ? AS prior',(str(prior_cache),))
                conn.execute('INSERT OR IGNORE INTO cache SELECT key,result FROM prior.cache')
    print('[UNIQUE]',len(u),'of',len(g),flush=True)
    original=J.load_rows
    summary={'status':'FAIL','unique_responses':len(u),'generations':len(g)}
    try:
        if len(u):
            J.load_rows=lambda *a,**k: rows
            J.run_judging(root=R,output_dir=O,workers=32,models=('gemma12b',))
            j=pd.read_csv(jd/'Baseline_Judgments.csv',keep_default_na=False)
            assert len(j)==len(u) and j.id.is_unique
            j=j.rename(columns={'id':'judge_id'})
            new=missing.merge(u,on=['id','response'],validate='many_to_one').merge(j[['judge_id']+lab],on='judge_id',validate='many_to_one')
            out=pd.concat([reused,new],ignore_index=True)
        else:
            out=reused
        out=out[g.columns.tolist()+lab].sort_values('key').reset_index(drop=True)
        assert len(out)==len(g) and out.key.is_unique
        base=pd.read_csv(R/'results/gemma12b_stage11/Baseline_Judgments.csv',keep_default_na=False)
        base=base[['id','correct','outcome']].rename(columns={'correct':'baseline_correct','outcome':'baseline_outcome'})
        out=out.merge(base,on='id',validate='many_to_one')
        for c in ['correct','baseline_correct']:
            assert out[c].isin([True,False]).all()
        out['repair']=~out.baseline_correct & out.correct
        out['harm']=out.baseline_correct & ~out.correct
        J.atomic_csv(out,O/'Screening_Judgments.csv')
        q=pd.read_csv(G/'Screening_Samples.csv')
        out=out.merge(q[['heldout','id','role']],on=['heldout','id'],validate='many_to_one')
        assert len(out)==len(g)
        J.atomic_csv(out,O/'Judgments.csv')
        metrics=out.groupby(['heldout','role','layer','scope','strength']).agg(n=('key','size'),accuracy=('correct','mean'),repair=('repair','sum'),harm=('harm','sum')).reset_index()
        assert metrics.n.sum()==len(g) and set(metrics.n)=={300,400,800}
        metrics['net']=metrics.repair-metrics.harm
        J.atomic_csv(metrics,O/'Candidate_Metrics.csv')
        out.groupby(['heldout','layer','scope','strength','baseline_outcome','outcome']).size().rename('n').reset_index().to_csv(O/'Outcome_Transitions.csv',index=False)
        summary.update(status='PASS',completed=len(out),methods=out.method.value_counts().to_dict(),reused=len(reused),new=len(missing))
    finally:
        J.load_rows=original
        with zipfile.ZipFile(R.parent/'Gemma12B_Protocol_16_Judging_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('Summary.json',json.dumps(summary,indent=2))
            for folder in [O,jd]:
                for f in folder.glob('*.csv'): z.write(f,str(f.relative_to(O)))
        print('[AUDIT]',R.parent/'Gemma12B_Protocol_16_Judging_Audit.zip',flush=True)
