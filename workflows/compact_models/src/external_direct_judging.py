"""External OOD baseline judging; reuse original semantic policy and cache."""
import json, zipfile, os, hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
from . import provail_common as C, provail_judging as J

def run(root=C.ROOT, workers=32):
    root=Path(root)
    base=root/'results/extensions/baseline13'
    out=root/'results/extensions/judging14'
    out.mkdir(parents=True,exist_ok=True)
    path=root/'data/extensions/final_candidate09/Candidate_Dataset.parquet'
    d=pd.read_parquet(path).sort_values('id')
    assert len(d)==1544 and d.id.is_unique
    assert Counter(zip(d.benchmark,d.answerable))==Counter({('qasper',True):372,('qasper',False):372,('newsqa',True):400,('newsqa',False):400})
    rows=[]
    for r in d.to_dict('records'):
        refs=C.list_value(r['gold_answers']); a=bool(r['answerable'])
        assert not a or refs
        rows.append(dict(id=r['id'],benchmark=r['benchmark'],context=r['context'],question=r['question'],answerable=a,gold_answer=refs[0] if a else 'ABSTAIN',original_gold_answers=refs,context_id=r['context_hash'],group_id=r['group_id'],cv_fold=-1,split='External OOD Test'))
    byid={r['id']:r for r in rows}; digest=C.digest(rows)
    for m in ('llama','qwen'):
        source=base/m; dest=out/m; dest.mkdir(exist_ok=True)
        manifest=json.loads((source/'complete.json').read_text()); assert manifest['completed']==len(rows)
        records=[json.loads(s) for s in (source/'baseline.jsonl').open() if s.strip()]
        assert len(records)==len(rows) and {x['id'] for x in records}==set(byid)
        for x in records:
            r=byid[x['id']]
            for k in ('benchmark','answerable','gold_answer','original_gold_answers','context_id','group_id','split','cv_fold'):
                assert x[k]==r[k],(m,x['id'],k)
            assert isinstance(x['response'],str)
        link=dest/'baseline.jsonl'
        if not link.exists(): link.symlink_to((source/'baseline.jsonl').resolve())
        assert link.resolve()==(source/'baseline.jsonl').resolve()
        # Legacy judge expects dataset hash in manifest; create a separate adapter manifest.
        manifest['dataset_sha256']=digest
        manifest['source_baseline_sha256']=hashlib.sha256(link.read_bytes()).hexdigest()
        (dest/'complete.json').write_text(json.dumps(manifest,indent=2))
    print('PREFLIGHT PASS',len(rows)*2,'responses',flush=True)
    original=J.load_rows
    try:
        J.load_rows=lambda *args,**kwargs: rows
        J.run_judging(root=root,output_dir=out,workers=workers,models=('llama','qwen'))
    finally:
        J.load_rows=original
    jd=out/'judging'; df=pd.read_csv(jd/'Baseline_Judgments.csv',keep_default_na=False)
    assert len(df)==3088 and not df.duplicated(['model','id']).any()
    for m in ('llama','qwen'): assert set(df.loc[df.model==m,'id'])==set(byid)
    df.groupby(['model','benchmark','method']).size().rename('n').reset_index().to_csv(jd/'Method_Counts.csv',index=False)
    audit=root.parent/'Benchmark_Extension_14_Judging_Audit.zip'
    tmp=audit.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in jd.iterdir():
            if p.suffix in ('.csv','.json'): z.write(p,p.name)
        for m in ('llama','qwen'): z.write(out/m/'complete.json',m+'/baseline_manifest.json')
    os.replace(tmp,audit)
    print('COMPLETE',audit,flush=True)
