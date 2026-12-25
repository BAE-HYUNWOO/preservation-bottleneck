"""Restart baseline judging, preserving original semantic policy."""
import json, sqlite3, shutil, zipfile
from pathlib import Path
from collections import Counter
import pandas as pd
import h5py
import numpy as np
from . import provail_common as C, provail_judging as J

def rows88(root):
    d=pd.read_parquet(root/'data/others88/Dataset.parquet')
    fields={'id','benchmark','context','question','answerable','gold_answer','original_gold_answers','split','cv_fold','context_id','group_id'}
    assert fields <= set(d) and len(d)==1600 and d.id.is_unique
    rows=[]
    for raw in d.sort_values('id').to_dict('records'):
        r={k:raw[k] for k in fields}
        assert str(r['answerable']).lower() in ('true','false','0','1')
        r['answerable']=str(r['answerable']).lower() in ('true','1')
        r['cv_fold']=int(r['cv_fold'])
        r['original_gold_answers']=list(dict.fromkeys(str(x) for x in C.list_value(r['original_gold_answers']) if str(x).strip()))
        assert all(isinstance(r[k],str) and r[k].strip() for k in fields-{'answerable','cv_fold','original_gold_answers'})
        assert r['split']=='Others' and (r['gold_answer']=='ABSTAIN') == (not r['answerable'])
        rows.append(r)
    assert Counter((r['benchmark'],r['answerable']) for r in rows)==Counter({(b,a):200 for b in C.BENCHMARKS for a in (True,False)})
    return rows

def verify(base,rows):
    for m,(_,layers,width,suffix) in C.MODELS.items():
        p=base/m; manifest=json.loads((p/'complete.json').read_text())
        assert manifest['dataset_sha256']==C.digest(rows) and manifest['completed']==len(rows)
        records=[json.loads(s) for s in (p/'baseline.jsonl').open() if s.strip()]
        ids=[r['id'] for r in rows]
        assert len(records)==len(ids) and set(x['id'] for x in records)==set(ids)
        with h5py.File(p/'hidden_states.h5','r') as h:
            assert h.attrs['signature']==manifest['signature']
            assert h['id'].asstr()[:].tolist()==ids and h['done'][:].all()
            x=h['hidden_states']; assert x.shape==(len(rows),layers,suffix+3,width)
            for i in range(0,len(rows),8): assert np.isfinite(x[i:i+8]).all(), (m,i)
        print('VERIFIED',base.name,m,len(rows),flush=True)

def run(root=C.ROOT):
    root=Path(root); old=C.load_rows(root); new=rows88(root)
    assert not ({r['id'] for r in old}&{r['id'] for r in new})
    out=root/'results/restart90_v1'; out.mkdir(parents=True,exist_ok=True)
    oldbase=root/'results/baseline_v1'; newbase=root/'results/others88_hidden_only'
    verify(oldbase,old); verify(newbase,new)
    # Separate output roots, symlinks only to immutable acquisition files.
    for tag,base,rows in [('old',oldbase,old),('new',newbase,new)]:
        dest=out/tag; dest.mkdir(exist_ok=True)
        for m in C.MODELS:
            p=dest/m
            if not p.exists(): p.symlink_to(base/m,target_is_directory=True)
            assert p.resolve()==(base/m).resolve()
        jd=dest/'judging'; jd.mkdir(exist_ok=True)
        cache=jd/'judge_cache.sqlite'
        with sqlite3.connect(cache) as dst:
            dst.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL)')
            for source in [oldbase/'judging/judge_cache.sqlite',newbase/'judging/judge_cache.sqlite',out/'old/judging/judge_cache.sqlite']:
                if not source.exists() or source.resolve()==cache.resolve(): continue
                with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as src:
                    dst.executemany('INSERT OR IGNORE INTO cache VALUES (?,?)',src.execute('SELECT key,result FROM cache'))
        original=J.load_rows
        try:
            J.load_rows=lambda *args,**kwargs: rows
            J.run_judging(root=root,output_dir=dest,workers=32,models=('llama','qwen'))
        finally: J.load_rows=original
    df=pd.concat([pd.read_csv(out/t/'judging/Baseline_Judgments.csv',keep_default_na=False) for t in ('old','new')],ignore_index=True)
    assert len(df)==7200 and not df.duplicated(['model','id']).any()
    for m in C.MODELS: assert set(df.loc[df.model==m,'id'])=={r['id'] for r in old+new}
    J.atomic_csv(df,out/'Baseline_Judgments.csv')
    summary={'completed':len(df),'judge':C.JUDGE,'version':J.JUDGE_VERSION,'old_hash':C.digest(old),'new_hash':C.digest(new),'methods':df.method.value_counts().to_dict()}
    (out/'complete.json').write_text(json.dumps(summary,indent=2))
    audit=root.parent/'ProVAIL_90_Judging_Audit.zip'
    with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'complete.json','complete.json')
        z.writestr('Schema.json',json.dumps(list(df.columns)))
        z.writestr('Coverage.csv',df.groupby(['model','benchmark','split','method']).size().rename('n').reset_index().to_csv(index=False))
    print('COMPLETE',audit,flush=True)
