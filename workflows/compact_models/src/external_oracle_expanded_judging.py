import json, sqlite3, time, zipfile, os, concurrent.futures as cf
from pathlib import Path
import pandas as pd
from . import provail_common as C, provail_judging as J

def run(root=C.ROOT, workers=32):
    root=Path(root); out=root/'results/extensions/judging39'; out.mkdir(parents=True,exist_ok=True)
    src=root/'results/extensions/fullscreen38'; prev=root/'results/extensions/final400/judging14/judging'; prior=root/'results/extensions/final400/judging18'
    d=pd.read_parquet(root/'data/extensions/final400/Dataset.parquet')
    rows={}
    for r in d.to_dict('records'):
        refs=C.list_value(r['gold_answers']); a=bool(r['answerable'])
        rows[r['id']]=dict(r,answerable=a,gold_answer=refs[0] if a else 'ABSTAIN',original_gold_answers=refs)
    b=pd.read_csv(prev/'Baseline_Judgments.csv',keep_default_na=False)
    t=pd.read_csv(prior/'Steering_Judgments.csv',keep_default_na=False)
    g=pd.concat([pd.read_csv(src/m/'Fullscreen_Additional_Generations.csv',keep_default_na=False) for m in ('llama','qwen')],ignore_index=True)
    assert len(rows)==800 and len(b)==1600 and len(g)==2400
    assert not g.duplicated(['model','heldout','id','method','strength']).any()
    assert set(g.method)=={'Oracle_action'}
    assert g.groupby(['model','heldout','method','strength']).size().eq(800).all()
    assert set(g.id)==set(rows)==set(b.id)
    assert J.JUDGE_VERSION=='semantic-v1' and J.JUDGE=='deepseek/deepseek-v4.1-flash-1017'
    b32=pd.read_csv(root/'results/extensions/judging32/Baseline_Judgments.csv',keep_default_na=False)
    assert len(b32)==32000
    b35=pd.read_csv(root/'results/extensions/judging35/Oracle_Judgments.csv',keep_default_na=False)
    assert len(b35)==33600
    b=pd.concat([b,t,b32,b35],ignore_index=True)
    base={}; results={}; waiting={}; keys={}; methods={}
    for r in b.to_dict('records'):
        k=(r['model'],r['id'],r['response']); x={v:r[v] for v in ('verdict','reason','outcome')}; assert x['outcome']==C.outcome(rows[r['id']]['answerable'],r['verdict']); assert k not in base or base[k]['verdict']==x['verdict'], k; base[k]=x
    with sqlite3.connect(out/'judge_cache.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY,result TEXT NOT NULL)'); db.commit()
        for r in g[['model','id','response']].drop_duplicates().to_dict('records'):
            k=(r['model'],r['id'],r['response']); item=rows[r['id']]; response=r['response']; v=C.exact(item,response)
            if k in base: results[k]=base[k]; methods[k]='baseline_reuse'; continue
            if not response.strip(): v='invalid'
            if v: results[k]=dict(verdict=v,reason='Empty response' if v=='invalid' else 'Normalized exact match'); methods[k]='python_exact'; continue
            payload=J.judge_payload(item,response); h=C.digest([J.JUDGE_VERSION,J.JUDGE,J.SYSTEM,payload]); keys[k]=h
            hit=db.execute('SELECT result FROM cache WHERE key=?',(h,)).fetchone()
            if hit: results[k]=json.loads(hit[0]); methods[k]='deepseek_cache'
            else: waiting.setdefault(h,(payload,[]))[1].append(k)
        print('PREFLIGHT PASS',len(g),'generations;',len(results)+sum(len(v[1]) for v in waiting.values()),'unique model/item/response;',len(waiting),'pending API calls',flush=True)
        start=time.monotonic(); initial=len(results); total=initial+sum(len(v[1]) for v in waiting.values()); errors=[]
        def save(h,x):
            db.execute('INSERT OR REPLACE INTO cache VALUES (?,?)',(h,json.dumps(x,ensure_ascii=False))); db.commit()
            for k in waiting[h][1]: results[k]=x; methods[k]='deepseek'
        if waiting:
            key=J.get_key(root); h=next(iter(waiting)); save(h,J.request_judge(key,waiting[h][0])); del waiting[h]
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                fs={pool.submit(J.request_judge,key,v[0]):h for h,v in waiting.items()}
                for i,f in enumerate(cf.as_completed(fs),1):
                    h=fs[f]
                    try: save(h,f.result())
                    except Exception as e:
                        errors.append(dict(key=h,error=type(e).__name__))
                        if isinstance(e,J.FatalJudgeError):
                            for pending in fs: pending.cancel()
                            break
                    if i%100==0 or i==len(fs): C.progress('JUDGING',len(results),total,start,initial,f'errors={len(errors)}')
        J.atomic_csv(pd.DataFrame(errors,columns=['key','error']),out/'Unresolved.csv')
        assert not errors and len(results)==total,'Incomplete; rerun to resume cached calls'
    records=[]
    for r in g.to_dict('records'):
        k=(r['model'],r['id'],r['response']); x=results[k]; v=x['verdict']; a=rows[r['id']]['answerable']; o=C.outcome(a,v)
        assert v in ('correct','wrong','abstain','invalid') and (a or v!='correct')
        records.append(dict(method=r['method'],strength=r['strength'],model=r['model'],heldout=r['heldout'],id=r['id'],response=r['response'],verdict=v,reason=x['reason'],outcome=o,correct=o in ('CorrectA','AbsU'),judge_method=methods[k]))
    df=pd.DataFrame(records); J.atomic_csv(df,out/'Oracle_Judgments.csv')
    J.atomic_csv(df.groupby(['model','judge_method']).size().rename('n').reset_index(),out/'Method_Counts.csv')
    (out/'complete.json').write_text(json.dumps(dict(completed=len(df),unique_responses=total,judge=J.JUDGE,version=J.JUDGE_VERSION,baseline_reused=sum(v=='baseline_reuse' for v in methods.values()),unique_api_calls=len(set(keys[k] for k in methods if methods[k]=='deepseek'))),indent=2))
    audit=root.parent/'Benchmark_Extension_39_Fullscreen_Judging_Audit.zip'; tmp=audit.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ('Oracle_Judgments.csv','Method_Counts.csv','Unresolved.csv','complete.json'): z.write(out/n,n)
    os.replace(tmp,audit); print('COMPLETE',audit,flush=True)
