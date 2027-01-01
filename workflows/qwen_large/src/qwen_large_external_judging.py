import json, hashlib, sqlite3, time, zipfile, concurrent.futures as cf
from pathlib import Path
import pandas as pd
import numpy as np
import h5py
from .preservation_bottleneck import judging as J
from .provail_common import list_value, digest
ROOT=Path('/root/autodl-tmp/preservation-bottleneck')

def run(workers=32):
    root=ROOT; p=root/'data/external/Dataset.parquet'; src=root/'data/activations/qwen8_external'; out=root/'results/qwen8/external_judging22'; out.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(p.read_bytes()).hexdigest(); meta=json.loads((src/'complete.json').read_text())
    assert sha==meta['dataset_sha256']=='a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0'
    d=pd.read_parquet(p).sort_values('id')
    d['original_gold_answers']=d.gold_answers.map(list_value)
    assert d.loc[d.answerable,'original_gold_answers'].map(
        lambda a: bool(a) and all(isinstance(x,str) for x in a)
    ).all()
    d['gold_answer']=[
        a[0] if y else 'ABSTAIN'
        for a,y in zip(d.original_gold_answers,d.answerable)
    ]
    rows=d.to_dict('records'); rec=[json.loads(s) for s in (src/'baseline.jsonl').open()]
    assert len(rows)==len(rec)==800 and d.id.is_unique and meta['completed']==800
    with h5py.File(src/'hidden_states.h5','r') as h:
        assert h.attrs['signature']==meta['signature'] and h['id'].asstr()[:].tolist()==d.id.tolist() and h['done'][:].all()
        x=h['hidden_states']; assert x.shape==(800,36,12,4096) and x.dtype==np.float16
        for i in range(0,800,16):
            assert np.isfinite(x[i:i+16]).all(), i
            if i%400==0: print('H5 verified',i,flush=True)
    results=[]; pending={}; errors=[]; start=time.monotonic()
    def add(base,v,method):
        label=J.outcome(base['answerable'],v['verdict']); results.append({**base,**v,'method':method,'outcome':label,'correct':label in ('CorrectA','AbsU')})
    with sqlite3.connect(out/'judge_cache.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY,result TEXT NOT NULL)')
        for i,(r,b) in enumerate(zip(rows,rec)):
            assert r['id']==b['id'] and b['row_index']==i and r['benchmark']==b['benchmark'] and bool(r['answerable'])==b['answerable']
            r['answerable']=bool(r['answerable']); r['original_gold_answers']=list_value(r['original_gold_answers']); response=b['response']; assert isinstance(response,str)
            base={k:r[k] for k in ('id','benchmark','answerable','gold_answer','question')}; base.update(model='qwen8',response=response,row_index=i,baseline_signature=meta['signature'])
            v=J.exact(r,response)
            if v: add(base,{'verdict':v,'reason':'Normalized exact match'},'python_exact'); continue
            payload=J.judge_payload(r,response); k=digest([J.JUDGE_VERSION,J.JUDGE,J.SYSTEM,payload]); hit=db.execute('SELECT result FROM cache WHERE key=?',(k,)).fetchone()
            if hit: add(base,json.loads(hit[0]),'deepseek_cache')
            else: pending.setdefault(k,(payload,[]))[1].append(base)
        initial=len(results); print('Resolved',initial,'API pending',len(pending),'judge',J.JUDGE,flush=True)
        def save(k,bases,v):
            db.execute('INSERT OR REPLACE INTO cache VALUES (?,?)',(k,json.dumps(v,ensure_ascii=False))); db.commit()
            for b in bases: add(b,v,'deepseek')
        if pending:
            key=J.get_key(root); k=next(iter(pending)); payload,bases=pending[k]; save(k,bases,J.request_judge(key,payload)); del pending[k]
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                fs={pool.submit(J.request_judge,key,payload):(k,bases) for k,(payload,bases) in pending.items()}; last=0
                for f in cf.as_completed(fs):
                    k,bases=fs[f]
                    try: save(k,bases,f.result())
                    except Exception as e:
                        errors.extend({'id':b['id'],'error':str(e) if isinstance(e,J.JudgeError) else type(e).__name__} for b in bases)
                        if isinstance(e,J.FatalJudgeError):
                            for other in fs: other.cancel()
                    done=len(results)+len(errors); rate=(done-initial)/max(time.monotonic()-start,1e-6)
                    if done-last>=100 or done==800:
                        print(f'JUDGE {done}/800 | resolved={len(results)} errors={len(errors)} | {rate:.2f}/s | ETA {(800-done)/max(rate,1e-6)/60:.1f} min',flush=True); last=done
    pd.DataFrame(errors,columns=['id','error']).to_csv(out/'Unresolved.csv',index=False)
    assert not errors and len(results)==800, 'Incomplete: rerun to reuse cache'
    j=pd.DataFrame(results).sort_values('row_index'); assert j.id.is_unique and j.id.tolist()==d.id.tolist()
    j['abstained']=j.outcome.isin(['AbsA','AbsU']); j['invalid']=j.outcome.isin(['InvalidA','InvalidU']); j.to_csv(out/'Baseline_Judgments.csv',index=False)
    bank=root/'data/banks/qwen8_external'; bank.mkdir(parents=True,exist_ok=True); tmp=bank/'baseline.tmp.parquet'; j.to_parquet(tmp,index=False); tmp.replace(bank/'baseline.parquet')
    summary=j.groupby(['benchmark','answerable']).agg(n=('id','size'),accuracy=('correct','mean'),abstention_rate=('abstained','mean')).reset_index(); summary.to_csv(out/'Summary.csv',index=False)
    j.groupby(['benchmark','outcome']).size().rename('n').reset_index().to_csv(out/'Outcome_Counts.csv',index=False)
    (out/'Audit.json').write_text(json.dumps({'status':'PASS','completed':len(j),'judge':J.JUDGE,'version':J.JUDGE_VERSION,'dataset_sha256':sha,'signature':meta['signature'],'h5_finite':True,'methods':j.method.value_counts().to_dict(),'elapsed_seconds':time.monotonic()-start},indent=2))
    with zipfile.ZipFile(root.parent/'Qwen3_8B_22_External_Judging_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('Audit.json','Summary.csv','Outcome_Counts.csv','Baseline_Judgments.csv','Unresolved.csv'): z.write(out/name,name)
    print(summary.to_string(index=False)); print('COMPLETE',out,flush=True)
