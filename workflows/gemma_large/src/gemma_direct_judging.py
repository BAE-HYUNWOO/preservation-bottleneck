import json, hashlib, zipfile, os
from pathlib import Path
from collections import Counter
import pandas as pd
import h5py
from . import provail_common as C, provail_judging as J
ROOT=C.ROOT
OUT=ROOT/'results/gemma12b_stage11'
BASE=ROOT/'data/activations/gemma12b_stage10'
AUDIT=ROOT.parent/'Gemma12B_11_Judging_Audit.zip'
SPECS=[('core','data/splits98/Dataset.parquet',3600,'33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'),('external','data/extensions/final400/Dataset.parquet',800,'a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0')]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    summary={'status':'FAIL','judge':C.JUDGE,'version':J.JUDGE_VERSION}
    try:
        assert C.JUDGE=='deepseek/deepseek-v4.1-flash-1017' and J.JUDGE_VERSION=='semantic-v1'
        rows=[]; records=[]; membership={}; provenance={}
        for tag,rel,n,digest in SPECS:
            p=ROOT/rel; assert sha(p)==digest
            d=pd.read_parquet(p).sort_values('id'); g=pd.read_parquet(BASE/(tag+'_generations.parquet'))
            assert len(d)==len(g)==n and d.id.is_unique and g.id.is_unique
            assert set(d.id)==set(g.id)
            byid=g.set_index('id').to_dict('index')
            with h5py.File(BASE/(tag+'.h5'),'r') as h:
                assert h['done'][:].all() and h['id'].asstr()[:].tolist()==d.id.tolist()
                assert h['hidden_states'].shape==(n,48,8,3840) and h['hidden_states'].dtype.name=='uint16'
                assert json.loads(h.attrs['contract'])['dataset_sha256']==digest
                for r in d.to_dict('records'):
                    a=bool(r['answerable']); x=byid[r['id']]; assert bool(x['answerable'])==a and x['benchmark']==r['benchmark'] and str(x['split'])==str(r['split'])
                    refs=C.list_value(r['original_gold_answers'] if tag=='core' else r['gold_answers'])
                    refs=list(dict.fromkeys(str(v) for v in refs if str(v).strip()))
                    gold=r['gold_answer'] if tag=='core' else (refs[0] if a else 'ABSTAIN')
                    assert isinstance(gold,str) and gold.strip() and (gold=='ABSTAIN')== (not a)
                    if tag=='external' and a: assert refs
                    row=dict(id=r['id'],benchmark=r['benchmark'],context=r['context'],question=r['question'],answerable=a,gold_answer=gold,original_gold_answers=refs,split=str(r['split']),cv_fold=int(r['cv_fold']) if tag=='core' else -1,context_id=r['context_id'] if tag=='core' else r['context_hash'],group_id=r['group_id'])
                    assert isinstance(x['generated_answer'],str)
                    rows.append(row); records.append({'id':r['id'],'response':x['generated_answer']}); membership[r['id']]=tag
            provenance[tag]={'dataset_sha256':digest,'generation_sha256':sha(BASE/(tag+'_generations.parquet')),'items':n}
        assert len(rows)==len(membership)==4400
        assert Counter((r['benchmark'],r['answerable']) for r in rows)==Counter({(b,a):n for b,n in [('squad2',450),('repliqa',450),('nq',450),('musique',450),('newsqa',200),('qasper',200)] for a in (True,False)})
        signature=C.digest(provenance); dest=OUT/'gemma12b'; dest.mkdir(exist_ok=True)
        (dest/'baseline.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
        (dest/'complete.json').write_text(json.dumps({'dataset_sha256':C.digest(rows),'completed':len(rows),'signature':signature,'provenance':provenance},indent=2))
        print('[PREFLIGHT PASS]',len(rows),'responses',flush=True)
        original=J.load_rows
        try:
            J.load_rows=lambda *args,**kwargs: rows
            J.run_judging(root=ROOT,output_dir=OUT,workers=32,models=('gemma12b',))
        finally: J.load_rows=original
        jd=OUT/'judging'; df=pd.read_csv(jd/'Baseline_Judgments.csv',keep_default_na=False)
        assert len(df)==4400 and df.id.is_unique and set(df.id)==set(membership)
        assert set(df.outcome)<= {'CorrectA','WrongA','AbsA','AnsU','AbsU','InvalidA','InvalidU'}
        df['dataset']=df.id.map(membership)
        J.atomic_csv(df,OUT/'Baseline_Judgments.csv')
        J.atomic_csv(df.groupby(['dataset','benchmark','split','outcome']).size().rename('n').reset_index(),OUT/'Outcome_Counts.csv')
        J.atomic_csv(df.groupby(['dataset','benchmark','method']).size().rename('n').reset_index(),OUT/'Method_Counts.csv')
        summary.update(status='PASS',completed=len(df),provenance=provenance,methods=df.method.value_counts().to_dict(),outcomes=df.outcome.value_counts().to_dict())
    except BaseException as e:
        summary['error']=type(e).__name__; raise
    finally:
        tmp=AUDIT.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('Summary.json',json.dumps(summary,indent=2))
            for folder in [OUT,OUT/'judging',OUT/'gemma12b']:
                for p in folder.glob('*'):
                    if p.is_file() and p.suffix in ('.csv','.json'): z.write(p,str(p.relative_to(OUT)))
        os.replace(tmp,AUDIT); print('[AUDIT]',AUDIT,flush=True)
