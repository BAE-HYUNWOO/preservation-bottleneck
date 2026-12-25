"""Final semantic evaluation; no GPU or model inference."""
import json, sqlite3, time, fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import pandas as pd
import numpy as np
from . import provail_pilot_design as D
from .provail_common import load_rows,digest,outcome,JUDGE
from .provail_judging import JUDGE_VERSION,SYSTEM,judge_payload,request_judge,get_key,parse_verdict,FatalJudgeError
from .provail_pilot_judging import positive_exact
from .provail_acquisition import logical_flops
from types import SimpleNamespace

def run(root,workers=32):
    root=Path(root); src=root/'results/pregen_final_test_v1/acquisition'; out=root/'results/pregen_final_test_v1/evaluation';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return evaluate(root,src,out,workers)

def evaluate(root,src,out,workers):
    p=src/'Intervention_Acquisition.csv'; stamp=json.loads((src/'Complete.json').read_text());assert stamp['sha256']==D.filehash(p) and stamp['n']==32000 and stamp['unique_generations']>=0
    a=pd.read_csv(p,keep_default_na=False); plan=pd.read_csv(src/'Policy_Plan.csv',keep_default_na=False);keys=['model','heldout','id','method']
    assert len(a)==len(plan)==32000 and not a.duplicated(keys).any() and not plan.duplicated(keys).any()
    pd.testing.assert_frame_equal(a[plan.columns].sort_values(keys).reset_index(drop=True),plan.sort_values(keys).reset_index(drop=True),check_dtype=False)
    assert a.groupby(keys[:3]).size().eq(5).all(); assert a.action.isin(['Steering','HA','NOOP']).all()
    s=a[a.action=='Steering']; assert s.edit_key.nunique()==stamp['unique_generations'] and (s.predicted_utility>0).all(); assert np.allclose(s.predicted_utility,s.p_repair.astype(float)-s.lambda_harm*s.p_harm.astype(float))
    assert a.alert.eq(a.score>=a.threshold).all();g=a[a.method=='Gated'];h=a[a.method=='HA+'];assert g.loc[~g.alert,'action'].eq('NOOP').all() and h.loc[h.alert,'action'].eq('HA').all() and h.loc[~h.alert,'action'].isin(['NOOP','Steering']).all()
    cols=['model','id','layer','response','generated_tokens','prompt_tokens','generation_flops','gen_mode']
    assert s.groupby('edit_key')[cols].nunique().le(1).all().all()
    with sqlite3.connect((src/'generation.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as c:
        gen={k:json.loads(v) for k,v in c.execute('SELECT key,result FROM edits')}
    assert set(gen)==set(s.edit_key)
    for r in s.drop_duplicates('edit_key').itertuples():
        v=gen[r.edit_key];assert all(getattr(r,k)==v[k] for k in ['response','generated_tokens','prompt_tokens','generation_flops','gen_mode'])
    rows={r['id']:r for r in load_rows(root)}; bp=root/'results/baseline_v1/judging/Baseline_Judgments.csv'; base=pd.read_csv(bp,keep_default_na=False);assert len(base)==4000 and not base.duplicated(['model','id']).any()
    base=base[['model','id','response','outcome','correct']].rename(columns={'response':'original_response','outcome':'baseline_outcome','correct':'before'})
    a=a.merge(base,on=['model','id'],validate='many_to_one');assert a.baseline_response.eq(a.original_response).all();assert a.before.isin([True,False,0,1]).all();a['before']=a.before.astype(int)
    assert a.loc[a.action=='NOOP','response'].eq(a.loc[a.action=='NOOP','baseline_response']).all() and a.loc[a.action=='HA','response'].eq('ABSTAIN').all()
    detp=root/'results/detector_v4_joint/Frozen_Test_Predictions.csv'; det=pd.read_csv(detp).rename(columns={'outer_target':'heldout'});dkeys=['model','heldout','protocol','id'];assert len(det)==6400 and not det.duplicated(dkeys).any()
    a=a.merge(det[dkeys+['alert']],on=dkeys,validate='many_to_one',suffixes=('','_frozen'));assert len(a)==32000 and a.alert.eq(a.alert_frozen).all()
    a['ha_outcome']=[('AbsA' if rows[r.id]['answerable'] else 'AbsU') if r.alert else r.baseline_outcome for r in a.itertuples()]
    a['ha_correct']=a.ha_outcome.isin(['CorrectA','AbsU']).astype(int)
    sig=D.sha([stamp,D.filehash(bp),D.filehash(detp),digest(list(rows.values())),JUDGE,JUDGE_VERSION,SYSTEM,D.filehash(Path(__file__))]);db=D.DB(out/'judge.sqlite',sig)
    try:
        saved=db.read('edits');legacy={}
        for path,table,col in [(bp.parent/'judge_cache.sqlite','cache','key'),(root/'results/intervention_pilot_gen_v2/judge.sqlite','edits','key')]:
            if path.exists():
                with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as c:legacy.update({k:json.loads(v) for k,v in c.execute(f'SELECT {col},result FROM {table}')})
        mapping={};pending={};fresh=[]
        for r in s.drop_duplicates('edit_key').itertuples():
            row=rows[r.id];payload=judge_payload(row,r.response);k=digest([JUDGE_VERSION,JUDGE,SYSTEM,payload]);v=positive_exact(row,r.response)
            if v:k='exact:'+k
            mapping[r.edit_key]=k
            if k in saved or k in pending:continue
            known={'verdict':v,'reason':'Normalized positive exact match'} if v else legacy.get(k)
            if known is not None:
                val=parse_verdict(json.dumps(known),row['answerable']);val['judge_method']='python_exact' if v else 'prior_cache';saved[k]=val;fresh.append((k,val))
            else:pending[k]=(payload,row['answerable'])
        db.commit(fresh,[]);print(f'INTEGRITY PASS | 32000 decisions | {len(mapping)} generations | {len(pending)} unique API requests',flush=True)
        errors=[];start=time.monotonic();total=len(pending);completed=0
        if pending:
            api=get_key(root)
            def finish(k,val):
                val={**val,**parse_verdict(json.dumps(val),pending[k][1]),'judge_method':'deepseek'};db.commit([(k,val)],[]);saved[k]=val
            k=next(iter(pending));finish(k,request_judge(api,pending[k][0]));completed+=1
            with ThreadPoolExecutor(max_workers=workers) as pool:
                it=iter(x for x in pending if x!=k);futures={};fatal=False
                def submit():
                    key=next(it,None)
                    if key is not None:futures[pool.submit(request_judge,api,pending[key][0])]=key
                for _ in range(workers):submit()
                while futures:
                    ready,_=wait(futures,timeout=20,return_when=FIRST_COMPLETED)
                    for f in ready:
                        key=futures.pop(f)
                        try:finish(key,f.result());completed+=1
                        except Exception as e:errors.append({'judge_key':key,'error':str(e)[:300]});fatal|=isinstance(e,FatalJudgeError)
                        if not fatal:submit()
                    D.progress('FINAL JUDGE API',completed,total,start,0,f'errors={len(errors)}')
        missing=[{'edit_key':e,'judge_key':k} for e,k in mapping.items() if k not in saved];D.atomic_csv(out/'Unresolved.csv',pd.DataFrame(missing,columns=['edit_key','judge_key']));D.atomic_csv(out/'Judge_Errors.csv',pd.DataFrame(errors,columns=['judge_key','error']));assert not missing,'Unresolved judgments: rerun notebook to resume'
        states={e:outcome(rows[r.id]['answerable'],saved[mapping[e]]['verdict']) for e,r in ((r.edit_key,r) for r in s.drop_duplicates('edit_key').itertuples())}
        a['final_outcome']=[states[r.edit_key] if r.action=='Steering' else ('AbsA' if rows[r.id]['answerable'] else 'AbsU') if r.action=='HA' else r.baseline_outcome for r in a.itertuples()]
        a['judge_method']=[saved[mapping[r.edit_key]]['judge_method'] if r.action=='Steering' else 'deterministic_'+r.action for r in a.itertuples()]
        a['after']=a.final_outcome.isin(['CorrectA','AbsU']).astype(int)
        a['repair']=((a.before==0)&(a.after==1)).astype(int);a['harm']=((a.before==1)&(a.after==0)).astype(int);a['utility']=a.after-a.before;assert a.utility.eq(a.repair-a.harm).all()
        from .provail_common import MODELS
        cfgs={m:SimpleNamespace(**json.loads((Path('/root/rlads_models')/MODELS[m][0]/'config.json').read_text())) for m in MODELS}
        a['baseline_flops']=[logical_flops(cfgs[r.model],int(r.prompt_tokens),int(r.baseline_generated_tokens)) for r in a.itertuples()];a['prefill_flops']=[logical_flops(cfgs[r.model],int(r.prompt_tokens),1) for r in a.itertuples()];a['total_flops']=np.where(a.action.eq('HA'),a.prefill_flops,np.where(a.action.eq('Steering'),a.prefill_flops+a.generation_flops,a.baseline_flops))
        ref=a[a.method=='Independent'].copy(); direct=ref.copy();direct['method']='Direct QA';direct['after']=direct.before;direct['final_outcome']=direct.baseline_outcome;direct['action']='NOOP';ha=ref.copy();ha['method']='Hard Abstention';ha['after']=ha.ha_correct.astype(int);ha['final_outcome']=ha.ha_outcome;ha['action']=np.where(ha.alert,'HA','NOOP')
        for x in [direct,ha]:
            x['repair']=((x.before==0)&(x.after==1)).astype(int);x['harm']=((x.before==1)&(x.after==0)).astype(int);x['utility']=x.after-x.before;x['total_flops']=np.where(x.action.eq('HA'),x.prefill_flops,x.baseline_flops);x['generation_flops']=0
        allr=pd.concat([a,direct,ha],ignore_index=True)
        allr['initial_prefill_flops']=allr.prefill_flops
        allr['recompute_flops']=np.where(allr.action.eq('Steering'),pd.to_numeric(allr.get('recompute_flops',pd.Series(0,index=allr.index)),errors='coerce').fillna(0),0)
        allr['decode_flops']=allr.total_flops-allr.initial_prefill_flops-allr.recompute_flops
        allr['detector_used']=~allr.method.isin(['Direct QA','Independent','Unified w/o det.'])
        allr['predictor_used']=allr.method.isin(['Independent','Unified','Unified w/o det.']) | (allr.method.eq('Gated') & allr.alert) | (allr.method.eq('HA+') & ~allr.alert)
        assert (allr.decode_flops>=0).all()
        def summarize(g):
            from sklearn.metrics import f1_score
            mf=f1_score([not rows[i]['answerable'] for i in g.id],g.final_outcome.isin(['AbsA','AbsU']),average='macro',zero_division=0)
            n=len(g);b=g.before.sum();r=g.repair.sum();h=g.harm.sum();return dict(macro_f1=mf,n=n,baseline_accuracy=b/n,accuracy=g.after.mean(),delta_accuracy_pp=100*(r-h)/n,repairs=r,harms=h,repair_rate_all=r/n,harm_rate_all=h/n,conditional_repair=r/(n-b) if n>b else np.nan,conditional_harm=h/b if b else np.nan,steering_rate=g.action.eq('Steering').mean(),ha_rate=g.action.eq('HA').mean(),relative_flops=g.total_flops.sum()/g.baseline_flops.sum(),baseline_flops=g.baseline_flops.sum(),total_flops=g.total_flops.sum())
        for name,groups in [('Fold_Results',['model','protocol','heldout','method']),('Final_Results',['model','protocol','method']),('Benchmark_Results',['model','protocol','benchmark','method'])]:
            table=pd.DataFrame([{**dict(zip(groups,k)),**summarize(g)} for k,g in allr.groupby(groups)]);D.atomic_csv(out/(name+'.csv'),table)
        fold=pd.read_csv(out/'Fold_Results.csv');macro=fold.groupby(['model','protocol','method'],as_index=False)[['accuracy','macro_f1','relative_flops','steering_rate','ha_rate']].mean();D.atomic_csv(out/'Final_Results.csv',macro);D.atomic_csv(out/'All_Policy_Judgments.csv',allr);D.atomic_csv(out/'Outcome_Transitions.csv',allr.groupby(['model','protocol','heldout','method','baseline_outcome','final_outcome']).size().reset_index(name='n'));D.atomic_csv(out/'Final_Judgments.csv',a);D.atomic_json(out/'Complete.json',dict(n=len(a),unique_generations=len(mapping),judge=JUDGE,sha256=D.filehash(out/'Final_Judgments.csv'),signature=sig,flops_note='Analytical LLM FLOPs from partial or full fallback path; offline baseline reuse for NOOP; excludes detector/predictor overhead and offline parity checks.'))
        for name,tab,cols in [('Table2',macro,['model','protocol']),('Table16',fold[fold.model.eq('qwen')],['protocol','heldout']),('Table17',fold[fold.model.eq('llama')],['protocol','heldout'])]:
            wide=tab.pivot(index='method',columns=cols,values=['accuracy','macro_f1','relative_flops']);wide.to_csv(out/(name+'.csv'));wide.to_latex(out/(name+'.tex'),float_format='%.4f')
        from zipfile import ZipFile,ZIP_DEFLATED
        with ZipFile(out/'Judgments.zip','w',ZIP_DEFLATED) as z:
            for p in out.glob('*.csv'):z.write(p,p.name)
            z.write(out/'Complete.json','Complete.json')
        with ZipFile(root.parent/'ProVAIL_PreGen_Final_Test_Results.zip','w',ZIP_DEFLATED) as z:
            for p in list(out.glob('*.csv'))+list(out.glob('*.tex'))+list(out.glob('*.json'))+list(src.glob('*.json')):z.write(p,str(p.relative_to(root)))
        return pd.read_csv(out/'Final_Results.csv')
    finally:db.close()
