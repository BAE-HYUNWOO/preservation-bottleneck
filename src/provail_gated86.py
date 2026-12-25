from pathlib import Path
import pandas as pd
import hashlib, json, zipfile
ROOT=Path(__file__).resolve().parents[1]
KEY=['model','heldout','protocol','id']
METHODS=['Direct QA','Detector + HA','Fixed','Adaptive Binary','Adaptive Multiclass']
GOOD={'CorrectA','AbsU'}
LABELS=GOOD|{'WrongA','AbsA','AnsU','InvalidA','InvalidU'}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def run(root=ROOT):
    root=Path(root); out=root/'results/gated86_v1';out.mkdir(parents=True,exist_ok=True)
    paths=[root/'results'/f'frozen{i}_v1'/'Item_Results.csv' for i in (84,85)]
    det=root/'results/multi_detector_mlp64_v1/Predictions.csv'
    frames=[]
    for p in paths:
        status=json.loads((p.parent/'Status.json').read_text());check(len(status)==2 and all(v=='complete' for v in status.values()),f'Incomplete: {p}')
        frames.append(pd.read_csv(p,keep_default_na=False))
    x=pd.concat(frames,ignore_index=True);d=pd.read_csv(det,keep_default_na=False).rename(columns={'outer_target':'heldout'})
    d=d[(d.model=='llama')&(d.detector=='D1')&d.protocol.isin(['IID_Test','OOD_Test'])].copy()
    check(not d.duplicated(KEY).any(),'Duplicate D1 keys');check(not x.duplicated(KEY+['method']).any(),'Duplicate test keys')
    check(set(x.model)=={'llama'} and set(x.heldout)=={'squad2','repliqa','nq','musique'},'Wrong model/folds')
    check(set(x.method)==set(METHODS) and set(x.protocol)=={'IID_Test','OOD_Test'},'Wrong methods/protocols')
    check(set(x.before)|set(x.after)<=LABELS,'Unknown outcomes')
    check(set(d.pred)<= {'A','U'} and set(d.gold)<= {'A','U'},'Unknown detector labels')
    check(set(x.gold_a.astype(str))<= {'True','False'},'Unknown gold labels')
    x['gold_a']=x.gold_a.astype(str).eq('True')
    check(len(x)==16000 and len(d)==3200,'Unexpected row count')
    check(set(map(tuple,x[KEY].values))==set(map(tuple,d[KEY].values)),'Detector/test key mismatch')
    x=x.merge(d[KEY+['pred','gold','score_A','score_U']],on=KEY,validate='many_to_one')
    check(x.gold_a.eq(x.gold.eq('A')).all(),'Gold mismatch')
    for c in ['before','after']: check(x[c].str.endswith('A').eq(x.gold_a).all(),f'Outcome/gold mismatch {c}')
    check(x.groupby(KEY).before.nunique().eq(1).all(),'Baseline mismatch')
    check(x.groupby(KEY).method.nunique().eq(5).all(),'Missing method')
    direct=x[x.method=='Direct QA'];check(direct.before.eq(direct.after).all(),'Direct mismatch')
    ha=x[x.method=='Detector + HA']; expected=ha.before.where(ha.pred.eq('A'),ha.gold_a.map({True:'AbsA',False:'AbsU'}));check(ha.after.eq(expected).all(),'HA replay mismatch')
    for k,g in x.groupby(['heldout','protocol','method']): check(len(g)==(300 if k[1]=='IID_Test' else 500),f'Count mismatch {k}')
    x.to_csv(out/'Matched_Items.csv',index=False)
    allrows=[x.assign(policy=x.method)]
    for m in METHODS[2:]:
        g=x[x.method==m].copy()
        for gate in ['A','U']:
            t=g.copy();t['policy']=f'{gate}-only {m}';t['after']=t.after.where(t.pred.eq(gate),t.before);t['strength']=t.strength.where(t.pred.eq(gate),0);allrows.append(t)
        t=g.copy();t['policy']=f'HA(U)+{m}(A)';t['after']=t.after.where(t.pred.eq('A'),t.gold_a.map({True:'AbsA',False:'AbsU'}));t['strength']=t.strength.where(t.pred.eq('A'),0);allrows.append(t)
    y=pd.concat(allrows,ignore_index=True)
    def metrics(g):
        b=g.before.isin(GOOD);a=g.after.isin(GOOD);r=int((~b&a).sum());h=int((b&~a).sum());n=len(g)
        return dict(n=n,baseline_correct=int(b.sum()),baseline_wrong=int((~b).sum()),correct=int(a.sum()),accuracy=100*a.mean(),repair=r,harm=h,net=r-h,repair_rate=r/(~b).sum() if (~b).any() else None,harm_rate=h/b.sum() if b.any() else None,semantic_repair=int((g.before.eq('WrongA')&g.after.eq('CorrectA')).sum()),semantic_harm=int((g.before.eq('CorrectA')&g.after.eq('WrongA')).sum()),correct_to_abstain=int((g.before.eq('CorrectA')&g.after.eq('AbsA')).sum()))
    for name,cols in [('Fold',['model','heldout','protocol','policy']),('Overall',['model','protocol','policy']),('Subgroup',['model','protocol','policy','pred']),('Fold_Subgroup',['model','heldout','protocol','policy','pred'])]:
        rows=[dict(zip(cols,k),**metrics(g)) for k,g in y.groupby(cols)];pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    y.groupby(['model','heldout','protocol','policy','pred','before','after']).size().rename('n').reset_index().to_csv(out/'Transitions.csv',index=False)
    y[KEY+['policy','pred','gold_a','before','after','strength']].to_csv(out/'Policy_Items.csv',index=False)
    report={'status':'PASS','matched_test_rows':len(x),'unique_keys':len(d),'ha_replay':'PASS','inputs':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[det]+[p.parent/'Status.json' for p in paths]},'note':'Post-hoc gating; no retraining or generation. Overall pools fold instances, not unique questions.'}
    (out/'Audit.json').write_text(json.dumps(report,indent=2))
    target=root.parent/'ProVAIL_86_Detector_Gated_Results.zip';tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.is_file(): z.write(p,p.name)
        z.write(__file__,'provail_gated86.py')
    tmp.replace(target);print(pd.read_csv(out/'Overall.csv').to_string(index=False));print('AUDIT PASS',target)
if __name__=='__main__': run()
