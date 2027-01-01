from pathlib import Path
import json, zipfile, hashlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

METHODS=['HA_U+AdaptivePenalty_A','Fixed','Adaptive','Detector+HA']

def analyze(d,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42); B=10000
    def ci(x): return np.quantile(x,[.025,.975])
    def boot(d,cols):
        sums=[]; counts=[]
        for _,g in d.groupby(['benchmark','answerable']):
            a=g.groupby('id')[cols].sum().to_numpy(); c=g.groupby('id').size().to_numpy(); n=len(c)
            ss=[]; cc=[]
            for i in range(0,B,100):
                idx=rng.integers(0,n,(min(100,B-i),n)); ss.append(a[idx].sum(1)); cc.append(c[idx].sum(1))
            sums.append(np.concatenate(ss)); counts.append(np.concatenate(cc))
        return np.sum(sums,axis=0)/np.sum(counts,axis=0)[:,None]
    assert len(d)==44800 and not d.duplicated(['role','heldout','id','method']).any()
    prev=[]; cross=[]; pairs=[]; dec=[]
    for role,g in d.groupby('role'):
        w=g.pivot(index=['heldout','id','benchmark','answerable'],columns='method',values='correct').reset_index()
        assert len(w)==({'IID_Test':1200,'OOD_Test':1600}[role]) and not w.isna().any().any()
        for method in METHODS:
            w['delta']=w[method].astype(float)-w['Detector+HA'].astype(float)
            a=w[w.answerable]; u=w[~w.answerable]; da=a.delta.mean(); du=u.delta.mean(); ba=boot(a,['delta'])[:,0]; bu=boot(u,['delta'])[:,0]
            for p in np.arange(.1,.901,.05):
                lo,hi=ci((1-p)*ba+p*bu); prev.append(['qwen8',role,method,p,(1-p)*da+p*du,lo,hi])
            valid=ba*bu<0; roots=-ba[valid]/(bu[valid]-ba[valid]); lo,hi=ci(roots) if len(roots) else (np.nan,np.nan)
            cross.append(['qwen8',role,method,-da/(du-da) if da*du<0 else np.nan,lo,hi,valid.mean()])
        for method in [m for m in g.method.unique() if m not in ['Oracle','MatchedOracle','Detector+HA']]:
            y=w[method].astype(bool); c=w['Detector+HA'].astype(bool); w['delta']=y.astype(float)-c.astype(float); x=int((y&~c).sum()); t=int((~y&c).sum()); lo,hi=ci(boot(w,['delta'])[:,0]); pairs.append(['qwen8',role,method,len(w),w.delta.mean(),lo,hi,x,t,binomtest(x,x+t).pvalue if x+t else 1])
        for method in ['Adaptive','AdaptivePenalty']:
            q=g[g.method.eq(method)].copy(); q['H']=q.baseline_correct&~q.correct; q['M']=~q.baseline_correct&~q.correct&q.matched; q['S']=q.full&~q.matched
            assert (q.H.astype(int)+q.M.astype(int)+q.S.astype(int)).eq(q.full.astype(int)-q.correct.astype(int)).all()
            for group,sub in [('heldout',q.groupby('heldout')),('benchmark',q.groupby('benchmark')),('all',[('all',q)])]:
                for name,s in sub:
                    h,m,ss=map(int,s[['H','M','S']].sum()); dec.append(['qwen8',role,method,group,name,len(s),h,m,ss,h/(h+m) if h+m else np.nan,s.correct.mean(),s.matched.mean(),s.full.mean()])
    for name,rows,cols in [('Prevalence_CI',prev,'model role method prevalence delta lo hi'),('Crossover_CI',cross,'model role method crossover lo hi crossing_fraction'),('HA_Paired_CI',pairs,'model role method n delta lo hi ours_only ha_only mcnemar_p'),('Oracle_Decomposition_Detail',dec,'model role method grouping group n H M S HDR accuracy matched_accuracy full_accuracy')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{name}.csv',index=False)
    print(pd.DataFrame(cross,columns='model role method crossover lo hi crossing_fraction'.split()).to_string(index=False))

def run(root=None):
    root=Path(root or Path(__file__).resolve().parents[1]); source=root/'results/qwen8/hybrid13/Combined_Predictions.csv'; out=root/'results/qwen8/analysis14'; analyze(pd.read_csv(source),out)
    (out/'Audit.json').write_text(json.dumps({'status':'PASS','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'bootstrap':10000,'seed':42,'gpu_generations':0,'api_calls':0,'mcnemar':'row-level exact; IID repeated IDs may violate independence; descriptive only','external_controls':'not included'},indent=2))
    archive=root.parent/'Qwen3_8B_14_Analysis_Audit.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.csv'): z.write(p,p.name)
        z.write(out/'Audit.json','Audit.json'); z.write(__file__,'src/qwen_large_core_analysis.py')
    print('COMPLETE',archive)
