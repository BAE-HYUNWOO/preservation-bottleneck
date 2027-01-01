from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from .paths import ROOT

def run(root=ROOT, output=None):
    R=Path(root); O=Path(output or R/'results/analysis157e'); O.mkdir(parents=True,exist_ok=True)
    B=10000; rng=np.random.default_rng(42)
    bank=R/'data/banks'
    def read(z,n):
        if z in ('116_Combined','142_Qwen_Full'):
            m='llama' if z=='116_Combined' else 'qwen'
            return pd.read_parquet(bank/f'predictions_{m}.parquet')
        if z=='125_External_Baselines':
            _,m,fold,method,_,_=n.split('/')
            d=pd.read_parquet(bank/'external.parquet')
            d=d[(d.model==m)&(d.heldout==fold)&(d.method==method)].copy()
            assert len(d)==700 and d.id.is_unique
            return d.rename(columns={'after':'outcome'})
        stage,m=z.split('_')
        if n=='Oracle_Predictions.csv':
            return pd.read_parquet(bank/'controls'/f'oracle_{m}.parquet')
        prefix={'150':'reverse150','151':'random151'}[stage]
        return pd.read_csv(bank/'controls/metadata'/f'{prefix}_{m}_v1'/n)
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
    prev=[]; cross=[]; pairs=[]; oracle=[]; dirs=[]
    for m,z in [('llama','116_Combined'),('qwen','142_Qwen_Full')]:
     d=read(z,'Combined_Predictions.csv'); print(m,d.shape)
     for role,g in d.groupby('role'):
      w=g.pivot(index=['heldout','id','benchmark','answerable'],columns='method',values='correct').reset_index(); assert len(w)==(1200 if role=='IID_Test' else 1600)
      methods=['HA_U+AdaptivePenalty_A','Fixed','Adaptive','Detector+HA'];
      for method in methods:
       w['delta']=w[method].astype(float)-w['Detector+HA'].astype(float)
       a=w[w.answerable]; u=w[~w.answerable]; da=a.delta.mean();du=u.delta.mean(); ba=boot(a,['delta'])[:,0];bu=boot(u,['delta'])[:,0]
       for p in np.arange(.1,.901,.05):
        lo,hi=ci((1-p)*ba+p*bu);prev.append([m,role,method,p,(1-p)*da+p*du,lo,hi])
       valid=(ba*bu<0); roots=-ba[valid]/(bu[valid]-ba[valid]); lo,hi=ci(roots) if len(roots) else (np.nan,np.nan);cross.append([m,role,method,-da/(du-da) if da*du<0 else np.nan,lo,hi,valid.mean()])
      cs=[]
      for f in w.heldout.unique():
       c=read('125_External_Baselines',f'full/{m}/{f}/CAA/Test/Judgments.csv'); assert c.id.is_unique;cs.append(c.assign(heldout=f,caa=c.outcome.isin(['CorrectA','AbsU']))[['heldout','id','caa']])
      w=w.merge(pd.concat(cs),on=['heldout','id'],validate='one_to_one'); assert len(w)==(1200 if role=='IID_Test' else 1600)
      for method in methods:
       y=w[method].astype(bool); c=w.caa; w['delta']=y.astype(float)-c.astype(float); x=(y&~c).sum(); t=(~y&c).sum();lo,hi=ci(boot(w,['delta'])[:,0]);pairs.append([m,role,method,len(w),w.delta.mean(),lo,hi,x,t,binomtest(x,x+t).pvalue if x+t else 1])
      q=read(f'152_{m}','Oracle_Predictions.csv');q=q[q.role==role].pivot(index=['heldout','id'],columns='method',values='correct').reset_index().merge(w[['heldout','id','benchmark','answerable']],on=['heldout','id'],validate='one_to_one');assert len(q)==len(w)
      for mode in ['full','matched']:
       q['delta']=q[f'Bidirectional_{mode}'].astype(float)-q[f'Abstention_{mode}'].astype(float);lo,hi=ci(boot(q,['delta'])[:,0]);oracle.append([m,role,mode,len(q),q.delta.mean(),lo,hi])
     for stage in [150,151]:
      x=read(f'{stage}_{m}','Metrics.csv');x['stage']=stage;dirs.append(x)
    for name,rows,cols in [('Prevalence_CI',prev,'model role method prevalence delta lo hi'),('Crossover_CI',cross,'model role method crossover lo hi crossing_fraction'),('CAA_Paired_CI',pairs,'model role method n delta lo hi ours_only caa_only mcnemar_p'),('Oracle_CI',oracle,'model role mode n delta lo hi')]:
     pd.DataFrame(rows,columns=cols.split()).to_csv(O/f'{name}.csv',index=False)
    pd.concat(dirs).to_csv(O/'Direction_Metrics.csv',index=False)
