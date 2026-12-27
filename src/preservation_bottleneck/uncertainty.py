import pandas as pd
import numpy as np
from pathlib import Path

def benchmark_hdr(x,data):
    keys=['model','heldout','id','benchmark']
    x=x[x.external & (x.role=='OOD_Test') & x.method.isin(['Adaptive','AdaptivePenalty'])]
    y=pd.read_parquet(Path(data)/'oracle/directional_items.parquet'); y=y[y.external & (y.oracle=='Abstention_matched')]
    d=x.merge(y[keys+['base','success','weight']],on=keys,validate='many_to_one',suffixes=('','_oracle'));assert len(d)==len(x) and (d.weight==.25).all() and (d.weight_oracle==.25).all();assert (d.success>=d.correct).all();d['H']=d.base & ~d.correct;d['M']=~d.base & d.success & ~d.correct;assert ((d.H.astype(int)+d.M.astype(int))==(d.success.astype(int)-d.correct.astype(int))).all()
    rng=np.random.default_rng(42);rows=[];B=50000
    for (m,b,p),g in d.groupby(['model','benchmark','method']):
     assert len(g)==1600 and g.id.nunique()==400 and (g.groupby('id').heldout.nunique()==4).all(); assert (g.groupby('id').answerable.nunique()==1).all()
     a=g.groupby(['answerable','id'])[['H','M','correct','success']].mean(); assert len(a.loc[True])==len(a.loc[False])==200
     t=a.sum().to_numpy(); sim=np.zeros((B,4))
     for s in [False,True]:
      v=a.loc[s].to_numpy();
      for start in range(0,B,1000):sim[start:start+1000]+=v[rng.integers(0,len(v),(min(1000,B-start),len(v)))].sum(axis=1)
     h,miss,pc,oc=t; den=sim[:,0]+sim[:,1]; hdr=np.divide(sim[:,0],den,out=np.full(B,np.nan),where=den>0)*100; gap=den/4; diff=sim[:,0]-sim[:,1]; obs=h-miss
     # centered bootstrap test of H-M > 0, null boundary 0
     pv=(1+np.sum(diff-obs>=obs))/(B+1)
     lo,hi=np.nanpercentile(hdr,[2.5,97.5]);gl,gh=np.percentile(gap,[2.5,97.5]);rows.append(dict(model=m,benchmark=b,policy=p,N=400,H=h,M=miss,policy_acc=pc/4,oracle_acc=oc/4,gap_pp=(h+miss)/4,gap_lo=gl,gap_hi=gh,HDR=100*h/(h+miss),HDR_lo=lo,HDR_hi=hi,p_one_sided=pv))
    out=pd.DataFrame(rows); mask=out.policy=='Adaptive'; ids=out.loc[mask,'p_one_sided'].sort_values().index;out['p_holm_primary']=np.nan;out.loc[ids,'p_holm_primary']=np.minimum(1,np.maximum.accumulate(out.loc[ids,'p_one_sided'].to_numpy()*np.arange(len(ids),0,-1)));return out
