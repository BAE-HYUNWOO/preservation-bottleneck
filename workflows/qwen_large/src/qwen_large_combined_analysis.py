from pathlib import Path
import hashlib,json,zipfile
import numpy as np,pandas as pd

def analyze(core,ext,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 a=pd.concat([core[core.role=='OOD_Test'].assign(weight=1.),ext.assign(weight=.25)],ignore_index=True)
 assert not a.duplicated(['heldout','id','method']).any()
 assert a.groupby('method').size().eq(4800).all() and a.id.nunique()==2400
 assert a.groupby(['method','id']).weight.sum().eq(1).all()
 for c in ['correct','baseline_correct','matched','full','answerable']:
  assert a[c].isin([True,False]).all();a[c]=a[c].astype(bool)
 a['repair']=~a.baseline_correct&a.correct;a['harm']=a.baseline_correct&~a.correct
 a['domain']=np.where(a.role=='External','External','Core')
 rng=np.random.default_rng(42); B=50000
 metrics=[];hdr=[];prev=[];cross=[]
 groups=[('Combined',a),('Core',a[a.domain=='Core']),('External',a[a.domain=='External'])]+list(a.groupby('benchmark'))
 def boot(x):
  # x indexed by unique question; resample within benchmark and gold label
  arr=x.to_numpy(float); total=np.zeros((B,arr.shape[1]))
  for _,ix in x.groupby(level=['benchmark','answerable']).indices.items():
   for j in range(0,B,500):
    k=min(500,B-j); total[j:j+k]+=arr[np.asarray(ix)[rng.integers(len(ix),size=(k,len(ix)))]].sum(1)
  return total
 for name,g in groups:
  for m,t in g.groupby('method'):
   w=t.weight; n=w.sum();metrics.append(dict(group=name,method=m,n=n,accuracy=(w*t.correct).sum()/n,repair=(w*t.repair).sum(),harm=(w*t.harm).sum(),net=(w*(t.repair.astype(int)-t.harm.astype(int))).sum()))
  for m in ['Adaptive','AdaptivePenalty']:
   t=g[g.method==m].copy();t['H']=t.baseline_correct&~t.correct;t['M']=~t.baseline_correct&~t.correct&t.matched;t['S']=t.full&~t.matched
   assert np.array_equal(t.H.astype(int)+t.M.astype(int)+t.S.astype(int),t.full.astype(int)-t.correct.astype(int))
   x=t.assign(**{c:t[c]*t.weight for c in ['H','M','S']}).groupby(['benchmark','answerable','id'])[['H','M','S']].sum(); h,mm,s=x.sum(); z=boot(x); den=z[:,0]+z[:,1]; ratio=np.divide(z[:,0],den,out=np.full(B,np.nan),where=den>0); lo,hi=np.nanquantile(ratio,[.025,.975]);p=(1+np.sum((z[:,0]-z[:,1])<=0))/(B+1)
   hdr.append(dict(group=name,method=m,H=h,M=mm,S=s,HDR=h/(h+mm),CI_low=lo,CI_high=hi,bootstrap_tail=p,valid_draws=int(np.isfinite(ratio).sum())))
  for m in ['HA_U+Fixed_A','HA_U+Adaptive_A','HA_U+AdaptivePenalty_A']:
   t=g[g.method.isin([m,'Detector+HA'])].copy();t['v']=t.correct*t.weight
   x=t.groupby(['benchmark','answerable','id','method']).v.sum().unstack(); assert x.notna().all().all();d=x[m]-x['Detector+HA']; y=d.index.get_level_values('answerable'); q=pd.DataFrame({'A':d*(y==True),'U':d*(y==False)},index=d.index); na=sum(y);nu=len(y)-na; da,du=q.sum()/[na,nu]; z=boot(q)/[na,nu]; delta=z.mean(1); lo,hi=np.quantile(delta,[.025,.975]); root=lambda aa,uu:np.divide(-aa,uu-aa,out=np.full_like(np.asarray(aa,dtype=float),np.nan),where=np.abs(uu-aa)>1e-12); r=float(root(da,du)); rr=root(z[:,0],z[:,1]); valid=rr[(rr>=0)&(rr<=1)]; cross.append(dict(group=name,method=m,delta_A=da,delta_U=du,delta_balanced=(da+du)/2,CI_low=lo,CI_high=hi,crossover=r if 0<=r<=1 else np.nan,crossover_CI_low=np.quantile(valid,.025) if len(valid) else np.nan,crossover_CI_high=np.quantile(valid,.975) if len(valid) else np.nan,crossover_valid_fraction=len(valid)/B))
   for p in np.linspace(.1,.9,17):
    v=(1-p)*z[:,0]+p*z[:,1];l,u=np.quantile(v,[.025,.975]);prev.append(dict(group=name,method=m,prevalence=p,delta=(1-p)*da+p*du,CI_low=l,CI_high=u))
 h=pd.DataFrame(hdr);h['holm_external_replication']=np.nan
 ix=h.index[h.group.isin(['newsqa','qasper'])]; order=h.loc[ix,'bootstrap_tail'].sort_values().index;h.loc[order,'holm_external_replication']=np.minimum(1,np.maximum.accumulate(h.loc[order,'bootstrap_tail'].to_numpy()*np.arange(len(order),0,-1)))
 for name,t in [('Metrics',pd.DataFrame(metrics)),('HDR',h),('Prevalence',pd.DataFrame(prev)),('Crossover',pd.DataFrame(cross))]:t.to_csv(out/(name+'.csv'),index=False)
 t=pd.DataFrame(metrics).pivot(index='method',columns='group',values='accuracy')*100
 (out/'Accuracy.tex').write_text(t.to_latex(float_format='%.2f'))
 (out/'Audit.json').write_text(json.dumps(dict(status='PASS',unique_questions=2400,fold_items=4800,bootstrap=B,seed=42,external_weight=.25,holm_family='Qwen8 external two benchmarks x two adaptive policies; replication only',tail_note='bootstrap tail probability, not exact null test',crossover_ci='conditional on in-range crossing'),indent=2))
 print(t.to_string());print(h.to_string(index=False))

def run(root=None):
 root=Path(root or Path(__file__).resolve().parents[1]);r=root/'results/qwen8';out=r/'analysis26'; paths=[r/'hybrid13/Combined_Predictions.csv',r/'external_hybrid25/Combined_Predictions.csv'];analyze(*(pd.read_csv(p) for p in paths),out);(out/'Inputs.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2)); target=root.parent/'Qwen3_8B_26_Analysis_Audit.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():z.write(p,p.name)
  z.write(__file__,'src/qwen_large_combined_analysis.py')
 print('COMPLETE',target)
