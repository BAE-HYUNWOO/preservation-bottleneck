from pathlib import Path
import pandas as pd, numpy as np, json, time, zipfile, os, subprocess, hashlib
from src import provail_training62 as P
A=P.A; D=P.D

def run(root):
 root=Path(root); start=time.monotonic(); out=root/'results/preflight83_v1';out.mkdir(parents=True,exist_ok=True)
 c=pd.read_csv(root/'audit/83_Candidate_Sets.csv'); md=pd.DataFrame(A.load_rows(root));parts,_=P.partitions(md)
 wanted={}; report=[]; errors=[]
 for m,l,scope in [('llama',14,'Q1+T'),('qwen',18,'T')]:
  hp,recs,lookup=A.load_model_inputs(root,m); k=A.MODELS[m][3];pos=A.scopes(k)[scope];idx=[j+k+3 for j in pos]
  for h in ('squad2','repliqa','nq','musique'):
   q=md.iloc[parts[h]['Train']];va=md.iloc[parts[h]['Validation']];assert not set(q.id)&set(va.id)
   strengths=list(map(float,c[(c.model==m)&(c.heldout==h)&(c.k==6)].iloc[0].strengths.split(';')))
   v,n=A.bank(root,m,h,l); src=root/'results/repair63_v2/full/llama_L14_Q1+T'/h/'Judgments.csv' if m=='llama' and h in ('squad2','repliqa') else root/'results/final73_v1'/m/h/'train/Judgments.csv'
   j=pd.read_csv(src,keep_default_na=False);j=j[j.role.eq('Train')];assert set(j.id)==set(q.id)
   for s in strengths:
    if not s:continue
    delta=D.delta(v[0],n,idx,-1,s);assert np.isfinite(delta).all()
    keys={D.edit_key(m,l,i,pos,delta) for i in q.id};assert len(keys)==len(q)
    old=set(j[j.strength.round(2).eq(s)].edit_key)&keys
    wanted[(m,h,s)]=(keys,old)
 allkeys=set().union(*(v[0] for v in wanted.values())); found={}; conflicts=set(); scanned=[]
 for path in (root/'results').rglob('*.csv'):
  if path.name not in ('Acquisition.csv','Judgments.csv','Labels.csv','Action_Bank.csv','Validation_Bank.csv','Test_Results.csv'):continue
  try:
   cols=pd.read_csv(path,nrows=0).columns
   if not {'edit_key','response'}<=set(cols):continue
   count=0
   for chunk in pd.read_csv(path,usecols=['edit_key','response'],keep_default_na=False,chunksize=50000):
    for r in chunk[chunk.edit_key.isin(allkeys)].itertuples():
     if r.edit_key in found and found[r.edit_key]!=r.response:conflicts.add(r.edit_key)
     else:found[r.edit_key]=r.response
     count+=1
   scanned.append(dict(path=str(path.relative_to(root)),matches=count))
  except Exception as e:errors.append(dict(path=str(path),error=repr(e)))
 good=set(found)-conflicts
 for (m,h,s),(keys,old) in wanted.items():
  report.append(dict(model=m,heldout=h,strength=s,n=len(keys),bank=len(old),csv_response_reuse=len(keys&good),conflicts=len(keys&conflicts),missing_csv=len(keys-good)))
 t=pd.DataFrame(report);t.to_csv(out/'Cache_Coverage.csv',index=False);pd.DataFrame(scanned).to_csv(out/'Scanned.csv',index=False);(out/'Errors.json').write_text(json.dumps(errors,indent=2))
 system={'cpu_count':os.cpu_count(),'affinity':len(os.sched_getaffinity(0)),'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,'meminfo':Path('/proc/meminfo').read_text().splitlines()[:3],'gpu':subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv'),'elapsed_seconds':time.monotonic()-start,'unique_keys':len(allkeys),'unique_missing_csv':len(allkeys-good),'conflicts':len(conflicts)}
 (out/'System.json').write_text(json.dumps(system,indent=2));print(t.to_string(index=False));print(system)
 with zipfile.ZipFile(root.parent/'ProVAIL_83_Preflight_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,f.name)
  for f in (root/'src').glob('provail*.py'):z.write(f,'src/'+f.name)
 print('AUDIT COMPLETE',flush=True)
