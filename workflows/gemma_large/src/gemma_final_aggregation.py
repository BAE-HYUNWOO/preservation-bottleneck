from pathlib import Path
import zipfile,json
import pandas as pd
R=Path('/root/autodl-tmp/preservation-bottleneck')
def run():
 stages=['16_metrics','18a','18b_judging','18c_metrics','18d_metrics','18e','18e_judging']
 audits=['Gemma12B_18A_FLOPs_Audit.zip','Gemma12B_18B_Judging_Audit.zip','Gemma12B_18C_Oracle_Audit.zip','Gemma12B_18D_Oracle_Audit.zip','Gemma12B_18E_Generation_Audit.zip','Gemma12B_18E_Judging_Audit.zip']
 for name in audits:
  p=R.parent/name
  assert p.is_file(),p
  with zipfile.ZipFile(p) as z: assert z.testzip() is None,p
 out=R.parent/'Gemma12B_18F_Final_Results_Audit.zip'
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for name in audits:z.write(R.parent/name,'audits/'+name)
  for p in (R/'results').glob('gemma12b_stage*'):
   for x in p.glob('*'):
    if x.is_file() and x.suffix in {'.csv','.json','.jsonl','.npz'}:z.write(x,str(x.relative_to(R)))
  z.writestr('Summary.json',json.dumps({'status':'PACKAGED','note':'Source metrics retained; no new gap decomposition computed','audits':audits},indent=2))
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 print('AUDIT:',out)
