from pathlib import Path
import sys,json,zipfile
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.preservation_bottleneck.paths import ROOT
from src.preservation_bottleneck import baselines,statistics,flops
O=ROOT/'results/analysis157e'; O.mkdir(parents=True,exist_ok=True)
summary={}
for m in ['llama','qwen']:
    for f in ['musique','nq','repliqa','squad2']:
        for method in baselines.METHODS:
            d=baselines.load_test(m,f,method)
            assert d.outcome.isin(['CorrectA','AbsU','WrongA','AbsA','AnsU','InvalidA','InvalidU']).all()
            summary[f'{m}/{f}/{method}']=len(d)
print('[PASS] External records',sum(summary.values()),flush=True)
statistics.run(); flops.run()
ref=ROOT/'configs/analysis_reference'
for name in ['Prevalence_CI','Crossover_CI','CAA_Paired_CI','Oracle_CI','Direction_Metrics','Recomputed_FLOPs']:
    a=pd.read_csv(O/(name+'.csv')); b=pd.read_csv(ref/(('ProVAIL_149_' if name=='Recomputed_FLOPs' else '')+name+'.csv'))
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-8,atol=1e-10)
    summary[name]='PASS'; print('[PASS]',name,flush=True)
with zipfile.ZipFile(ROOT.parent/'ProVAIL_157E_Analysis_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('Summary.json',json.dumps(summary,indent=2))
    for p in O.glob('*.csv'): z.write(p,p.name)
print('[COMPLETE]')
