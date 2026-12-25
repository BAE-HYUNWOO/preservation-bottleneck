import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.preservation_bottleneck.data import load_hidden_registry, BENCHMARKS
from src.preservation_bottleneck.detector import predict, STAGES
from src.preservation_bottleneck.paths import RESULTS
from threadpoolctl import threadpool_limits
import json,zipfile

def main():
    reg=load_hidden_registry(); report=[]
    with threadpool_limits(1):
        for model,stage in STAGES.items():
            p=pd.read_csv(RESULTS/stage/'Predictions.csv')
            for fold in BENCHMARKS:
                g=p[(p.heldout==fold)&p.role.isin(['IID_Test','OOD_Test'])].reset_index(drop=True)
                assert len(g)==700 and g.id.is_unique,(model,fold,len(g))
                s,a=predict(model,fold,g.id.tolist(),reg)
                err=float(np.max(np.abs(s-g.score.to_numpy())))
                mismatch=int(np.sum(a!=g.alert.to_numpy(dtype=bool)))
                row=dict(model=model,fold=fold,n=len(g),max_error=err,alert_mismatch=mismatch,passed=err<=1e-5 and mismatch==0)
                report.append(row);print(row,flush=True)
    out=RESULTS.parent.parent/'ProVAIL_157C_Detector_Parity_Audit.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z: z.writestr('Parity.json',json.dumps(report,indent=2))
    print('[AUDIT]',out)
    assert all(r['passed'] for r in report),'Parity failed'
    print('[PASS] 5600 frozen detector predictions')
if __name__=='__main__': main()
