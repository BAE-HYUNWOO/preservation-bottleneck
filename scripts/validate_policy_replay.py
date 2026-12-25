import sys,json,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.preservation_bottleneck.paths import ROOT,RESULTS
from src.preservation_bottleneck.policies import combine
from src.preservation_bottleneck.evaluation import summarize
from src.preservation_bottleneck.adaptive import predict
from src.preservation_bottleneck.activations import pooled
import joblib,numpy as np
rows=[]
for model,base,final,det in [('llama','full115_v1','full116_pilot_v1','detector100_v1'),('qwen','full142_qwen_v1','full142_qwen_v1','detector_qwen123_v1')]:
    p=pd.read_csv(RESULTS/base/'Predictions.csv'); p=p[p.role.isin(['IID_Test','OOD_Test'])]
    if model=='llama': p=pd.concat([p,pd.read_csv(RESULTS/final/'Pilot_Predictions.csv')],ignore_index=True)
    d=pd.read_csv(RESULTS/det/'Predictions.csv'); a=combine(p,d)
    ref=pd.read_csv(RESULTS/final/'Combined_Predictions.csv')
    keys=['heldout','id','role','method']; cols=['correct','strength','intervention','repair','harm']
    pd.testing.assert_frame_equal(a.set_index(keys)[cols].sort_index(),ref.set_index(keys)[cols].sort_index(),check_dtype=False)
    rows.append(dict(model=model,policy_rows=len(a),policy_parity='PASS'))
    print('[PASS]',model,len(a),'policy rows',flush=True)
    for s in pd.read_csv(RESULTS/base/'Frozen_Selections.csv').itertuples():
        b=joblib.load(RESULTS/base/'models'/f'{s.heldout}_K{s.K}.joblib')
        g=p[(p.heldout==s.heldout)&(p.method=='Adaptive')].sort_values('id'); ids=g.id.tolist()
        X=pooled(model,ids,int(s.layer),s.scope)
        for method,w in [('Adaptive',0),('AdaptivePenalty',s.weight)]:
            target=p[(p.heldout==s.heldout)&(p.method==method)].set_index('id').loc[ids,'strength'].to_numpy()
            actual=predict(b,X,w,s.peak)
            assert np.allclose(actual,target,rtol=0,atol=1e-9),(model,s.heldout,method,int((abs(actual-target)>1e-9).sum()))
        rows.append(dict(model=model,fold=s.heldout,adaptive_rows=2*len(ids),adaptive_parity='PASS'))
        print('[PASS]',model,s.heldout,'adaptive',flush=True)
    del a,ref,p,d
out=ROOT.parent/'ProVAIL_157D_Parity_Audit.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('Summary.json',json.dumps(rows,indent=2))
print('[AUDIT]',out)
