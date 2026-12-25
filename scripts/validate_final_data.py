import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from preservation_bottleneck.data import load_dataset,load_manifest,load_hidden_registry,load_judgments
import h5py
import numpy as np

d=load_dataset(); print('[PASS] Dataset',len(d),flush=True)
m=load_manifest(d); print('[PASS] Manifest',len(m),flush=True)
j=load_judgments(d); print('[PASS] Judgments',len(j),flush=True)
r=load_hidden_registry(d)
for path,g in r.groupby('path'):
    with h5py.File(path,'r') as h:
        ids=h['id']; done=h['done']; states=h['hidden_states']
        model=g.model.iloc[0]
        expected=(36,12,2560) if model=='qwen' else (28,8,3072)
        assert states.shape[1:]==expected,(path,states.shape)
        for row in g.itertuples():
            value=ids[row.row]
            if isinstance(value,bytes): value=value.decode()
            assert value==row.id and bool(done[row.row]),(path,row.row)
    print('[PASS] Hidden',model,len(g),Path(path).parent.parent.name,flush=True)
print('[COMPLETE] 7200 hidden references verified; no tensor bulk read')
