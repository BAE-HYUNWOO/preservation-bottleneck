import hashlib
import joblib
import numpy as np
import pandas as pd
from .paths import ARTIFACTS
from .activations import pooled

STAGES={'llama':'detector100_v1','qwen':'detector_qwen123_v1'}

def load_probe(model, fold):
    root=ARTIFACTS/'frozen'/model/'detector'
    row=pd.read_csv(root/'Frozen_Selections.csv').set_index('heldout').loc[fold]
    path=root/fold/'Frozen_Probe.joblib'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row.sha256: raise ValueError('Frozen hash mismatch')
    return row,joblib.load(path)

def predict(model, fold, ids, registry=None):
    row,pack=load_probe(model,fold)
    x=pooled(model,ids,int(row.layer),row.scope,pack.get('pooling','mean'),registry)
    z=(x-pack['mu'])/pack['sd']
    if pack.get('transformer') is not None: z=pack['transformer'].transform(z)
    score=pack['clf'].predict_proba(z)[:,1]
    return score,score>=pack['threshold']
