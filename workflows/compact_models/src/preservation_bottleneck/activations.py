import numpy as np
import h5py
from .steering import scopes
from .data import load_hidden_registry

SHAPES = {'llama': (28,8,3072), 'qwen': (36,12,2560)}

def pooled(model, ids, layer, scope, mode='mean', registry=None):
    ids=list(ids)
    if len(set(ids))!=len(ids): raise ValueError('Duplicate IDs')
    layers, positions, width=SHAPES[model]
    if not 0<=layer<layers: raise ValueError('Invalid layer')
    pos=list(scopes(positions-3)[scope])
    if mode not in ('mean','max','last'): raise ValueError(mode)
    r=load_hidden_registry() if registry is None else registry
    r=r[(r.model==model)&r.id.isin(ids)]
    if len(r)!=len(ids) or set(r.id)!=set(ids): raise ValueError('Registry coverage')
    ix={v:i for i,v in enumerate(ids)}
    out=np.empty((len(ids),width),np.float32)
    for path,g in r.groupby('path'):
        g=g.sort_values('row')
        with h5py.File(path,'r') as h:
            if tuple(h['hidden_states'].shape[1:])!=SHAPES[model]: raise ValueError(path)
            for start in range(0,len(g),64):
                b=g.iloc[start:start+64]; rows=b.row.astype(int).tolist()
                if list(h['id'].asstr()[rows])!=b.id.tolist() or not h['done'][rows].all(): raise ValueError('Hidden identity')
                x=h['hidden_states'][rows,layer,:,:].astype(np.float32)[:,pos,:]
                if not np.isfinite(x).all(): raise ValueError('Nonfinite hidden')
                out[[ix[v] for v in b.id]]=x.mean(1) if mode=='mean' else x.max(1) if mode=='max' else x[:,-1,:]
    return out
