import numpy as np

def scopes(k):
    return {**{f"Q{i}":tuple(range(-k-i,-k)) for i in range(1,4)},
            **{f"T{i}":tuple(range(-i,0)) for i in range(1,k)},
            "T":tuple(range(-k,0)),
            **{f"Q{i}+T":tuple(range(-k-i,0)) for i in range(1,4)}}

def unit(x):
    x=np.asarray(x,np.float32)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError("Degenerate direction; cannot silently omit an action")
    return x/n

def contrast(x,ds,pos,neg,d,support,min_contrast):
    v=np.zeros(x.shape[1:],np.float32)
    for dom in sorted(set(ds)):
        p=(ds==dom)&pos; q=(ds==dom)&neg
        ok=min(p.sum(),q.sum())>=min_contrast
        support.append(dict(direction=d,benchmark=dom,pos=int(p.sum()),neg=int(q.sum()),eligible=bool(ok)))
        if ok: v+=x[p].mean(0)-x[q].mean(0)
    return unit(v)

def delta(v,n,idx,sign,strength):
    scale=np.array([sign*strength*float(n[j])/np.sqrt(len(idx)) for j in idx],np.float32)
    return np.ascontiguousarray(v[list(idx)]*scale[:,None],np.float32)


def load_direction(model, fold, seed=None):
    import pandas as pd
    from .paths import ARTIFACTS

    root = ARTIFACTS / "frozen" / model
    row = pd.read_csv(
        root / "adaptive" / "Frozen_Selections.csv"
    ).set_index("heldout").loc[fold]

    prefix = f"{fold}_{int(row.layer)}"

    with np.load(
        root / "directions" / "Directions.npz",
        allow_pickle=False
    ) as bank:
        v = bank[prefix + "_v"]
        n = bank[prefix + "_n"]

    if seed is not None:
        with np.load(
            root / "directions" / "Random_Directions.npz",
            allow_pickle=False
        ) as bank:
            v = bank[f"{prefix}_{seed}"]

    return row, v, n
