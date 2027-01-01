"""102B proxy and position-wise source-only screening design (no model imports)."""
import hashlib, json, math, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DOMAINS=("musique","nq","repliqa","squad2")
DEFAULT_LAYERS={"qwen":[8],"llama":[4]}
DIRECTIONS=tuple(f"D{i}" for i in range(1,9))
EPS=.05
STRENGTH=.75
DATA_HASH="891b28fb8abd5dc8a59a019ad3ae0b27f289c572844696d68aa34ac70ea73cba"
# Exact 93B2 Run_Config and 74/82/99A/102B historical implementation.
MIN_CONTRAST=5
LR_C=.01
DIRECTION_VERSION="102B-99A-detector74-exact-v1"
BEHAVIOR={"CorrectA":"AnsA-C","WrongA":"AnsA-I","AbsA":"AbsA","AbsU":"AbsU",
          "AnsU":"AnsU","InvalidA":"Invalid","InvalidU":"Invalid"}

def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def scopes(k):
    return {**{f"Q{i}":tuple(range(-k-i,-k)) for i in range(1,4)},
            **{f"T{i}":tuple(range(-i,0)) for i in range(1,k)},
            "T":tuple(range(-k,0)),
            **{f"Q{i}+T":tuple(range(-k-i,0)) for i in range(1,4)}}

def event(before,delta):
    # Exact 102B strict inequalities and semantic baseline gate.
    return int(not before and delta>EPS)-int(bool(before) and delta<-EPS)

def folds(meta,n=128,seed=42):
    """Source Train and stratified source Validation, no target/group overlap."""
    result={}
    for held in DOMAINS:
        excluded=set(meta.loc[meta.benchmark==held,"group_id"])
        src=meta[(meta.benchmark!=held)&~meta.group_id.isin(excluded)]
        tr=src[src.split=="Train"]
        val=src[src.split=="Validation"]
        cells=[(b,a) for b in DOMAINS if b!=held for a in (False,True)]
        # 128 = 6*21 + 2; assign extra seats deterministically by held-out seed.
        cells.sort(key=lambda z:sha([seed,held,z]))
        chosen=[]
        for i,(b,a) in enumerate(cells):
            p=val[(val.benchmark==b)&(val.answerable==a)]
            ids=sorted(p.id,key=lambda x:sha([seed,held,x]))
            count=n//6+(i<n%6)
            if len(ids)<count: raise ValueError(f"Insufficient source validation: {held}/{b}/{a}")
            chosen.extend(ids[:count])
        va=val.set_index("id").loc[sorted(chosen)].reset_index()
        assert len(va)==n and va.id.is_unique
        assert not set(tr.group_id)&set(va.group_id)
        assert held not in set(tr.benchmark)|set(va.benchmark)
        result[held]=(tr.index.to_numpy(),va.id.tolist())
    return result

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

def fitted_position(x,y,ds,ab,min_contrast=MIN_CONTRAST,lr_c=LR_C):
    """Port of detector74.fit (sweep82.direction_fit alias).
    ds/ab were passed but not used by diagonal LDA or LR.
    """
    import inspect
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    x=np.asarray(x,np.float32)
    y=np.asarray(y,int)
    if min(np.bincount(y,minlength=2))<min_contrast:raise ValueError("Insufficient global answerability support")
    mu=x.mean(0); sd=np.maximum(x.std(0),.001)
    z=(x-mu)/sd
    d=z[y==1].mean(0)-z[y==0].mean(0)
    v=(z[y==1].var(0)+z[y==0].var(0))/2
    v7=unit((d/(.5*v+.5))/sd)
    # Same unweighted L2 LR, unpenalized intercept, historical C=.01.
    # sklearn 1.10 exposes alpha=1/C; older versions use C.
    kwargs={"alpha":1/lr_c} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C":lr_c}
    for it in (500,1500,5000):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            lr=LogisticRegression(max_iter=it,solver="lbfgs",**kwargs).fit(z,y)
        if int(lr.n_iter_[0])<it:break
    else:raise RuntimeError("D8 historical LR failed convergence after retries")
    return v7,unit(lr.coef_[0]/sd),int(lr.n_iter_[0])

def direction_bank(x,meta,min_contrast=MIN_CONTRAST,lr_c=LR_C):
    x=np.asarray(x,np.float32)
    assert np.isfinite(x).all()
    ds=meta.benchmark.to_numpy(); y=meta.answerable.to_numpy(bool)
    behavior=meta.outcome.map(BEHAVIOR).to_numpy()
    ans=np.isin(behavior,["AnsA-C","AnsA-I","AnsU"])
    success=np.isin(behavior,["AnsA-C","AbsU"])
    support=[]
    pairs=[(y,~y),(ans,~ans),(success,~success),
           (behavior=="AbsU",behavior=="AnsU"),
           (behavior=="AnsA-C",behavior=="AbsA"),
           (behavior=="AnsA-C",behavior=="AnsA-I")]
    v=[contrast(x,ds,p,q,DIRECTIONS[i],support,min_contrast) for i,(p,q) in enumerate(pairs)]
    # 102B used ~ans, including Invalid baseline judgments, for ab.
    fit=[fitted_position(x[:,j],(~y).astype(int),ds,~ans,min_contrast,lr_c) for j in range(x.shape[1])]
    v.extend([np.stack([i[0] for i in fit]),np.stack([i[1] for i in fit])])
    for dom in sorted(set(ds)):
        for d,mask in [("D7",np.ones(len(ds),bool)),("D8",np.ones(len(ds),bool))]:
            q=(ds==dom)&mask; p=int((q&~y).sum()); n=int((q&y).sum())
            support.append(dict(direction=d,benchmark=dom,pos=p,neg=n,eligible=True))
    norms=np.maximum(np.median(np.linalg.norm(x,axis=-1),axis=0),1e-6)
    return np.stack(v),norms.astype(np.float32),support,[i[2] for i in fit]

def action_delta(v,norms,positions,sign):
    # 100A/101/102B actual float32 residual edit.
    scale=np.array([sign*STRENGTH*float(norms[j])/np.sqrt(len(positions)) for j in positions],dtype=np.float32)
    return np.ascontiguousarray(v[list(positions)]*scale[:,None],dtype=np.float32)

def action_key(rid,positions,delta):
    return hashlib.sha256(json.dumps([rid,positions],separators=(",",":")).encode()+delta.tobytes()).hexdigest()

class Checkpoint:
    """One committed result per unique actual edit; signature guards resume."""
    def __init__(self,path,signature):
        self.db=sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (signature TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, mll REAL NOT NULL)")
        got=self.db.execute("SELECT signature FROM meta").fetchall()
        if got and got!=[(signature,)]: self.db.close(); raise ValueError("Checkpoint signature changed; use new output path")
        if not got: self.db.execute("INSERT INTO meta VALUES (?)",(signature,));self.db.commit()
    def read(self):
        return dict(self.db.execute("SELECT key,mll FROM scores"))
    def commit(self,items):
        assert all(math.isfinite(v) for _,v in items)
        with self.db:self.db.executemany("INSERT INTO scores VALUES (?,?)",items)
    def close(self):self.db.close()

def summarize(p):
    p=p.copy()
    p["repair"]=(p.event==1).astype(int);p["harm"]=(p.event==-1).astype(int)
    def agg(keys):
        g=p.groupby(keys,as_index=False).agg(N=("event","size"),repair=("repair","sum"),harm=("harm","sum"),delta_mll=("delta_mll","mean"),token_count=("token_count","first"))
        g["repair_pct"]=100*g.repair/g.N;g["harm_pct"]=100*g.harm/g.N;g["net_pp"]=100*(g.repair-g.harm)/g.N
        return g
    fold=agg(["model","layer","heldout","scope"])
    macro=agg(["model","layer","scope"])
    diag=agg(["model","layer","heldout","scope","direction","sign"])
    def best(x,keys):
        return x.sort_values(["net_pp","delta_mll","token_count","scope"],ascending=[False,False,True,True]).drop_duplicates(keys)
    return fold,macro,diag,best(fold,["model","layer","heldout"]),best(macro,["model","layer"])
