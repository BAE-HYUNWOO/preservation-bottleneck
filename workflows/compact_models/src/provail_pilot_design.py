"""Frozen source-only pilot design and transactional state."""
import hashlib,json,sqlite3,time,os
from pathlib import Path
import numpy as np
import pandas as pd

VERSION="pilot-gen-v2"
DOMAINS=("musique","nq","repliqa","squad2")
REGIONS={"qwen":(range(0,12),range(12,24),range(24,36)),
         "llama":(range(0,9),range(9,19),range(19,28))}
DIRS=("D1","D2","D4","D5","D7","D8")
STRENGTHS=(.75,1.25)
METHODS=("Independent","Gated","HA+","Unified")
QUOTAS={"AnsU":12,"AbsA":10,"WrongA":10,"CorrectA":16,"AbsU":16}
SCOPE={
 "qwen":{"musique":("T1","Q1+T","T1"),"nq":("Q1+T","Q1+T","T1"),"repliqa":("Q1+T","Q1+T","Q1+T"),"squad2":("Q1+T","Q2+T","T1")},
 "llama":{"musique":("T1","T1","T1"),"nq":("T2","T2","T2"),"repliqa":("T2","T2","T1"),"squad2":("T2","T2","T1")}}
def sha(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def atomic_json(p,o):
    p=Path(p); q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(o,indent=2,allow_nan=False));os.replace(q,p)
def atomic_csv(p,d):
    p=Path(p);q=p.with_suffix(p.suffix+".tmp");d.to_csv(q,index=False);os.replace(q,p)
def scope_map(m,h):
    a,b,c=SCOPE[m][h];return dict(zip(METHODS,(a,b,c,a)))
def select(md,model,held,seed=42):
    excluded=set(md.loc[md.benchmark==held,"group_id"])
    pool=md[(md.split=="Train")&(md.benchmark!=held)&~md.group_id.isin(excluded)&md.outcome.isin(QUOTAS)]
    used=[]; ids=set()
    for state,n in QUOTAS.items():
        candidates=pool[pool.outcome==state].id.tolist()
        candidates.sort(key=lambda x:sha([seed,model,held,state,x]))
        used+=candidates[:n];ids.update(candidates[:n])
    rest=sorted(set(pool.id)-ids,key=lambda x:sha([seed,model,held,"fill",x]))
    used+=rest[:64-len(used)]
    if len(used)!=64 or len(set(used))!=64:raise ValueError("Not enough source train questions")
    out=pool.set_index("id").loc[used].reset_index()
    # Random but balanced assignment within each region: no label-based layer selection.
    for j,region in enumerate(REGIONS[model]):
        ordered=sorted(used,key=lambda x:sha([seed,model,held,j,x]))
        rng=np.random.default_rng(int(sha([seed,model,held,j])[:8],16))
        perm=rng.permutation(list(region)); mapping={r:int(perm[i%len(perm)]) for i,r in enumerate(ordered)}
        out[f"layer{j}"]=out.id.map(mapping)
    assert set(out.benchmark).isdisjoint({held}) and out.split.eq("Train").all()
    return out.assign(model=model,heldout=held)
def actions(samples):
    rows=[]
    for r in samples.to_dict("records"):
        sm=scope_map(r["model"],r["heldout"])
        for region in range(3):
            for scope in sorted(set(sm.values())):
                for direction in DIRS:
                    for sign in (-1,1):
                        for strength in STRENGTHS:
                            z=dict(model=r["model"],heldout=r["heldout"],id=r["id"],benchmark=r["benchmark"],group_id=r["group_id"],region=region,layer=r[f"layer{region}"],scope=scope,direction=direction,sign=sign,strength=strength,methods="|".join(m for m,s in sm.items() if s==scope))
                            z["action_id"]=sha(z);rows.append(z)
    d=pd.DataFrame(rows);assert d.action_id.is_unique
    return d
def delta(v,n,idx,sign,strength):
    scale=np.array([sign*strength*float(n[j])/np.sqrt(len(idx)) for j in idx],np.float32)
    return np.ascontiguousarray(v[list(idx)]*scale[:,None],np.float32)
def edit_key(model,layer,rid,pos,d):
    return hashlib.sha256(json.dumps([model,int(layer),rid,list(pos)],separators=(",",":")).encode()+d.tobytes()).hexdigest()
class DB:
    def __init__(self,p,signature):
        self.c=sqlite3.connect(p);self.c.execute("PRAGMA journal_mode=WAL");self.c.execute("PRAGMA synchronous=FULL")
        self.c.execute("CREATE TABLE IF NOT EXISTS meta (signature TEXT PRIMARY KEY)")
        self.c.execute("CREATE TABLE IF NOT EXISTS edits (key TEXT PRIMARY KEY,result TEXT NOT NULL)")
        self.c.execute("CREATE TABLE IF NOT EXISTS actions (key TEXT PRIMARY KEY,result TEXT NOT NULL)")
        got=self.c.execute("SELECT signature FROM meta").fetchall()
        if got and got!=[(signature,)]:self.c.close();raise ValueError("Resume manifest mismatch; use separate output directory")
        if not got:
            with self.c:self.c.execute("INSERT INTO meta VALUES (?)",(signature,))
    def read(self,table):
        assert table in ("edits","actions")
        return {k:json.loads(v) for k,v in self.c.execute("SELECT key,result FROM "+table)}
    def commit(self,edits,actions):
        with self.c:
            for tab,items in (("edits",edits),("actions",actions)):
                self.c.executemany("INSERT INTO "+tab+" VALUES (?,?)",[(k,json.dumps(v,allow_nan=False)) for k,v in items])
    def close(self):self.c.close()
def progress(label,done,total,start,initial=0,extra=""):
    rate=(done-initial)/max(time.monotonic()-start,1e-6)
    eta=(total-done)/rate/60 if rate>0 else float("inf")
    print(f"{label} {done}/{total} ({100*done/total:.1f}%) | {rate:.2f}/s | ETA {eta:.1f} min | {extra}",flush=True)

def verify_sources(root):
    expected=json.loads((Path(root)/"config/provail_pilot/Audited_Source_Hashes.json").read_text())
    src=Path(root)/"src"
    for name,h in expected.items():
        if filehash(src/name)!=h:
            raise ValueError("Audited source changed: "+name+"; verify compatibility before experiment")
