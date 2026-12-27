"""CPU reproduction of final paper metrics, using adjudicated item records."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PB_DATA_ROOT", ROOT / "data"))
KEYS = ["model", "heldout", "id"]
FOLDS = {"squad2", "repliqa", "nq", "musique"}

def load_items(data=DATA):
    x = pd.read_parquet(Path(data) / "evaluation/items.parquet")
    assert len(x) == 228000 and not x.duplicated(KEYS+["method","role"]).any()
    assert set(x.model)=={"llama","qwen"} and set(x.heldout)==FOLDS and x.method.nunique()==19
    assert (x.correct == x.outcome.isin(["CorrectA","AbsU"])).all()
    assert (x.answerable == x.outcome.isin(["CorrectA","WrongA","AbsA","InvalidA"])).all()
    assert np.array_equal(x.weight, np.where(x.external,.25,1.))
    assert np.isfinite(x[["flops","direct_flops"]]).all().all() and (x[["flops","direct_flops"]]>0).all().all()
    x["answer"] = x.outcome.isin(["CorrectA","WrongA","AnsU"])
    for (_,_,role),g in x.groupby(["model","method","role"]):
        assert g.weight.sum()==(2400 if role=="OOD_Test" else 1200)
        assert len(g)==(4800 if role=="OOD_Test" else 1200)
        if role=="OOD_Test":
            ext=g[g.external]
            assert ext.groupby(["heldout","benchmark","answerable"]).size().eq(200).all()
            assert len(ext)==3200 and ext.id.nunique()==800
    return x

def metrics(d):
    w=d.weight; y=d.answerable; a=d.answer
    tp=w[y&a].sum(); tn=w[~y&~a].sum(); fp=w[~y&a].sum(); fn=w[y&~a].sum()
    return {"n":len(d),"effective_n":w.sum(),"accuracy":100*(w*d.correct).sum()/w.sum(),
            "macro_f1":50*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn)),
            "rFLOPs":(w*d.flops).sum()/(w*d.direct_flops).sum()}

def aggregate(d):
    keys=["model","method","role"]
    def group(cols):
        return pd.DataFrame([dict(zip(cols,k),**metrics(g)) for k,g in d.groupby(cols)])
    f=group(keys+["heldout"])
    a=group(keys).drop(columns="rFLOPs").merge(f.groupby(keys).rFLOPs.mean().reset_index(),on=keys,validate="one_to_one")
    return a,f

def main_tables(x):
    out={}
    for region,d in [("combined",x),("core",x[~x.external]),("external",x[x.external])]:
        out[region],out[region+"_by_fold"]=aggregate(d)
    return out

def oracle_tables(x,data=DATA):
    data=Path(data)
    y=pd.read_parquet(data/"oracle/directional_items.parquet")
    assert len(y)==57600 and not y.duplicated(KEYS+["oracle"]).any()
    w=y.pivot(index=KEYS+["benchmark","external","weight","base"],columns="oracle",values="success").reset_index()
    assert w.shape[0]==9600
    x=x[x.role=="OOD_Test"]; base=x[x.method=="Vanilla"].set_index(KEYS)
    assert (w.set_index(KEYS).base==base.correct.reindex(w.set_index(KEYS).index)).all()
    rows=[]; de=[]
    for m in ["llama","qwen"]:
        for region in ["Core","External","Combined"]:
            d=w[w.model==m]; d=d if region=="Combined" else d[d.external==(region=="External")]
            n=d.weight.sum()
            for method in y.oracle.unique():
                rows.append([m,region,method,n,(d.weight*d.base).sum()/n,(d.weight*d[method]).sum()/n])
            for method in ["Adaptive","AdaptivePenalty"]:
                q=d.set_index(KEYS); pol=x[x.method==method].set_index(KEYS).correct.reindex(q.index)
                b0=q.base; bm=q.Abstention_matched; bf=q.Abstention_full
                assert pol.notna().all() and (bm>=pol).all() and (bf>=bm).all()
                H=(q.weight*(b0&~pol)).sum(); M=(q.weight*(~b0&bm&~pol)).sum(); S=(q.weight*(bf.astype(int)-bm.astype(int))).sum()
                pc=(q.weight*pol).sum(); mc=(q.weight*bm).sum(); fc=(q.weight*bf).sum()
                assert abs(H+M+S-(fc-pc))<1e-8
                de.append([m,region,method,n,pc,mc,fc,H,M,S,100*H/(H+M)])
    metrics=pd.DataFrame(rows,columns=["model","region","oracle","N","baseline_accuracy","oracle_accuracy"])
    dec=pd.DataFrame(de,columns=["model","region","policy","N","policy_correct","matched","full","H","M","S","HDR"])
    return metrics,dec

def expanded_table(x,dec,data=DATA):
    a=pd.read_parquet(Path(data)/"oracle/expanded_external_items.parquet").set_index(KEYS)
    assert len(a)==6400 and a.index.is_unique and (a.expanded>=a.success).all()
    x=x[x.role=="OOD_Test"]; rows=[]
    for m in ["qwen","llama"]:
        for pol in ["Adaptive","AdaptivePenalty"]:
            q=a.loc[m].copy(); q["policy"]=x[(x.model==m)&(x.method==pol)].set_index(["heldout","id"]).correct.reindex(q.index)
            assert q.policy.notna().all() and (q.success>=q.policy).all()
            q["H"]=q.base&~q.policy; q["M"]=~q.base&q.success&~q.policy
            for reg in ["newsqa","qasper","External"]:
                d=q if reg=="External" else q[q.benchmark==reg]
                v={c:float((d.weight*d[c]).sum()) for c in ["policy","success","expanded","H","M","S"]}
                n=d.weight.sum(); assert abs(v["expanded"]-v["policy"]-v["H"]-v["M"]-v["S"])<1e-8
                rows.append([m,pol,reg,n,*v.values()])
            # Core expanded oracle is an aggregate from the recorded paper result.
            # It is not an item-level reconstruction of the screened core grid.
            v=rows[-1]; c=dec.query('model==@m and policy==@pol and region=="Core"').iloc[0]
            full={"qwen":1341,"llama":1284}[m]; s=full-c.matched
            rows.append([m,pol,"Combined",v[3]+c.N,v[4]+c.policy_correct,v[5]+c.matched,v[6]+full,v[7]+c.H,v[8]+c.M,v[9]+s])
    d=pd.DataFrame(rows,columns=["model","policy","region","N","policy_correct","matched","expanded","H","M","S"])
    d["HDR"]=100*d.H/(d.H+d.M);d["expanded_gap_pp"]=100*(d.expanded-d.policy_correct)/d.N;d["expanded_accuracy"]=100*d.expanded/d.N
    return d

def run(data=DATA,output=ROOT/"results"/"recomputed"):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    x=load_items(data)
    for name,d in main_tables(x).items():d.to_csv(output/(name+".csv"),index=False)
    m,d=oracle_tables(x,data)
    m.to_csv(output/"directional_oracle.csv",index=False);d.to_csv(output/"oracle_decomposition.csv",index=False)
    expanded_table(x,d,data).to_csv(output/"expanded_oracle.csv",index=False)
    from .uncertainty import benchmark_hdr
    benchmark_hdr(x,data).to_csv(output/"benchmark_hdr.csv",index=False)
    return output

if __name__=="__main__":
    print(run())
