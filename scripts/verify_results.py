import argparse, hashlib, json, math
from pathlib import Path
import pandas as pd
import numpy as np
MODELS={'4B_Llama':{'llama_3_2_3b','qwen3_4b'},'8B':{'qwen3_8b'},'12B':{'gemma3_12b_it'}}
GOOD={'CorrectA','AbsU'}
A_OUT={'CorrectA','WrongA','AbsA','InvalidA'}
U_OUT={'AnsU','AbsU','InvalidU'}
ANSWER={'CorrectA','WrongA','AnsU'}
METHODS={'Vanilla','Detector+HA','Fixed','Fixed_A','Fixed_U','Adaptive','Adaptive_A','Adaptive_U','AdaptivePenalty','AdaptivePenalty_A','AdaptivePenalty_U','HA_U+Fixed_A','HA_U+Adaptive_A','HA_U+AdaptivePenalty_A','CoT','P(True)','CAA','Lavi + HA','Ans. steer.'}
def check(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def verify(root,items):
    for item in items:
        p=root/item['path'];check(p.is_file() and sha(p)==item['sha256'],'Manifest mismatch: '+str(p))
    return len(items)
def boolcol(s):
    check(s.notna().all(),'null boolean '+str(s.name))
    if pd.api.types.is_bool_dtype(s):return s.astype(bool)
    v=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    check(v.notna().all(),'Invalid boolean '+str(s.name));return v.astype(bool)
def replay(g):
    y=boolcol(g.answerable); c=boolcol(g.correct); b=boolcol(g.baseline_correct)
    a=g.outcome.isin(ANSWER); w=g.weight
    check(g.outcome.isin(A_OUT|U_OUT).all(),'unknown outcome')
    check(y.eq(g.outcome.isin(A_OUT)).all(),'gold outcome mismatch')
    check(c.eq(g.outcome.isin(GOOD)).all(),'correctness mismatch')
    check(b.eq(g.baseline_outcome.isin(GOOD)).all(),'baseline mismatch')
    check((~b&c).eq(boolcol(g.repair)).all(),'repair mismatch')
    check((b&~c).eq(boolcol(g.harm)).all(),'harm mismatch')
    check(a.eq(boolcol(g.decision_answer)).all(),'decision mismatch')
    check(w.eq(np.where(boolcol(g.external),.25,1.)).all(),'weight mismatch')
    tp=(w*(y&a)).sum();tn=(w*(~y&~a)).sum();fp=(w*(~y&a)).sum();fn=(w*(y&~a)).sum()
    return {'rows':len(g),'effective_n':float(w.sum()),'accuracy':100*(w*c).sum()/w.sum(),
            'a_acc':100*(w*c*y).sum()/(w*y).sum(),'u_acc':100*(w*c*~y).sum()/(w*~y).sum(),
            'decision_macro_f1':50*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn)),
            'repair':float((w*(~b&c)).sum()),'harm':float((w*(b&~c)).sum()),'cost_rows':int(g.flops.notna().sum())}
BASELINES={"Vanilla","CoT","P(True)","CAA","Lavi + HA","Ans. steer."}
PENDING={"llama_3_2_3b","gemma3_12b_it"}
def main():
    a=argparse.ArgumentParser(description="Verify recorded QA outcomes (CPU replay only)")
    a.add_argument("--dataset-dir",required=True,type=Path,help="Root of downloaded dataset repository")
    a.add_argument("--model",action="append",choices=sorted(set.union(*MODELS.values())))
    a.add_argument("--output",type=Path,help="Optional JSON integrity report")
    p=a.parse_args()
    models=p.model or sorted(set.union(*MODELS.values()))
    refs=json.loads((Path(__file__).resolve().parents[1]/"checks"/"expected_metrics.json").read_text())
    ref={(r["model"],r["method"],r["role"]):r for r in refs}
    result=[]
    for model in models:
        d=pd.read_parquet(p.dataset_dir/"evaluation"/model/"items.parquet")
        expected_methods=BASELINES if model in PENDING else METHODS
        check(len(d)==6000*len(expected_methods) and set(d.model)=={model},"Unexpected model or count")
        check(not d.duplicated(["heldout","role","id","method"]).any(),"Duplicate item keys")
        check(set(d.method)==expected_methods,"Unexpected method coverage")
        check(set(d.role)=={"IID_Test","OOD_Test"},"Unexpected role coverage")
        base=d[d.method=="Vanilla"].set_index(["heldout","role","id"]).outcome
        check(d.baseline_outcome.eq(d.set_index(["heldout","role","id"]).index.map(base)).all(),"Direct QA pairing mismatch")
        if model=="gemma3_12b_it" and model not in PENDING:
            idx=["heldout","role","id"]
            direct=d[d.method=="Vanilla"].set_index(idx)
            flag=boolcol(direct.alert)
            for method in ("Fixed","Adaptive","AdaptivePenalty"):
                full=d[d.method==method].set_index(idx).reindex(direct.index)
                only=d[d.method==method+"_A"].set_index(idx).reindex(direct.index)
                u=d[d.method==method+"_U"].set_index(idx).reindex(direct.index)
                hybrid=d[d.method=="HA_U+"+method+"_A"].set_index(idx).reindex(direct.index)
                check(boolcol(only.replay).all() and only.flops.isna().all(),"Derived gate provenance")
                check(only.source.eq("derived_gate_replay_from_recorded_stage16").all(),"Derived source label")
                for col in ("outcome","correct","strength"):
                    check(only[col].eq(full[col].where(~flag,direct[col])).all(),"Gemma A gate mismatch")
                    check(u[col].eq(full[col].where(flag,direct[col])).all(),"Gemma U gate mismatch")
                    check(hybrid.loc[~flag,col].eq(full.loc[~flag,col]).all(),"Gemma hybrid A branch mismatch")
                check(boolcol(hybrid.ha).eq(flag).all(),"Gemma hybrid HA gate mismatch")
            check(d.replay.sum()==18000 and d.loc[~d.replay,"flops"].notna().sum()<=96000,"Gemma replay/cost coverage")
        for (method,role),g in d.groupby(["method","role"]):
            k=(model,method,role);r=replay(g)
            check(r["rows"]==(1200 if role=="IID_Test" else 4800),"Row count mismatch")
            check(r["effective_n"]==(1200 if role=="IID_Test" else 2400),"Weight mismatch")
            for col,v in r.items():
                check(math.isclose(v,ref[k][col],rel_tol=1e-10,abs_tol=1e-9),str(k)+": "+col+" mismatch")
            result.append(dict(model=model,method=method,role=role,**r))
        print("[PASS]",model,len(d),"evaluation rows")
    check(len(result)==sum(2*len(BASELINES if model in PENDING else METHODS) for model in models),"metric coverage")
    if p.output:
        with p.output.open("x") as f:json.dump(result,f,indent=2)
    print("[PASS]",len(result),"metric groups. No model inference or judging performed.")
if __name__=="__main__":main()

