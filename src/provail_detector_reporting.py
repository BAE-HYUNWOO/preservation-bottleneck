"""CSV and Overleaf reports; no test results used during configuration selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from .provail_detector_metrics import metrics

def factor_table(agg, model, npos):
    """Best jointly selected configuration within each factor value.
    These are profiled validation scores, not independent causal ablations.
    """
    out=[]
    for col,title in [("family","Detector family"),("scope","Token scope"),("regularization","Regularization")]:
        # LR C and LDA shrinkage are distinct factors.
        frame=agg.copy()
        if col=="regularization":
            frame[col]=np.where(frame.family=="Mean LDA","LDA "+frame[col],"LR C="+frame[col])
        for v,g in frame.groupby(col,sort=False):
            r=g.iloc[0]  # already ranked by validation AUROC, then other validation metrics
            out.append(dict(model=model,factor=title,configuration=v,selected_key=r.key,
                            **{m:float(r[m]) for m in ["auroc","auprc","ba","macro_f1"]}))
    # Show full suffix as T and its model-specific cumulative alias; no duplicate fitting.
    alias=next(x for x in out if x["factor"]=="Token scope" and x["configuration"]=="T")
    out.append(dict(alias,configuration=f"T{npos-3}"))
    return pd.DataFrame(out)

def safe_ratio(a,b):
    return float(a/b) if b else np.nan

def summarize(g):
    y=g.unanswerable.to_numpy(int); b=g.baseline_correct.to_numpy(bool); a=g.ha_correct.to_numpy(bool)
    # Strict OOD pooled scores across separately fitted probes need not be comparable.
    # Per-domain metrics use each fitted threshold; pooled accuracy/BA/F1 use decisions.
    if g.threshold.nunique()==1:
        m=metrics(y,g.score,g.threshold.iloc[0])
    else:
        from sklearn.metrics import balanced_accuracy_score,f1_score
        m=dict(auroc=np.nan,auprc=np.nan,ba=balanced_accuracy_score(y,g.alert),
               macro_f1=f1_score(y,g.alert,average="macro",zero_division=0),n=len(g),
               n_u=int(y.sum()),alert_rate=g.alert.mean())
    m.update(baseline_accuracy=b.mean(),ha_accuracy=a.mean(),delta_accuracy_pp=100*(a.mean()-b.mean()),
             repairs=int(g.repair.sum()),harms=int(g.harm.sum()),
             repair_rate_all=g.repair.mean(),harm_rate_all=g.harm.mean(),
             conditional_repair=safe_ratio(g.repair.sum(),(~b).sum()),
             conditional_harm=safe_ratio(g.harm.sum(),b.sum()))
    return m

def report_all(out,pred,factors,selections):
    from .provail_detector import atomic_csv, atomic_json
    out=Path(out)
    atomic_csv(out/"Frozen_Test_Predictions.csv",pred)
    atomic_csv(out/"Frozen_Selections.csv",pd.DataFrame(selections).drop(columns=["source_domains"],errors="ignore"))
    atomic_csv(out/"Table8_Validation_Profile.csv",factors)
    report=[]
    for (model,protocol),g in pred.groupby(["model","protocol"]):
        if g.id.duplicated().any(): raise ValueError("Duplicate test predictions within protocol")
        details=[]
        for benchmark,h in g.groupby("benchmark"):
            row=dict(model=model,protocol=protocol,benchmark=benchmark,**summarize(h))
            details.append(row);report.append(row)
        macro={k:float(np.mean([d[k] for d in details])) for k in
               ["auroc","auprc","ba","macro_f1","alert_rate","baseline_accuracy","ha_accuracy","delta_accuracy_pp"]}
        report.append(dict(model=model,protocol=protocol,benchmark="Macro",**macro))
        pooled=summarize(g)
        if protocol=="Strict_OOD":
            pooled["auroc"]=np.nan;pooled["auprc"]=np.nan
        report.append(dict(model=model,protocol=protocol,benchmark="Pooled",**pooled))
    atomic_csv(out/"Frozen_Test_and_HA_Results.csv",pd.DataFrame(report))
    transitions=(pred.groupby(["model","protocol","benchmark","baseline_outcome","ha_outcome"]).size().reset_index(name="count"))
    atomic_csv(out/"HA_Outcome_Transitions.csv",transitions)
    # Joint report with one table row per factor/choice; unavailable model-specific scopes show N/A.
    lines=[r"\begin{table*}[t]",r"\centering\footnotesize",r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{llrrrrrrrr}",r"\toprule",
           r"& & \multicolumn{4}{c}{Qwen3-4B} & \multicolumn{4}{c}{Llama-3.2-3B-Instruct} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"Factor & Configuration & AUROC & AUPRC & BA & M-F1 & AUROC & AUPRC & BA & M-F1 \\",
           r"\midrule"]
    # Keep the scope order meaningful; Q@/T@ denote individual tokens.
    family_order=["Single LR","Mean LDA","ScoreMean LR"]
    scope_order=["Q1","Q2","Q3","Q@-2","Q@-3"]+[f"T{k}" for k in range(1,10)]+["T"]+[f"Q{k}+T" for k in range(1,4)]+[f"T@-{k}" for k in range(2,10)]
    reg_order=["LR C=0.001","LR C=0.01","LR C=0.1","LR C=1.0","LDA OAS","LDA 0.1","LDA 0.5"]
    for factor,order in [("Detector family",family_order),("Token scope",scope_order),("Regularization",reg_order)]:
        sub=factors[factors.factor==factor]; vals=set(sub.configuration)
        first=True
        for val in order+[v for v in sorted(vals) if v not in order]:
            if val not in vals:continue
            cells=[factor if first else "",val];first=False
            for model in ["qwen","llama"]:
                r=sub[(sub.model==model)&(sub.configuration==val)]
                cells+=([f"{float(r.iloc[0][m]):.3f}" for m in ["auroc","auprc","ba","macro_f1"]] if len(r) else ["N/A"]*4)
            lines.append(" & ".join(cells)+r" \\")
        lines.append(r"\midrule")
    lines[-1]=r"\bottomrule"
    lines += [r"\end{tabular}",r"\caption{Four-fold LODO validation profiles. Each row reports the best joint configuration constrained to the displayed factor value, with layer and alert threshold selected on source validation. Metrics are macro-averaged across held-out validation folds; no test results enter selection. Qk and Tk are cumulative suffixes of each token group; Q@ and T@ denote individual positions. T is the full template suffix. N/A marks unavailable configurations.}",r"\label{tab:detector_factors}",r"\end{table*}"]
    # Avoid overwriting original Overleaf project.
    latex=out/"overleaf"/"tables";latex.mkdir(parents=True,exist_ok=True)
    (latex/"detector_factors.tex").write_text("\n".join(lines)+"\n")
