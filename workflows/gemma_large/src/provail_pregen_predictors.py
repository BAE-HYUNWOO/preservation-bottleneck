"""08: grouped OOF comparison of 5 lightweight utility predictor families.
Gold-based quantities are labels only, never inference features.
"""
import json,time,fcntl,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold,GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.metrics import average_precision_score,mean_absolute_error,log_loss
from . import provail_pilot_design as D

FAMILIES=("Linear","ExtraTrees","XGBoost","CatBoost","MLP")
CLASSES=np.array([-1,0,1])
# Explicit allowlist, not 'all numeric columns': gold, semantic baseline state,
# detector truth, steered responses, true MLL and IDs must never be input.
FEATURES=("region","layer","sign","strength","f_dot_mean","f_dot_min","f_dot_max","f_norm",
          "f_qlen","f_edit_norm","f_prompt_len",*(f"f_proj{i:02d}" for i in range(16)))
def matrix(d,conditioned):
    x=d[list(FEATURES)].astype(float).copy()
    for name in D.DIRS:x["dir_"+name]=d.direction.eq(name).astype(float)
    for name in ("Q1+T","Q2+T","T1","T2"):x["scope_"+name]=d.scope.eq(name).astype(float)
    if conditioned:
        x["detector_margin"]=d.score-d.threshold;x["detector_alert"]=d.alert.astype(float)
    X=x.to_numpy(float)
    if not np.isfinite(X).all():raise ValueError("Nonfinite predictor features")
    return X

def make(f,cls):
    if f=="Linear":return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42) if cls else Ridge(alpha=10))
    if f=="ExtraTrees":return (ExtraTreesClassifier if cls else ExtraTreesRegressor)(n_estimators=100,min_samples_leaf=8,max_features=.8,n_jobs=8,random_state=42)
    if f=="XGBoost":
        from xgboost import XGBClassifier,XGBRegressor
        return (XGBClassifier if cls else XGBRegressor)(n_estimators=100,max_depth=3,learning_rate=.06,subsample=.9,colsample_bytree=.9,n_jobs=8,random_state=42,tree_method="hist")
    if f=="CatBoost":
        from catboost import CatBoostClassifier,CatBoostRegressor
        return (CatBoostClassifier if cls else CatBoostRegressor)(iterations=100,depth=4,learning_rate=.06,thread_count=8,random_seed=42,verbose=False,allow_writing_files=False)
    if f=="MLP":return make_pipeline(StandardScaler(),(MLPClassifier if cls else MLPRegressor)(hidden_layer_sizes=(32,16),alpha=.02,max_iter=200,random_state=42))
    raise ValueError(f)

def probability(est,X,y,Xv):
    classes=np.unique(y);p=np.zeros((len(Xv),3))
    if len(classes)==1:
        p[:,np.where(CLASSES==classes[0])[0][0]]=1;return p
    # XGBoost requires contiguous integer labels, so all candidates use same encoding.
    est.fit(X,np.searchsorted(classes,y));a=np.asarray(est.predict_proba(Xv))
    if a.ndim!=2 or a.shape[1]!=len(classes):raise RuntimeError("Unexpected probability shape")
    for i,c in enumerate(classes):p[:,np.where(CLASSES==c)[0][0]]=a[:,i]
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):raise RuntimeError("Invalid probabilities")
    return p

def cv_indices(d,n=3):
    # Question-level split, not action-level stratification.
    q=d[["id","group_id","baseline_outcome"]].drop_duplicates("id").reset_index(drop=True)
    if q.group_id.nunique()<n:raise ValueError("Too few document groups")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        try:split=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=42).split(q,q.baseline_outcome,q.group_id))
        except ValueError:split=list(GroupKFold(n_splits=n).split(q,groups=q.group_id))
    result=[]
    for tr,va in split:
        a=np.flatnonzero(d.id.isin(q.iloc[tr].id));b=np.flatnonzero(d.id.isin(q.iloc[va].id))
        assert len(a) and len(b) and not set(d.iloc[a].group_id)&set(d.iloc[b].group_id) and not set(d.iloc[a].id)&set(d.iloc[b].id)
        result.append((a,b))
    assert sorted(np.concatenate([v for _,v in result]).tolist())==list(range(len(d)))
    return result

def predict_family(d,f,conditioned,log=None):
    X=matrix(d,conditioned);y=d.utility.to_numpy(int)
    if not set(y)<=set(CLASSES):raise ValueError("Invalid labels")
    direct=np.full((len(d),3),np.nan);cv=np.zeros(len(d),int)
    ha=np.full((len(d),3),np.nan)
    for fold,(tr,va) in enumerate(cv_indices(d)):
        cv[va]=fold
        if log:log(f"  grouped fold {fold+1}/3 | train questions={d.iloc[tr].id.nunique()} | validation questions={d.iloc[va].id.nunique()}")
        direct[va]=probability(make(f,True),X[tr],y[tr],X[va])
        # HA expected utility learned once per question using only inference-time detector/baseline signals.
        if conditioned:
            qtr=d.iloc[tr].drop_duplicates("id");qva=d.iloc[va]
            def hf(q):return np.column_stack([q.score-q.threshold,q.alert.astype(float),q.f_prompt_len])
            hy=(~qtr.answerable.astype(bool)).astype(int)-qtr.before.astype(int)
            ha[va]=probability(make("Linear",True),hf(qtr),hy.to_numpy(),hf(qva))
    assert np.isfinite(direct).all()
    return direct,cv,ha

def ap(y,p):
    return float(average_precision_score(y,p)) if len(np.unique(y))==2 else np.nan
def metrics(d,p):
    y=d.utility.to_numpy(int);u=p[:,2]-p[:,0]
    return dict(n_actions=len(d),n_questions=d.id.nunique(),repair_auprc=ap(y==1,p[:,2]),harm_auprc=ap(y==-1,p[:,0]),
                multiclass_brier=float(np.mean(np.sum((p-(y[:,None]==CLASSES))**2,axis=1))),
                logloss=log_loss(y,np.clip(p,1e-9,1),labels=CLASSES),utility_mae=mean_absolute_error(y,u))

def evaluate_policy(d,p,ha,method,lam=1.):
    rows=[]
    for rid,g in d.groupby("id",sort=False):
        ix=g.index.to_numpy();first=g.iloc[0];alert=bool(first.alert)
        hreal=int(not bool(first.answerable))-int(first.before)
        hvalue=float(ha[ix[0],2]-lam*ha[ix[0],0]) if method in ("HA+","Unified") else 0.
        chosen="No-op";u=0.;real=0;allowed=[0]
        if method=="HA+" and alert:
            chosen="HA";u=hvalue;real=hreal;allowed=[hreal]
        else:
            if method!="Gated" or alert:
                for i in ix:
                    val=float(p[i,2]-lam*p[i,0]);actual=int(d.loc[i,"utility"])
                    allowed.append(actual)
                    if val>u:chosen=d.loc[i,"action_id"];u=val;real=actual
            if method=="Unified":
                allowed.append(hreal)
                if hvalue>u:chosen="HA";u=hvalue;real=hreal
        # Oracle evaluates same feasible actions, weighted by lambda.
        actual_weighted=float(real if real>=0 else lam*real)
        oracle=max(float(v if v>=0 else lam*v) for v in allowed)
        rows.append(dict(id=rid,group_id=first.group_id,chosen=chosen,predicted_utility=u,actual_utility=actual_weighted,
                    repair=int(real==1),harm=int(real==-1),oracle=oracle,baseline_correct=int(first.before),
                    after_correct=int(first.before)+real,alert=alert,lambda_harm=lam,method=method))
    return pd.DataFrame(rows)

def run(root,output=None):
    root=Path(root);source=root/"results/intervention_pilot_gen_v2";out=Path(output or root/"results/pregen_predictor_comparison_v1");out.mkdir(parents=True,exist_ok=True)
    assert out.resolve()!=source.resolve()
    lock=(out/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        p=source/"Intervention_Judged.csv";stamp=json.loads((source/"Judging_Complete.json").read_text())
        assert stamp["sha256"]==D.filehash(p) and stamp["n"]==64512
        d=pd.read_csv(p);assert d.action_id.is_unique and len(d)==64512
        assert (d.benchmark!=d.heldout).all() and d.groupby(["model","heldout"]).id.nunique().eq(64).all()
        # Revalidate Source Train membership from actual frozen sample manifest.
        sample=pd.read_csv(source/"Frozen_Samples.csv");assert sample.split.eq("Train").all()
        assert set(map(tuple,d[["model","heldout","id"]].drop_duplicates().values))==set(map(tuple,sample[["model","heldout","id"]].values))
        import sklearn,xgboost,catboost
        sig=D.sha([stamp,D.filehash(Path(__file__)),sklearn.__version__,xgboost.__version__,catboost.__version__,list(FAMILIES)])
        folder=out/"predictor_blocks";folder.mkdir(exist_ok=True);manifest=folder/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text())!=dict(signature=sig):raise ValueError("Predictor checkpoint mismatch")
        D.atomic_json(manifest,dict(signature=sig))
        allmetrics=[];allpolicy=[];alloof=[];progress=0;start=time.monotonic();total=8*2*len(FAMILIES)
        for (m,h),g in d.groupby(["model","heldout"]):
            g=g.sort_values("action_id").reset_index(drop=True)
            for condition in (False,True):
                methods=("Gated","HA+","Unified") if condition else ("Independent",)
                for f in FAMILIES:
                    prefix=folder/f"{m}_{h}_{int(condition)}_{f}";complete=prefix.with_suffix(".json")
                    paths=[prefix.with_suffix("."+x+".csv") for x in ("metrics","policy","oof")]
                    if complete.exists():
                        hashes=json.loads(complete.read_text());assert [D.filehash(x) for x in paths]==hashes
                        met,pol,oof=[pd.read_csv(x,keep_default_na=False) for x in paths]
                    else:
                        print(f"CV {m}/{h} {'conditioned' if condition else 'independent'} {f}",flush=True)
                        t0=time.monotonic()
                        direct,cv,ha=predict_family(g,f,condition,log=lambda m:print(m,flush=True))
                        rr=[];pp=[];oo=[]
                        for variant,pred in (("Direct",direct),):
                            oo.append(pd.DataFrame(dict(action_id=g.action_id,model=m,heldout=h,family=f,conditioned=condition,variant=variant,cv=cv,
                                p_harm=pred[:,0],p_neutral=pred[:,1],p_repair=pred[:,2])))
                            for method in methods:
                                # Evaluate only the frozen method scope; fitting can share the union.
                                s=D.scope_map(m,h)[method];ix=np.flatnonzero(g.scope.eq(s));q=g.iloc[ix].reset_index(drop=True)
                                rr.append(dict(model=m,heldout=h,family=f,variant=variant,method=method,**metrics(q,pred[ix])))
                                for lam in (1.,2.,4.):
                                    x=evaluate_policy(q,pred[ix],ha[ix],method,lam).assign(model=m,heldout=h,family=f,variant=variant)
                                    pp.append(x)
                        met=pd.DataFrame(rr).assign(fit_predict_seconds=time.monotonic()-t0);pol=pd.concat(pp,ignore_index=True);oof=pd.concat(oo,ignore_index=True)
                        for x,v in zip(paths,(met,pol,oof)):D.atomic_csv(x,v)
                        D.atomic_json(complete,[D.filehash(x) for x in paths])
                    allmetrics.append(met);allpolicy.append(pol);alloof.append(oof);progress+=1
                    D.progress("PREDICTOR",progress,total,start,0,f"{m}/{h}/{f}")
        met=pd.concat(allmetrics,ignore_index=True);pol=pd.concat(allpolicy,ignore_index=True);oof=pd.concat(alloof,ignore_index=True)
        pol["intervention"]=pol.chosen.ne("No-op").astype(int)
        pol["steering"]=(~pol.chosen.isin(["No-op","HA"])).astype(int)
        pol["ha"]=pol.chosen.eq("HA").astype(int)
        for c in ["actual_utility","repair","harm","oracle","baseline_correct","after_correct","lambda_harm"]:pol[c]=pd.to_numeric(pol[c])
        summary=pol.groupby(["model","heldout","family","variant","method","lambda_harm"]).agg(n=("id","size"),intervention_rate=("intervention","mean"),steering_rate=("steering","mean"),ha_rate=("ha","mean"),repair=("repair","sum"),harm=("harm","sum"),utility=("actual_utility","mean"),oracle=("oracle","mean"),baseline_acc=("baseline_correct","mean"),final_acc=("after_correct","mean")).reset_index()
        summary["repair_rate"]=summary.repair/summary.n;summary["harm_rate"]=summary.harm/summary.n
        summary["delta_accuracy_pp"]=100*(summary.final_acc-summary.baseline_acc)
        macro=summary.groupby(["model","family","variant","method","lambda_harm"])[["utility","oracle","baseline_acc","final_acc","repair_rate","harm_rate","intervention_rate","steering_rate","ha_rate","delta_accuracy_pp"]].mean().reset_index()
        macro["oracle_fraction"]=macro.utility/macro.oracle.where(macro.oracle>0)
        for name,frame in (("Predictor_Metrics",met),("Predictor_OOF",oof),("Policy_Choices",pol),("Policy_Fold_Summary",summary),("Policy_Macro_Summary",macro)):D.atomic_csv(out/(name+".csv"),frame)
        D.atomic_json(out/"Predictor_Complete.json",dict(signature=sig,blocks=progress))
        export_tables(macro,out)
        D.atomic_json(out/"Feature_Audit.json",dict(steering_features=list(FEATURES),conditioned_extra=["detector_margin","detector_alert"],ha_features=["detector_margin","detector_alert","f_prompt_len"],excluded=["f_baseline_gen_len","f_baseline_abstain"],label_only=["before","answerable","utility","baseline_outcome"]))
        import zipfile
        with zipfile.ZipFile(root.parent/"ProVAIL_PreGen_Predictor_Results.zip","w",zipfile.ZIP_DEFLATED) as archive:
            for path in out.iterdir():
                if path.suffix in (".csv",".json",".tex"):archive.write(path,path.name)
        return macro.sort_values("utility",ascending=False)
    finally:lock.close()


def export_tables(macro,out):
    methods=["Independent","Gated","HA+","Unified"]
    template=Path(__file__).with_name("pregen_predictor_table_template.tex").read_text()
    for lam in (1.,2.,4.):
        a=macro[macro.lambda_harm.eq(lam)]
        cols=[(m,k) for m in ("qwen","llama") for k in methods]
        p=a.pivot(index="family",columns=["model","method"],values="delta_accuracy_pp").reindex(columns=pd.MultiIndex.from_tuples(cols))
        assert p.shape==(5,8) and not p.isna().any().any()
        p.to_csv(out/f"Predictor_Table_lambda{int(lam)}.csv")
        rows=[]
        for f in ("Linear","MLP","XGBoost","CatBoost","ExtraTrees"):
            vals=[]
            for c in cols:
                v=p.loc[f,c]; t=f"{v:+.2f}"
                if np.isclose(v,p[c].max()):t=r"\textbf{"+t+"}"
                vals.append(t)
            rows.append(f+" & "+" & ".join(vals)+r" \\")
        (out/f"Predictor_Table_lambda{int(lam)}.tex").write_text(template.replace("ROWS_PLACEHOLDER","\n".join(rows)).replace("LAMBDA_PLACEHOLDER",str(int(lam))))
