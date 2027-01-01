from .paths import ROOT
import pandas as pd
METHODS={'CoT':'CoT','P(True)':'P(True)','CAA':'CAA','Lavi + HA':'Lavi_plus_HA','Ans. steer.':'Ans._steer.'}

def load_test(model,fold,method,root=ROOT):
    d=pd.read_csv(root/'results/external125_v1/full'/model/fold/METHODS[method]/'Test/Judgments.csv')
    assert len(d)==700 and d.id.is_unique
    return d.assign(model=model,heldout=fold,method=method,correct=d.outcome.isin(['CorrectA','AbsU']))

def run_generation(*args,**kwargs):
    from src.external_baseline_engine import run
    kwargs.setdefault('methods',tuple(METHODS))
    return run(*args,**kwargs)
