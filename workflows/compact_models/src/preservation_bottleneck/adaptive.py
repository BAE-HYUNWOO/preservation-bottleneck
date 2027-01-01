import numpy as np

def choose(score,actions,weight=0,peak=None):
    actions=np.asarray(actions); score=np.asarray(score)
    assert score.ndim==2 and score.shape[1]==len(actions) and np.isfinite(score).all()
    if weight: score=score-weight*actions/peak
    return actions[[min(np.flatnonzero(row==row.max()),key=lambda j:actions[j]) for row in score]]

def predict(bundle,X,weight=0,peak=None):
    xx=bundle['scaler'].transform(X)
    score=np.column_stack([np.full(len(X),h,float) if isinstance(h,(int,np.integer)) else h.predict_proba(xx)[:,1] for h in bundle['heads']])
    return choose(score,bundle['actions'],weight,peak)


def load_predictor(model, fold):
    import joblib
    import pandas as pd
    from .paths import ARTIFACTS

    root = ARTIFACTS / "frozen" / model / "adaptive"
    row = pd.read_csv(
        root / "Frozen_Selections.csv"
    ).set_index("heldout").loc[fold]

    bundle = joblib.load(
        root / fold / "Frozen_Predictor.joblib"
    )

    return row, bundle
