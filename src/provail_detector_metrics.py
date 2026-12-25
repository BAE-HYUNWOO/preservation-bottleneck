"""Binary unanswerability metrics and downstream hard abstention."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, balanced_accuracy_score, f1_score

def threshold_ba(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) != 2 or not np.isfinite(score).all():
        raise ValueError("Threshold selection requires both classes and finite scores")
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    # sklearn orders thresholds descending; ties prefer fewer alerts.
    i = int(np.argmax(tpr - fpr))
    t = float(thresholds[i])
    return t if np.isfinite(t) else float(np.nextafter(score.max(), np.inf))

def metrics(y, score, threshold):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) != 2 or not np.isfinite(score).all():
        raise ValueError("Metrics require both classes and finite scores")
    pred = score >= threshold
    return dict(auroc=float(roc_auc_score(y, score)),
                auprc=float(average_precision_score(y, score)),
                ba=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0,1], average="macro", zero_division=0)),
                n=int(len(y)), n_u=int(y.sum()), alert_rate=float(pred.mean()))

def hard_abstention(y, alert, baseline_correct, baseline_outcome):
    """Alert overwrites response with literal ABSTAIN; non-alert retains response."""
    y = np.asarray(y, bool); alert = np.asarray(alert, bool)
    b = np.asarray(baseline_correct, bool); state = np.asarray(baseline_outcome, str)
    after = np.where(alert, y, b)
    outcome = np.where(alert, np.where(y, "AbsU", "AbsA"), state)
    return after, outcome, (~b & after), (b & ~after)
