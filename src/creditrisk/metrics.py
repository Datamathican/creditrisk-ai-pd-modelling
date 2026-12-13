import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_score, recall_score


def evaluate(y, p, threshold=0.15):
    y, p = np.asarray(y), np.asarray(p)
    auc = roc_auc_score(y, p)
    return {"roc_auc": float(auc), "gini": float(2*auc-1),
            "ks": float(ks_2samp(p[y==0], p[y==1]).statistic),
            "average_precision": float(average_precision_score(y,p)),
            "brier": float(brier_score_loss(y,p)), "event_rate": float(y.mean()),
            "precision": float(precision_score(y,p>=threshold,zero_division=0)),
            "recall": float(recall_score(y,p>=threshold,zero_division=0)), "n": len(y)}


def stability(reference, current, bins=10):
    """PSI/CSI with fixed reference quantiles and separate missing bin."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    valid = reference[np.isfinite(reference)]
    if not len(valid):
        raise ValueError("No finite reference values")
    edges = np.r_[-np.inf, np.unique(np.quantile(valid,np.linspace(0,1,bins+1)[1:-1])),np.inf]
    def shares(a):
        f = a[np.isfinite(a)]
        counts = np.r_[np.histogram(f,edges)[0],len(a)-len(f)] + 0.5
        return counts/counts.sum()
    r,c = shares(reference),shares(current)
    return float(np.sum((c-r)*np.log(c/r)))
