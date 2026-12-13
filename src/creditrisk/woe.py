import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WOEEncoder(TransformerMixin, BaseEstimator):
    """Training-only quantile bins with missing bin and smoothed good/bad shares.

    WOE = log(good share / bad share); IV = sum((good share-bad share)*WOE).
    """
    def __init__(self, bins=5, smoothing=0.5):
        self.bins = bins
        self.smoothing = smoothing

    def _bucket(self, values, edges):
        return pd.cut(values, edges, labels=False, include_lowest=True).fillna(-1).astype(int)

    def fit(self, X, y):
        self.columns_ = list(X.columns)
        self.edges_, self.mapping_, self.iv_, self.tables_ = {}, {}, {}, {}
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Both binary classes required")
        for c in self.columns_:
            x = X[c].dropna().to_numpy()
            internal = np.unique(np.quantile(x, np.linspace(0, 1, self.bins+1)[1:-1])) if len(x) else []
            edges = np.r_[-np.inf, internal, np.inf]
            b = self._bucket(X[c], edges).to_numpy()
            keys = np.arange(-1, len(edges)-1)
            good = np.array([np.sum((b==k)&(y==0)) for k in keys], dtype=float)
            bad = np.array([np.sum((b==k)&(y==1)) for k in keys], dtype=float)
            g = (good+self.smoothing)/(good.sum()+len(keys)*self.smoothing)
            d = (bad+self.smoothing)/(bad.sum()+len(keys)*self.smoothing)
            w = np.log(g/d)
            self.edges_[c] = edges
            self.mapping_[c] = dict(zip(keys, w))
            self.iv_[c] = float(np.sum((g-d)*w))
            self.tables_[c] = pd.DataFrame({"bin": keys, "good": good, "bad": bad, "woe": w, "iv": (g-d)*w})
        return self

    def transform(self, X):
        return pd.DataFrame({c: self._bucket(X[c], self.edges_[c]).map(self.mapping_[c]) for c in self.columns_}, index=X.index)
