"""Scaling of the audio features. Fit on train, reuse everywhere."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, SKEWED


class Prep:
    """log1p on skewed columns, then standard scaling."""

    def __init__(self):
        self.scaler = StandardScaler()

    def _log(self, X):
        X = np.array(X, dtype=float, copy=True)
        for name in SKEWED:
            X[:, FEATURES.index(name)] = np.log1p(X[:, FEATURES.index(name)])
        return X

    def fit(self, X):
        self.scaler.fit(self._log(X))
        return self

    def transform(self, X):
        return self.scaler.transform(self._log(X))

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse(self, Z):
        X = self.scaler.inverse_transform(Z)
        for name in SKEWED:
            X[:, FEATURES.index(name)] = np.expm1(X[:, FEATURES.index(name)])
        return X
