"""Feature selection as an optimisation problem for a swarm.

A candidate solution is a vector of bits, one per feature (1 = keep, 0 = drop).
Its fitness (lower is better) balances two goals:

    fitness = alpha * (1 - accuracy) + (1 - alpha) * (features kept / all features)

`accuracy` is the mean cross-validated accuracy of a classifier trained on the kept features.
Data scaling happens inside each cross-validation fold, so no information leaks from the test
fold into training.
"""
from __future__ import annotations
from xml.parsers.expat import model

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class FeatureSelection:
    def __init__(self, X, y, feature_names=None, estimator=None, alpha: float = 0.95,
                 cv: int = 5, seed: int = 0):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        if self.X.ndim != 2 or len(self.X) != len(self.y):
            raise ValueError("X must be 2D with one row per label in y")
        self.n_features = self.X.shape[1]
        self.feature_names = ([str(n) for n in feature_names] if feature_names is not None
                              else [f"feature_{i}" for i in range(self.n_features)])
        if len(self.feature_names) != self.n_features:
            raise ValueError("feature_names must have one name per column of X")
        self.alpha = alpha
        self.model = make_pipeline(StandardScaler(),
                                   clone(estimator) if estimator is not None
                                   else KNeighborsClassifier(n_neighbors=5))
        # fixed folds: the same subset must always get the same score
        self.folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        self._cache: dict[bytes, float] = {}

    @property
    def bounds(self) -> np.ndarray:
        """One [0, 1] row per feature, the shape every optimiser expects."""
        return np.tile([0.0, 1.0], (self.n_features, 1))

    def _mask(self, x) -> np.ndarray:
        mask = np.asarray(x) > 0.5
        if mask.shape != (self.n_features,):
            raise ValueError(f"expected {self.n_features} bits, got shape {mask.shape}")
        return mask

    def accuracy(self, mask: np.ndarray) -> float:
        """Cross-validated accuracy using only the features where mask is True."""
        if not mask.any():
            return 0.0
        key = mask.tobytes()
        if key not in self._cache:
            self._cache[key] = float(
                cross_val_score(self.model, self.X[:, mask], self.y, cv=self.folds).mean())
        return self._cache[key]
    
    def holdout_accuracy(self, x, X_test, y_test) -> float:
        """Accuracy on patients the search never saw: train on all training data, test on these."""
        mask = self._mask(x)
        if not mask.any():
            return 0.0
        model = clone(self.model).fit(self.X[:, mask], self.y)
        return float(model.score(np.asarray(X_test, dtype=float)[:, mask], y_test))
   

    def __call__(self, x) -> float:
        """Fitness of a bit vector (lower is better). An empty subset scores the worst, 1.0."""
        mask = self._mask(x)
        if not mask.any():
            return 1.0
        share = mask.sum() / self.n_features
        return self.alpha * (1.0 - self.accuracy(mask)) + (1.0 - self.alpha) * share

    def details(self, x) -> dict:
        """Human-readable summary of a subset."""
        mask = self._mask(x)
        return {
            "accuracy": self.accuracy(mask),
            "n_selected": int(mask.sum()),
            "n_total": self.n_features,
            "fitness": self(x),
            "selected": [n for n, keep in zip(self.feature_names, mask) if keep],
        }


def breast_cancer_problem(**kwargs) -> FeatureSelection:
    """Wisconsin breast cancer data: 569 patients, 30 measurements, benign vs malignant."""
    data = load_breast_cancer()
    return FeatureSelection(data.data, data.target, feature_names=data.feature_names, **kwargs)