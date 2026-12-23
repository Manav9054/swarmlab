"""Hyperparameter tuning as an optimisation problem.

Every optimiser searches the unit cube [0, 1]^d. `decode` maps a point of the cube to real
hyperparameter values (log-scaled where that makes sense, rounded for whole numbers).
The fitness is the cross-validated error rate (1 - accuracy), so lower is better.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class Param:
    name: str
    low: float
    high: float
    log: bool = False      # search on a log scale (for values spanning many orders of magnitude)
    integer: bool = False  # round to a whole number

    def decode(self, u: float) -> float | int:
        """Map u in [0, 1] to the real range."""
        u = float(np.clip(u, 0.0, 1.0))
        if self.log:
            value = float(np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low))))
        else:
            value = self.low + u * (self.high - self.low)
        return int(round(value)) if self.integer else value


# search space and model factory for each supported model
SEARCH_SPACES: dict[str, list[Param]] = {
    "svm": [Param("C", 1e-2, 1e3, log=True), Param("gamma", 1e-5, 1e1, log=True)],
    "forest": [Param("n_estimators", 10, 100, integer=True),
               Param("max_depth", 2, 20, integer=True),
               Param("min_samples_leaf", 1, 10, integer=True)],
}


def _build(model: str, params: dict):
    if model == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", **params))
    return RandomForestClassifier(random_state=0, n_jobs=1, **params)


class HyperparameterTuning:
    def __init__(self, X, y, model: str = "svm", cv: int = 5, seed: int = 0):
        if model not in SEARCH_SPACES:
            raise ValueError(f"model must be one of {sorted(SEARCH_SPACES)}")
        self.X, self.y = np.asarray(X, dtype=float), np.asarray(y)
        self.model = model
        self.params = SEARCH_SPACES[model]
        self.folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        self._cache: dict[tuple, float] = {}

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def bounds(self) -> np.ndarray:
        return np.tile([0.0, 1.0], (self.dim, 1))

    def decode(self, x) -> dict:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dim,):
            raise ValueError(f"expected {self.dim} values, got shape {x.shape}")
        return {p.name: p.decode(u) for p, u in zip(self.params, x)}

    def error(self, params: dict) -> float:
        """Cross-validated error rate of the model built with these real hyperparameters."""
        key = tuple(sorted(params.items()))
        if key not in self._cache:
            acc = cross_val_score(_build(self.model, params), self.X, self.y, cv=self.folds).mean()
            self._cache[key] = float(1.0 - acc)
        return self._cache[key]

    def holdout_error(self, params: dict, X_test, y_test) -> float:
        """Error on patients the search never saw: train on all training data, test on these."""
        model = _build(self.model, params).fit(self.X, self.y)
        return float(1.0 - model.score(np.asarray(X_test, dtype=float), y_test))

    def __call__(self, x) -> float:
        """Fitness of a point in the unit cube (lower is better)."""
        return self.error(self.decode(x))