"""Tune an SVM on the breast-cancer data with a swarm, Optuna and random search.

Every method gets the same number of model evaluations (the budget) and is repeated
with several random seeds, because a single run proves very little.
"""
import time

from sklearn.datasets import load_breast_cancer

from swarmlab import ABC, GWO, PSO
from swarmlab.analysis.tuning_compare import compare
from swarmlab.problems.tuning import HyperparameterTuning

BUDGET = 60  # model evaluations per run
SEEDS = range(10)

X, y = load_breast_cancer(return_X_y=True)
problem = HyperparameterTuning(X, y, model="svm", cv=5)

start = time.time()
scores = compare(problem, BUDGET, SEEDS, swarms={"PSO": PSO, "GWO": GWO, "ABC": ABC})

print(f"SVM on breast cancer: {BUDGET} evaluations per run, {len(SEEDS)} runs per method")
print(f"{'method':15s} {'mean error':>11s} {'std':>7s} {'best':>7s} {'worst':>7s}")
for name, e in sorted(scores.items(), key=lambda kv: kv[1].mean()):
    print(f"{name:15s} {e.mean():11.4f} {e.std(ddof=1):7.4f} {e.min():7.4f} {e.max():7.4f}")
print(f"(error = 1 - cross-validated accuracy; lower is better; {time.time() - start:.0f} s)")