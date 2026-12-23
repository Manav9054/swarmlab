"""When does a swarm help pick genes? Swarm vs random search vs a simple filter, on leukaemia data.

Data: Golub et al. (1999), 72 patients, 7,129 genes, standard split of 38 patients to search on
and 34 held back. The swarm and the baselines never see the 34 held-back patients while searching.

Every method gets a trade-off curve of (number of genes, cross-validated error). From each curve
we pick the smallest gene set within one patient's worth of the best cross-validated accuracy,
then score that gene set on the 34 held-back patients. Takes about 10 minutes.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

from swarmlab.analysis.pareto import Archive, hypervolume, pareto_front, random_front, swarm_front
from swarmlab.problems.feature_selection import FeatureSelection

N_GENES = 500                # keep the 500 genes that vary most across the training patients
N_SEEDS = 5
ALPHAS = (0.02, 0.1, 0.3, 0.6, 0.9, 0.99)
START = (0.002, 0.05)        # the swarm starts from small gene sets
TOLERANCE = 1 / 38           # one training patient

z = np.load("data/golub_leukemia.npz")
X_train, y_train, X_test, y_test = (z[k].astype(float) for k in ("Xtr", "ytr", "Xte", "yte"))
y_train, y_test = y_train.astype(int), y_test.astype(int)

keep = np.argsort(X_train.var(axis=0))[::-1][:N_GENES]
X_train, X_test = X_train[:, keep], X_test[:, keep]


def problem() -> FeatureSelection:
    return FeatureSelection(X_train, y_train)


def choose(front):
    """Smallest gene set whose CV accuracy is within one patient of the best on this curve."""
    best = max(1 - p["cv_error"] for p in front)
    return next(p for p in front if 1 - p["cv_error"] >= best - TOLERANCE)


def filter_front():
    """Top-k genes ranked by an F-score computed on the training patients only."""
    archive = Archive(problem(), alpha=1.0)
    order = np.argsort(np.nan_to_num(f_classif(X_train, y_train)[0]))[::-1]
    for k in range(1, 41):
        mask = np.zeros(N_GENES)
        mask[order[:k]] = 1.0
        archive(mask)
    return pareto_front(archive.entries)


rows, start = [], time.time()
scorer = problem()
for seed in range(N_SEEDS):
    swarm, calls = swarm_front(problem(), ALPHAS, n_agents=20, max_iter=25, seed=seed, start_density=START)
    fronts = {
        "Swarm": swarm,
        "Random search": random_front(problem(), calls, seed=seed),
        "Filter": filter_front(),
    }
    for name, front in fronts.items():
        pick = choose(front)
        rows.append({
            "seed": seed, "method": name, "area under curve": hypervolume(front, N_GENES),
            "genes picked": pick["n_features"], "CV accuracy": 1 - pick["cv_error"],
            "held-back accuracy": scorer.holdout_accuracy(pick["mask"], X_test, y_test),
        })
    print(f"seed {seed} done ({time.time() - start:.0f} s)", flush=True)

table = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
table.to_csv("results/leukemia_study.csv", index=False)

all_genes = scorer.holdout_accuracy(np.ones(N_GENES), X_test, y_test)
summary = table.groupby("method")[["area under curve", "genes picked", "CV accuracy", "held-back accuracy"]]
print(f"\nAll {N_GENES} genes, no selection: held-back accuracy {all_genes:.3f}")
print(f"(one held-back patient = {1 / len(y_test):.3f})\n")
print(summary.mean().round(3).to_string())
print("\nspread between seeds (std):")
print(summary.std().round(3).to_string())
print("\nSaved results/leukemia_study.csv")