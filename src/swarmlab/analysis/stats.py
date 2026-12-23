"""Fair comparison of optimisers: many repeated runs, then proper statistical tests."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats


def run_many(algorithms: dict, benchmark, dim: int = 10, n_agents: int = 30,
             max_iter: int = 150, seeds=range(30)) -> dict[str, np.ndarray]:
    """Run every algorithm once per seed on one benchmark. Returns the final best score of each run.

    Run number i uses the same seed for every algorithm, so the runs are paired.
    """
    bounds = benchmark.bounds(dim)
    out = {}
    for name, cls in algorithms.items():
        scores = []
        for s in seeds:
            optimizer = cls(n_agents=n_agents, max_iter=max_iter, seed=int(s))
            scores.append(optimizer.optimize(benchmark.func, bounds).best_score)
        out[name] = np.array(scores, dtype=float)
    return out


def friedman_test(scores: dict[str, np.ndarray]) -> float:
    """p-value of 'all algorithms perform the same' (needs 3 or more algorithms)."""
    return float(stats.friedmanchisquare(*scores.values()).pvalue)


def holm(p_values: list[float]) -> list[float]:
    """Holm correction: when you make many comparisons, some look significant by luck."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def pairwise_wilcoxon(scores: dict[str, np.ndarray]) -> list[dict]:
    """Paired Wilcoxon test for every pair of algorithms, with Holm-corrected p-values."""
    rows = []
    for a, b in combinations(scores, 2):
        x, y = scores[a], scores[b]
        p = 1.0 if np.allclose(x, y) else float(stats.wilcoxon(x, y).pvalue)
        rows.append({"A": a, "B": b, "median A": float(np.median(x)), "median B": float(np.median(y)),
                     "wins A": int(np.sum(x < y)), "wins B": int(np.sum(y < x)), "p": p})
    for row, adj in zip(rows, holm([r["p"] for r in rows])):
        row["p (Holm)"] = adj
    return rows