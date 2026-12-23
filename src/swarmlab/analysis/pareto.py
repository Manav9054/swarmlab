"""Multi-objective feature selection: the whole trade-off between accuracy and number of features.

One run of the swarm gives one answer. Here we run it with several different balances between the
two goals, remember every subset it tried, and keep the ones that nothing else beats on both goals
(the Pareto front).
"""
from __future__ import annotations

import numpy as np

from swarmlab.algorithms.bpso import BinaryPSO


class Archive:
    """Scores subsets for one balance (alpha) and remembers every subset it is asked about."""

    def __init__(self, problem, alpha: float):
        self.problem, self.alpha = problem, alpha
        self.entries: dict[bytes, tuple[int, float]] = {}  # mask -> (features kept, CV error)
        self.calls = 0

    def __call__(self, x) -> float:
        self.calls += 1
        mask = np.asarray(x) > 0.5
        k = int(mask.sum())
        if k == 0:
            return 1.0
        error = 1.0 - self.problem.accuracy(mask)
        self.entries[mask.tobytes()] = (k, error)
        return self.alpha * error + (1.0 - self.alpha) * k / self.problem.n_features


def pareto_front(entries: dict[bytes, tuple[int, float]]) -> list[dict]:
    """Keep subsets that no other subset beats on both fewer features and lower error.

    Returns one dict per front point, ordered from fewest to most features.
    """
    best: dict[int, tuple[float, bytes]] = {}
    for key, (k, err) in entries.items():
        if k not in best or err < best[k][0]:
            best[k] = (err, key)
    front, lowest = [], np.inf
    for k in sorted(best):
        err, key = best[k]
        if err < lowest:  # strictly better than every smaller subset
            front.append({"n_features": k, "cv_error": err, "mask": np.frombuffer(key, dtype=bool)})
            lowest = err
    return front


def hypervolume(front: list[dict], n_total: int) -> float:
    """Area (0 to 1) dominated by the front; bigger is better.

    Measured in the box from 0 to all features and from error 0 to error 1.
    """
    area, prev_err = 0.0, 1.0
    for point in front:
        area += (n_total - point["n_features"]) / n_total * (prev_err - point["cv_error"])
        prev_err = point["cv_error"]
    return float(area)


def swarm_front(problem, alphas=(0.5, 0.8, 0.9, 0.95, 0.99), n_agents: int = 30,
                max_iter: int = 40, seed: int = 0,
                start_density=0.5) -> tuple[list[dict], int]:
    """Run BinaryPSO once per alpha, pool everything it tried, return (front, fitness calls)."""
    pooled, calls = {}, 0
    for i, alpha in enumerate(alphas):
        archive = Archive(problem, alpha)
        swarm = BinaryPSO(n_agents=n_agents, max_iter=max_iter, seed=seed * 100 + i,
                          start_density=start_density)
        swarm.optimize(archive, problem.bounds)
        pooled.update(archive.entries)
        calls += archive.calls
    return pareto_front(pooled), calls


def random_front(problem, calls: int, seed: int = 0) -> list[dict]:
    """The same number of fitness calls spent on random subsets of random sizes (the baseline)."""
    rng = np.random.default_rng(seed)
    archive = Archive(problem, alpha=1.0)
    n = problem.n_features
    for _ in range(calls):
        k = int(rng.integers(1, n + 1))
        mask = np.zeros(n)
        mask[rng.choice(n, size=k, replace=False)] = 1.0
        archive(mask)
    return pareto_front(archive.entries)