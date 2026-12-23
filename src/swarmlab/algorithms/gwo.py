"""Grey Wolf Optimiser (Mirjalili, Mirjalili & Lewis, 2014), written from scratch.

The three best wolves (alpha, beta, delta) lead the pack. Every other wolf moves to the
average of three positions, each one computed relative to one of the leaders.
The parameter `a` shrinks from 2 to 0, which shifts the pack from exploring to attacking.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swarmlab.core import History, Optimizer, Result


class GWO(Optimizer):
    name = "GWO"

    def __init__(self, n_agents: int = 30, max_iter: int = 100, seed: int | None = None):
        if n_agents < 3:
            raise ValueError("GWO needs at least 3 wolves (alpha, beta, delta)")
        super().__init__(n_agents, max_iter, seed)

    def optimize(self, func: Callable[[np.ndarray], float], bounds) -> Result:
        b = self._check_bounds(bounds)
        low, high = b[:, 0], b[:, 1]
        dim = len(b)
        rng = np.random.default_rng(self.seed)

        x = rng.uniform(low, high, (self.n_agents, dim))
        f = self._evaluate(func, x)
        n_evals = self.n_agents

        # leaders = the three best positions found so far (alpha best, then beta, then delta)
        order = np.argsort(f)[:3]
        leaders, leader_f = x[order].copy(), f[order].copy()

        hist = History()
        hist.record(x, f, leader_f[0], leaders[0], n_evals)

        for t in range(self.max_iter):
            a = 2.0 * (1.0 - t / self.max_iter)  # decreases linearly from 2 to 0

            # each wolf is pulled towards a point near each of the three leaders
            pulls = np.zeros((3, self.n_agents, dim))
            for k in range(3):
                r1 = rng.random((self.n_agents, dim))
                r2 = rng.random((self.n_agents, dim))
                A = 2 * a * r1 - a            # in [-a, a]: |A|<1 attack, |A|>1 search
                C = 2 * r2                     # random emphasis on the leader
                D = np.abs(C * leaders[k] - x)  # distance to the (weighted) leader
                pulls[k] = leaders[k] - A * D
            x = np.clip(pulls.mean(axis=0), low, high)

            f = self._evaluate(func, x)
            n_evals += self.n_agents

            # keep the three best of (old leaders + new pack)
            all_x = np.vstack([leaders, x])
            all_f = np.concatenate([leader_f, f])
            order = np.argsort(all_f)[:3]
            leaders, leader_f = all_x[order].copy(), all_f[order].copy()

            hist.record(x, f, leader_f[0], leaders[0], n_evals)

        return Result(leaders[0].copy(), float(leader_f[0]), hist, n_evals)