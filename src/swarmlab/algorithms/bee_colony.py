"""Artificial Bee Colony (Karaboga, 2005), written from scratch.

The colony has three kinds of bees working on a set of food sources (candidate solutions):
  employed bees  - each one tweaks its own food source and keeps the change only if it is better
  onlooker bees  - choose a food source with probability proportional to its quality, then tweak it
  scout bees     - when a source has not improved for `limit` tries, abandon it for a random one
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swarmlab.core import History, Optimizer, Result


class ABC(Optimizer):
    name = "ABC"

    def __init__(self, n_agents: int = 30, max_iter: int = 100, seed: int | None = None,
                 limit: int | None = None):
        """`n_agents` is the colony size: half employed bees, half onlookers.
        The number of food sources is therefore n_agents // 2."""
        if n_agents < 4:
            raise ValueError("ABC needs at least 4 bees (2 employed + 2 onlookers)")
        super().__init__(n_agents, max_iter, seed)
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit

    @staticmethod
    def _quality(f: np.ndarray) -> np.ndarray:
        """Turn 'lower is better' scores into positive qualities for roulette selection."""
        return np.where(f >= 0, 1.0 / (1.0 + f), 1.0 + np.abs(f))

    def optimize(self, func: Callable[[np.ndarray], float], bounds) -> Result:
        b = self._check_bounds(bounds)
        low, high = b[:, 0], b[:, 1]
        dim = len(b)
        rng = np.random.default_rng(self.seed)
        n_src = self.n_agents // 2
        limit = self.limit if self.limit is not None else n_src * dim

        x = rng.uniform(low, high, (n_src, dim))
        f = self._evaluate(func, x)
        n_evals = n_src
        trials = np.zeros(n_src, dtype=int)

        g = int(np.argmin(f))
        best_x, best_f = x[g].copy(), float(f[g])

        hist = History()
        hist.record(x, f, best_f, best_x, n_evals)

        def explore(sources: np.ndarray) -> None:
            """Each bee tweaks one random dimension of its source, using a random neighbour."""
            nonlocal n_evals, best_x, best_f
            m = len(sources)
            partner = rng.integers(0, n_src - 1, m)
            partner = np.where(partner >= sources, partner + 1, partner)  # never itself
            j = rng.integers(0, dim, m)
            phi = rng.uniform(-1, 1, m)

            cand = x[sources].copy()
            rows = np.arange(m)
            cand[rows, j] += phi * (x[sources, j] - x[partner, j])
            cand = np.clip(cand, low, high)
            cand_f = self._evaluate(func, cand)
            n_evals += m

            for i in range(m):  # greedy selection: keep the better of old and new
                s = sources[i]
                if cand_f[i] < f[s]:
                    x[s], f[s], trials[s] = cand[i], cand_f[i], 0
                else:
                    trials[s] += 1

        for _ in range(self.max_iter):
            explore(np.arange(n_src))  # employed bees: one per source

            q = self._quality(f)  # onlooker bees: favour good sources
            explore(rng.choice(n_src, size=n_src, p=q / q.sum()))

            g = int(np.argmin(f))  # remember the best ever seen
            if f[g] < best_f:
                best_x, best_f = x[g].copy(), float(f[g])

            worst = int(np.argmax(trials))  # scout bee: at most one abandonment per cycle
            if trials[worst] > limit:
                x[worst] = rng.uniform(low, high)
                f[worst] = func(x[worst])
                n_evals += 1
                trials[worst] = 0

            hist.record(x, f, best_f, best_x, n_evals)

        return Result(best_x, best_f, hist, n_evals)