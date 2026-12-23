"""Particle Swarm Optimisation (Kennedy & Eberhart, 1995), written from scratch.

Velocity update:  v = w*v + c1*r1*(pbest - x) + c2*r2*(leader - x)
Supports global-best and ring (local-best) topologies, and linearly decaying inertia.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swarmlab.core import History, Optimizer, Result


class PSO(Optimizer):
    name = "PSO"

    def __init__(self, n_agents: int = 30, max_iter: int = 100, seed: int | None = None,
                 w: float = 0.72, c1: float = 1.49, c2: float = 1.49,
                 w_end: float | None = None, v_max_frac: float = 0.2,
                 topology: str = "global"):
        super().__init__(n_agents, max_iter, seed)
        if topology not in ("global", "ring"):
            raise ValueError("topology must be 'global' or 'ring'")
        self.w, self.c1, self.c2 = w, c1, c2
        self.w_end = w if w_end is None else w_end  # inertia decays linearly to this value
        self.v_max_frac = v_max_frac  # speed limit as a fraction of the search range
        self.topology = topology

    def _leader(self, pbest: np.ndarray, pbest_f: np.ndarray) -> np.ndarray:
        """The position each particle is attracted to socially."""
        if self.topology == "global":
            return np.tile(pbest[np.argmin(pbest_f)], (self.n_agents, 1))
        # ring: each particle only sees itself and its two neighbours
        idx = np.arange(self.n_agents)
        trio = np.stack([idx - 1, idx, idx + 1], axis=1) % self.n_agents
        winner = trio[idx, np.argmin(pbest_f[trio], axis=1)]
        return pbest[winner]

    def optimize(self, func: Callable[[np.ndarray], float], bounds) -> Result:
        b = self._check_bounds(bounds)
        low, high = b[:, 0], b[:, 1]
        dim = len(b)
        rng = np.random.default_rng(self.seed)
        v_max = self.v_max_frac * (high - low)

        # random start: positions inside the bounds, small random velocities
        x = rng.uniform(low, high, (self.n_agents, dim))
        v = rng.uniform(-v_max, v_max, (self.n_agents, dim))
        f = self._evaluate(func, x)
        n_evals = self.n_agents

        # personal bests and the global best
        pbest, pbest_f = x.copy(), f.copy()
        g = int(np.argmin(pbest_f))
        gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])

        hist = History()
        hist.record(x, f, gbest_f, gbest, n_evals)

        for t in range(self.max_iter):
            w = self.w + (self.w_end - self.w) * t / max(1, self.max_iter - 1)
            leader = self._leader(pbest, pbest_f)
            r1 = rng.random((self.n_agents, dim))
            r2 = rng.random((self.n_agents, dim))

            # the heart of PSO: momentum + pull to own best + pull to the leader
            v = w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (leader - x)
            v = np.clip(v, -v_max, v_max)
            x = x + v

            # keep particles inside the search space; weaken velocity where they hit a wall
            hit_wall = (x < low) | (x > high)
            x = np.clip(x, low, high)
            v[hit_wall] *= -0.5

            f = self._evaluate(func, x)
            n_evals += self.n_agents

            # update personal bests, then the global best
            better = f < pbest_f
            pbest[better], pbest_f[better] = x[better], f[better]
            g = int(np.argmin(pbest_f))
            if pbest_f[g] < gbest_f:
                gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])

            hist.record(x, f, gbest_f, gbest, n_evals)

        return Result(gbest, gbest_f, hist, n_evals)