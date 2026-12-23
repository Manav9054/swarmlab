"""Binary Particle Swarm Optimisation (Kennedy & Eberhart, 1997), written from scratch.

Same velocity rule as ordinary PSO, but a position is a vector of bits (0 or 1).
The velocity no longer moves the particle. It sets the *probability* that each bit is 1:

    P(bit = 1) = sigmoid(velocity) = 1 / (1 + exp(-velocity))

Use it for yes/no decisions, for example "is this feature selected?".
`bounds` only supplies the number of bits: pass an array of shape (n_bits, 2).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swarmlab.core import History, Optimizer, Result


class BinaryPSO(Optimizer):
    name = "BinaryPSO"

    def __init__(self, n_agents: int = 30, max_iter: int = 100, seed: int | None = None,
                 w: float = 0.9, w_end: float = 0.4, c1: float = 2.0, c2: float = 2.0,
                 v_max: float = 6.0,
                 start_density: float | tuple[float, float] = 0.5):
        super().__init__(n_agents, max_iter, seed)
        if v_max <= 0:
            raise ValueError("v_max must be positive")
        self.w, self.w_end, self.c1, self.c2, self.v_max = w, w_end, c1, c2, v_max
        self.start_density = start_density

    def optimize(self, func: Callable[[np.ndarray], float], bounds) -> Result:
        n_bits = len(self._check_bounds(bounds))
        rng = np.random.default_rng(self.seed)

        # starting bits: one share of 1-bits for everyone, or (low, high) to give each particle its own
        if isinstance(self.start_density, tuple):
            density = rng.uniform(*self.start_density, (self.n_agents, 1))
        else:
            density = self.start_density
        x = (rng.random((self.n_agents, n_bits)) < density).astype(float)
        v = rng.uniform(-1.0, 1.0, (self.n_agents, n_bits))
        f = self._evaluate(func, x)
        n_evals = self.n_agents

        pbest, pbest_f = x.copy(), f.copy()
        g = int(np.argmin(pbest_f))
        gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])

        hist = History()
        hist.record(x, f, gbest_f, gbest, n_evals)

        for t in range(self.max_iter):
            w = self.w + (self.w_end - self.w) * t / max(1, self.max_iter - 1)
            r1 = rng.random((self.n_agents, n_bits))
            r2 = rng.random((self.n_agents, n_bits))

            # identical to PSO: momentum + pull to own best + pull to the swarm's best
            v = w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x)
            v = np.clip(v, -self.v_max, self.v_max)

            # the new twist: velocity becomes a probability, and each bit is re-drawn
            prob_one = 1.0 / (1.0 + np.exp(-v))
            x = (rng.random((self.n_agents, n_bits)) < prob_one).astype(float)

            f = self._evaluate(func, x)
            n_evals += self.n_agents

            better = f < pbest_f
            pbest[better], pbest_f[better] = x[better], f[better]
            g = int(np.argmin(pbest_f))
            if pbest_f[g] < gbest_f:
                gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])

            hist.record(x, f, gbest_f, gbest, n_evals)

        return Result(gbest, gbest_f, hist, n_evals)