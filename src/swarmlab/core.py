"""Shared interface for every swarm algorithm in SwarmLab.

Every optimiser records a full History (positions and best score at each iteration).
The same object feeds experiments, plots and the live animations in the app.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class History:
    """Everything that happened during one optimisation run."""

    positions: list[np.ndarray] = field(default_factory=list)  # (n_agents, dim) per iteration
    scores: list[np.ndarray] = field(default_factory=list)  # (n_agents,) per iteration
    best_score: list[float] = field(default_factory=list)  # global best so far
    best_position: list[np.ndarray] = field(default_factory=list)
    evaluations: list[int] = field(default_factory=list)  # cumulative function evaluations

    def record(self, pos, scores, best_f, best_x, n_evals) -> None:
        self.positions.append(pos.copy())
        self.scores.append(scores.copy())
        self.best_score.append(float(best_f))
        self.best_position.append(best_x.copy())
        self.evaluations.append(int(n_evals))


@dataclass
class Result:
    """What a finished run hands back."""

    best_position: np.ndarray
    best_score: float
    history: History
    n_evaluations: int


class Optimizer(ABC):
    """Base class: minimise `func` inside `bounds` using a population of agents."""

    name = "Optimizer"

    def __init__(self, n_agents: int = 30, max_iter: int = 100, seed: int | None = None):
        if n_agents < 2:
            raise ValueError("n_agents must be at least 2")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.n_agents = n_agents
        self.max_iter = max_iter
        self.seed = seed

    @abstractmethod
    def optimize(self, func: Callable[[np.ndarray], float], bounds: np.ndarray) -> Result:
        """Minimise `func`. `bounds` has shape (dim, 2) as [low, high] per dimension."""

    @staticmethod
    def _check_bounds(bounds) -> np.ndarray:
        b = np.asarray(bounds, dtype=float)
        if b.ndim != 2 or b.shape[1] != 2:
            raise ValueError("bounds must have shape (dim, 2)")
        if np.any(b[:, 0] >= b[:, 1]):
            raise ValueError("each lower bound must be below its upper bound")
        return b

    @staticmethod
    def _evaluate(func: Callable[[np.ndarray], float], pos: np.ndarray) -> np.ndarray:
        return np.array([func(x) for x in pos], dtype=float)