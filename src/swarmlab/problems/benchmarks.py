"""Classic continuous benchmark functions (all minimisation, global minimum known)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Benchmark:
    name: str
    func: Callable[[np.ndarray], float]
    low: float
    high: float
    optimum: float  # value of the global minimum
    optimum_at: float  # every coordinate of the global minimiser
    description: str

    def bounds(self, dim: int) -> np.ndarray:
        """Search-space bounds as a (dim, 2) array of [low, high] rows."""
        return np.tile([self.low, self.high], (dim, 1)).astype(float)


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x ** 2))


def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def ackley(x: np.ndarray) -> float:
    n = len(x)
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def griewank(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    return float(np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))) + 1)


def schwefel(x: np.ndarray) -> float:
    return float(418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


BENCHMARKS: dict[str, Benchmark] = {
    "Sphere": Benchmark("Sphere", sphere, -5.12, 5.12, 0.0, 0.0,
                        "Smooth bowl with one minimum. The easy baseline."),
    "Rastrigin": Benchmark("Rastrigin", rastrigin, -5.12, 5.12, 0.0, 0.0,
                           "Regular grid of local minima. Tests exploration."),
    "Ackley": Benchmark("Ackley", ackley, -32.768, 32.768, 0.0, 0.0,
                        "Nearly flat outer region with a deep central hole."),
    "Rosenbrock": Benchmark("Rosenbrock", rosenbrock, -5.0, 10.0, 0.0, 1.0,
                            "Narrow curved valley. Easy to find, hard to follow."),
    "Griewank": Benchmark("Griewank", griewank, -600.0, 600.0, 0.0, 0.0,
                          "Many shallow local minima over a wide area."),
    "Schwefel": Benchmark("Schwefel", schwefel, -500.0, 500.0, 0.0, 420.9687,
                          "Deceptive: best minimum is far from the next best."),
}


def shifted(benchmark: Benchmark, fraction: float = 0.5) -> Benchmark:
    """The same problem with its best answer moved away from the centre of the search area.

    Every coordinate of the minimiser moves by `fraction` of the half-width of the bounds.
    The shape of the landscape is unchanged, only where the best point sits.
    """
    shift = fraction * (benchmark.high - benchmark.low) / 2
    func = benchmark.func

    def moved(x: np.ndarray) -> float:
        return func(np.asarray(x, dtype=float) - shift)

    return Benchmark(f"{benchmark.name} (shifted)", moved, benchmark.low, benchmark.high,
                     benchmark.optimum, benchmark.optimum_at + shift, benchmark.description)