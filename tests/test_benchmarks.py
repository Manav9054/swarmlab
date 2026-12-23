import numpy as np
import pytest

from swarmlab import BENCHMARKS


@pytest.mark.parametrize("name", list(BENCHMARKS))
@pytest.mark.parametrize("dim", [2, 5, 10])
def test_known_optimum_value(name, dim):
    """Every function must score its known optimum at its known best point."""
    b = BENCHMARKS[name]
    x = np.full(dim, b.optimum_at)
    assert b.func(x) == pytest.approx(b.optimum, abs=1e-3)


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_optimum_is_a_minimum(name):
    """Random points inside the bounds must never beat the global optimum."""
    b = BENCHMARKS[name]
    rng = np.random.default_rng(0)
    pts = rng.uniform(b.low, b.high, (200, 5))
    assert all(b.func(p) >= b.optimum - 1e-3 for p in pts)


def test_bounds_shape():
    assert BENCHMARKS["Sphere"].bounds(7).shape == (7, 2)

def test_shifted_moves_the_minimum_and_keeps_its_value():
    from swarmlab.problems.benchmarks import shifted

    for name in ("Sphere", "Rastrigin", "Ackley", "Griewank"):
        b = shifted(BENCHMARKS[name], 0.5)
        best = np.full(5, b.optimum_at)
        assert abs(b.func(best) - b.optimum) < 1e-9
        assert b.low < b.optimum_at < b.high
        assert b.func(np.zeros(5)) > b.optimum + 1e-6  # the old centre is no longer the best