import numpy as np
import pytest

from swarmlab import BENCHMARKS
from swarmlab.algorithms.gwo import GWO


def run(name="Sphere", dim=5, **kw):
    b = BENCHMARKS[name]
    return GWO(**kw).optimize(b.func, b.bounds(dim))


def test_solves_sphere():
    assert run(n_agents=30, max_iter=200, seed=0).best_score < 1e-6


def test_same_seed_is_reproducible():
    a, b = run(seed=7, max_iter=30), run(seed=7, max_iter=30)
    assert a.best_score == b.best_score
    np.testing.assert_array_equal(a.best_position, b.best_position)


def test_best_score_never_gets_worse():
    s = np.array(run("Rastrigin", seed=3, max_iter=60).history.best_score)
    assert np.all(np.diff(s) <= 0)


def test_wolves_stay_in_bounds():
    b = BENCHMARKS["Ackley"]
    r = GWO(n_agents=20, max_iter=50, seed=5).optimize(b.func, b.bounds(3))
    assert all(p.min() >= b.low and p.max() <= b.high for p in r.history.positions)


def test_history_and_evaluation_count():
    r = run(n_agents=10, max_iter=25, seed=0)
    assert len(r.history.positions) == 26
    assert r.n_evaluations == 10 * 26


def test_needs_three_wolves():
    with pytest.raises(ValueError):
        GWO(n_agents=2)