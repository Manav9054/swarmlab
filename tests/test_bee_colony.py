import numpy as np
import pytest

from swarmlab import BENCHMARKS
from swarmlab.algorithms.bee_colony import ABC


def run(name="Sphere", dim=5, **kw):
    b = BENCHMARKS[name]
    return ABC(**kw).optimize(b.func, b.bounds(dim))


def test_solves_sphere():
    assert run(n_agents=40, max_iter=300, seed=0).best_score < 1e-3


def test_same_seed_is_reproducible():
    a, b = run(seed=7, max_iter=30), run(seed=7, max_iter=30)
    assert a.best_score == b.best_score
    np.testing.assert_array_equal(a.best_position, b.best_position)


def test_best_score_never_gets_worse():
    s = np.array(run("Rastrigin", seed=3, max_iter=60).history.best_score)
    assert np.all(np.diff(s) <= 0)


def test_sources_stay_in_bounds():
    b = BENCHMARKS["Ackley"]
    r = ABC(n_agents=20, max_iter=50, seed=5).optimize(b.func, b.bounds(3))
    assert all(p.min() >= b.low and p.max() <= b.high for p in r.history.positions)


def test_food_sources_are_half_the_colony():
    r = run(n_agents=20, max_iter=5, seed=0)
    assert r.history.positions[0].shape == (10, 5)


def test_evaluation_count_matches_history():
    r = run(n_agents=10, max_iter=25, seed=0)
    assert r.n_evaluations == r.history.evaluations[-1]
    assert r.n_evaluations >= 5 + 25 * 10  # initial + employed + onlookers (+ scouts)


def test_scouts_fire_with_tiny_limit():
    """With limit=1, abandoned sources must be replaced, which costs extra evaluations."""
    r = run("Rastrigin", n_agents=10, max_iter=60, seed=0, limit=1)
    assert r.n_evaluations > 5 + 60 * 10


@pytest.mark.parametrize("kw", [{"n_agents": 3}, {"limit": 0}])
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        ABC(**kw)