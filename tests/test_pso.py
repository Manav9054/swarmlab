import numpy as np
import pytest

from swarmlab import BENCHMARKS, PSO


def run(name="Sphere", dim=5, **kw):
    b = BENCHMARKS[name]
    return PSO(**kw).optimize(b.func, b.bounds(dim))


def test_solves_sphere():
    assert run(n_agents=30, max_iter=200, seed=0).best_score < 1e-6


def test_same_seed_is_reproducible():
    a = run(seed=42, max_iter=30)
    b = run(seed=42, max_iter=30)
    assert a.best_score == b.best_score
    np.testing.assert_array_equal(a.best_position, b.best_position)


def test_different_seeds_differ():
    assert run(seed=1, max_iter=10).best_score != run(seed=2, max_iter=10).best_score


def test_best_score_never_gets_worse():
    scores = np.array(run("Rastrigin", seed=3, max_iter=60).history.best_score)
    assert np.all(np.diff(scores) <= 0)


def test_particles_stay_in_bounds():
    b = BENCHMARKS["Ackley"]
    r = PSO(n_agents=20, max_iter=50, seed=5).optimize(b.func, b.bounds(3))
    for pos in r.history.positions:
        assert pos.min() >= b.low and pos.max() <= b.high


def test_history_lengths_and_evaluation_count():
    r = run(n_agents=10, max_iter=25, seed=0)
    assert len(r.history.positions) == 26  # initial swarm + 25 iterations
    assert r.n_evaluations == 10 * 26


def test_ring_topology_improves():
    r = run("Rastrigin", seed=0, max_iter=80, topology="ring")
    assert r.best_score < r.history.best_score[0]


@pytest.mark.parametrize("kw", [{"n_agents": 1}, {"max_iter": 0}, {"topology": "star"}])
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        PSO(**kw)


def test_invalid_bounds():
    with pytest.raises(ValueError):
        PSO().optimize(lambda x: 0.0, np.array([[1.0, 0.0]]))