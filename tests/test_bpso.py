import numpy as np
import pytest

from swarmlab.algorithms.bpso import BinaryPSO


def bits(n):
    """The 'bounds' for n bits: only the number of rows matters."""
    return np.tile([0.0, 1.0], (n, 1))


def mismatches(target):
    return lambda x: float(np.sum(x != target))


def test_usually_finds_a_hidden_bit_pattern():
    """20 bits, 150 iterations: most (not necessarily all) seeds should find it exactly."""
    solved = 0
    for seed in range(10):
        target = np.random.default_rng(100 + seed).integers(0, 2, 20)
        r = BinaryPSO(n_agents=30, max_iter=150, seed=seed).optimize(mismatches(target), bits(20))
        solved += r.best_score == 0
    assert solved >= 8


def test_positions_are_always_bits():
    target = np.random.default_rng(1).integers(0, 2, 20)
    r = BinaryPSO(n_agents=10, max_iter=20, seed=2).optimize(mismatches(target), bits(20))
    for pos in r.history.positions:
        assert set(np.unique(pos)) <= {0.0, 1.0}


def test_same_seed_is_reproducible():
    target = np.random.default_rng(2).integers(0, 2, 25)
    a = BinaryPSO(seed=5, max_iter=30).optimize(mismatches(target), bits(25))
    b = BinaryPSO(seed=5, max_iter=30).optimize(mismatches(target), bits(25))
    assert a.best_score == b.best_score
    np.testing.assert_array_equal(a.best_position, b.best_position)


def test_best_score_never_gets_worse():
    target = np.random.default_rng(3).integers(0, 2, 30)
    r = BinaryPSO(seed=0, max_iter=50).optimize(mismatches(target), bits(30))
    assert np.all(np.diff(r.history.best_score) <= 0)


def test_history_and_evaluation_count():
    r = BinaryPSO(n_agents=10, max_iter=25, seed=0).optimize(lambda x: float(x.sum()), bits(8))
    assert len(r.history.positions) == 26
    assert r.n_evaluations == 10 * 26


def test_beats_random_guessing_on_the_same_budget():
    target = np.random.default_rng(4).integers(0, 2, 40)
    f = mismatches(target)
    r = BinaryPSO(n_agents=30, max_iter=100, seed=0).optimize(f, bits(40))
    rng = np.random.default_rng(0)
    random_best = min(f(rng.integers(0, 2, 40)) for _ in range(r.n_evaluations))
    assert r.best_score < random_best


@pytest.mark.parametrize("kw", [{"n_agents": 1}, {"max_iter": 0}, {"v_max": 0}])
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        BinaryPSO(**kw)

def test_sparse_start_begins_with_few_ones():
    seen = []

    def spy(bits):
        seen.append(bits.sum())
        return float(bits.sum())

    swarm = BinaryPSO(n_agents=20, max_iter=1, seed=0, start_density=0.05)
    swarm.optimize(spy, np.tile([0.0, 1.0], (200, 1)))
    assert np.mean(seen[:20]) < 20  # about 10 of 200 bits, far below the usual 100


def test_start_density_range_gives_each_particle_its_own_share():
    ones = []
    BinaryPSO(n_agents=40, max_iter=1, seed=0, start_density=(0.01, 0.9)).optimize(
        lambda bits: ones.append(bits.sum()) or 0.0, np.tile([0.0, 1.0], (100, 1)))
    assert np.std(ones[:40]) > 10  # sizes are spread out, not all near 50