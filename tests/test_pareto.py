import numpy as np

from swarmlab.analysis.pareto import Archive, hypervolume, pareto_front, random_front, swarm_front
from swarmlab.problems.feature_selection import breast_cancer_problem


def _entry(bits, k, err):
    return np.array(bits, dtype=bool).tobytes(), (k, err)


def test_pareto_front_drops_subsets_that_are_beaten_on_both_goals():
    entries = dict([
        _entry([1, 0, 0], 1, 0.30),
        _entry([1, 1, 0], 2, 0.10),
        _entry([0, 1, 1], 2, 0.20),   # same size as the one above but worse
        _entry([1, 1, 1], 3, 0.12),   # bigger and worse than the 2-feature one
        _entry([0, 0, 1], 1, 0.35),   # same size as the first but worse
    ])
    front = pareto_front(entries)
    assert [(p["n_features"], p["cv_error"]) for p in front] == [(1, 0.30), (2, 0.10)]


def test_pareto_front_is_ordered_and_strictly_improving():
    rng = np.random.default_rng(0)
    entries = {rng.bytes(8): (int(rng.integers(1, 30)), float(rng.random())) for _ in range(200)}
    front = pareto_front(entries)
    sizes = [p["n_features"] for p in front]
    errors = [p["cv_error"] for p in front]
    assert sizes == sorted(sizes)
    assert all(a > b for a, b in zip(errors, errors[1:]))


def test_hypervolume_is_larger_for_a_better_front():
    good = [{"n_features": 2, "cv_error": 0.05}]
    bad = [{"n_features": 5, "cv_error": 0.20}]
    assert 0.0 < hypervolume(bad, 10) < hypervolume(good, 10) <= 1.0
    assert hypervolume([], 10) == 0.0


def test_archive_remembers_every_subset_it_scores():
    problem = breast_cancer_problem()
    archive = Archive(problem, alpha=0.9)
    mask = np.zeros(30)
    mask[[0, 1, 2]] = 1
    score = archive(mask)
    assert archive.calls == 1 and len(archive.entries) == 1
    k, err = next(iter(archive.entries.values()))
    assert k == 3 and 0.0 <= err <= 1.0
    assert 0.0 <= score <= 1.0
    assert archive(np.zeros(30)) == 1.0  # an empty subset is the worst possible


def test_swarm_front_and_random_front_run_end_to_end():
    problem = breast_cancer_problem()
    front, calls = swarm_front(problem, alphas=(0.5, 0.95), n_agents=6, max_iter=3, seed=0)
    assert calls == 2 * 6 * 4 and len(front) >= 1
    baseline = random_front(breast_cancer_problem(), calls=40, seed=0)
    assert len(baseline) >= 1
    assert all(1 <= p["n_features"] <= 30 for p in front + baseline)