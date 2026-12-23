import numpy as np
import pytest
from sklearn.datasets import make_classification

from swarmlab import BinaryPSO
from swarmlab.problems.feature_selection import FeatureSelection, breast_cancer_problem


@pytest.fixture(scope="module")
def small():
    """100 samples, 10 features, of which only the first 3 carry information."""
    X, y = make_classification(n_samples=100, n_features=10, n_informative=3, n_redundant=0,
                               n_repeated=0, shuffle=False, random_state=0)
    return FeatureSelection(X, y)


def test_empty_subset_gets_the_worst_score(small):
    assert small(np.zeros(10)) == 1.0
    assert small.details(np.zeros(10))["accuracy"] == 0.0


def test_same_subset_always_gets_the_same_score(small):
    x = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    assert small(x) == small(x)


def test_informative_features_beat_noise_features(small):
    good = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    noise = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    assert small(good) < small(noise)


def test_bounds_shape(small):
    assert small.bounds.shape == (10, 2)


def test_alpha_one_ignores_subset_size(small):
    p = FeatureSelection(small.X, small.y, alpha=1.0)
    x = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    assert p(x) == pytest.approx(1.0 - p.details(x)["accuracy"])


def test_details_lists_selected_names():
    X, y = make_classification(n_samples=60, n_features=4, random_state=1)
    p = FeatureSelection(X, y, feature_names=["a", "b", "c", "d"])
    assert p.details(np.array([1, 0, 1, 0]))["selected"] == ["a", "c"]


@pytest.mark.parametrize("kw", [{"alpha": 0.0}, {"alpha": 1.5}])
def test_invalid_alpha(kw):
    with pytest.raises(ValueError):
        FeatureSelection(np.zeros((10, 2)), np.zeros(10), **kw)


def test_wrong_number_of_bits_is_rejected(small):
    with pytest.raises(ValueError):
        small(np.ones(3))


def test_swarm_finds_a_good_small_subset(small):
    r = BinaryPSO(n_agents=12, max_iter=15, seed=0).optimize(small, small.bounds)
    d = small.details(r.best_position)
    assert d["accuracy"] > 0.8
    assert d["n_selected"] < 10


def test_breast_cancer_loads_and_scores_well():
    p = breast_cancer_problem()
    assert p.n_features == 30
    assert p.details(np.ones(30))["accuracy"] > 0.93

    
    
    
def test_holdout_accuracy_uses_unseen_patients(small):
    X, y = small.X, small.y
    p = FeatureSelection(X[:70], y[:70])
    x = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    acc = p.holdout_accuracy(x, X[70:], y[70:])
    assert 0.0 <= acc <= 1.0
    assert p.holdout_accuracy(np.zeros(10), X[70:], y[70:]) == 0.0