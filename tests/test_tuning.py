import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from swarmlab import PSO
from swarmlab.analysis.tuning_compare import compare, run_optuna, run_random, run_swarm
from swarmlab.problems.tuning import HyperparameterTuning, Param


@pytest.fixture(scope="module")
def problem():
    X, y = load_breast_cancer(return_X_y=True)
    return HyperparameterTuning(X, y, model="svm", cv=3)


def test_decode_hits_the_ends_of_the_range():
    p = Param("C", 0.01, 1000.0, log=True)
    assert p.decode(0.0) == pytest.approx(0.01)
    assert p.decode(1.0) == pytest.approx(1000.0)


def test_log_scale_midpoint_is_the_geometric_mean():
    assert Param("C", 0.01, 100.0, log=True).decode(0.5) == pytest.approx(1.0)


def test_linear_midpoint_is_the_average():
    assert Param("a", 0.0, 10.0).decode(0.5) == pytest.approx(5.0)


def test_integer_params_are_whole_numbers():
    v = Param("depth", 2, 20, integer=True).decode(0.37)
    assert isinstance(v, int) and 2 <= v <= 20


def test_decode_clips_values_outside_the_cube():
    assert Param("a", 0.0, 10.0).decode(1.7) == 10.0


def test_error_is_between_0_and_1_and_repeatable(problem):
    x = np.array([0.5, 0.3])
    assert 0.0 <= problem(x) <= 1.0
    assert problem(x) == problem(x)


def test_good_settings_beat_bad_settings(problem):
    good = problem.error({"C": 10.0, "gamma": 0.01})
    bad = problem.error({"C": 0.01, "gamma": 10.0})
    assert good < bad


def test_wrong_input_size_is_rejected(problem):
    with pytest.raises(ValueError):
        problem.decode(np.ones(5))


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        HyperparameterTuning(np.zeros((6, 2)), np.array([0, 1] * 3), model="magic")


def test_all_three_tuners_return_valid_results(problem):
    for f, params in (run_random(problem, 12, 0), run_optuna(problem, 12, 0),
                      run_swarm(problem, 12, 0, PSO, n_agents=4)):
        assert 0.0 <= f <= 1.0
        assert set(params) == {"C", "gamma"}


def test_compare_returns_one_score_per_seed(problem):
    out = compare(problem, budget=12, seeds=[0, 1], swarms={"PSO": PSO})
    assert set(out) == {"Random search", "Optuna (TPE)", "PSO"}
    assert all(len(v) == 2 for v in out.values())