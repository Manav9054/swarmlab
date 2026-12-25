from pathlib import Path

import pytest

from swarmlab.analysis.results import (
    best_per_function,
    load_leukemia,
    load_statistics,
    medians_by_algorithm,
    summarise_leukemia,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def stats():
    return load_statistics(RESULTS / "statistics.csv")


def test_verdict_names_the_algorithm_with_the_lower_median(stats):
    row = stats[(stats["function"] == "Sphere") & (stats["A"] == "PSO") & (stats["B"] == "GWO")].iloc[0]
    assert row["verdict"] == "GWO better"


def test_verdict_says_no_clear_difference_for_a_large_p_value(stats):
    row = stats[(stats["function"] == "Rosenbrock") & (stats["A"] == "PSO") & (stats["B"] == "GWO")].iloc[0]
    assert row["verdict"] == "no clear difference"


def test_each_function_lists_three_algorithms(stats):
    meds = medians_by_algorithm(stats)
    assert (meds.groupby("function")["algorithm"].nunique() == 3).all()


def test_best_per_function_matches_the_findings(stats):
    best = best_per_function(stats).set_index("function")
    assert best.loc["Sphere", "best by median"] == "GWO"
    assert best.loc["Schwefel", "best by median"] == "ABC"
    assert best.loc["Rosenbrock", "how sure"] == "clearly best"
    assert "cannot be told apart" in best.loc["Griewank", "how sure"]


def test_leukemia_summary_has_one_row_per_method():
    table = summarise_leukemia(load_leukemia(RESULTS / "leukemia_study.csv"))
    assert set(table["method"]) == {"Swarm", "Random search", "Filter"}
    assert (table["runs"] == 5).all()
    swarm = table.set_index("method").loc["Swarm"]
    assert swarm["held-back accuracy"] == pytest.approx(0.882, abs=0.001)