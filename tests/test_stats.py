import numpy as np

from swarmlab import GWO, PSO
from swarmlab.analysis.stats import friedman_test, holm, pairwise_wilcoxon, run_many
from swarmlab.problems.benchmarks import BENCHMARKS


def test_run_many_gives_one_score_per_seed_and_is_repeatable():
    a = run_many({"PSO": PSO}, BENCHMARKS["Sphere"], dim=3, n_agents=10, max_iter=20, seeds=range(4))
    b = run_many({"PSO": PSO}, BENCHMARKS["Sphere"], dim=3, n_agents=10, max_iter=20, seeds=range(4))
    assert a["PSO"].shape == (4,)
    assert np.array_equal(a["PSO"], b["PSO"])


def test_holm_never_lowers_a_p_value_and_caps_at_one():
    raw = [0.01, 0.04, 0.03]
    adj = holm(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert max(adj) <= 1.0
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_wilcoxon_finds_a_clear_difference_and_ignores_none():
    rng = np.random.default_rng(0)
    base = rng.random(30)
    rows = pairwise_wilcoxon({"good": base, "bad": base + 1.0, "same": base.copy()})
    by_pair = {(r["A"], r["B"]): r for r in rows}
    assert by_pair[("good", "bad")]["p (Holm)"] < 0.01
    assert by_pair[("good", "same")]["p"] == 1.0


def test_friedman_detects_a_difference():
    rng = np.random.default_rng(1)
    base = rng.random(30)
    assert friedman_test({"a": base, "b": base + 1, "c": base + 2}) < 0.001


def test_real_comparison_runs_end_to_end():
    s = run_many({"PSO": PSO, "GWO": GWO}, BENCHMARKS["Sphere"], dim=3, n_agents=10, max_iter=30,
                 seeds=range(6))
    rows = pairwise_wilcoxon(s)
    assert len(rows) == 1 and 0.0 <= rows[0]["p (Holm)"] <= 1.0