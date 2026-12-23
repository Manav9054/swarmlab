"""Does Grey Wolf win only because the best answer sits in the middle of the search area?

Runs PSO, GWO and ABC on four problems twice: as normal, and with the best answer moved off-centre.
"""
import numpy as np

from swarmlab import ABC, BENCHMARKS, GWO, PSO
from swarmlab.analysis.stats import pairwise_wilcoxon, run_many
from swarmlab.problems.benchmarks import shifted

ALGORITHMS = {"PSO": PSO, "GWO": GWO, "ABC": ABC}
DIM, N_AGENTS, MAX_ITER, N_RUNS = 10, 30, 150, 30

for fname in ["Sphere", "Rastrigin", "Ackley", "Griewank"]:
    print(f"\n{fname}")
    for label, bench in (("centre ", BENCHMARKS[fname]), ("shifted", shifted(BENCHMARKS[fname], 0.5))):
        scores = run_many(ALGORITHMS, bench, DIM, N_AGENTS, MAX_ITER, seeds=range(N_RUNS))
        medians = "   ".join(f"{n} {np.median(s):.3g}" for n, s in scores.items())
        gwo_vs_pso = next(r for r in pairwise_wilcoxon(scores) if (r["A"], r["B"]) == ("PSO", "GWO"))
        verdict = "GWO better" if gwo_vs_pso["wins B"] > gwo_vs_pso["wins A"] else "PSO better"
        sig = "real" if gwo_vs_pso["p (Holm)"] < 0.05 else "not clear"
        print(f"  best answer {label}: {medians}   | GWO vs PSO: {verdict} ({sig})")