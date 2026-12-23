"""Run PSO, GWO and ABC many times on every benchmark and test which differences are real.

Takes a few minutes. Results are printed and saved to results/statistics.csv.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swarmlab import ABC, BENCHMARKS, GWO, PSO
from swarmlab.analysis.stats import friedman_test, pairwise_wilcoxon, run_many

ALGORITHMS = {"PSO": PSO, "GWO": GWO, "ABC": ABC}
FUNCTIONS = ["Sphere", "Rastrigin", "Ackley", "Rosenbrock", "Griewank", "Schwefel"]
DIM, N_AGENTS, MAX_ITER, N_RUNS = 10, 30, 150, 30

rows = []
start = time.time()
for fname in FUNCTIONS:
    scores = run_many(ALGORITHMS, BENCHMARKS[fname], DIM, N_AGENTS, MAX_ITER, seeds=range(N_RUNS))
    medians = "   ".join(f"{name} {np.median(s):.3g}" for name, s in scores.items())
    print(f"\n{fname}: median final score over {N_RUNS} runs:   {medians}")
    print(f"  Friedman p = {friedman_test(scores):.2g}")
    for r in pairwise_wilcoxon(scores):
        verdict = "real difference" if r["p (Holm)"] < 0.05 else "no clear difference"
        wins = f"{r['wins A']}-{r['wins B']}"
        print(f"  {r['A']} vs {r['B']}: wins {wins}, p(Holm) = {r['p (Holm)']:.2g}  {verdict}")
        rows.append({"function": fname, **r})

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/statistics.csv", index=False)
print(f"\nSaved results/statistics.csv  ({time.time() - start:.0f} s)")