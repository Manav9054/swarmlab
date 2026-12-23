"""Quick check: can Binary PSO pick a small, accurate subset of breast-cancer measurements?"""
import time

import numpy as np

from swarmlab import BinaryPSO
from swarmlab.problems.feature_selection import breast_cancer_problem

problem = breast_cancer_problem()

everything = problem.details(np.ones(problem.n_features))
print(f"All {everything['n_total']} features: accuracy {everything['accuracy']:.4f}")

start = time.time()
result = BinaryPSO(n_agents=30, max_iter=60, seed=1).optimize(problem, problem.bounds)
best = problem.details(result.best_position)

print(f"Binary PSO:  accuracy {best['accuracy']:.4f} using {best['n_selected']} of "
      f"{best['n_total']} features  ({time.time() - start:.0f} s)")
print("Selected:", ", ".join(best["selected"]))

# fair comparison: random subsets of the same size, scored the same way
rng = np.random.default_rng(0)
share = best["n_selected"] / problem.n_features
random_scores = [problem.details((rng.random(problem.n_features) < share).astype(float))["accuracy"]
                 for _ in range(200)]
print(f"200 random subsets of similar size: mean accuracy {np.mean(random_scores):.4f}, "
      f"best {np.max(random_scores):.4f}")