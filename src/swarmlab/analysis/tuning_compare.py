"""Run swarm, random-search and Optuna tuners on the same problem with the same budget."""
from __future__ import annotations

import numpy as np
import optuna

from swarmlab.problems.tuning import HyperparameterTuning

optuna.logging.set_verbosity(optuna.logging.WARNING)
class Recorder:
    """Wraps a tuning problem and logs every model evaluation as (settings, error)."""

    def __init__(self, problem: HyperparameterTuning):
        self.problem = problem
        self.trials: list[tuple[dict, float]] = []

    dim = property(lambda self: self.problem.dim)
    bounds = property(lambda self: self.problem.bounds)
    params = property(lambda self: self.problem.params)

    def decode(self, x) -> dict:
        return self.problem.decode(x)

    def error(self, params: dict) -> float:
        e = self.problem.error(params)
        self.trials.append((dict(params), e))
        return e

    def __call__(self, x) -> float:
        return self.error(self.problem.decode(x))


def run_random(problem: HyperparameterTuning, budget: int, seed: int) -> tuple[float, dict]:
    """Try `budget` random settings and keep the best."""
    rng = np.random.default_rng(seed)
    best_x, best_f = None, np.inf
    for _ in range(budget):
        x = rng.random(problem.dim)
        f = problem(x)
        if f < best_f:
            best_x, best_f = x, f
    return best_f, problem.decode(best_x)


def run_optuna(problem: HyperparameterTuning, budget: int, seed: int) -> tuple[float, dict]:
    """Optuna's default TPE sampler (a Bayesian-style method), `budget` trials."""
    def objective(trial):
        params = {}
        for p in problem.params:
            if p.integer:
                params[p.name] = trial.suggest_int(p.name, int(p.low), int(p.high), log=p.log)
            else:
                params[p.name] = trial.suggest_float(p.name, p.low, p.high, log=p.log)
        return problem.error(params)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=budget)
    return study.best_value, dict(study.best_params)


def run_swarm(problem: HyperparameterTuning, budget: int, seed: int, algorithm, n_agents: int = 10):
    """A swarm with `n_agents` agents; the iteration count is chosen to use the same budget."""
    max_iter = max(1, budget // n_agents - 1)
    result = algorithm(n_agents=n_agents, max_iter=max_iter, seed=seed).optimize(
        problem, problem.bounds)
    return result.best_score, problem.decode(result.best_position)


def compare(problem: HyperparameterTuning, budget: int, seeds, swarms: dict) -> dict:
    """Return {method name: array of best error rates, one per seed}."""
    out: dict[str, list[float]] = {"Random search": [], "Optuna (TPE)": []}
    out.update({name: [] for name in swarms})
    for s in seeds:
        out["Random search"].append(run_random(problem, budget, s)[0])
        out["Optuna (TPE)"].append(run_optuna(problem, budget, s)[0])
        for name, algo in swarms.items():
            out[name].append(run_swarm(problem, budget, s, algo)[0])
    return {k: np.array(v) for k, v in out.items()}