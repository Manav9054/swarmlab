# SwarmLab

[![tests](https://github.com/Manav9054/swarmlab/actions/workflows/tests.yml/badge.svg)](https://github.com/Manav9054/swarmlab/actions)

**Live app:** [swarmlab.streamlit.app](https://swarmlab.streamlit.app) (if it is asleep, click the button to wake it; it takes a minute or so)

An interactive lab for swarm intelligence. The algorithms are written from scratch in NumPy, covered by automated tests, and explored through a Streamlit web app. Every claim below comes from a script in this repository that you can rerun.

![Particle swarm searching the Rastrigin landscape](docs/playground.png)

## What is in it

- **Algorithms from scratch:** Particle Swarm Optimisation (PSO), Grey Wolf Optimiser (GWO), Artificial Bee Colony (ABC) and Binary PSO for yes/no choices.
- **Playground:** watch a swarm search a 2D landscape, in 3D or on a flat map, and change its settings with sliders.
- **Algorithm Battle:** run several algorithms on the same problem many times and compare them.
- **Feature Selection Lab:** a swarm picks which breast-cancer measurements to keep, scored on patients it never saw.
- **Tuning Lab:** a swarm tunes a support vector machine, compared with Optuna and random search.
- **Results Explorer:** browse the saved experiment results, with the statistics behind each finding.
- **Learn:** how each algorithm works in plain words, with an interactive diagram and a glossary.
- **Statistics tools:** repeated runs, Friedman and paired Wilcoxon tests with Holm correction.

## What I found

**1. No algorithm wins everywhere.** Over 30 paired runs per function (10 dimensions, 30 agents, 150 iterations, `experiments/statistics_study.py`):

| Function | Best algorithm |
|---|---|
| Sphere, Ackley | Grey Wolf, every run |
| Rastrigin, Schwefel | Artificial Bee Colony (Schwefel: every run against both others) |
| Rosenbrock | Artificial Bee Colony; PSO and Grey Wolf cannot be told apart |
| Griewank | Grey Wolf and Bee Colony cannot be told apart |

**2. Grey Wolf's wins were mostly centre bias.** Grey Wolf beat PSO on all four test functions when the best answer sat in the middle of the search area. When I moved it off-centre (`experiments/centre_bias.py`), PSO beat Grey Wolf on all four, and every gap was statistically real. PSO barely changed. This is one shift size on four functions, so I read it as strong evidence, not proof.

**3. On medical feature selection, the swarm mostly ties with simple baselines.**
- *Breast cancer (569 patients, 30 measurements):* about a third of the measurements gave the same held-back accuracy as all of them, within the margin of error (one held-back patient is worth about 0.6%).
- *Leukaemia (72 patients, 7,129 genes, `experiments/leukemia_study.py`):* using the standard 38/34 split and 5 repeats, the held-back accuracy was:

| Method | Genes picked | Accuracy on 34 held-back patients |
|---|---|---|
| All 500 genes, no selection | 500 | 0.912 |
| Simple filter (top genes by a statistic) | 1 | 0.912 |
| Swarm | about 36 | 0.882 (spread 0.029) |
| Random search, same budget | about 15 | 0.847 (spread 0.082) |

One held-back patient is worth 0.029, so these gaps are one or two patients. The swarm was steadier from run to run than random search, and no method beat a single well-chosen gene. Gene sets that scored 97 to 100% on the 38 search patients scored only 77 to 94% on the held-back ones, which is why the held-back check matters.

**4. Swarms did not clearly beat Optuna on SVM tuning.** With 60 trials and 10 repeats, PSO, GWO and Optuna ended within about one patient of each other (`experiments/compare_tuners.py`).

**Tried and dropped:** a PSO that adjusts its own inertia from swarm diversity did not beat a plain decaying schedule, so it is not included. On breast cancer, a swarm-built accuracy-versus-size trade-off curve was not better than random search.

## Run it

```bash
pip install -e ".[dev]"
pytest
streamlit run app/Home.py
```

Experiments (run from the project folder):

```bash
python experiments/statistics_study.py     # about 20 seconds
python experiments/centre_bias.py          # about 1 minute
python experiments/compare_tuners.py       # about 2 minutes
python experiments/leukemia_study.py       # about 10 to 30 minutes
```

## Project layout

```
src/swarmlab/   algorithms, benchmark and medical problems, statistics and trade-off tools
app/            Streamlit pages
experiments/    scripts that produce the tables above
results/        saved result tables
data/           leukaemia data
tests/          pytest suite
```

## Data

- Breast cancer: Wisconsin diagnostic data, loaded through scikit-learn.
- Leukaemia: Golub et al., Science 1999, in the version distributed with the `datamicroarray` R package.

## Honest notes

- Built with guidance from an AI assistant. I ran, tested and checked every step, and the findings above are results I reproduced myself.
- Small medical datasets give noisy scores. This is a study project and not a diagnosis tool.

## Status

The app is complete, with six live pages. Automatic tests cover the algorithms, statistics and charts, and run on every push. A short report and a demo video are still to come.