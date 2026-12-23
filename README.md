# SwarmLab

An interactive lab for swarm intelligence. The algorithms are written from scratch in NumPy, covered by automated tests, and explored through a Streamlit web app.

![Particle swarm searching the Rastrigin landscape](docs/playground.png)

## What it does

- **Algorithms from scratch:** Particle Swarm Optimisation (PSO), Grey Wolf Optimiser (GWO), Artificial Bee Colony (ABC) and Binary PSO.
- **Playground:** watch a swarm search a 2D landscape and change its settings with sliders.
- **Algorithm Battle:** run several algorithms on the same problem many times and compare them fairly.
- **Feature Selection Lab:** a swarm picks which breast-cancer measurements to keep. The final score is measured on held-back patients the search never saw.
- **Tuning Lab:** a swarm tunes a support vector machine and is compared with Optuna and random search.

## What I found

- On the breast-cancer data, about 10 of 30 measurements gave the same accuracy as all 30, within the margin of error.
- For SVM tuning, a swarm, Optuna and random search all found essentially equally good settings. The gaps were about one patient.
- Grey Wolf looks strong when the best answer is at the centre of the search space and weaker when it is not.

## Run it

```bash
pip install -e ".[dev]"
pytest
streamlit run app/Home.py
```

## Project layout

```
src/swarmlab/   algorithms, problems, analysis tools
app/            Streamlit pages
experiments/    scripts that compare methods
tests/          pytest suite
```

## Status

Work in progress. Next: statistical tests across many runs, and an original adaptive swarm.