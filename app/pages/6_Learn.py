import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from swarmlab import BENCHMARKS
from swarmlab.analysis.plots import pso_step_figure

st.set_page_config(page_title="Learn | SwarmLab", page_icon="🐝", layout="wide")
st.title("Learn")
st.caption("How the algorithms work, in plain words, and what the words on the other pages mean.")

st.header("The big idea")
st.markdown(
    """
**Optimisation** means finding the best answer among a huge number of possible answers: the best
settings for a model, the best handful of genes, the lowest point of a landscape. Trying every option is
impossible, so we search cleverly.

A **swarm algorithm** sends out many simple agents at once. Each agent tries an answer, remembers how good
it was, and is nudged towards the good answers that it or its neighbours have found. No agent is clever.
The group is.

Every swarm algorithm balances two urges:

- **Exploration:** keep wandering, because a better answer may be somewhere nobody has looked.
- **Exploitation:** dig in near the best answer found so far, to polish it.

Too much exploring and the swarm never settles. Too much digging in and it settles on a mediocre answer.
Most of the settings in this app are dials between those two.
"""
)

st.header("Try it: one PSO move")
st.markdown(
    "A particle in Particle Swarm Optimisation (PSO) remembers two things: **the best place it has been** "
    "and **the best place the whole swarm has found**. Each move is the sum of three arrows. "
    "Change the settings and watch the new position change."
)

left, right = st.columns([3, 2])
with right:
    w = st.slider("Momentum (inertia, w)", 0.0, 1.2, 0.72, 0.01,
                  help="How much of its old direction the particle keeps.")
    c1 = st.slider("Pull to its own best (c1)", 0.0, 2.0, 1.49, 0.01)
    c2 = st.slider("Pull to the swarm's best (c2)", 0.0, 2.0, 1.49, 0.01)
    dice = st.slider("Roll the dice", 0, 20, 16, help="Each pull is multiplied by a random number.")
    r1, r2 = np.random.default_rng(dice).random(2)
    st.caption(f"Random numbers for this roll: r1 = {r1:.2f} (own best), r2 = {r2:.2f} (swarm's best). "
               "In the real algorithm every coordinate gets its own random numbers. "
               "The picture uses one pair to stay readable.")
    st.markdown(
        """
**What the dials do.** A high momentum keeps particles gliding past good spots (more exploring). A low
one makes them turn quickly (more digging in). A big pull to the swarm's best makes the swarm herd
together and settle fast, sometimes too early. A big pull to its own best keeps particles more
independent.
"""
    )
with left:
    fig, new_x = pso_step_figure(w, c1, c2, float(r1), float(r2))
    st.plotly_chart(fig, width="stretch")

st.header("The four algorithms")
tab_pso, tab_gwo, tab_abc, tab_bpso = st.tabs(["PSO", "Grey Wolf", "Bee Colony", "Binary PSO"])

with tab_pso:
    st.markdown(
        """
**Particle Swarm Optimisation** (Kennedy and Eberhart, 1995). Think of birds looking for food: each bird
remembers the best spot it has seen and hears about the best spot anyone has seen.

**Each round, every particle:**
1. keeps some of its old velocity (momentum),
2. is pulled towards the best place *it* has found,
3. is pulled towards the best place the *swarm* has found (or, with the *ring* setting, the best place
   among itself and its two neighbours, which slows the herd instinct and explores for longer).

**Dials:** inertia `w` (it can shrink during the run, which switches from exploring to digging in),
`c1` and `c2` (the two pulls), and the topology (global or ring).

**In our results:** PSO was not the best on any of the six test functions, but moving the best answer
away from the centre of the search area did not hurt it, and it finished in the top group when tuning a
support vector machine.
"""
    )

with tab_gwo:
    st.markdown(
        """
**Grey Wolf Optimiser** (Mirjalili and colleagues, 2014). A wolf pack follows its three best members,
called alpha, beta and delta.

**Each round, every wolf:**
1. works out a point near each of the three leaders,
2. moves to the average of those three points.

A number `a` shrinks from 2 to 0 over the run. Early on, wolves can overshoot the leaders and search
widely. Late in the run they close in.

**Dials:** none to tune, apart from the number of wolves and rounds. That simplicity is part of its
appeal.

**In our results:** Grey Wolf was the best on Sphere, Ackley and (tied with Bee Colony) Griewank. But
when we moved the best answer away from the centre of the search area, its lead disappeared and PSO beat
it on all four functions we tried. A likely reading is that Grey Wolf is biased towards the centre, so a
win on a function whose best answer is in the middle may say more about the function than the algorithm.
"""
    )

with tab_abc:
    st.markdown(
        """
**Artificial Bee Colony** (Karaboga, 2005). A hive keeps a list of food sources (candidate answers) and
three kinds of bees work on them.

**Each round:**
1. **Employed bees:** each one tweaks its own food source using a neighbour's, and keeps the change only
   if it is better.
2. **Onlooker bees:** pick a food source, favouring the good ones, and tweak that.
3. **Scout bees:** a source that has not improved for a long time is abandoned and replaced by a random
   new one.

**Dials:** the `limit` (how long to put up with a source that is not improving).

**In our results:** Bee Colony was the best on the bumpy and tricky functions (Rastrigin, Schwefel and
Rosenbrock). We did not test why. One guess is that the scouts keep throwing in fresh answers, which
helps when there are many false valleys. It was the weakest on Sphere and Ackley.
"""
    )

with tab_bpso:
    st.markdown(
        """
**Binary PSO** (Kennedy and Eberhart, 1997). Some questions are yes/no for every item: *keep this
measurement or not? use this gene or not?* An answer is then a string of 0s and 1s, and "move a bit to
the left" means nothing.

Binary PSO keeps the same three-part velocity as ordinary PSO, but the velocity is turned into a
**probability** that each bit is 1 (using a smooth S-shaped curve). Then each bit is re-drawn at random with
that probability. A strong push towards "1" makes a 1 very likely, a strong push the other way makes it
very unlikely.

**Dials:** the same as PSO, plus how many 1s the particles start with. In the leukaemia study the swarm
started with few genes switched on, so that it began from small gene sets.

**Where you see it:** the Feature Selection Lab.
"""
    )

st.header("Which one should I use?")
st.markdown(
    """
Our study says there is no single winner. On six test functions: Grey Wolf was best on Sphere and Ackley,
Bee Colony on the bumpy and tricky ones, and PSO was never the best but was the least affected when the
best answer moved. For real problems, try more than one and compare over many runs, not one.

These are results from one study (10 dimensions, 30 runs per function). Treat them as hints. The
**Results Explorer** page shows the numbers.
"""
)

st.header("The test landscapes")
st.markdown("The Playground and the Algorithm Battle use these six standard test functions. "
            "Lower is better, and each has a known best score of 0.")
rows = [{"function": name, "what it looks like": b.description,
         "search range": f"{b.low:g} to {b.high:g}",
         "best answer at": f"every coordinate = {b.optimum_at:g}"} for name, b in BENCHMARKS.items()]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.header("Words used in this app")
with st.expander("Open the glossary"):
    st.markdown(
        """
- **Agent / particle / wolf / bee:** one member of the swarm, holding one candidate answer.
- **Iteration:** one round in which every agent moves once.
- **Evaluation:** one call to the function being optimised. When methods are compared fairly, each gets
  the same number of evaluations.
- **Seed:** the number that fixes the random choices, so a run can be repeated exactly.
- **Benchmark function:** a made-up landscape with a known best answer, used to test algorithms.
- **Cross-validation (CV):** scoring a model by repeatedly training on part of the data and testing on
  the rest. When a swarm is allowed to *optimise* that score, it can overfit to it.
- **Held-back data:** patients that no method sees until the very end. Scores on these are the honest ones.
- **Median:** the middle result of many runs. It is not thrown off by one very lucky or very unlucky run.
- **p-value:** how surprising a difference would be if the two methods were really equal. Small means
  surprising, so the difference is probably real.
- **Holm correction:** when many comparisons are made, some small p-values appear by luck. Holm's method
  makes the cut-off stricter to allow for that.
"""
    )