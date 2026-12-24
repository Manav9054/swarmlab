import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swarmlab import ABC, BENCHMARKS, GWO, PSO
from swarmlab.analysis.plots import convergence_plot

st.set_page_config(page_title="Algorithm Battle | SwarmLab", page_icon="🐝", layout="wide")
st.title("Algorithm Battle")
st.caption("Same problem, same budget, many random starts. One run proves nothing, so we repeat it.")

ALGORITHMS = {"PSO": PSO, "GWO": GWO, "ABC": ABC}

# ---- controls live in a form: nothing runs until you press the button ----
with st.sidebar.form("battle"):
    st.header("Problem")
    fname = st.selectbox("Function", list(BENCHMARKS), index=1)
    dim = st.select_slider("Dimensions", options=[2, 5, 10, 20, 30], value=10)
    st.header("Budget")
    n_agents = st.slider("Agents per swarm", 10, 100, 30)
    max_iter = st.slider("Iterations", 20, 300, 150)
    st.header("Repeats")
    n_runs = st.slider("Independent runs", 3, 30, 10)
    base_seed = st.number_input("First seed", 0, 9999, 0)
    chosen = st.multiselect("Algorithms", list(ALGORITHMS), default=list(ALGORITHMS))
    go_button = st.form_submit_button("Run battle", type="primary")


@st.cache_data(show_spinner=False)
def battle(fname, dim, n_agents, max_iter, n_runs, base_seed, names):
    """Run every algorithm n_runs times; return {name: (curves, evaluations)}."""
    bench = BENCHMARKS[fname]
    out = {}
    for name in names:
        curves, evals = [], []
        for s in range(n_runs):
            algo = ALGORITHMS[name](n_agents=n_agents, max_iter=max_iter, seed=base_seed + s)
            res = algo.optimize(bench.func, bench.bounds(dim))
            curves.append(res.history.best_score)
            evals.append(res.n_evaluations)
        out[name] = (np.array(curves), np.array(evals))
    return out


if len(chosen) < 2:
    st.info("Pick at least two algorithms in the sidebar, then press **Run battle**.")
    st.stop()
if not go_button and "ran_once" not in st.session_state:
    st.info("Set up the battle in the sidebar and press **Run battle**.")
    st.stop()
st.session_state["ran_once"] = True

bench = BENCHMARKS[fname]
with st.spinner("Swarms are searching..."):
    results = battle(fname, dim, n_agents, max_iter, n_runs, int(base_seed), tuple(chosen))

finals = {n: c[:, -1] for n, (c, _) in results.items()}

evals = {n: int(round(e.mean())) for n, (_, e) in results.items()}
st.subheader(f"{fname} in {dim}D: {n_runs} runs each")
st.caption("Function evaluations per run (the budget): "
           + ", ".join(f"{n} {v}" for n, v in evals.items()))
st.caption(bench.description)

left, right = st.columns(2)
with left:
    st.markdown("**Typical convergence** (median over runs)")
    st.plotly_chart(convergence_plot({n: list(np.median(c, axis=0)) for n, (c, _) in results.items()}),
                    width="stretch")
with right:
    st.markdown("**Final score in every run** (lower is better)")
    box = go.Figure([go.Box(y=v, name=n, boxpoints="all", jitter=0.4, pointpos=0)
                     for n, v in finals.items()])
    all_pos = all(v.min() > 0 for v in finals.values())
    box.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      yaxis_type="log" if all_pos else "linear", yaxis_title="final best score")
    st.plotly_chart(box, width="stretch")

table = pd.DataFrame({
    n: {"best run": v.min(), "median": np.median(v), "mean": v.mean(), "worst run": v.max(),
        "std dev": v.std(ddof=1),
        "runs within 0.01 of optimum": f"{int((v - bench.optimum < 0.01).sum())} / {len(v)}"}
    for n, v in finals.items()}).T
st.dataframe(table.style.format({c: "{:.3g}" for c in table.columns if c != "runs within 0.01 of optimum"}),
             width="stretch")

best = min(finals, key=lambda n: np.median(finals[n]))
st.success(f"Lowest median score: **{best}**. With only {n_runs} runs and one function, "
           "treat this as a hint, not a proof. Proper statistical tests come later in the project.")