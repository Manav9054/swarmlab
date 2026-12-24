import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from swarmlab import ABC, GWO, PSO
from swarmlab.analysis.tuning_compare import Recorder, run_optuna, run_random, run_swarm
from swarmlab.problems.tuning import HyperparameterTuning

st.set_page_config(page_title="Tuning Lab | SwarmLab", page_icon="🐝", layout="wide")
st.title("Tuning Lab")
st.caption("Choosing the best settings (C and gamma) for a support vector machine. The map shows how "
           "good every setting is. The dots show where each method chose to look.")

RUNNERS = {
    "Random search": run_random,
    "Optuna (TPE)": run_optuna,
    "PSO": lambda p, b, s: run_swarm(p, b, s, PSO),
    "GWO": lambda p, b, s: run_swarm(p, b, s, GWO),
    "ABC": lambda p, b, s: run_swarm(p, b, s, ABC),
}


@st.cache_resource
def get_problem():
    """Breast-cancer data: 70% to tune on, 30% held back to check the final choice."""
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    return HyperparameterTuning(X_tr, y_tr, model="svm", cv=5), X_te, y_te


@st.cache_data(show_spinner="Mapping the landscape once (about 10 seconds)...")
def landscape(n: int = 20):
    problem, _, _ = get_problem()
    log_c = np.linspace(np.log10(1e-2), np.log10(1e3), n)
    log_g = np.linspace(np.log10(1e-5), np.log10(1e1), n)
    z = np.array([[problem.error({"C": 10 ** c, "gamma": 10 ** g}) for c in log_c] for g in log_g])
    return log_c, log_g, z


with st.sidebar.form("tune"):
    st.header("Methods")
    chosen = st.multiselect("Compare", list(RUNNERS), default=["Random search", "Optuna (TPE)", "PSO"])
    st.header("Budget")
    budget = st.slider("Settings each method may try", 20, 150, 60, 10,
                       help="Every method gets the same number of tries.")
    seed = st.number_input("Random seed", 0, 9999, 0)
    go_button = st.form_submit_button("Run", type="primary")

problem, X_te, y_te = get_problem()

if go_button and chosen:
    runs = {}
    bar = st.progress(0.0, text="Tuning...")
    for i, name in enumerate(chosen):
        bar.progress(i / len(chosen), text=f"Running {name}...")
        rec = Recorder(problem)
        best_err, best_params = RUNNERS[name](rec, budget, int(seed))
        runs[name] = dict(trials=rec.trials, best_err=best_err, best_params=best_params,
                          test_err=problem.holdout_error(best_params, X_te, y_te))
    bar.empty()
    st.session_state["tune_run"] = runs

runs = st.session_state.get("tune_run")
if not runs:
    st.info("Pick methods and press **Run**. Each run takes a few seconds.")
    st.stop()

log_c, log_g, z = landscape()
n_test = len(y_te)

st.subheader("Where did each method look?")
view = st.radio("Show the settings tried by", list(runs), horizontal=True)
trials = runs[view]["trials"]
tx = [np.log10(p["C"]) for p, _ in trials]
ty = [np.log10(p["gamma"]) for p, _ in trials]
bp = runs[view]["best_params"]

hover = "log10 C %{x:.2f}<br>log10 gamma %{y:.2f}<br>error %{z:.3f}<extra></extra>"
fig = go.Figure(go.Heatmap(x=log_c, y=log_g, z=z, colorscale="Viridis", colorbar=dict(title="error"),
                           hovertemplate=hover))
fig.add_trace(go.Scatter(x=tx, y=ty, mode="markers", name="settings tried",
                         marker=dict(size=8, color="#ffffff", line=dict(width=1, color="#111"))))
star = dict(size=16, color="#e63946", symbol="star", line=dict(width=1, color="#fff"))
fig.add_trace(go.Scatter(x=[np.log10(bp["C"])], y=[np.log10(bp["gamma"])], mode="markers",
                         name="best found", marker=star))
fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="log10 C (bigger = stricter)",
                  yaxis_title="log10 gamma (bigger = more wiggly)",
                  legend=dict(orientation="h", y=1.08, x=0))
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Dark purple = few mistakes, yellow = many. {len(trials)} settings tried by {view}.")
with right:
    st.markdown("**Best score found so far, per try**")
    curves = go.Figure()
    for name, r in runs.items():
        running_best = np.minimum.accumulate([e for _, e in r["trials"]])
        curves.add_trace(go.Scatter(y=running_best, mode="lines", name=name))
    curves.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                         xaxis_title="settings tried", yaxis_title="best error so far")
    st.plotly_chart(curves, width="stretch")
    st.caption(f"The lowest error on the map is {z.min():.3f}.")

st.subheader("Results of this run")
rows = [{"Method": n, "Settings tried": len(r["trials"]), "Best error (tuning)": f"{r['best_err']:.4f}",
         "C": f"{r['best_params']['C']:.3g}", "gamma": f"{r['best_params']['gamma']:.3g}",
         "Error on held-back patients": f"{r['test_err']:.4f}"} for n, r in runs.items()]
st.dataframe(rows, width="stretch", hide_index=True)
st.warning(f"This is **one run** of each method. On {n_test} held-back patients, one patient is "
           f"{1 / n_test:.3f} of error, so differences smaller than about 0.01 mean nothing. "
           "For a fair comparison, repeat many runs (see experiments/compare_tuners.py) "
           "and use statistical tests.")