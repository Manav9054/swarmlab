import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from swarmlab import BinaryPSO
from swarmlab.analysis.plots import convergence_plot
from swarmlab.problems.feature_selection import FeatureSelection

st.set_page_config(page_title="Feature Selection Lab | SwarmLab", page_icon="🐝", layout="wide")
st.title("Feature Selection Lab")
st.caption("A swarm decides which medical measurements to keep. Some of the patients are held back "
           "and never shown to the swarm, so the final score is an honest one.")

CLASSIFIERS = {
    "k-Nearest Neighbours": lambda: KNeighborsClassifier(n_neighbors=5),
    "Logistic regression": lambda: LogisticRegression(max_iter=1000),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=0),
}

with st.sidebar.form("lab"):
    st.header("Data")
    st.write("**Breast cancer (Wisconsin)**: 569 patients, 30 measurements, benign or malignant.")
    st.header("Classifier")
    clf_name = st.selectbox("Model used to judge a feature set", list(CLASSIFIERS))
    st.header("Swarm (Binary PSO)")
    n_agents = st.slider("Particles", 10, 50, 25)
    max_iter = st.slider("Iterations", 10, 100, 40,
                         help="Binary PSO needs a fair number of iterations to settle.")
    alpha = st.slider("Accuracy versus fewer features", 0.80, 1.00, 0.95, 0.01,
                      help="1.00 = only accuracy matters. Lower values reward smaller subsets.")
    seed = st.number_input("Random seed", 0, 9999, 1)
    go_button = st.form_submit_button("Run the swarm", type="primary")


@st.cache_data
def load_data():
    d = load_breast_cancer()
    return d.data, d.target, [str(n) for n in d.feature_names]


X, y, names = load_data()
if go_button:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y,
                                              random_state=int(seed))
    problem = FeatureSelection(X_tr, y_tr, feature_names=names, estimator=CLASSIFIERS[clf_name](),
                               alpha=alpha, seed=int(seed))
    total = n_agents * (max_iter + 1)
    bar = st.progress(0.0, text="Swarm is searching...")
    count = 0
    start = time.time()

    def tracked(bits):
        """Fitness function that also moves the progress bar."""
        global count
        count += 1
        if count % 10 == 0 or count == total:
            bar.progress(min(count / total, 1.0), text=f"Scored {count} of {total} feature subsets")
        return problem(bits)

    result = BinaryPSO(n_agents=n_agents, max_iter=max_iter, seed=int(seed)).optimize(
        tracked, problem.bounds)
    bar.empty()

    everything = np.ones(len(names))
    best = result.best_position
    st.session_state["lab_run"] = dict(
        seconds=time.time() - start, names=names,
        best=best, details=problem.details(best), n_test=len(y_te),
        all_train_cv=problem.details(everything)["accuracy"],
        all_test=problem.holdout_accuracy(everything, X_te, y_te),
        best_test=problem.holdout_accuracy(best, X_te, y_te),
        curve=result.history.best_score,
        masks=np.array(result.history.best_position),
    )

run = st.session_state.get("lab_run")
if run is None:
    st.info("Choose settings in the sidebar and press **Run the swarm**. A run takes 20 to 60 seconds.")
    st.stop()

d, n_test = run["details"], run["n_test"]


def se(acc):  # standard error of an accuracy measured on n_test patients
    return np.sqrt(acc * (1 - acc) / n_test)


c1, c2, c3, c4 = st.columns(4)
c1.metric("All 30 features", f"{run['all_test']:.1%}", help="Accuracy on the held-back patients.")
c2.metric("Swarm's choice", f"{run['best_test']:.1%}",
          delta=f"{run['best_test'] - run['all_test']:+.1%} vs all features",
          help="Accuracy on the held-back patients, which the swarm never saw.")
c3.metric("Features kept", f"{d['n_selected']} of {d['n_total']}")
c4.metric("Score the swarm saw", f"{d['accuracy']:.1%}",
          help="Cross-validated accuracy on training patients. This guided the search, "
               "so it is optimistic.")
st.caption(f"Held-back test set: {n_test} patients. Each score is uncertain by about "
           f"±{se(run['best_test']):.1%}. A gap between two scores smaller than that is "
           f"not evidence of a real difference. Run took {run['seconds']:.0f} s.")

left, right = st.columns([3, 2])
with left:
    st.markdown("**How the swarm's choice settled** (each row = one iteration, purple = feature kept)")
    heat = go.Figure(go.Heatmap(z=run["masks"], x=run["names"], colorscale=[[0, "#f1f1f1"], [1, "#5b3fa0"]],
                                showscale=False, hovertemplate="iteration %{y}<br>%{x}<extra></extra>"))
    heat.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                       yaxis=dict(title="iteration", autorange="reversed"),
                       xaxis=dict(tickangle=60))
    st.plotly_chart(heat, width="stretch")
with right:
    st.markdown("**Best fitness so far** (lower is better)")
    st.plotly_chart(convergence_plot({"best fitness": run["curve"]}, log_y=False), width="stretch")
    kept = [n for n, b in zip(run["names"], run["best"]) if b > 0.5]
    st.markdown("**Kept:** " + ", ".join(kept))
    st.markdown("**Dropped:** " + ", ".join(n for n in run["names"] if n not in kept))

with st.expander("How to read this page"):
    st.markdown(
        "- The swarm only ever sees the **training** patients (70%). It judges a feature set by "
        "cross-validated accuracy on them.\n"
        "- The **held-back 30%** are used once, at the end, to score the final choice. "
        "That score is the trustworthy one.\n"
        "- If the *score the swarm saw* is clearly higher than the held-back score, the search has "
        "partly tuned itself to its training folds. That gap is called **optimism**.\n"
        "- Try lowering *Accuracy versus fewer features* to 0.85: the swarm should keep fewer features."
    )