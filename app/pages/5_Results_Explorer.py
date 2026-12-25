import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import plotly.graph_objects as go
import streamlit as st

from swarmlab.analysis.results import (
    best_per_function,
    load_leukemia,
    load_statistics,
    medians_by_algorithm,
    summarise_leukemia,
)

RESULTS = Path(__file__).resolve().parents[2] / "results"
ALL_GENES_HELD_BACK = 0.912  # printed by experiments/leukemia_study.py; it is not a row in the CSV

st.set_page_config(page_title="Results Explorer | SwarmLab", page_icon="🐝", layout="wide")
st.title("Results Explorer")
st.caption("Saved results from the experiment scripts in this repository. "
           "Nothing here is re-run when you open the page.")

tab_algos, tab_leuk, tab_other = st.tabs(
    ["Algorithm comparison", "Leukaemia gene selection", "Other findings"])

# ---------------------------------------------------------------- algorithm comparison
with tab_algos:
    stats = load_statistics(RESULTS / "statistics.csv")
    st.markdown(
        "Each algorithm ran **30 times** on every function (10 dimensions, 30 agents, 150 iterations), "
        "with the same random seeds for all three, so the runs can be compared in pairs. "
        "**Lower scores are better.** A gap counts as *clear* when the Holm-corrected p-value is below 0.05."
    )

    st.subheader("Best algorithm per function")
    st.dataframe(best_per_function(stats), hide_index=True, width="stretch")

    meds = medians_by_algorithm(stats)
    fig = go.Figure()
    for algo in ("PSO", "GWO", "ABC"):
        sub = meds[meds["algorithm"] == algo]
        fig.add_bar(x=sub["function"], y=sub["median"], name=algo)
    fig.update_layout(barmode="group", height=380, margin=dict(l=0, r=0, t=30, b=0),
                      yaxis=dict(type="log", exponentformat="power", dtick=4,
                                 title="median final score (log scale, lower is better)"),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption("No algorithm has the shortest bar everywhere: the best one depends on the problem.")

    st.subheader("Every pairwise comparison")
    choice = st.selectbox("Function", ["All"] + list(stats["function"].unique()))
    shown = stats if choice == "All" else stats[stats["function"] == choice]
    table = shown[["function", "A", "B", "median A", "median B", "wins A", "wins B", "p (Holm)", "verdict"]]
    table = table.copy()
    table["median A"] = table["median A"].map("{:.3g}".format)
    table["median B"] = table["median B"].map("{:.3g}".format)
    table["p (Holm)"] = table["p (Holm)"].map("{:.2g}".format)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("**wins A / wins B** count the runs (out of 30) in which that algorithm got the lower score.")
    st.download_button("Download the full table (CSV)", stats.to_csv(index=False),
                       "statistics.csv", "text/csv")

# ---------------------------------------------------------------- leukaemia
with tab_leuk:
    leuk = load_leukemia(RESULTS / "leukemia_study.csv")
    st.markdown(
        "Golub leukaemia data: 7,129 genes, 38 patients to search on and **34 held-back patients** "
        "that no method sees until the end. The swarm and random search choose from the 500 most "
        "variable genes. Each method was repeated 5 times."
    )

    summary = summarise_leukemia(leuk)
    st.dataframe(
        summary.style.format({"genes picked": "{:.1f}", "area under curve": "{:.3f}", "CV accuracy": "{:.3f}",
                              "held-back accuracy": "{:.3f}", "held-back spread": "{:.3f}"}),
        hide_index=True, width="stretch")

    fig = go.Figure()
    for method in summary["method"]:
        pts = leuk[leuk["method"] == method]
        fig.add_trace(go.Box(y=pts["held-back accuracy"], name=method, boxpoints="all", jitter=0.5,
                             pointpos=0, boxmean=True, fillcolor="rgba(0,0,0,0)", line=dict(width=1.5)))
    fig.add_hline(y=ALL_GENES_HELD_BACK, line_dash="dash",
                  annotation_text=f"all 500 genes, no selection ({ALL_GENES_HELD_BACK})",
                  annotation_position="bottom right")
    fig.update_layout(showlegend=False, height=420, margin=dict(l=0, r=0, t=30, b=0),
                      yaxis_title="accuracy on the 34 held-back patients", yaxis_range=[0.7, 1.0])
    st.plotly_chart(fig, width="stretch")

    st.info(
        "One held-back patient is worth 0.029, so most of these gaps are one or two patients. "
        "No method beat a single well-chosen gene, or all genes. The swarm was steadier from run to run "
        "than random search. The 'CV accuracy' column is scored on the search patients, and it is higher "
        "than the held-back accuracy for every method: that gap is why the held-back check matters."
    )

    with st.expander("Every run"):
        st.dataframe(leuk, hide_index=True, width="stretch")
        st.download_button("Download (CSV)", leuk.to_csv(index=False), "leukemia_study.csv", "text/csv")

# ---------------------------------------------------------------- other findings
with tab_other:
    st.markdown(
        """
These results are printed by their scripts rather than saved as tables. Run the script to reproduce them.

**Grey Wolf's wins were mostly centre bias** (`experiments/centre_bias.py`).
With the best answer in the middle of the search area, Grey Wolf beat PSO on all four test functions.
After moving the best answer off-centre, PSO beat Grey Wolf on all four, and every gap was statistically
real. PSO barely changed. This is one shift size on four functions, so it is strong evidence, not proof.

**Swarms did not clearly beat Optuna at tuning a support vector machine** (`experiments/compare_tuners.py`).
Breast-cancer data, 60 model evaluations per run, 10 runs per method. Mean error (1 minus
cross-validated accuracy, lower is better):

| Method | Mean error |
|---|---|
| PSO | 0.0163 |
| Grey Wolf | 0.0167 |
| Optuna | 0.0167 |
| Random search | 0.0186 |
| Bee Colony | 0.0186 |

PSO, Grey Wolf and Optuna ended within about one patient of each other, so treat them as tied.
Random search and Bee Colony were slightly behind.

**Tried and dropped.** A PSO that adjusts its own inertia from swarm diversity was not better than a
plain decaying schedule. A swarm-built accuracy-versus-size trade-off curve on breast cancer was not
better than random search.
"""
    )