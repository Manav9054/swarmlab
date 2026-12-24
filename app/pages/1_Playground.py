import sys
from pathlib import Path

# the hosted app runs straight from the repository, so point Python at the source folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import streamlit as st

from swarmlab import BENCHMARKS, PSO
from swarmlab.analysis.plots import convergence_plot, swarm_animation, swarm_animation_3d

st.set_page_config(page_title="Playground | SwarmLab", page_icon="🐝", layout="wide")
st.title("Playground")
st.caption("Particle Swarm Optimisation on a 2D landscape. Change a setting and the swarm re-runs.")

# ---- sidebar: all the controls ----
with st.sidebar:
    st.header("Problem")
    fname = st.selectbox("Function", list(BENCHMARKS), index=1)
    bench = BENCHMARKS[fname]
    st.caption(bench.description)

    st.header("Swarm settings")
    n_agents = st.slider("Particles", 5, 100, 30)
    max_iter = st.slider("Iterations", 10, 300, 80)
    w = st.slider("Inertia (w)", 0.0, 1.2, 0.72, 0.01,
                  help="How much of its old velocity a particle keeps. High = explores more.")
    c1 = st.slider("Personal pull (c1)", 0.0, 3.0, 1.49, 0.01,
                   help="Attraction to the particle's own best position.")
    c2 = st.slider("Social pull (c2)", 0.0, 3.0, 1.49, 0.01,
                   help="Attraction to the best position found by its neighbours.")
    topology = st.radio("Topology", ["global", "ring"], horizontal=True,
                        help="Global: everyone follows the single best. Ring: each follows "
                             "its two neighbours, which keeps diversity longer.")
    decay = st.checkbox("Decay inertia to 0.4", value=False)
    seed = st.number_input("Random seed", 0, 9999, 0)


@st.cache_data(show_spinner=False)
def run_pso(fname, n_agents, max_iter, w, c1, c2, topology, decay, seed):
    """Run PSO once per distinct set of settings (Streamlit remembers the answer)."""
    b = BENCHMARKS[fname]
    algo = PSO(n_agents=n_agents, max_iter=max_iter, seed=int(seed), w=w, c1=c1, c2=c2,
               w_end=0.4 if decay else None, topology=topology)
    return algo.optimize(b.func, b.bounds(2))


res = run_pso(fname, n_agents, max_iter, w, c1, c2, topology, decay, seed)

# ---- main area: animation on the left, numbers on the right ----
left, right = st.columns([3, 2])
with left:
    view = st.radio("View", ["3D landscape", "Flat map"], horizontal=True)
    if view == "3D landscape":
        st.plotly_chart(swarm_animation_3d(bench, res.history), width="stretch")
        st.caption("Drag to rotate, scroll to zoom. White dots are particles, the red diamond is the best "
                   "position so far, and the red dots on the floor show the same particles from above. "
                   "Heights are drawn as the square root of the function value.")
    else:
        st.plotly_chart(swarm_animation(bench, res.history), width="stretch")
with right:
    st.metric("Best score found", f"{res.best_score:.3g}",
              delta=f"{res.best_score - bench.optimum:.3g} from the true optimum",
              delta_color="inverse")
    st.write(f"Best position: `{res.best_position.round(4).tolist()}`  \n"
             f"True optimum at: `[{bench.optimum_at}, {bench.optimum_at}]`")
    st.write(f"Function evaluations: **{res.n_evaluations}**")
    st.plotly_chart(convergence_plot({"PSO": res.history.best_score}), width="stretch")

with st.expander("What to try"):
    st.markdown(
        "- **Rastrigin** with inertia 0.3: the swarm collapses early into a local minimum.\n"
        "- Same function with inertia 0.9 or a **ring** topology: it explores longer.\n"
        "- **Rosenbrock**: easy to reach the valley, slow to reach the end of it.\n"
        "- Set c1 and c2 both to 0: particles just drift. Set c1 = 0: no memory, only social."
    )