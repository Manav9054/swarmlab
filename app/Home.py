import streamlit as st

st.set_page_config(page_title="SwarmLab", page_icon="🐝", layout="wide")

st.title("🐝 SwarmLab")
st.subheader("An interactive lab for swarm intelligence")

st.markdown(
    """
Swarm algorithms solve hard problems the way a flock of birds finds food: many simple agents
search together and share what they find. Here you can watch them work, change their settings,
and see how well they really do.

Use the **sidebar** to open a page. New to swarm algorithms? Start with **Learn**.

- **Playground:** pick a function, tune Particle Swarm Optimisation and watch the swarm move,
  in 3D or on a flat map.
- **Algorithm Battle:** run PSO, Grey Wolf and Bee Colony many times on one problem and compare them.
- **Feature Selection Lab:** a swarm picks which breast-cancer measurements to keep, and the result
  is checked on patients it never saw.
- **Tuning Lab:** a swarm tunes a support vector machine, compared with Optuna and random search.
- **Results Explorer:** the saved results of the experiments, with the statistics behind each claim.
- **Learn:** how each algorithm works in plain words, with an interactive diagram and a glossary.
"""
)

st.info(
    "One run proves very little. The pages show the spread over repeated runs, or score the result "
    "on held-back data. The full findings are in the project README."
)

st.markdown("Source code and findings: [github.com/Manav9054/swarmlab](https://github.com/Manav9054/swarmlab)")