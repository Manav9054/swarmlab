import streamlit as st

st.set_page_config(page_title="SwarmLab", page_icon="🐝", layout="wide")

st.title("🐝 SwarmLab")
st.subheader("An interactive lab for swarm intelligence")

st.markdown(
    """
Watch swarm algorithms search, change their settings with sliders, and see how they behave.

Use the **sidebar** to open a page:

- **Playground**: pick a function, tune Particle Swarm Optimisation and watch the swarm move.

More pages (algorithm battle, medical feature selection, model tuning) will appear as we build them.
"""
)