"""Plotly figures shared by the app and the experiment scripts."""
from __future__ import annotations

import base64
import io

import numpy as np
import plotly.graph_objects as go
from PIL import Image
from plotly.colors import sample_colorscale

from swarmlab.core import History
from swarmlab.problems.benchmarks import Benchmark


def landscape_image(bench: Benchmark, resolution: int = 160) -> str:
    """Render the 2D landscape as a PNG (data URI) used as the chart background."""
    xs = np.linspace(bench.low, bench.high, resolution)
    ys = np.linspace(bench.low, bench.high, resolution)
    z = np.array([[bench.func(np.array([x, y])) for x in xs] for y in ys])
    z = (z - z.min()) / (z.max() - z.min())  # scale to 0..1

    colours = sample_colorscale("Viridis", list(np.linspace(0, 1, 256)))
    lut = np.array([[int(v) for v in c[4:-1].split(",")] for c in colours], dtype=np.uint8)
    rgb = lut[(z * 255).astype(int)][::-1]  # flip: row 0 of an image is the top

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def swarm_animation(bench: Benchmark, history: History, max_frames: int = 120) -> go.Figure:
    """Animated 2D map: white dots are particles, the red star is the best point so far."""
    # pick at most max_frames iterations to keep the animation light
    n = len(history.positions)
    step = max(1, int(np.ceil(n / max_frames)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)

    def particle_trace(i):
        p = history.positions[i]
        return go.Scatter(x=p[:, 0], y=p[:, 1], mode="markers", name="particles",
                          marker=dict(size=8, color="#ffffff", line=dict(width=1, color="#111")))

    def best_trace(i):
        b = history.best_position[i]
        return go.Scatter(x=[b[0]], y=[b[1]], mode="markers", name="best so far",
                          marker=dict(size=15, color="#e63946", symbol="star",
                                      line=dict(width=1, color="#fff")))

    span = bench.high - bench.low

    def score_trace(i):
        # text drawn in the top-left corner; it updates with the frame, unlike the title
        return go.Scatter(x=[bench.low + 0.02 * span], y=[bench.high - 0.04 * span], mode="text",
                          text=[f"best = {history.best_score[i]:.4g}"], textposition="middle right",
                          textfont=dict(color="#ffffff", size=15), hoverinfo="skip")

    fig = go.Figure(
        data=[particle_trace(0), best_trace(0), score_trace(0)],
        frames=[go.Frame(data=[particle_trace(i), best_trace(i), score_trace(i)],
                         traces=[0, 1, 2], name=str(i))
                for i in idx],
    )
    fig.update_layout(
        title=f"{bench.name}: swarm search",
        images=[dict(source=landscape_image(bench), xref="x", yref="y", x=bench.low, y=bench.high,
                     sizex=span, sizey=span, xanchor="left", yanchor="top",
                     sizing="stretch", layer="below")],
        xaxis=dict(range=[bench.low, bench.high], title="x1", showgrid=False,
                   zeroline=False, constrain="domain"),
        yaxis=dict(range=[bench.low, bench.high], title="x2", showgrid=False,
                   zeroline=False, scaleanchor="x"),
        height=560, margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.08, showactive=False,
                          buttons=[
                              dict(label="Play", method="animate",
                                   args=[None, dict(frame=dict(duration=70, redraw=False),
                                                    fromcurrent=True, transition=dict(duration=0))]),
                              dict(label="Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                      mode="immediate")]),
                          ])],
        sliders=[dict(active=0, x=0.15, len=0.85, y=-0.05,
                      currentvalue=dict(prefix="iteration "),
                      steps=[dict(method="animate", label=str(i),
                                  args=[[str(i)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=False),
                                                       transition=dict(duration=0))])
                             for i in idx])],
    )
    return fig


def convergence_plot(curves: dict[str, list[float]], log_y: bool = True) -> go.Figure:
    fig = go.Figure()
    for name, ys in curves.items():
        fig.add_trace(go.Scatter(y=ys, mode="lines", name=name))
    fig.update_layout(xaxis_title="iteration", yaxis_title="best score so far",
                      height=320, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_type="log" if log_y and all(min(c) > 0 for c in curves.values())
                      else "linear")
    return fig