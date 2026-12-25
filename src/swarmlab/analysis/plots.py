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

def _height(values) -> np.ndarray:
    """Heights used for drawing the 3D landscape. A square root keeps very tall functions readable."""
    return np.sqrt(np.maximum(np.asarray(values, dtype=float), 0.0))


def swarm_animation_3d(bench: Benchmark, history: History, max_frames: int = 90,
                       grid: int = 61) -> go.Figure:
    """Animated 3D landscape: the particles fly over the surface, the red diamond is the best so far.

    Heights are drawn as the square root of the function value, so tall functions stay readable.
    """
    n = len(history.positions)
    step = max(1, int(np.ceil(n / max_frames)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)

    xs = np.linspace(bench.low, bench.high, grid)
    z = _height([[bench.func(np.array([x, y])) for x in xs] for y in xs])
    lift = 0.08 * float(z.max() - z.min())  # float the dots slightly above the surface

    surface = go.Surface(
        x=xs, y=xs, z=z, colorscale="Viridis", showscale=False, opacity=0.96, hoverinfo="skip",
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True)),
        lighting=dict(ambient=0.7, diffuse=0.8, specular=0.2, roughness=0.6))

    def particle_trace(i):
        p = history.positions[i]
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=_height(history.scores[i]) + lift, mode="markers",
                            name="particles", hoverinfo="skip",
                            marker=dict(size=5, color="#ffffff", line=dict(width=1.5, color="#111")))

    def best_trace(i):
        b = history.best_position[i]
        return go.Scatter3d(x=[b[0]], y=[b[1]], z=[float(_height(history.best_score[i])) + 2 * lift],
                            mode="markers", name="best so far", hoverinfo="skip",
                            marker=dict(size=10, color="#e63946", symbol="diamond",
                                        line=dict(width=1, color="#fff")))

    def shadow_trace(i):
        # the same dots pressed flat onto the floor, so they stay visible when they sink into a narrow dip
        p = history.positions[i]
        return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=np.zeros(len(p)), mode="markers", hoverinfo="skip",
                            name="shadow", marker=dict(size=3, color="#e63946", opacity=0.8))

    fig = go.Figure(
        data=[surface, particle_trace(0), best_trace(0), shadow_trace(0)],
        frames=[go.Frame(data=[particle_trace(i), best_trace(i), shadow_trace(i)], traces=[1, 2, 3],
                         name=str(i)) for i in idx],
    )
    fig.update_layout(
        title=f"{bench.name}: swarm search (3D)",
        scene=dict(
            xaxis=dict(title="x1", showbackground=False), yaxis=dict(title="x2", showbackground=False),
            zaxis=dict(title="height", showbackground=False, showticklabels=False),
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.55),
            camera=dict(eye=dict(x=0.95, y=-0.95, z=1.25))),
        height=600, margin=dict(l=0, r=0, t=50, b=0), showlegend=False,
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=0.02, showactive=False,
                          buttons=[
                              dict(label="Play", method="animate",
                                   args=[None, dict(frame=dict(duration=80, redraw=True),
                                                    fromcurrent=True, transition=dict(duration=0))]),
                              dict(label="Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=True),
                                                      mode="immediate")]),
                          ])],
        # the slider's own tick labels are hidden; the label of the current step shows the best score
        sliders=[dict(active=0, x=0.15, len=0.8, y=0.02, font=dict(color="rgba(0,0,0,0)", size=1),
                      currentvalue=dict(prefix="iteration ", font=dict(size=14, color="#444")),
                      steps=[dict(method="animate", label=f"{i}   |   best = {history.best_score[i]:.4g}",
                                  args=[[str(i)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for i in idx])],
    )
    return fig

def pso_step_figure(w: float, c1: float, c2: float, r1: float, r2: float) -> tuple[go.Figure, np.ndarray]:
    """One PSO move for one particle, drawn as three arrows that add up to the new position.

    The scene is fixed: only the settings and the two random numbers change. In the real algorithm every
    coordinate gets its own random numbers. Here one pair is used so the picture stays readable.
    """
    x = np.array([-3.0, -2.0])      # where the particle is now
    v = np.array([1.5, -0.5])       # where it was heading
    own_best = np.array([1.0, 2.5])
    swarm_best = np.array([3.0, -1.0])

    momentum = w * v
    own_pull = c1 * r1 * (own_best - x)
    swarm_pull = c2 * r2 * (swarm_best - x)
    p1 = x + momentum
    p2 = p1 + own_pull
    new_x = p2 + swarm_pull

    fig = go.Figure()
    for start, end, colour, label in (
        (x, p1, "#7f7f7f", "momentum (keep going)"),
        (p1, p2, "#1f77b4", "pull towards its own best"),
        (p2, new_x, "#e63946", "pull towards the swarm's best"),
    ):
        fig.add_trace(go.Scatter(x=[start[0], end[0]], y=[start[1], end[1]], mode="lines",
                                 line=dict(color=colour, width=4), name=label))
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.0,
                           arrowwidth=4, arrowcolor=colour)
    for point, label, symbol, colour, where in (
        (x, "particle now", "circle", "#111111", "top center"),
        (own_best, "its own best so far", "diamond", "#1f77b4", "top center"),
        (swarm_best, "swarm's best so far", "star", "#e63946", "bottom center"),
    ):
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers+text", text=[label],
                                 textposition=where, showlegend=False, hoverinfo="skip",
                                 marker=dict(size=14, symbol=symbol, color=colour)))
    fig.add_trace(go.Scatter(x=[new_x[0]], y=[new_x[1]], mode="markers+text", text=["new position"],
                             textposition="middle right", showlegend=False, hoverinfo="skip",
                             marker=dict(size=14, symbol="circle-open", color="#2a9d8f",
                                         line=dict(width=3, color="#2a9d8f"))))
    pts = np.array([x, p1, p2, new_x, own_best, swarm_best])
    lo, hi = pts.min(axis=0) - 1.5, pts.max(axis=0) + 1.5  # room for the labels
    hi[0] += 2.5  # the 'new position' label sits to the right of its marker
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(visible=False, range=[lo[0], hi[0]]),
                      yaxis=dict(visible=False, range=[lo[1], hi[1]], scaleanchor="x"),
                      legend=dict(orientation="h", y=-0.05))
    return fig, new_x


def convergence_plot(curves: dict[str, list[float]], log_y: bool = True) -> go.Figure:
    fig = go.Figure()
    for name, ys in curves.items():
        fig.add_trace(go.Scatter(y=ys, mode="lines", name=name))
    fig.update_layout(xaxis_title="iteration", yaxis_title="best score so far",
                      height=320, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_type="log" if log_y and all(min(c) > 0 for c in curves.values())
                      else "linear")
    return fig