import numpy as np

from swarmlab import BENCHMARKS, PSO
from swarmlab.analysis.plots import swarm_animation_3d


def _history(name="Ackley", n_agents=10, max_iter=20):
    b = BENCHMARKS[name]
    return b, PSO(n_agents=n_agents, max_iter=max_iter, seed=0).optimize(b.func, b.bounds(2)).history


def test_3d_animation_has_surface_and_three_moving_traces():
    b, hist = _history()
    fig = swarm_animation_3d(b, hist)
    assert [t.type for t in fig.data] == ["surface", "scatter3d", "scatter3d", "scatter3d"]
    assert all(list(f.traces) == [1, 2, 3] for f in fig.frames)


def test_3d_animation_keeps_first_and_last_iteration():
    b, hist = _history()
    fig = swarm_animation_3d(b, hist)
    names = [f.name for f in fig.frames]
    assert names[0] == "0"
    assert names[-1] == str(len(hist.positions) - 1)


def test_3d_animation_limits_frames_and_is_finite():
    b, hist = _history(max_iter=200)
    fig = swarm_animation_3d(b, hist, max_frames=50)
    assert len(fig.frames) <= 51
    assert np.isfinite(np.asarray(fig.data[0].z)).all()
    for f in fig.frames:
        for trace in f.data:
            assert np.isfinite(np.asarray(trace.z, dtype=float)).all()