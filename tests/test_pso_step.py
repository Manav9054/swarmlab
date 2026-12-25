import pytest

from swarmlab.analysis.plots import pso_step_figure


def test_with_no_pulls_the_particle_just_follows_its_momentum():
    _, new_x = pso_step_figure(w=1.0, c1=0.0, c2=0.0, r1=0.5, r2=0.5)
    assert new_x == pytest.approx([-3.0 + 1.5, -2.0 - 0.5])


def test_with_no_momentum_and_no_pulls_the_particle_stays_put():
    _, new_x = pso_step_figure(w=0.0, c1=0.0, c2=0.0, r1=0.3, r2=0.9)
    assert new_x == pytest.approx([-3.0, -2.0])


def test_the_new_position_is_the_sum_of_the_three_arrows():
    _, new_x = pso_step_figure(w=0.5, c1=1.0, c2=2.0, r1=0.5, r2=0.25)
    assert new_x == pytest.approx([2.75, 0.5])


def test_figure_has_three_arrows_and_four_markers():
    fig, _ = pso_step_figure(0.72, 1.49, 1.49, 0.4, 0.6)
    assert len(fig.data) == 7
    assert len(fig.layout.annotations) == 3