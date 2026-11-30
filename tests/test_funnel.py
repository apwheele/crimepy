"""Poisson funnel limits."""

import numpy as np
import pytest

from crimepy.funnel import _normal_band, funnel_plot, poisson_funnel


def test_pooled_target_and_a_spike_is_outside():
    exposure = np.array([200.0, 5000.0])
    count = np.array([40.0, 50.0])
    table = poisson_funnel(count, exposure, target=0.01, z=(3,))
    assert table.loc[0, "outside_z3"]
    assert not table.loc[1, "outside_z3"]
    assert table["rate"].iloc[1] == pytest.approx(0.01)


def test_default_target_is_the_pooled_rate():
    table = poisson_funnel([2, 8], [10, 10], z=(2,))
    assert table["target"].iloc[0] == pytest.approx(0.5)


def test_the_funnel_is_wider_for_a_smaller_exposure():
    low_small, high_small = _normal_band(np.array([100.0]), 0.01, 2)
    low_large, high_large = _normal_band(np.array([10_000.0]), 0.01, 2)
    assert (high_small - low_small) > (high_large - low_large)


def test_exact_limits_sit_near_the_normal_ones_for_a_large_count():
    normal = poisson_funnel([1000], [100_000], target=0.01, z=(2,), method="normal")
    exact = poisson_funnel([1000], [100_000], target=0.01, z=(2,), method="exact")
    assert exact["low_z2"].iloc[0] == pytest.approx(normal["low_z2"].iloc[0], rel=0.05)
    assert exact["high_z2"].iloc[0] == pytest.approx(normal["high_z2"].iloc[0], rel=0.05)


def test_plot_returns_the_table():
    ax, table = funnel_plot([1, 40, 20], [100, 200, 2000], target=0.01, z=(2, 3))
    assert len(table) == 3
    assert ax.get_xlabel() == "Exposure"
    ax.figure.clf()
