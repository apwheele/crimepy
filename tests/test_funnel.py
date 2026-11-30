"""Binomial funnel limits, Clopper-Pearson via the inverse beta."""

import numpy as np
import pytest
from scipy.stats import beta

from crimepy.funnel import binomial_funnel, binomial_limits, funnel_plot


def test_pooled_target_and_a_spike_is_outside():
    exposure = np.array([10_000.0, 100_000.0])
    count = np.array([20.0, 6.0])
    table = binomial_funnel(count, exposure, target=6 / 100_000, alpha=0.01, per=100_000)
    assert table.loc[0, "outside"]
    assert not table.loc[1, "outside"]
    assert table["rate"].iloc[1] == pytest.approx(6.0)


def test_default_target_is_the_pooled_proportion():
    table = binomial_funnel([2, 8], [10, 10], alpha=0.05)
    assert table["target"].iloc[0] == pytest.approx(0.5)
    assert table["rate"].iloc[0] == pytest.approx(0.2)


def test_limits_match_the_inverse_beta():
    # The 2014 chart: 99% bounds for 6 homicides per 100,000 in a city of 100,000.
    # That interval runs from about 2 to just under 16 per 100,000.
    n = 100_000.0
    p = 6 / n
    low, high = binomial_limits(np.array([n]), p, alpha=0.01)
    k = p * n
    expect_low = beta.ppf(0.005, k, n - k + 1)
    expect_high = beta.ppf(0.995, k + 1, n - k)
    assert low[0] == pytest.approx(expect_low)
    assert high[0] == pytest.approx(expect_high)
    # About 2 to 16 homicides per 100,000, the interval described in the 2014 post.
    assert low[0] * n == pytest.approx(1.537, abs=0.01)
    assert high[0] * n == pytest.approx(15.659, abs=0.01)


def test_troy_matches_the_spss_note():
    # Proportion_FunnelPlot.sps: Troy's 99% bounds are 0.66 and 21.71 per 100,000.
    # Pooled rate of the 2012 New York and Pennsylvania agencies, Troy population 50,391.
    p = 5.90788446651753 / 100_000
    low, high = binomial_limits(np.array([50391.0]), p, alpha=0.01)
    assert low[0] * 100_000 == pytest.approx(0.657, abs=0.01)
    assert high[0] * 100_000 == pytest.approx(21.707, abs=0.01)


def test_a_zero_target_has_a_zero_lower_limit():
    low, high = binomial_limits(np.array([50.0]), 0.0, alpha=0.01)
    assert low[0] == 0
    assert 0 < high[0] < 1


def test_the_funnel_is_wider_for_a_smaller_population():
    table = binomial_funnel([0, 0], [10_000, 1_000_000], target=6 / 100_000, alpha=0.01, per=100_000)
    small = table["high"].iloc[0] - table["low"].iloc[0]
    large = table["high"].iloc[1] - table["low"].iloc[1]
    assert small > large


def test_two_alphas_get_their_own_columns():
    table = binomial_funnel([6], [100_000], target=6 / 100_000, alpha=(0.05, 0.01), per=100_000)
    assert table["high_0.05"].iloc[0] < table["high_0.01"].iloc[0]


def test_plot_returns_the_table():
    ax, table = funnel_plot([1, 40, 20], [10_000, 20_000, 200_000], target=0.0002, alpha=0.01, per=100_000)
    assert len(table) == 3
    assert ax.get_xlabel() == "Exposure"
    assert ax.get_xscale() == "log"
    ax.figure.clf()
