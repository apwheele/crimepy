'''
Binomial funnel charts for comparing rates.

A funnel plots a rate against the exposure that produced it. The curves are
a Clopper-Pearson interval for one target proportion, drawn at each exposure
via the inverse beta distribution. Small populations get a wide funnel. A
point outside the curve is further from the target than that interval allows.

The interval is the one in Spiegelhalter (2005), written with the beta
quantile the way the 2014 homicide-rate example does it:

    low  = BetaInv(alpha/2,     k,     n - k + 1)
    high = BetaInv(1 - alpha/2, k + 1, n - k)

where k = target * n. k may be a fraction. A target of zero has a lower
limit of zero. A target of one has an upper limit of one.

Spiegelhalter, D. J. (2005). Funnel plots for comparing institutional
performance. Statistics in Medicine, 24(8), 1185-1202.

Wheeler, A. P. (2014). Using funnel charts for monitoring rates.
https://andrewpwheeler.com/2014/10/12/using-funnel-charts-for-monitoring-rates/
'''

import numpy as np
import pandas as pd
from scipy.stats import beta


def _as_pair(count, exposure):
    count = np.asarray(count, dtype=float).ravel()
    exposure = np.asarray(exposure, dtype=float).ravel()
    if count.shape != exposure.shape:
        raise ValueError("count and exposure must be the same length")
    if np.any(exposure <= 0):
        raise ValueError("exposure must be positive")
    if np.any(count < 0):
        raise ValueError("count must be non-negative")
    if np.any(count > exposure + 1e-8):
        raise ValueError("count cannot exceed exposure for a binomial rate")
    return count, exposure


def _alphas(alpha):
    if isinstance(alpha, (int, float)):
        values = (float(alpha),)
    else:
        values = tuple(float(a) for a in alpha)
    if not values or any(a <= 0 or a >= 1 for a in values):
        raise ValueError("alpha must be between 0 and 1")
    return values


def binomial_limits(exposure, proportion, alpha=0.01):
    """
    Clopper-Pearson interval for `proportion` at each exposure.

    Returns two arrays on the proportion scale (0 to 1), not per 100,000.
    """
    exposure = np.asarray(exposure, dtype=float)
    proportion = float(proportion)
    if not 0 <= proportion <= 1:
        raise ValueError("proportion must be between 0 and 1")
    alpha = float(alpha)
    k = proportion * exposure
    low = np.zeros(exposure.shape, dtype=float)
    high = np.ones(exposure.shape, dtype=float)
    pos = k > 0
    if np.any(pos):
        low[pos] = beta.ppf(alpha / 2, k[pos], exposure[pos] - k[pos] + 1)
    room = k < exposure
    if np.any(room):
        high[room] = beta.ppf(1 - alpha / 2, k[room] + 1, exposure[room] - k[room])
    return np.clip(low, 0, 1), np.clip(high, 0, 1)


def _tag(alpha):
    # 0.01 -> "0.01", 0.1 -> "0.1"
    return f"{alpha:g}"


def binomial_funnel(count, exposure, target=None, alpha=0.01, per=1.0):
    """
    Rate, target, and binomial limits for each area.

    Parameters
    ----------
    count : array-like
        Events in each area.
    exposure : array-like
        Denominator, the binomial n (population, stops, and so on).
    target : float, optional
        Proportion the limits are drawn around (events per one unit of
        exposure). The default is the pooled proportion.
    alpha : float or sequence of float, default 0.01
        Two-sided error rate. 0.01 is the 99% interval used for the
        New York and Pennsylvania homicide chart.
    per : float, default 1
        Multiply the rate, the target, and the limits by this. Use
        100000 for a rate per 100,000.

    Returns
    -------
    DataFrame
        count, exposure, rate, target, and for each alpha a low, high,
        and outside column. With one alpha the columns are low, high,
        and outside.
    """
    count, exposure = _as_pair(count, exposure)
    per = float(per)
    if per <= 0:
        raise ValueError("per must be positive")
    if target is None:
        target = float(count.sum() / exposure.sum())
    else:
        target = float(target)
    alphas = _alphas(alpha)
    single = len(alphas) == 1
    table = pd.DataFrame({
        "count": count,
        "exposure": exposure,
        "rate": count / exposure * per,
        "target": target * per,
    })
    for a in alphas:
        low, high = binomial_limits(exposure, target, a)
        suffix = "" if single else f"_{_tag(a)}"
        table[f"low{suffix}"] = low * per
        table[f"high{suffix}"] = high * per
        table[f"outside{suffix}"] = (table["rate"] < low * per) | (table["rate"] > high * per)
    return table


def funnel_curves(exposure_min, exposure_max, target, alpha=0.01, n=200, per=1.0):
    """Smooth limit curves across a range of exposures, for plotting."""
    if exposure_min <= 0 or exposure_max <= 0:
        raise ValueError("exposure range must be positive")
    grid = np.geomspace(exposure_min, exposure_max, n)
    return binomial_funnel(np.zeros(n), grid, target=target, alpha=alpha, per=per)


def funnel_plot(count, exposure, target=None, alpha=0.01, per=1.0,
                ax=None, xlabel="Exposure", ylabel="Rate"):
    """
    Scatter the areas on a funnel and draw the binomial limit curves.

    Points outside the widest interval (the largest alpha's complement,
    i.e. the last alpha) are drawn in red. The exposure axis is logged.
    Returns the axes and the table from `binomial_funnel`.
    """
    import matplotlib.pyplot as plt

    alphas = _alphas(alpha)
    table = binomial_funnel(count, exposure, target=target, alpha=alphas, per=per)
    # target column is already scaled
    target_rate = float(table["target"].iloc[0])
    proportion = target_rate / float(per)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    grid = funnel_curves(
        float(table["exposure"].min()), float(table["exposure"].max()),
        proportion, alpha=alphas, per=per,
    )
    ax.axhline(target_rate, color="C3", linewidth=1.4, label="target", zorder=2)
    colors = ("0.45", "0.65", "0.8")
    single = len(alphas) == 1
    for color, a in zip(colors, alphas):
        suffix = "" if single else f"_{_tag(a)}"
        label = f"{100 * (1 - a):.0f}% limits"
        ax.plot(grid["exposure"], grid[f"low{suffix}"], color=color, linewidth=1, label=label)
        ax.plot(grid["exposure"], grid[f"high{suffix}"], color=color, linewidth=1)
    outer = "outside" if single else f"outside_{_tag(alphas[-1])}"
    inside = ~table[outer]
    ax.scatter(table.loc[inside, "exposure"], table.loc[inside, "rate"],
               color="0.25", s=18, zorder=3, alpha=0.7, label="inside")
    if table[outer].any():
        ax.scatter(table.loc[table[outer], "exposure"], table.loc[table[outer], "rate"],
                   color="C3", s=22, zorder=4, label="outside")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return ax, table
