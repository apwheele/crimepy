'''
Poisson funnel charts for comparing area rates.

A funnel plots a rate against the exposure that produced it (population,
months, or another denominator). The curves are the normal limits around a
target rate. Small exposures get a wide funnel. A point outside the outer
curve is further from the target than that z-score.

Spiegelhalter, D. J. (2005). Funnel plots for comparing institutional
performance. Statistics in Medicine, 24(8), 1185-1202.

The same picture, for homicide rates across cities, is in Wheeler and
Kovandzic (2018), Homicide Studies.
'''

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson


def _as_pair(count, exposure):
    count = np.asarray(count, dtype=float).ravel()
    exposure = np.asarray(exposure, dtype=float).ravel()
    if count.shape != exposure.shape:
        raise ValueError("count and exposure must be the same length")
    if np.any(exposure <= 0):
        raise ValueError("exposure must be positive")
    if np.any(count < 0):
        raise ValueError("count must be non-negative")
    return count, exposure


def _normal_band(exposure, target, z):
    se = np.sqrt(target / np.asarray(exposure, dtype=float))
    return target - z * se, target + z * se


def _exact_band(exposure, target, z):
    """Poisson quantile limits with the same two-sided probability as `z`."""
    exposure = np.asarray(exposure, dtype=float)
    alpha = 2 * norm.sf(z)
    mu = exposure * target
    low = poisson.ppf(alpha / 2, mu) / exposure
    high = poisson.ppf(1 - alpha / 2, mu) / exposure
    return low, high


def poisson_funnel(count, exposure, target=None, z=(2, 3), method="normal"):
    """
    Rate, target, and funnel limits for each area.

    Parameters
    ----------
    count : array-like
        Events in each area.
    exposure : array-like
        Denominator for each area (population, months, vehicle-miles).
    target : float, optional
        Rate the limits are drawn around. The default is the pooled rate,
        total count divided by total exposure.
    z : sequence of float, default (2, 3)
        Normal z-scores for the inner and outer curves. 2 is about one
        point in 20. 3 is about one point in 370.
    method : {'normal', 'exact'}, default 'normal'
        'normal' uses target ± z * sqrt(target / exposure). 'exact' uses
        the Poisson quantiles with the same tail probability.

    Returns
    -------
    DataFrame
        count, exposure, rate, target, and for each z a low, high, and
        outside column.
    """
    count, exposure = _as_pair(count, exposure)
    if target is None:
        target = float(count.sum() / exposure.sum())
    else:
        target = float(target)
    if method == "normal":
        band = _normal_band
    elif method == "exact":
        band = _exact_band
    else:
        raise ValueError("method must be 'normal' or 'exact'")
    table = pd.DataFrame({
        "count": count,
        "exposure": exposure,
        "rate": count / exposure,
        "target": target,
    })
    for zi in z:
        low, high = band(exposure, target, zi)
        tag = f"{zi:g}"
        table[f"low_z{tag}"] = low
        table[f"high_z{tag}"] = high
        table[f"outside_z{tag}"] = (table["rate"] < low) | (table["rate"] > high)
    return table


def funnel_curves(exposure_min, exposure_max, target, z=(2, 3), n=200, method="normal"):
    """Smooth limit curves across a range of exposures, for plotting."""
    if exposure_min <= 0 or exposure_max <= 0:
        raise ValueError("exposure range must be positive")
    grid = np.geomspace(exposure_min, exposure_max, n)
    return poisson_funnel(np.zeros(n), grid, target=target, z=z, method=method)


def funnel_plot(count, exposure, target=None, z=(2, 3), method="normal",
                ax=None, xlabel="Exposure", ylabel="Rate"):
    """
    Scatter the areas on a funnel and draw the limit curves.

    Points outside the largest z are drawn in red. The lower curve is
    cut at 0, since a rate cannot be negative. Returns the axes and the
    table from `poisson_funnel`.
    """
    import matplotlib.pyplot as plt

    table = poisson_funnel(count, exposure, target=target, z=z, method=method)
    target_rate = float(table["target"].iloc[0])
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    grid = funnel_curves(
        float(table["exposure"].min()), float(table["exposure"].max()),
        target_rate, z=z, method=method,
    )
    ax.axhline(target_rate, color="black", linewidth=1, label="target")
    colors = ("0.55", "C0", "C1", "C2")
    for color, zi in zip(colors, z):
        tag = f"{zi:g}"
        ax.plot(grid["exposure"], np.clip(grid[f"low_z{tag}"], 0, None),
                color=color, linewidth=1)
        ax.plot(grid["exposure"], grid[f"high_z{tag}"], color=color,
                linewidth=1, label=f"z = {tag}")
    outer = f"outside_z{z[-1]:g}"
    inside = ~table[outer]
    ax.scatter(table.loc[inside, "exposure"], table.loc[inside, "rate"],
               color="0.25", zorder=3, label="inside")
    if table[outer].any():
        ax.scatter(table.loc[table[outer], "exposure"], table.loc[table[outer], "rate"],
                   color="C3", zorder=4, label=f"outside z = {z[-1]:g}")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax, table
