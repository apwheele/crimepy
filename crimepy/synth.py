'''
Synthetic control estimators and a lasso synthetic-control class.

Two estimators of the counterfactual for a treated unit:

- `fit_synth`: classic synthetic control. Donor weights are non-negative and
  sum to one, chosen to minimize pre-period squared error.
- `fit_lasso`: lasso of the treated series on the donors, non-negative
  coefficients and an intercept.

Inference:

- `placebo_pvalues`: in-space placebos.
- `jackknife`, `cum_band_iid`, `cum_band_block`: leave-one-period-out
  conformal errors. The cumulative band that draws each post period
  independently is too narrow after the first post period.
- `rolling_origin_errors`: conformal bands from pre-period forecast errors.
- `cwz_pvalue`: moving-block permutation test.

`Synth` is the analysis object: fit, weights, effects, placebos, and the
two plots. It follows the SynthPower / SynthRTCI class.

Wheeler, A. P. (2023). Synthetic control in Python.
https://andrewpwheeler.com/2023/10/04/synthetic-control-in-python-opioid-death-increases-in-oregon-and-washington/

https://github.com/apwheele/SynthPower
https://github.com/apwheele/SynthRTCI
'''

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, lasso_path


_PLOT = {
    "axes.grid": True,
    "grid.linestyle": "--",
    "figure.dpi": 100,
}


def _quiet_fit(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit()


# ---------------------------------------------------------------------------
# Estimators. Each fit_* returns an object with predict(X).


class SynthFit:
    def __init__(self, w):
        self.w = np.asarray(w, dtype=float)
        self.intercept = 0.0

    def predict(self, X):
        return np.asarray(X) @ self.w


def fit_synth(X, y, penalty=1e3):
    """
    Weights w >= 0 with sum(w) = 1 minimizing ||y - Xw||^2.

    Solved as non-negative least squares with an extra, heavily weighted row
    that enforces the sum-to-one constraint.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    scale = np.abs(y).mean()
    scale = scale if scale > 0 else 1.0
    extra = penalty * np.ones(X.shape[1])
    design = np.vstack([X / scale, extra])
    target = np.append(y / scale, penalty)
    w, _ = nnls(design, target, maxiter=50 * X.shape[1])
    total = w.sum()
    if total <= 0:
        raise ValueError("synthetic control found no positive donor weight")
    return SynthFit(w / total)


class LassoFit:
    def __init__(self, model):
        self.model = model
        self.w = model.coef_
        self.intercept = float(model.intercept_)

    def predict(self, X):
        return self.model.predict(X)


def lasso_alpha(X, y, n_alphas=100, cv=5, max_iter=10000, random_state=None):
    """
    Penalty chosen by cross-validation.

    Same 5-fold LassoCV as the original lasso synthetic control, except that
    a penalty so large that no donor gets a weight (an intercept-only model)
    is not allowed.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def _choose():
        search = LassoCV(
            positive=True, fit_intercept=True, alphas=n_alphas, cv=cv,
            max_iter=max_iter, random_state=random_state,
        )
        search.fit(X, y)
        if np.any(fit_lasso(X, y, search.alpha_, max_iter).w > 0):
            return search.alpha_
        mse = search.mse_path_.mean(axis=1)
        _, coefs, _ = lasso_path(
            X - X.mean(axis=0), y - y.mean(), alphas=search.alphas_,
            positive=True, max_iter=max_iter,
        )
        ok = (coefs > 0).any(axis=0)
        if not ok.any():
            return search.alphas_[-1]
        return search.alphas_[ok][np.argmin(mse[ok])]

    return float(_quiet_fit(_choose))


def fit_lasso(X, y, alpha, max_iter=10000):
    """Non-negative lasso with an intercept."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def _fit():
        model = Lasso(alpha=alpha, positive=True, fit_intercept=True, max_iter=max_iter)
        model.fit(X, y)
        return LassoFit(model)

    return _quiet_fit(_fit)


def make_fitter(method, X_pre, y_pre, random_state=None):
    """Return f(X, y) -> fit, with any tuning chosen once on the pre-period."""
    if method == "synth":
        return fit_synth
    if method == "lasso":
        alpha = lasso_alpha(X_pre, y_pre, random_state=random_state)
        return lambda X, y: fit_lasso(X, y, alpha)
    raise ValueError("method must be 'synth' or 'lasso'")


# ---------------------------------------------------------------------------
# Placebo inference


def gaps(fitter, Y, unit, donors, pre_end):
    """Observed minus synthetic for one unit, using the given donor columns."""
    Y = np.asarray(Y, dtype=float)
    donors = np.asarray(donors)
    design = Y[:, donors]
    outcome = Y[:, unit]
    fit = fitter(design[:pre_end], outcome[:pre_end])
    return outcome - fit.predict(design)


def placebo_stats(gap, pre_end):
    """Post/pre RMSPE ratio, and |post sum| / pre RMSPE."""
    gap = np.asarray(gap, dtype=float)
    pre, post = gap[:pre_end], gap[pre_end:]
    rmspe_pre = np.sqrt(np.mean(pre ** 2))
    return {
        "ratio": np.sqrt(np.mean(post ** 2)) / rmspe_pre,
        "cum": np.abs(post.sum()) / rmspe_pre,
    }


def placebo_pvalues(treated_stats, placebo_stats_list):
    """p = (1 + number of placebos at least as extreme) / (N placebos + 1)."""
    n = len(placebo_stats_list)
    out = {}
    for key, value in treated_stats.items():
        other = np.array([row[key] for row in placebo_stats_list])
        out[key] = (1 + np.sum(other >= value)) / (n + 1)
    return out


def conformal_quantile(scores, alpha):
    """
    Finite-sample conformal quantile of the absolute scores.

    Infinite when there are too few scores to reach the 1 - alpha level.
    A 95% interval needs at least 19 scores.
    """
    ordered = np.sort(np.abs(np.asarray(scores, dtype=float)))
    n = len(ordered)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return np.inf if k > n else float(ordered[k - 1])


def placebo_band(gap, placebo_gaps, pre_end, alpha=0.05):
    """
    Cumulative band whose width comes from the placebos.

    At each post-period horizon, placebo cumulative gaps are scaled by each
    placebo's pre-period RMSPE, and the conformal quantile of those scaled
    values is multiplied by the treated unit's pre-period RMSPE.
    """
    gap = np.asarray(gap, dtype=float)
    placebo = np.asarray(placebo_gaps, dtype=float)
    scale = np.sqrt(np.mean(placebo[:, :pre_end] ** 2, axis=1))
    cumulative = np.cumsum(placebo[:, pre_end:], axis=1) / scale[:, None]
    width_unit = np.array([
        conformal_quantile(cumulative[:, h], alpha) for h in range(cumulative.shape[1])
    ])
    cum = np.cumsum(gap[pre_end:])
    width = width_unit * np.sqrt(np.mean(gap[:pre_end] ** 2))
    return cum, cum - width, cum + width


# ---------------------------------------------------------------------------
# Jackknife conformal inference, weights fit on the pre-period only


def jackknife(fitter, X_pre, y_pre):
    """Leave-one-period-out prediction errors in the pre-period."""
    X_pre = np.asarray(X_pre, dtype=float)
    y_pre = np.asarray(y_pre, dtype=float)
    n_pre = len(y_pre)
    residual = np.empty(n_pre)
    index = np.arange(n_pre)
    for t in range(n_pre):
        keep = index != t
        fit = fitter(X_pre[keep], y_pre[keep])
        residual[t] = y_pre[t] - fit.predict(X_pre[t:t + 1])[0]
    return residual


def cum_band_iid(dif, residual, alpha=0.05, nsim=2000, rng=None, match_pointwise=True):
    """
    Cumulative band from independent draws of +/- jackknife errors.

    Each post period gets its own independent draw from the symmetrized
    error distribution. The simulated percentiles skip the finite-sample
    adjustment and come out a little narrower (about 7% with 20 pre-periods).
    With `match_pointwise` (the default), every period's half-width is scaled
    so the first post period matches the pointwise conformal interval.
    """
    generator = np.random.default_rng(rng)
    dif = np.asarray(dif, dtype=float)
    residual = np.asarray(residual, dtype=float)
    pool = np.concatenate([np.abs(residual), -np.abs(residual)])
    draws = generator.choice(pool, size=(nsim, len(dif)))
    cum = np.cumsum(dif)
    sims = np.cumsum(dif[None, :] + draws, axis=1)
    lo, hi = np.quantile(sims, [alpha / 2, 1 - alpha / 2], axis=0)
    if not match_pointwise:
        return cum, lo, hi
    half = (hi - lo) / 2
    pointwise = conformal_quantile(residual, alpha)
    scale = pointwise / half[0] if half[0] > 0 else np.inf
    width = half * scale
    return cum, cum - width, cum + width


def block_sums(residual, horizon):
    """Every sum of `horizon` cyclically consecutive values."""
    residual = np.asarray(residual, dtype=float)
    n = len(residual)
    wrapped = np.concatenate([residual, residual[:horizon - 1]]) if horizon > 1 else residual
    cumulative = np.concatenate([[0.0], np.cumsum(wrapped)])
    return cumulative[horizon:horizon + n] - cumulative[:n]


def cum_band_block(dif, residual, alpha=0.05):
    """
    Cumulative band from sums of consecutive jackknife errors.

    For horizon h, the reference distribution is every sum of h consecutive
    pre-period errors (wrapping around), plus their negatives via the
    absolute conformal quantile.
    """
    dif = np.asarray(dif, dtype=float)
    cum = np.cumsum(dif)
    lo = np.empty(len(dif))
    hi = np.empty(len(dif))
    for h in range(1, len(dif) + 1):
        q = conformal_quantile(block_sums(residual, h), alpha)
        lo[h - 1], hi[h - 1] = cum[h - 1] - q, cum[h - 1] + q
    return cum, lo, hi


def rolling_origin_errors(fitter, X_pre, y_pre, horizon, min_train=10):
    """
    Out-of-sample forecast errors from rolling origins inside the pre-period.

    For each origin s (min_train <= s < T0), fit on periods before s and
    forecast the next periods that are still inside the pre-period. Cells
    that would run past the pre-period are NaN.
    """
    X_pre = np.asarray(X_pre, dtype=float)
    y_pre = np.asarray(y_pre, dtype=float)
    n_pre = len(y_pre)
    origins = range(min_train, n_pre)
    errors = np.full((len(list(origins)), horizon), np.nan)
    for i, s in enumerate(range(min_train, n_pre)):
        fit = fitter(X_pre[:s], y_pre[:s])
        k = min(horizon, n_pre - s)
        errors[i, :k] = y_pre[s:s + k] - fit.predict(X_pre[s:s + k])
    return errors


def rolling_origin_bands(dif, errors, alpha=0.05):
    """Pointwise and cumulative conformal bands from rolling-origin errors."""
    dif = np.asarray(dif, dtype=float)
    horizon = len(dif)
    cum = np.cumsum(dif)
    pointwise = np.array([
        conformal_quantile(errors[~np.isnan(errors[:, h]), h], alpha) for h in range(horizon)
    ])
    summed = np.cumsum(errors, axis=1)
    cumulative = np.array([
        conformal_quantile(summed[~np.isnan(summed[:, h]), h], alpha) for h in range(horizon)
    ])
    return (dif - pointwise, dif + pointwise), (cum - cumulative, cum + cumulative)


def cwz_pvalue(fitter, X, y, pre_end, theta=0.0):
    """
    p-value for the hypothesis that the effect is `theta` in every post period.

    Chernozhukov, Wuthrich, and Zhu (2021). Fit on all periods with the post
    outcome shifted by theta, then compare the absolute sum of post residuals
    with the same statistic for every cyclic shift of the residual series.
    """
    X = np.asarray(X, dtype=float)
    shifted = np.asarray(y, dtype=float).copy()
    shifted[pre_end:] -= theta
    residual = shifted - fitter(X, shifted).predict(X)
    horizon = len(shifted) - pre_end
    sums = np.abs(block_sums(np.roll(residual, -pre_end), horizon))
    return float(np.mean(sums >= sums[0] - 1e-12))


# ---------------------------------------------------------------------------
# The analysis object used in the examples.


def _combo_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    unique = list(dict.fromkeys(labels))
    grouped = [tuple(h for h, lab in zip(handles, labels) if lab == name) for name in unique]
    return grouped, unique


def prep_longdata(data, time, outcome, group):
    """
    Long data to wide: one column per group, rows are time periods in order.

    Time within each group is ranked, so the columns line up even when the
    original time labels differ. The rank column is dropped.
    """
    frame = data[[time, outcome, group]].reset_index(drop=True)
    frame = frame.sort_values(by=[group, time])
    frame[time] = frame.groupby(group)[time].rank(method="first").astype(int)
    wide = pd.pivot(frame, index=time, columns=group, values=outcome)
    return wide.reset_index(drop=True)


class Synth:
    """
    Lasso synthetic control for one treated series.

    Parameters
    ----------
    data : DataFrame
        Wide panel. Each column is a unit, each row is a time period, already
        in time order. Build it with `prep_longdata` when the source is long.
    y : str
        Column name of the treated unit.
    post : int
        First post-period row. Rows `0 .. post-1` are the pre-period.
    alpha : float, default 1
        Lasso penalty. `suggest_alpha` replaces this with a cross-validated one.
    max_iter : int, default 10000
    random_state : int, default 10
        Used for the cross-validation folds and the cumulative-band simulation.
    """

    def __init__(self, data, y, post, alpha=1.0, max_iter=10000, random_state=10):
        self.data = data.reset_index(drop=True)
        self.y = y
        self.post = int(post)
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.donors = [column for column in data.columns if column != y]
        self.pre_x = self.data.loc[:self.post - 1, self.donors]
        self.pre_y = self.data.loc[:self.post - 1, y]
        self.post_x = self.data.loc[self.post:, self.donors]
        self.post_y = self.data.loc[self.post:, y]
        self.suggested = False
        self.model = None
        self.pre_fit = None
        self.stats = None
        self.scores = None
        self.placebo_gaps = None
        self.roll_errors = None
        self._effects = {}

    def _fitter(self):
        alpha = self.alpha
        max_iter = self.max_iter
        return lambda X, outcome: fit_lasso(X, outcome, alpha, max_iter)

    def suggest_alpha(self):
        """Cross-validated penalty that still gives at least one donor a weight."""
        self.alpha = lasso_alpha(
            self.pre_x.to_numpy(), self.pre_y.to_numpy(),
            max_iter=self.max_iter, random_state=self.random_state,
        )
        self.suggested = True
        return self.alpha

    def fit(self):
        """Fit on the pre-period and store leave-one-period-out scores."""
        design = self.pre_x.to_numpy()
        outcome = self.pre_y.to_numpy()
        self.model = self._fitter()(design, outcome)
        predicted = self.model.predict(design)
        self.pre_fit = pd.DataFrame({"Obs": outcome, "Pred": predicted})
        self.scores = jackknife(self._fitter(), design, outcome)
        sq_err = (outcome - predicted) ** 2
        total = ((outcome - outcome.mean()) ** 2).sum()
        self.stats = {
            "RMSE": float(np.sqrt(sq_err.mean())),
            "RSquare": float(1 - sq_err.sum() / total) if total > 0 else np.nan,
        }
        self._effects = {}
        return self.stats

    def weights_table(self, drop_zeros=True):
        """Intercept, then donors, largest weight first."""
        table = pd.DataFrame({"Group": self.donors, "Coef": self.model.w})
        table = table.sort_values("Coef", ascending=False)
        intercept = pd.DataFrame({"Group": ["Intercept"], "Coef": [self.model.intercept]})
        table = pd.concat([intercept, table], ignore_index=True)
        if drop_zeros:
            table = table[table["Coef"] >= 1e-6].reset_index(drop=True)
        return table

    def placebos(self, pool=None):
        """
        In-space placebos. Each donor is treated in turn.

        A placebo's donor pool is the other donors, never the treated unit.
        If `suggest_alpha` was used, each placebo gets its own penalty.
        Otherwise every placebo uses the fixed alpha.
        """
        if self.model is None:
            raise RuntimeError("call fit() before placebos()")
        pool = self.donors if pool is None else list(pool)
        outcome = self.data[self.donors].to_numpy()
        columns = {name: i for i, name in enumerate(self.donors)}
        gaps_out = {}
        for name in pool:
            j = columns[name]
            rest = np.array([i for i in range(len(self.donors)) if i != j])
            pre_x = outcome[:self.post, rest]
            pre_y = outcome[:self.post, j]
            if self.suggested:
                alpha = lasso_alpha(pre_x, pre_y, max_iter=self.max_iter, random_state=self.random_state)
            else:
                alpha = self.alpha
            fit = fit_lasso(pre_x, pre_y, alpha, self.max_iter)
            gaps_out[name] = outcome[:, j] - fit.predict(outcome[:, rest])
        self.placebo_gaps = pd.DataFrame(gaps_out)
        self._effects = {}
        treated_gap = self._treated_gap()
        others = [placebo_stats(g, self.post) for g in self.placebo_gaps.to_numpy().T]
        return placebo_pvalues(placebo_stats(treated_gap, self.post), others)

    def _treated_gap(self):
        return (
            self.data[self.y].to_numpy()
            - self.model.predict(self.data[self.donors].to_numpy())
        )

    def rolling(self, min_train=10):
        """
        Forecast errors from rolling origins inside the pre-period.

        `effects` then adds conformal bands from these out-of-sample errors.
        A 95% band needs at least 19 origins that reach a horizon.
        """
        horizon = len(self.post_y)
        self.roll_errors = rolling_origin_errors(
            self._fitter(), self.pre_x.to_numpy(), self.pre_y.to_numpy(), horizon, min_train,
        )
        self._effects = {}
        return self.roll_errors

    def effects(self, alpha=0.05, cumsim=1000):
        """
        Post-period prediction, gap, and cumulative gap, with interval columns.

        Low/High are the pointwise conformal interval around the prediction.
        CumDifLow/CumDifHig are the jackknife cumulative band. Placebo and
        rolling columns are added when those methods have been run.

        The jackknife cumulative band treats each post period as an independent
        draw. It undercover after the first post period.
        """
        key = (alpha, cumsim)
        if key in self._effects:
            return self._effects[key].copy()
        predicted = self.model.predict(self.post_x.to_numpy())
        observed = self.post_y.to_numpy()
        half = conformal_quantile(self.scores, alpha)
        frame = pd.DataFrame({
            "Obs": observed,
            "Pred": predicted,
            "Low": predicted - half,
            "High": predicted + half,
            "Dif": observed - predicted,
        }, index=self.post_y.index)
        cum, lo, hi = cum_band_iid(
            frame["Dif"].to_numpy(), self.scores, alpha, nsim=cumsim, rng=self.random_state,
        )
        frame["CumDif"] = cum
        frame["CumDifLow"] = lo
        frame["CumDifHig"] = hi
        if self.placebo_gaps is not None:
            _, plo, phi = placebo_band(
                self._treated_gap(), self.placebo_gaps.to_numpy().T, self.post, alpha,
            )
            frame["PlaceboCumLow"] = plo
            frame["PlaceboCumHig"] = phi
        if self.roll_errors is not None:
            (point_lo, point_hi), (cum_lo, cum_hi) = rolling_origin_bands(
                frame["Dif"].to_numpy(), self.roll_errors, alpha,
            )
            gap = frame["Dif"].to_numpy()
            frame["RollLow"] = predicted + (point_lo - gap)
            frame["RollHig"] = predicted + (point_hi - gap)
            frame["RollCumLow"] = cum_lo
            frame["RollCumHig"] = cum_hi
        self._effects[key] = frame
        return frame.copy()

    def graph(self, title, show=True, alpha=0.05, figsize=(10, 4),
              colors=("black", "C0", "0.4"), loc="upper left"):
        """Observed and synthetic series, with the post-period prediction band."""
        with plt.rc_context(_PLOT):
            fig, ax = plt.subplots(figsize=figsize)
            pre = self.pre_fit
            post = self.effects(alpha)
            ax.plot(pre.index, pre["Obs"], marker="o", markeredgecolor="white",
                    color=colors[0], label="Observed")
            ax.plot(post.index, post["Obs"], marker="o", markeredgecolor="white", color=colors[0])
            ax.plot(pre.index, pre["Pred"], marker="s", markeredgecolor="white",
                    color=colors[1], label="Synthetic")
            ax.plot(post.index, post["Pred"], marker="s", markeredgecolor="white", color=colors[1])
            ax.fill_between(post.index, post["Low"], post["High"], alpha=0.2,
                            color=colors[1], label="Synthetic")
            ax.axvline(self.post - 0.5, color=colors[2], linewidth=1.5)
            handles, labels = _combo_legend(ax)
            ax.legend(handles, labels, loc=loc)
            ax.set_title(title, loc="left")
        if show:
            plt.show()
            return None
        return fig, ax

    def cumgraph(self, title, show=True, alpha=0.05, figsize=(8, 5),
                 colors=("black", "C0"), band="auto"):
        """
        Cumulative post-period gap.

        `band` is 'jackknife', 'placebo', 'rolling', or 'auto'. Auto uses the
        placebo band if placebos have been run, otherwise the rolling band,
        otherwise the jackknife band.
        """
        post = self.effects(alpha)
        if band == "auto":
            if "PlaceboCumLow" in post:
                band = "placebo"
            elif "RollCumLow" in post:
                band = "rolling"
            else:
                band = "jackknife"
        columns = {
            "placebo": ("PlaceboCumLow", "PlaceboCumHig"),
            "rolling": ("RollCumLow", "RollCumHig"),
            "jackknife": ("CumDifLow", "CumDifHig"),
        }[band]
        with plt.rc_context(_PLOT):
            fig, ax = plt.subplots(figsize=figsize)
            ax.plot(post.index, post["CumDif"], marker="s", markeredgecolor="white", color=colors[1])
            ax.fill_between(post.index, post[columns[0]], post[columns[1]], alpha=0.2, color=colors[1])
            ax.axhline(0, color=colors[0], linewidth=1.5)
            ax.set_title(title, loc="left")
            ax.set_ylabel("Cumulative gap")
        if show:
            plt.show()
            return None
        return fig, ax
