'''Synthetic control estimators and the lasso Synth class.'''

import numpy as np
import pandas as pd
import pytest

from crimepy.synth import (
    Synth,
    conformal_quantile,
    cum_band_iid,
    fit_lasso,
    fit_synth,
    placebo_pvalues,
    prep_longdata,
)


def _panel(seed=0, n_time=24, n_donors=4, post=16, shift=4.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_time)
    donors = np.column_stack([
        20 + 0.15 * t + 2 * np.sin(t / 3 + j) + rng.normal(0, 0.3, n_time)
        for j in range(n_donors)
    ])
    weights = np.array([0.5, 0.3, 0.2, 0.0])
    treated = donors @ weights + rng.normal(0, 0.2, n_time)
    treated[post:] += shift
    columns = [f"D{j}" for j in range(n_donors)]
    wide = pd.DataFrame(donors, columns=columns)
    wide.insert(0, "City", treated)
    return wide, post


class TestEstimators:
    def test_classic_weights_recover_a_mixture(self):
        rng = np.random.default_rng(1)
        design = np.abs(rng.normal(size=(40, 4))) + 0.2
        weights = np.array([0.5, 0.5, 0.0, 0.0])
        outcome = design @ weights
        fit = fit_synth(design, outcome)
        assert fit.w.sum() == pytest.approx(1.0)
        assert np.all(fit.w >= -1e-8)
        assert fit.w == pytest.approx(weights, abs=1e-2)
        assert fit.predict(design) == pytest.approx(outcome, abs=1e-2)

    def test_lasso_weights_are_nonnegative(self):
        rng = np.random.default_rng(2)
        design = np.abs(rng.normal(size=(40, 3))) + 0.2
        outcome = 5 + design @ np.array([0.4, 0.0, 0.0])
        fit = fit_lasso(design, outcome, alpha=0.05)
        assert np.all(fit.w >= -1e-8)
        assert fit.intercept > 0

    def test_conformal_quantile_needs_19_scores(self):
        scores = np.arange(1, 19)
        assert conformal_quantile(scores, 0.05) == np.inf
        assert conformal_quantile(np.arange(1, 20), 0.05) == 19

    def test_cumulative_band_matches_the_pointwise_interval(self):
        residual = np.linspace(-2, 2, 30)
        dif = np.array([1.0, -0.4, 0.2])
        _, lo, hi = cum_band_iid(dif, residual, alpha=0.05, nsim=4000, rng=0)
        half = conformal_quantile(residual, 0.05)
        assert (hi[0] - lo[0]) / 2 == pytest.approx(half)

    def test_placebo_pvalue_adds_the_treated_unit(self):
        treated = {"ratio": 10.0, "cum": 8.0}
        placebos = [{"ratio": 1.0, "cum": 1.0}, {"ratio": 12.0, "cum": 3.0}]
        p = placebo_pvalues(treated, placebos)
        assert p["ratio"] == pytest.approx(2 / 3)
        assert p["cum"] == pytest.approx(1 / 3)


class TestSynth:
    def test_prep_longdata_lines_up_groups(self):
        long = pd.DataFrame({
            "year": [2019, 2020, 2019, 2020],
            "rate": [1.0, 2.0, 3.0, 4.0],
            "city": ["A", "A", "B", "B"],
        })
        wide = prep_longdata(long, "year", "rate", "city")
        assert list(wide.columns) == ["A", "B"]
        assert wide.shape == (2, 2)
        assert wide.iloc[1]["B"] == 4.0

    def test_fit_effects_and_placebos(self):
        wide, post = _panel()
        model = Synth(wide, "City", post=post, alpha=0.05, random_state=0)
        stats = model.fit()
        assert stats["RMSE"] > 0
        assert model.weights_table().iloc[0]["Group"] == "Intercept"
        effects = model.effects(cumsim=200)
        for column in ["Obs", "Pred", "Low", "High", "Dif", "CumDif", "CumDifLow", "CumDifHig"]:
            assert column in effects.columns
        assert len(effects) == len(wide) - post
        p = model.placebos()
        assert set(p) == {"ratio", "cum"}
        assert 0 < p["ratio"] <= 1
        again = model.effects(cumsim=200)
        assert "PlaceboCumLow" in again.columns
        fig, ax = model.graph("shift", show=False)
        assert ax.get_title(loc="left") == "shift"
        fig.clf()
        fig, ax = model.cumgraph("gap", show=False, band="auto")
        assert ax.get_ylabel() == "Cumulative gap"
        fig.clf()
