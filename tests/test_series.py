"""Geographic profiling, case linkage, and network graphs on simulated series."""

import numpy as np
import pandas as pd
import pytest

from crimepy import geoprofile as gp
from crimepy import linkage as lk
from crimepy.network import network_graph

COMPARE = dict(x="x", y="y", time="begin", end="end", categorical=["entry", "premise"], sets=["items"])


def test_simulated_series_has_offenders_homes_and_solved_crimes():
    crimes, offenders = lk.simulate_series(seed=1)
    assert len(offenders) == 10
    assert set(crimes.columns) >= {"crime_id", "x", "y", "begin", "end", "entry", "premise", "items", "offender", "series"}
    assert crimes["series"].notna().sum() > 0
    # Background crimes are never in a solved series.
    assert crimes.loc[crimes["offender"].str.startswith("B"), "series"].isna().all()
    assert (crimes["end"] >= crimes["begin"]).all()


def test_the_profile_finds_homes_better_than_chance():
    crimes, offenders = lk.simulate_series(seed=2)
    searched = []
    for _, person in offenders.iterrows():
        own = crimes[crimes["offender"] == person["offender"]]
        profile = gp.geo_profile(own, x="x", y="y", n=60)
        assert profile["score"].sum() == pytest.approx(1.0)
        assert profile["search"].is_monotonic_increasing
        searched.append(gp.hit_score(profile, (person["home_x"], person["home_y"]))["search"])
    # Chance is about half the area; a decay profile does far better on these series.
    assert np.median(searched) < 0.2


@pytest.mark.parametrize("method", ["negexp", "truncated", "buffer", "cgt"])
def test_each_decay_scores_the_grid(method):
    crimes, _ = lk.simulate_series(seed=3, n_offenders=1, n_background=0, crimes_per=(8, 8))
    profile = gp.geo_profile(crimes, x="x", y="y", method=method, n=40)
    assert len(profile) >= 40 * 20
    assert (profile["score"] >= 0).all()
    assert profile.attrs["method"] == method


def test_cgt_is_continuous_at_the_buffer():
    below = gp.decay(np.array([99.999]), method="cgt", buffer=100.0)
    above = gp.decay(np.array([100.001]), method="cgt", buffer=100.0)
    assert below[0] == pytest.approx(above[0], rel=1e-3)
    # Inside the buffer the score rises toward its edge.
    inside = gp.decay(np.array([10.0, 50.0, 90.0]), method="cgt", buffer=100.0)
    assert inside[0] < inside[1] < inside[2]


def test_calibrated_distances_profile():
    crimes, offenders = lk.simulate_series(seed=4, n_offenders=20)
    homes = offenders.rename(columns={"home_x": "x", "home_y": "y"})
    solved = crimes[crimes["offender"].str.startswith("O")]
    kde = gp.calibrate_distances(homes, solved, home_id="offender", crime_id="offender")
    assert len(kde.distances) == len(solved)
    # The density is zero-mirrored: it integrates to about 1 over distances above 0.
    d = np.linspace(0, 60000, 3000)
    assert np.trapezoid(kde(d), d) == pytest.approx(1.0, abs=0.05)
    own = crimes[crimes["offender"] == "O01"]
    profile = gp.geo_profile(own, x="x", y="y", method="kde", kde=kde, n=40)
    assert profile["score"].iloc[0] > profile["score"].iloc[-1]


def test_centrographic_estimates():
    square = pd.DataFrame({"x": [0, 10, 10, 0], "y": [0, 0, 10, 10]})
    c = gp.centrographic(square, x="x", y="y")
    assert c["mean_center"] == pytest.approx((5, 5))
    assert c["median_center"] == pytest.approx((5, 5), abs=1e-4)
    assert c["circle_radius"] == pytest.approx(np.hypot(10, 10) / 2)


def test_pair_features_compare_windows_categories_and_sets():
    crimes = pd.DataFrame(
        {
            "x": [0.0, 300.0, 0.0],
            "y": [0.0, 400.0, 0.0],
            "begin": pd.to_datetime(["2026-01-05 22:00", "2026-01-06 23:00", "2026-01-12 10:00"]),
            "end": pd.to_datetime(["2026-01-06 02:00", "2026-01-07 01:00", "2026-01-12 10:00"]),
            "entry": ["window", "window", None],
            "items": ["cash;jewelry", "jewelry;laptop", ""],
        }
    )
    pairs = lk.pair_features(crimes, x="x", y="y", time="begin", end="end", categorical=["entry"], sets=["items"])
    first = pairs[(pairs["i"] == 0) & (pairs["j"] == 1)].iloc[0]
    assert first["distance"] == pytest.approx(500.0)
    assert first["same_entry"] == 1.0
    assert first["jaccard_items"] == pytest.approx(1 / 3)
    # Windows around midnight are close in time of day, though the clock reads 22 to 01.
    assert first["hour"] < 3
    assert first["days"] == pytest.approx(1.0 + 0.5 / 24 * 2, abs=0.15)
    third = pairs[(pairs["i"] == 0) & (pairs["j"] == 2)].iloc[0]
    assert third["same_entry"] == 0.5
    assert third["jaccard_items"] == 0.5


def test_linkage_separates_series_and_ranks_the_offender():
    train, _ = lk.simulate_series(seed=10)
    pairs = lk.pair_features(train, **COMPARE)
    linked = lk.label_pairs(pairs, train, "series")
    model = lk.fit_linkage(pairs, linked, weight_series=train["series"].to_numpy()[pairs["i"].to_numpy()])
    assert set(model.table()["feature"]) == set(model.features)
    test, _ = lk.simulate_series(seed=11)
    tp = lk.pair_features(test, **COMPARE)
    truth = test["offender"].to_numpy()[tp["i"]] == test["offender"].to_numpy()[tp["j"]]
    prob = model.predict(tp)
    assert prob[truth].mean() > prob[~truth].mean() + 0.4
    groups = lk.cluster_series(len(test), tp, prob)
    assert len(groups) == len(test) and groups.min() == 1
    unsolved = test[test["series"].isna() & test["offender"].str.startswith("O")]
    hits = 0
    for _, crime in unsolved.head(10).iterrows():
        ranked = lk.rank_series(crime, test, model, "series", top=3, **COMPARE)
        hits += crime["offender"] in set(ranked["series"])
    assert hits >= 7


def test_blocking_limits_pairs():
    crimes, _ = lk.simulate_series(seed=12)
    every = lk.pair_features(crimes, **COMPARE)
    near = lk.pair_features(crimes, max_distance=5000, max_days=30, **COMPARE)
    assert 0 < len(near) < len(every)
    assert (near["distance"] <= 5000).all()


def test_profile_map_shades_cumulative_bands():
    pytest.importorskip("folium")
    crimes, _ = lk.simulate_series(seed=1, n_offenders=1, n_background=0, crimes_per=(6, 6))
    profile = gp.geo_profile(crimes, x="x", y="y", n=40)
    m = gp.profile_map(profile, crimes, crs="EPSG:2276", x="x", y="y", bands=(0.05, 0.1, 0.2))
    layer = next(
        child for child in m._children.values()
        if getattr(child, "data", None) and child.data.get("type") == "FeatureCollection"
    )
    props = [feature["properties"] for feature in layer.data["features"]]
    assert {row["band"] for row in props} == {"First 5%", "5% to 10%", "10% to 20%"}
    fills = {row["band"]: row["fill"] for row in props}
    assert len(set(fills.values())) == 3
    # YlOrRd runs yellow to dark red. The first band is the dark end (less green).
    assert int(fills["First 5%"][3:5], 16) < int(fills["10% to 20%"][3:5], 16)
    html = m.get_root().render()
    assert "Searched first" in html
    assert "First 5%" in html
    equal = gp.profile_map(profile, crs="EPSG:2276", top=0.2, bands=4)
    equal_bands = {
        feature["properties"]["band"]
        for child in equal._children.values()
        if getattr(child, "data", None) and child.data.get("type") == "FeatureCollection"
        for feature in child.data["features"]
    }
    assert equal_bands == {"First 5%", "5% to 10%", "10% to 15%", "15% to 20%"}
    with pytest.raises(ValueError, match="must increase"):
        gp.profile_map(profile, crs="EPSG:2276", bands=(0.2, 0.1))


def test_profile_plot_draws_every_cell():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    crimes, offenders = lk.simulate_series(seed=1, n_offenders=1, n_background=0, crimes_per=(6, 6))
    profile = gp.geo_profile(crimes, x="x", y="y", n=20)
    person = offenders.iloc[0]
    circle = gp.centrographic(crimes, x="x", y="y")
    ax = gp.profile_plot(
        profile, crimes, home=(person["home_x"], person["home_y"]), x="x", y="y",
        circle=(circle["circle_center"][0], circle["circle_center"][1], circle["circle_radius"]),
    )
    assert len(ax.images) == 1
    assert ax.images[0].get_array().size == len(profile)


def test_network_graph_page():
    edges = pd.DataFrame({"Source": ["a", "a", "b"], "Target": ["b", "c", "c"]})
    page = network_graph(edges=edges)._repr_html_()
    assert "cytoscape" in page.lower()
    assert "vv-network-graph" in page
