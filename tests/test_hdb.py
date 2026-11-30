"""HDBSCAN hotspots on two separated blobs."""

import numpy as np
import pytest

from crimepy.geo import hdb_hotspots


def test_two_blobs_become_two_hotspots():
    geopandas = pytest.importorskip("geopandas")
    rng = np.random.default_rng(0)
    blob_a = rng.normal(loc=(0.0, 0.0), scale=15, size=(25, 2))
    blob_b = rng.normal(loc=(800.0, 800.0), scale=15, size=(25, 2))
    xy = np.vstack([blob_a, blob_b])
    points = geopandas.GeoDataFrame(
        geometry=geopandas.points_from_xy(xy[:, 0], xy[:, 1]),
        crs="EPSG:3857",
    )
    hot = hdb_hotspots(points, distance=40, min_cluster=8)
    assert hot is not None and not isinstance(hot, int)
    assert len(hot) == 2
    assert hot["weight"].sum() == 50
    capped = hdb_hotspots(points, distance=40, min_cluster=8, max_cluster=30)
    assert len(capped) == 2
    with pytest.raises(ValueError):
        hdb_hotspots(points, distance=40, min_cluster=8, selection="city")
