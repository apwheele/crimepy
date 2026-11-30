"""Districting and site selection solve on PuLP 3 and PuLP 4."""

import numpy as np
import pandas as pd
import pytest

import pulp
from crimepy.pmed import SiteSelection, pmed


def _highs():
    pytest.importorskip("highspy")
    return pulp.HiGHS(msg=False)


def test_site_selection_picks_the_near_site():
    crimes = pd.DataFrame({
        "x": [0.0, 0.0, 10.0],
        "y": [0.0, 1.0, 10.0],
        "count": [5, 5, 1],
    })
    sites = pd.DataFrame({"x": [0.0, 10.0], "y": [0.0, 10.0]})
    sel = SiteSelection(crimes, sites, num_sites=1)
    sel.solve(_highs())
    assert sel.solution["status"] == "Optimal"
    assert [row["site_id"] for row in sel.solution["selected_locations"]] == [0]
    assigned = sel.solution["assignments"]
    assert set(assigned["crime_id"]) == {0, 1, 2}
    assert set(assigned["site_id"]) == {0}


def test_minmax_site_sits_between_the_crimes():
    crimes = pd.DataFrame({"x": [0.0, 10.0], "y": [0.0, 0.0], "count": [1, 1]})
    sites = pd.DataFrame({"x": [0.0, 5.0, 10.0], "y": [0.0, 0.0, 0.0]})
    sel = SiteSelection(crimes, sites, num_sites=1, problem="minmax")
    sel.solve(_highs())
    assert sel.solution["status"] == "Optimal"
    assert [row["site_id"] for row in sel.solution["selected_locations"]] == [1]
    assert sel.solution["optimal_value"] == pytest.approx(5)


def test_four_cell_districts_split_the_grid():
    pytest.importorskip("libpysal")
    geopandas = pytest.importorskip("geopandas")
    box = pytest.importorskip("shapely.geometry").box
    cells = gpd_cells(geopandas, box)
    dist = _distances(cells)
    model = pmed(cells, "calls", "id", ta=2, ine=0.0, th=5.0, dist_matrix=dist)
    model.create_problem()
    model.solve(_highs())
    assert model.objective >= 0
    pairs = model.pairs
    assert set(pairs["Dest"]) == {0, 1, 2, 3}
    assert pairs["Source"].nunique() == 2
    assert pairs.groupby("Source")["Calls"].sum().tolist() == [2, 2]


def gpd_cells(geopandas, box):
    return geopandas.GeoDataFrame(
        {
            "id": [0, 1, 2, 3],
            "calls": [1, 1, 1, 1],
            "geometry": [box(0, 1, 1, 2), box(1, 1, 2, 2), box(0, 0, 1, 1), box(1, 0, 2, 1)],
        },
        crs="EPSG:3857",
    )


def _distances(cells):
    cent = np.column_stack([cells.geometry.centroid.x, cells.geometry.centroid.y])
    rows = []
    for i in range(len(cent)):
        for j in range(len(cent)):
            if i == j:
                continue
            gap = cent[i] - cent[j]
            rows.append((int(cells["id"].iloc[i]), int(cells["id"].iloc[j]), float(np.hypot(*gap))))
    return pd.DataFrame(rows, columns=["ID1", "ID2", "imputed_distance"])
