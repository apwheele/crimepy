"""Contiguous control areas and the running WDD counter."""

import numpy as np
import pytest
from scipy import sparse

from crimepy import wdd


def _cell(r, c, ncols):
    return r * ncols + c


def _connected(adj, nodes):
    sub = adj[nodes][:, nodes]
    return sparse.csgraph.connected_components(sub, directed=False)[0] == 1


def test_criteria_match_a_perfect_copy():
    y = np.full(24, 10.0)
    criteria = wdd.Criteria.from_series(y, dispersion=1.0, scales=(6,))
    assert criteria.tau == pytest.approx(24 * np.sqrt(2 * 20 / np.pi))
    assert criteria.level == pytest.approx(np.sqrt(24 * 20))
    assert len(criteria.blocks) == 1 and criteria.blocks[0][0].shape == (4, 24)
    assert criteria.violation(y) == 0.0
    wider = wdd.Criteria.from_series(y, dispersion=4.0)
    assert wider.tau == pytest.approx(2 * criteria.tau)
    assert wider.slope == pytest.approx(2 * criteria.slope)


def test_fill_holes_on_a_grid():
    adj, _xy = wdd.rook_grid(5, 5)
    ring = [6, 7, 8, 11, 13, 16, 17, 18]  # 3 by 3 square around cell 12, without the middle
    edge = np.zeros(25, dtype=bool)
    filled, left = wdd.fill_holes(np.array(ring), adj, edge, np.ones(25, dtype=bool))
    assert 12 in filled and left == 0
    blocked = np.ones(25, dtype=bool)
    blocked[12] = False
    filled, left = wdd.fill_holes(np.array(ring), adj, edge, blocked)
    assert 12 not in filled and left == 1


def test_running_wdd_matches_the_equal_window_estimate():
    t_pre, c_pre = np.array([10.0, 12.0, 11.0]), np.array([9.0, 11.0, 13.0])
    t_post, c_post = np.array([8.0, 7.0, 9.0]), np.array([10.0, 12.0, 11.0])
    out = wdd.running_wdd(t_pre, c_pre, t_post, c_post)
    est = (t_post.sum() - t_pre.sum()) - (c_post.sum() - c_pre.sum())
    se = np.sqrt(t_pre.sum() + t_post.sum() + c_pre.sum() + c_post.sum())
    assert out["est"].iloc[-1] == pytest.approx(est)
    assert out["se"].iloc[-1] == pytest.approx(se)
    assert list(out["period"]) == [1, 2, 3]


def test_contiguous_control_finds_the_matching_block():
    nrows = ncols = 8
    periods = 12
    adj, xy = wdd.rook_grid(nrows, ncols)
    treated_rc = [(1, 1), (1, 2), (2, 1), (2, 2)]
    donor_rc = [(1, 5), (1, 6), (2, 5), (2, 6)]
    treated = [_cell(r, c, ncols) for r, c in treated_rc]
    donor = [_cell(r, c, ncols) for r, c in donor_rc]
    y = np.array([8, 9, 7, 10, 8, 9, 11, 8, 7, 9, 10, 8], dtype=float)
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.3, size=(nrows * ncols, periods)).astype(float)
    counts[treated] = y / 4
    counts[donor] = y / 4
    excluded = np.zeros(nrows * ncols, dtype=bool)
    for r in range(nrows):
        for c in range(ncols):
            near = min(max(abs(r - tr), abs(c - tc)) for tr, tc in treated_rc) <= 1
            if near:
                excluded[_cell(r, c, ncols)] = True
    assert not excluded[donor].any()
    graph = wdd.distance_graph(adj, xy)
    dist = np.hypot(xy[:, 0] - xy[treated, 0].mean(), xy[:, 1] - xy[treated, 1].mean())
    result = wdd.contiguous_control(
        counts, y, graph, ~excluded, dist_to_treated=dist, dispersion=1.0,
        top=8, time_limit=3, refine=1, refine_time=2, max_units=40,
        center_spacing=2.0, xy=xy,
    )
    chosen = result.best.nodes
    assert len(chosen) > 0
    assert not excluded[chosen].any()
    assert _connected(adj, chosen)
    assert result.best.viol <= 1.0
    # The donor block is an exact match, so the chosen area is that block
    # (extra empty cells would not be needed, and background cells spoil the fit).
    assert set(donor) <= set(chosen)
    series = counts[chosen].sum(axis=0)
    assert result.best.cost == pytest.approx(result.criteria.fit(series))
