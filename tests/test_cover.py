"""Maximal covering camera siting with a minority-share cap."""

import numpy as np
import pytest
from scipy import sparse

from crimepy.pmed import CoverProblem, greedy_cover, solve_cover


def _problem():
    # Three demand locations. Site 0 covers the two high-crime locations and
    # sits in a minority neighborhood. Site 1 covers less crime and does not.
    cover = sparse.csr_matrix(np.array([
        [1, 0],
        [1, 0],
        [0, 1],
    ], dtype=float))
    return CoverProblem(
        cover=cover,
        crimes=np.array([10.0, 10.0, 8.0]),
        pop_total=np.array([100.0, 100.0]),
        pop_minority=np.array([90.0, 20.0]),
    )


def test_unconstrained_cover_takes_the_most_crime():
    prob = _problem()
    greedy = greedy_cover(prob, k=1)
    assert list(greedy) == [0]
    sol = solve_cover(prob, k=1, time_limit=10)
    assert list(sol.selected) == [0]
    assert sol.captured == 20
    assert sol.upper_bound == pytest.approx(20)
    assert prob.minority_share(sol.selected) == 0.9


def test_fairness_cap_moves_the_camera():
    prob = _problem()
    sol = solve_cover(prob, k=1, max_minority=0.30, time_limit=10)
    assert list(sol.selected) == [1]
    assert sol.captured == 8
    assert sol.upper_bound == pytest.approx(8)
    assert prob.minority_share(sol.selected) <= 0.30
