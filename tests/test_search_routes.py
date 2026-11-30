"""Coordinated drone search paths on a small probability grid."""

import numpy as np

from crimepy import pmed


def test_paths_are_disjoint_and_beat_a_single_greedy_route():
    _x, _y, probability = pmed.make_probability_surface(grid_size=12, extent=10, bandwidth=1.8)
    plan = pmed.plan_search(
        probability, drones=2, length=6, time_limit=8,
        refinement_rounds=1, translation_radius=2,
    )
    pmed.validate_paths(plan.paths, probability.shape, expected_length=6)
    assert len(plan.paths) == 2
    assert plan.score == pmed.path_score(probability, plan.paths)
    greedy = pmed.greedy_endpoint_plan(probability, drones=1, length=6)
    assert plan.score > pmed.path_score(probability, greedy)


def test_failed_search_zeros_the_searched_cells():
    probability = np.full((4, 4), 0.25 / 4)
    posterior = pmed.update_probability_after_no_detection(probability, [[0, 1, 2]])
    assert posterior.ravel()[0] == 0
    assert abs(posterior.sum() - 1) < 1e-9
    # The unsearched mass is renormalized.
    assert posterior.ravel()[3] > probability.ravel()[3]
