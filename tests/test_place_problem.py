"""rl_navigation.mapping.saved_map.place_problem: whether a robot of a given footprint can be sent
to a place on a map, and why not ("off_map", "unobserved", "occupied", "too_close")."""

import math

import numpy as np
import pytest

from rl_navigation.mapping.grid import LIDAR_LOG_ODDS
from rl_navigation.mapping.saved_map import (
    OCCUPIED,
    OFF_MAP,
    TOO_CLOSE,
    UNOBSERVED,
    SavedMap,
    place_problem,
)

# 16 x 16 cells of 0.25 m from (-0.5, -0.5): x and y in [-0.5, 3.5], the box [0, 3] x [0, 3].
RES, ORIGIN, BOX = 0.25, (-0.5, -0.5), (0.0, 0.0, 3.0, 3.0)
OBSERVED = np.ones((16, 16), dtype=bool)
OBSERVED[:, 2] = False  # x in [0, 0.25): never scanned
OCCUPIED_CELLS = np.zeros((16, 16), dtype=bool)
OCCUPIED_CELLS[10, 12] = True  # x in [2.5, 2.75], y in [2.0, 2.25]


def _problem(xy, clearance=0.1):
    return place_problem(OCCUPIED_CELLS, OBSERVED, RES, ORIGIN, BOX, xy, clearance)


@pytest.mark.parametrize(
    "xy",
    [(-0.1, 1.5), (3.2, 1.5), (1.5, -0.01), (1.5, 3.01), (math.nan, 1.5), (1.5, math.inf)],
    ids=["left-of-the-box", "right-of-the-box", "below", "above", "nan", "inf"],
)
def test_a_place_outside_the_box_is_off_the_map(xy):
    assert _problem(xy) == OFF_MAP


def test_the_boxs_edges_are_on_the_map():
    assert _problem((3.0, 1.5), clearance=0.0) is None
    assert _problem((1.5, 0.0), clearance=0.0) is None


def test_a_place_in_a_cell_no_scan_reached_is_unobserved():
    assert _problem((0.1, 1.5)) == UNOBSERVED
    assert _problem((0.3, 1.5)) is None, "the next column was scanned"


def test_a_place_in_an_occupied_cell_is_occupied():
    assert _problem((2.6, 2.1)) == OCCUPIED


def test_a_place_closer_than_the_clearance_to_an_occupied_cell_is_too_close():
    """(2.0, 2.1) lies 0.5 m left of the occupied cell's edge at x = 2.5: a footprint of exactly
    0.5 m fits, a larger one does not."""
    assert _problem((2.0, 2.1), clearance=0.5) is None
    assert _problem((2.0, 2.1), clearance=0.5 + 1e-9) == TOO_CLOSE


def test_an_occupied_cell_more_cells_away_than_the_clearance_rounds_to_is_still_seen():
    """(1.625, 1.9) is 4 columns and 1 row from the occupied cell, 0.8807 m from its corner
    (2.5, 2.0): a 0.9 m footprint is too close, though 0.9 m is under 4 cells of 0.25 m."""
    assert _problem((1.625, 1.9), clearance=0.88) is None
    assert _problem((1.625, 1.9), clearance=0.9) == TOO_CLOSE


def test_the_distance_to_an_occupied_cell_is_to_its_nearest_corner():
    """(2.25, 1.75) is 0.25 m from the cell's corner (2.5, 2.0) on each axis: 0.354 m away."""
    assert _problem((2.25, 1.75), clearance=0.35) is None
    assert _problem((2.25, 1.75), clearance=0.36) == TOO_CLOSE


def test_the_boxs_edges_are_walls_for_the_clearance():
    """(0.6, 1.5) is 0.6 m from the box's left edge, which the planner treats as a wall."""
    assert _problem((0.6, 1.5), clearance=0.6) is None
    assert _problem((0.6, 1.5), clearance=0.61) == TOO_CLOSE
    assert _problem((1.5, 2.6), clearance=0.41) == TOO_CLOSE, "0.4 m below the top edge"


def test_the_checks_go_in_order_off_map_unobserved_occupied_too_close():
    observed = OBSERVED.copy()
    observed[10, 12] = False
    occupied = OCCUPIED_CELLS.copy()
    occupied[10, 11] = True
    check = place_problem
    assert check(occupied, observed, RES, ORIGIN, BOX, (2.6, 2.1), 0.1) == UNOBSERVED
    assert check(occupied, observed, RES, ORIGIN, BOX, (2.35, 2.1), 1.0) == OCCUPIED


def test_a_saved_map_checks_its_own_places():
    log_odds = np.where(OCCUPIED_CELLS, LIDAR_LOG_ODDS.l_max, np.where(OBSERVED, -1.0, 0.0))
    saved = SavedMap(log_odds, OBSERVED, RES, ORIGIN, LIDAR_LOG_ODDS, BOX)
    assert saved.place_problem((2.6, 2.1), 0.1) == OCCUPIED
    assert saved.place_problem((0.1, 1.5), 0.1) == UNOBSERVED
    assert saved.place_problem((1.5, 1.5), 0.1) is None


def test_place_problem_refuses_a_negative_clearance():
    with pytest.raises(ValueError, match="clearance"):
        _problem((1.5, 1.5), clearance=-0.1)
