"""rl_navigation.planning.frontiers: frontier cells, view gaps, clusters, the robot-width rule,
reachability through seen space, the gain and the score.

Scenes are drawn on 5 cm grids as log-odds: -1 known free, +1 occupied, 0 unknown. Rows run
along y, columns along x, as everywhere in the planner.
"""

import math

import numpy as np
import pytest

from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.planning.frontiers import (
    FrontierParams,
    cluster_extent,
    find_frontiers,
    frontier_clusters,
    frontier_mask,
    is_frontier_cell,
    map_masks,
    opens_onto,
    view_gap_pockets,
)
from rl_navigation.planning.grid import from_occupied
from rl_navigation.planning.navigator import OccupancyMap
from rl_navigation.sim import lidar
from tests.planning_oracles import distance_to_square

RES = 0.05
PARAMS = FrontierParams()
FREE, OCCUPIED, UNKNOWN = -1.0, 1.0, 0.0


def scene(rows=60, cols=80, fill=FREE):
    return np.full((rows, cols), fill)


def world(log_odds):
    """An OccupancyMap over an arena-sized grid holding ``log_odds`` (non-zero cells observed)."""
    grid = OccupancyGrid(lidar(num_beams=4), log_odds.shape, RES, LIDAR_LOG_ODDS, log_odds=log_odds)
    return OccupancyMap(grid)


class MaskMap:
    """A frontier map whose observed cells the test sets apart from the log-odds, so that an
    observed cell at log-odds exactly 0 can be drawn (an OccupancyGrid built from a saved map
    counts every non-zero cell as observed and nothing else)."""

    def __init__(self, log_odds, observed):
        self._log_odds = np.asarray(log_odds, dtype=float)
        self._observed = np.asarray(observed, dtype=bool)
        self.resolution = RES

    def window_state(self):
        return self._log_odds, self._observed

    def grid(self, inflation):
        return from_occupied(self._log_odds > 0.0, RES, inflation)


def centre(row, col):
    return np.array([(col + 0.5) * RES, (row + 0.5) * RES])


# ---------------------------------------------------------------------------
# Cells: known free, unknown, frontier
# ---------------------------------------------------------------------------


def test_a_frontier_cell_is_known_free_with_an_unknown_edge_neighbour():
    known_free = np.ones((5, 5), dtype=bool)
    unknown = np.zeros((5, 5), dtype=bool)
    known_free[2, 2], unknown[2, 2] = False, True
    expected = np.zeros((5, 5), dtype=bool)
    expected[[1, 3, 2, 2], [2, 2, 1, 3]] = True
    np.testing.assert_array_equal(
        frontier_mask(known_free, unknown), expected, "only the four edge neighbours, no diagonal"
    )


def test_the_grids_edge_and_occupied_cells_make_no_frontier():
    known_free = np.zeros((4, 4), dtype=bool)
    known_free[:, :2] = True
    unknown = np.zeros((4, 4), dtype=bool)
    unknown[:, 3] = True  # column 2 is occupied: neither free nor unknown
    assert not frontier_mask(known_free, unknown).any(), (
        "free cells beside an occupied column, and at the grid's edge, are not frontiers"
    )
    unknown[1, 2] = True
    mask = frontier_mask(known_free, unknown)
    assert mask.tolist()[1] == [False, True, False, False] and mask.sum() == 1


def test_an_observed_cell_at_log_odds_zero_is_neither_free_nor_unknown():
    log_odds = np.array([[-1.0, 0.0, 0.0, 1.0]])
    observed = np.array([[True, True, False, True]])
    known_free, unknown = map_masks(log_odds, observed)
    assert known_free.tolist() == [[True, False, False, False]]
    assert unknown.tolist() == [[False, False, True, False]]
    assert not frontier_mask(known_free, unknown).any(), (
        "a free cell next to a cell whose evidence cancelled is not a frontier"
    )


@pytest.mark.parametrize("seed", range(3))
def test_one_cells_check_agrees_with_the_frontier_mask(seed):
    rng = np.random.default_rng(seed)
    log_odds = rng.choice([FREE, OCCUPIED, 0.0], size=(12, 15))
    observed = (log_odds != 0.0) | (rng.random(log_odds.shape) < 0.2)  # some seen at 0
    mask = frontier_mask(*map_masks(log_odds, observed))
    cells = np.array(
        [[is_frontier_cell(log_odds, observed, (i, j)) for j in range(15)] for i in range(12)]
    )
    np.testing.assert_array_equal(cells, mask)
    assert mask.any() and not mask.all()


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------


def reference_components(mask):
    """8-connected components by repeated min-label passes: slow and obviously right."""
    labels = np.where(mask, np.arange(mask.size).reshape(mask.shape), -1)
    rows, cols = mask.shape
    changed = True
    while changed:
        changed = False
        for i, j in zip(*np.nonzero(mask), strict=True):
            best = labels[i, j]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    k, m = i + di, j + dj
                    if 0 <= k < rows and 0 <= m < cols and mask[k, m]:
                        best = min(best, labels[k, m])
            if best < labels[i, j]:
                labels[i, j], changed = best, True
    groups = {}
    for i, j in zip(*np.nonzero(mask), strict=True):
        groups.setdefault(labels[i, j], set()).add((int(i), int(j)))
    return {frozenset(cells) for cells in groups.values()}


@pytest.mark.parametrize("seed", range(10))
def test_clusters_are_the_8_connected_components(seed):
    mask = np.random.default_rng(seed).random((18, 22)) < 0.3
    clusters = frontier_clusters(mask)
    found = {frozenset(map(tuple, cells.tolist())) for cells in clusters}
    assert found == reference_components(mask), f"seed {seed}: the clusters differ"
    assert sum(len(cells) for cells in clusters) == mask.sum(), "every cell in one cluster"
    firsts = [np.ravel_multi_index(tuple(cells[0]), mask.shape) for cells in clusters]
    assert firsts == sorted(firsts), "clusters come in the order of their first cell"


def test_a_diagonal_line_is_one_cluster():
    mask = np.eye(5, dtype=bool)
    assert len(frontier_clusters(mask)) == 1


@pytest.mark.parametrize(
    "cells, extent",
    [
        ([(0, 0), (0, 1), (0, 2)], RES * math.hypot(1, 3)),  # 0.158 m: shorter than the robot
        ([(0, 0), (0, 1), (0, 2), (0, 3)], RES * math.hypot(1, 4)),  # 0.206 m
        ([(0, 0), (1, 1), (2, 2)], RES * math.hypot(3, 3)),  # 0.212 m: a diagonal opening
    ],
)
def test_a_clusters_extent_is_the_diagonal_of_its_cells_box(cells, extent):
    assert cluster_extent(np.array(cells), RES) == pytest.approx(extent)


# ---------------------------------------------------------------------------
# View gaps: unknown pockets smaller than the robot
# ---------------------------------------------------------------------------


def test_unknown_pockets_smaller_than_the_robots_footprint_are_view_gaps():
    assert PARAMS.min_unknown_cells(RES) == 13, "ceil(pi 0.1^2 / 0.05^2) = ceil(12.57)"
    log_odds = scene(30, 40)
    log_odds[5, 5] = UNKNOWN  # 1 cell
    log_odds[5:8, 15:19] = UNKNOWN  # 12 cells
    log_odds[20, 5:18] = UNKNOWN  # 13 cells
    known_free, unknown = map_masks(log_odds, log_odds != 0.0)
    pockets = view_gap_pockets(unknown, known_free, 13)
    assert pockets[5, 5] and pockets[5:8, 15:19].all(), "1 and 12 cells are pockets"
    assert not pockets[20, 5:18].any(), "13 cells is a real unknown region"
    assert pockets.sum() == 13


def test_view_gaps_make_no_frontier_and_a_real_region_does():
    log_odds = scene(40, 40)
    log_odds[8, 8] = UNKNOWN
    log_odds[8:11, 20:24] = UNKNOWN
    frontiers = find_frontiers(world(log_odds), centre(30, 20), PARAMS)
    assert frontiers == [], "view gaps are not frontiers"
    log_odds[30, 5:18] = UNKNOWN  # 13 cells
    frontiers = find_frontiers(world(log_odds), centre(20, 20), PARAMS)
    assert len(frontiers) == 1, "a 13-cell unknown region is worth a visit"


def test_a_view_gap_across_a_corridor_does_not_cut_off_the_frontier_beyond():
    # A corridor 8 cells (0.4 m) wide along x between occupied walls, open into an unknown
    # region at its far end; a single unknown row crosses it half-way.
    log_odds = scene(40, 80, OCCUPIED)
    log_odds[16:24, 2:60] = FREE
    log_odds[16:24, 60:78] = UNKNOWN
    log_odds[16:24, 30] = UNKNOWN  # 8 cells: a view gap
    frontiers = find_frontiers(world(log_odds), centre(19, 10), PARAMS)
    assert len(frontiers) == 1, "the corridor's far end is reachable across the view gap"
    assert frontiers[0].target[1] == 59


# ---------------------------------------------------------------------------
# The robot-width rule and reachability
# ---------------------------------------------------------------------------


def room_behind_a_gap(gap_cells):
    """A wall at column 40 with a gap of ``gap_cells`` rows; beyond it a room seen up to column
    59, unknown from column 60 on: its frontier is the line at column 59."""
    log_odds = scene(60, 80)
    log_odds[:, 40] = OCCUPIED
    first = 30 - gap_cells // 2
    log_odds[first : first + gap_cells, 40] = FREE
    log_odds[:, 60:] = UNKNOWN
    return log_odds


@pytest.mark.parametrize("gap_cells", [3, 6])
def test_a_frontier_behind_a_mapped_gap_of_six_cells_or_fewer_is_not_reachable(gap_cells):
    """A mapped gap passes when some cell centre in it lies more than r + res/2 = 0.125 m from
    both jambs: at 5 cm, 7 free cells. Six (0.30 m) leave every centre within 0.125 m of a jamb,
    as on the navigator's own grid at its smallest inflation."""
    frontiers = find_frontiers(world(room_behind_a_gap(gap_cells)), centre(30, 10), PARAMS)
    assert frontiers == [], f"a {gap_cells}-cell gap: nothing beyond it is reachable"


@pytest.mark.parametrize("gap_cells", [7, 8])
def test_a_frontier_behind_a_mapped_gap_of_seven_cells_or_more_is_reachable(gap_cells):
    frontiers = find_frontiers(world(room_behind_a_gap(gap_cells)), centre(30, 10), PARAMS)
    assert len(frontiers) == 1, f"a {gap_cells}-cell gap ({0.05 * gap_cells:.2f} m) is passable"
    (frontier,) = frontiers
    assert frontier.target[1] == 59 and frontier.distance > 2.0


@pytest.mark.parametrize("gap_cells, reached", [(4, 0), (5, 1), (6, 1)])
def test_at_the_robots_radius_a_mapped_gap_of_five_cells_is_reachable(gap_cells, reached):
    """Without the half-cell allowance a centre must lie more than r = 0.1 m from both jambs: at
    5 cm, 5 free cells. Four (0.20 m, the robot's own width) still do not pass."""
    world_map = world(room_behind_a_gap(gap_cells))
    frontiers = find_frontiers(world_map, centre(30, 10), PARAMS, inflation=PARAMS.robot_radius)
    assert len(frontiers) == reached


def test_the_escape_bubble_is_the_searchs_own_inflation():
    """In a 2-cell gap the robot's cell is blocked at either inflation. The cells within 0.125 m
    of it reach past the wall's band at 0.1 m, so that larger bubble would open a gap narrower than
    the robot; those within 0.1 m do not."""
    world_map, between = world(room_behind_a_gap(2)), centre(30, 40)
    assert world_map.grid(0.1).blocked[30, 40], "the scene's premise"
    assert not find_frontiers(world_map, between, PARAMS, inflation=0.1)


# ---------------------------------------------------------------------------
# The unknown region a frontier opens onto
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("min_cells, large", [(599, True), (600, True), (601, False)])
def test_opens_onto_compares_the_size_of_the_region_beside_the_cluster(min_cells, large):
    log_odds = scene(60, 80)
    log_odds[:, 70:] = UNKNOWN  # 60 x 10 = 600 cells
    _, unknown = map_masks(log_odds, log_odds != UNKNOWN)
    cluster = np.array([[r, 69] for r in range(20, 30)])
    assert opens_onto(unknown, cluster, min_cells) is large


def test_opens_onto_takes_the_largest_region_not_their_sum():
    """A cluster between two separate unknown regions of 100 and 150 cells: neither holds 200."""
    log_odds = scene(60, 80)
    log_odds[20:30, 10:20] = UNKNOWN
    log_odds[20:30, 21:36] = UNKNOWN
    _, unknown = map_masks(log_odds, log_odds != UNKNOWN)
    cluster = np.array([[r, 20] for r in range(20, 30)])
    assert opens_onto(unknown, cluster, 150) and not opens_onto(unknown, cluster, 151)


def test_opens_onto_reads_no_cell_past_the_grids_edge():
    unknown = np.zeros((4, 4), dtype=bool)
    unknown[3, 3] = True
    assert not opens_onto(unknown, np.array([[0, 0]]), 1), "row -1 is no neighbour"


def test_observed_cells_at_log_odds_zero_are_never_crossed():
    """The only way to the far frontier crosses a band of observed cells whose evidence cancelled
    (log-odds 0): neither free nor occupied, so no inflation blocks them, yet they are not seen
    free and may not be crossed."""
    log_odds = scene(40, 80)
    observed = np.ones(log_odds.shape, dtype=bool)
    log_odds[:, 30:40] = 0.0  # the band, observed
    observed[:, 60:] = False
    log_odds[:, 60:] = 0.0
    world_map = MaskMap(log_odds, observed)
    assert not world_map.grid(0.125).blocked[20, 35], "the band is not inflated"
    assert find_frontiers(world_map, centre(20, 10), PARAMS) == []


def test_an_excluded_mask_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="excluded"):
        find_frontiers(
            world(room_behind_a_gap(8)), centre(30, 10), PARAMS, excluded=np.zeros(80, dtype=bool)
        )


def test_a_box_missing_one_surface_cell_gives_no_reachable_frontier():
    log_odds = scene(40, 40)
    log_odds[12:22, 12:22] = OCCUPIED
    log_odds[13:21, 13:21] = UNKNOWN  # an unseen inside: 64 cells
    log_odds[12, 16] = UNKNOWN  # one surface cell the scans missed
    assert find_frontiers(world(log_odds), centre(30, 30), PARAMS) == []


def test_a_frontier_reachable_only_through_unknown_space_is_not_reachable():
    # Unknown columns 30 to 39 split the room; the far side is seen free, with its own frontier.
    log_odds = scene(40, 80)
    log_odds[:, 30:40] = UNKNOWN
    frontiers = find_frontiers(world(log_odds), centre(20, 10), PARAMS)
    assert len(frontiers) == 1, "the far side's frontier is reached only through unknown space"
    assert (frontiers[0].cells[:, 1] < 30).all(), "the one found is the near side's"


def test_a_robot_in_the_inflation_band_still_reaches_the_frontiers_beyond():
    """An estimate 0.09 m from a wall (SLAM's error puts it there): its cell and the next are
    in the band, so without the navigator's escape bubble nothing would be reachable."""
    log_odds = scene(40, 80)
    log_odds[:, 20] = OCCUPIED  # x 1.00 to 1.05
    log_odds[:, 60:] = UNKNOWN
    position = np.array([1.05 + 0.09, 1.0])
    frontiers = find_frontiers(world(log_odds), position, PARAMS)
    assert len(frontiers) == 1, "the escape bubble lets the robot leave the band"


def test_excluded_cells_are_not_targets():
    log_odds = room_behind_a_gap(8)
    excluded = np.zeros(log_odds.shape, dtype=bool)
    excluded[:, 59] = True
    assert find_frontiers(world(log_odds), centre(30, 10), PARAMS, excluded=excluded) == []


# ---------------------------------------------------------------------------
# Gain, target, distance and score
# ---------------------------------------------------------------------------


def test_the_gain_is_the_unknown_area_around_the_target():
    log_odds = scene(60, 80)
    log_odds[:, 60:] = UNKNOWN
    (frontier,) = find_frontiers(world(log_odds), centre(30, 10), PARAMS)
    i, j = frontier.target
    lower = np.array([j * RES, i * RES])
    expected = sum(
        RES**2
        for k, m in zip(*np.nonzero(log_odds == UNKNOWN), strict=True)
        if distance_to_square(centre(k, m), lower, RES) <= PARAMS.gain_radius + 1e-9
    )
    assert frontier.gain == pytest.approx(expected), "unknown cells within gain_radius, in m^2"
    log_odds[30, 50] = UNKNOWN  # a view gap beside the target: no gain
    (gapped,) = find_frontiers(world(log_odds), centre(30, 10), PARAMS)
    assert gapped.target == frontier.target and gapped.gain == pytest.approx(expected), (
        "a view gap is not unknown area worth a visit"
    )


def test_the_target_is_the_reached_cell_nearest_the_clusters_centroid():
    # A 10 x 10 unknown square in a seen room: its frontier is a ring whose centroid is the
    # square's centre, which is unknown. The four sides' middle cells tie; the first in row
    # order wins.
    log_odds = scene(40, 40)
    log_odds[15:25, 15:25] = UNKNOWN
    (frontier,) = find_frontiers(world(log_odds), centre(35, 35), PARAMS)
    centroid = frontier.cells.mean(axis=0)
    gaps = np.hypot(*(frontier.cells - centroid).T)
    assert tuple(frontier.target) in set(map(tuple, frontier.cells.tolist()))
    assert np.hypot(*(np.array(frontier.target) - centroid)) == pytest.approx(gaps.min())
    assert frontier.target == (14, 19), "of the tied cells, the first in row order"
    np.testing.assert_allclose(frontier.point, centre(14, 19))
    # With three of the tied cells excluded, the first in row order, (19, 25) on the right side,
    # is not the first the cluster's search meets from its top-left cell: (20, 14) on the left.
    excluded = np.zeros(log_odds.shape, dtype=bool)
    excluded[[14, 14, 19], [19, 20, 14]] = True
    (frontier,) = find_frontiers(world(log_odds), centre(35, 35), PARAMS, excluded=excluded)
    assert frontier.target == (19, 25), "ties go by row order, not by the order cells were found"


def test_the_distance_is_the_rings_to_the_target():
    log_odds = scene(40, 80)
    log_odds[:, 60:] = UNKNOWN
    (frontier,) = find_frontiers(world(log_odds), centre(19, 10), PARAMS)
    i, j = frontier.target
    assert frontier.distance == pytest.approx(RES * (abs(i - 19) + abs(j - 10)))


def two_frontiers():
    """A near frontier with little unknown behind it (a 4 x 4 unknown patch in the room) and a
    far one with much (the room's unseen far end)."""
    log_odds = scene(60, 100)
    log_odds[:, 80:] = UNKNOWN
    log_odds[28:32, 28:32] = UNKNOWN  # 16 cells: more than a view gap
    return log_odds


def test_the_score_trades_the_gain_against_the_distance():
    position = centre(30, 20)
    frontiers = find_frontiers(world(two_frontiers()), position, PARAMS)
    assert len(frontiers) == 2
    for frontier in frontiers:
        expected = frontier.gain * math.exp(-PARAMS.distance_weight * frontier.distance)
        assert frontier.score == pytest.approx(expected)
    near, far = sorted(frontiers, key=lambda f: f.distance)
    assert frontiers[0] is far, "at 0.5 /m the far end's unknown area outweighs its distance"
    greedy = find_frontiers(world(two_frontiers()), position, FrontierParams(distance_weight=100.0))
    assert greedy[0].target == near.target, "a heavy distance weight picks the nearest"


def test_equal_frontiers_are_ordered_by_distance_then_cell():
    # Unknown strips at both ends of a seen room, the robot half-way: the same gain and the
    # same distance.
    log_odds = scene(40, 81)
    log_odds[:, :10] = UNKNOWN
    log_odds[:, 71:] = UNKNOWN
    first, second = find_frontiers(world(log_odds), centre(20, 40), PARAMS)
    assert first.distance == second.distance and first.score == second.score, "a true tie"
    assert first.target[1] < second.target[1], "the tie goes to the first cell in row order"


def test_an_opening_shorter_than_the_robot_is_dropped_by_its_extent():
    # A 64-cell unknown region whose only border with seen free space is ``width`` cells long;
    # every other border cell is observed at log-odds 0, so no inflation decides the case.
    def frontiers(width):
        log_odds = scene(40, 40)
        observed = np.ones(log_odds.shape, dtype=bool)
        log_odds[10:20, 10:20] = 0.0  # the border observed at 0, the inside unknown
        observed[11:19, 11:19] = False
        observed[10, 11 : 11 + width] = False  # the opening, unknown
        return find_frontiers(MaskMap(log_odds, observed), centre(30, 15), PARAMS)

    assert frontiers(3) == [], "three cells in a line: 0.158 m, shorter than 0.2 m"
    assert len(frontiers(4)) == 1, "four cells: 0.206 m"


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"robot_radius": 0.0}, "robot_radius"),
        ({"gain_radius": -1.0}, "gain_radius"),
        ({"distance_weight": -0.1}, "distance_weight"),
        ({"distance_weight": math.inf}, "distance_weight"),
    ],
)
def test_frontier_params_refuse_values_out_of_range(kwargs, name):
    with pytest.raises(ValueError, match=name):
        FrontierParams(**kwargs)


def test_a_robot_outside_the_window_finds_nothing():
    """A robot small enough that the window's edge does not wall it in would reach the frontier
    from the edge cell nearest to it; outside the window it finds none."""
    log_odds = scene(20, 20)
    log_odds[:, 15:] = UNKNOWN
    small = FrontierParams(robot_radius=0.01)
    assert len(find_frontiers(world(log_odds), centre(10, 0), small)) == 1
    assert find_frontiers(world(log_odds), np.array([-0.3, 0.5]), small) == []
