"""rl_navigation.planning.grid: the configuration-space grid, its two inflations and reachability."""

import numpy as np
import pytest

from rl_navigation.planning.grid import (
    PlanningGrid,
    base_inflation,
    block_any,
    block_view,
    cell_distances,
    escape_bubble,
    from_arena,
    from_occupied,
    from_subcells,
    inflation_offsets,
    reachable,
    subcell_gaps,
    subcell_reach,
)
from rl_navigation.planning.navigator import NavigatorParams
from rl_navigation.sim import Arena, LayoutParams, generate_layout, occupancy_grid, path_exists
from tests.planning_oracles import bellman_ford, distance_to_square


def offsets_set(resolution, inflation):
    return {tuple(int(v) for v in row) for row in inflation_offsets(resolution, inflation)}


@pytest.mark.parametrize(
    "inflation, count",
    [
        (0.0, 1),  # only the cell itself
        (0.5, 5),  # the four edge neighbours touch at 0.5; the diagonal corner is 0.707 away
        (0.75, 9),  # the diagonals' corners are at hypot(0.5, 0.5) = 0.707
        (1.5, 13),  # (2, 0) at 1.5; (2, 1) at hypot(1.5, 0.5) = 1.58 is out
    ],
)
def test_inflation_offsets_on_unit_cells_are_worked_out_by_hand(inflation, count):
    offsets = offsets_set(1.0, inflation)
    assert len(offsets) == count, f"I={inflation}: expected {count} offsets, got {sorted(offsets)}"
    assert (0, 0) in offsets


def test_inflation_offsets_measure_to_the_occupied_square_not_its_centre():
    """The review's diagonal case: at 5 cm cells and I = 0.18 m, offset (3, 3) has the occupied
    square's corner at 0.05 hypot(2.5, 2.5) = 0.177 m, inside I, while its centre is 0.212 m away,
    beyond even I + res/2 = 0.205 m; a centre-distance rule would leave the cell free."""
    offsets = offsets_set(0.05, 0.18)
    assert (3, 3) in offsets and (-3, 3) in offsets, "the diagonal at 0.177 m must be blocked"
    assert (4, 1) in offsets, "(4, 1) is 0.05 hypot(3.5, 0.5) = 0.177 m away: inside I"
    assert (4, 2) not in offsets, "(4, 2) is 0.05 hypot(3.5, 1.5) = 0.190 m away, beyond I"


@pytest.mark.parametrize("seed", range(6))
def test_from_occupied_blocks_exactly_the_cells_within_inflation_of_an_occupied_square(seed):
    rng = np.random.default_rng(seed)
    occupied = rng.random((9, 11)) < 0.08
    resolution, inflation = 0.05, float(rng.uniform(0.0, 0.2))
    grid = from_occupied(occupied, resolution, inflation, origin=(1.0, -2.0))
    rows, cols = occupied.shape
    for i in range(rows):
        for j in range(cols):
            centre = np.array([1.0 + (j + 0.5) * resolution, -2.0 + (i + 0.5) * resolution])
            near_obstacle = any(
                distance_to_square(
                    centre, (1.0 + m * resolution, -2.0 + k * resolution), resolution
                )
                <= inflation + 1e-9
                for k, m in zip(*np.nonzero(occupied), strict=True)
            )
            edge = min(
                centre[0] - 1.0,
                1.0 + cols * resolution - centre[0],
                centre[1] + 2.0,
                -2.0 + rows * resolution - centre[1],
            )
            expected = near_obstacle or edge <= inflation + 1e-9
            assert grid.blocked[i, j] == expected, (
                f"cell {(i, j)} at I={inflation:.3f}: blocked should be {expected} "
                f"(near an occupied square: {near_obstacle}, {edge:.3f} m from the edge)"
            )


def test_from_occupied_edge_band_matches_occupancy_grid_walls():
    """With nothing occupied, the blocked band is the walls, exactly as the true map inflates them."""
    arena = Arena(2.0, 1.5)
    for inflation in (0.0, 0.1, 0.175, 0.3):
        expected = occupancy_grid(arena, 0.05, inflate=inflation)
        got = from_occupied(np.zeros(expected.shape, dtype=bool), 0.05, inflation).blocked
        np.testing.assert_array_equal(got, expected, err_msg=f"wall band differs at I={inflation}")


def test_from_arena_is_the_simulators_inflated_grid():
    arena = Arena(
        3.0, 2.0, circle_centers=[[1.0, 1.0]], circle_radii=[0.3], boxes=[[2.0, 0.5, 2.4, 1.2]]
    )
    grid = from_arena(arena, 0.05, 0.175)
    np.testing.assert_array_equal(grid.blocked, occupancy_grid(arena, 0.05, inflate=0.175))
    assert grid.resolution == 0.05 and grid.origin == (0.0, 0.0) and grid.shape == (40, 60)


def test_a_larger_inflation_blocks_a_superset():
    rng = np.random.default_rng(3)
    occupied = rng.random((20, 20)) < 0.05
    small = from_occupied(occupied, 0.05, 0.1).blocked
    large = from_occupied(occupied, 0.05, 0.2).blocked
    assert (large | small == large).all() and large.sum() > small.sum()


def test_the_grid_is_read_only_and_a_copy():
    mask = np.zeros((3, 4), dtype=bool)
    grid = PlanningGrid(mask, 0.5)
    mask[0, 0] = True
    assert not grid.blocked[0, 0], "the grid must hold its own copy"
    with pytest.raises(ValueError):
        grid.blocked[0, 0] = True


def test_cell_of_and_centres_follow_occupancy_grid_convention():
    grid = PlanningGrid(np.zeros((4, 6), dtype=bool), 0.5, origin=(1.0, 2.0))
    assert grid.cell_of([1.0, 2.0]) == (0, 0)
    assert grid.cell_of([3.9, 3.6]) == (3, 5), "x picks the column, y the row"
    assert grid.cell_of([4.0, 4.0]) == (3, 5), "the far edge belongs to the last cell"
    np.testing.assert_allclose(grid.centres([(0, 0), (3, 5)]), [[1.25, 2.25], [3.75, 3.75]])
    for outside in ([0.99, 2.5], [2.0, 4.01], [np.nan, 2.5]):
        with pytest.raises(ValueError, match="outside"):
            grid.cell_of(outside)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"blocked": np.zeros(4, dtype=bool), "resolution": 1.0},
        {"blocked": np.zeros((0, 3), dtype=bool), "resolution": 1.0},
        {"blocked": np.zeros((2, 2), dtype=bool), "resolution": 0.0},
        {"blocked": np.zeros((2, 2), dtype=bool), "resolution": 1.0, "origin": (0.0, np.inf)},
    ],
)
def test_planning_grid_refuses_bad_arguments(kwargs):
    with pytest.raises(ValueError, match="PlanningGrid"):
        PlanningGrid(**kwargs)


def test_inflation_must_be_finite_and_not_negative():
    for bad in (-0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="inflation"):
            inflation_offsets(0.05, bad)
        with pytest.raises(ValueError, match="inflation"):
            from_arena(Arena(1.0, 1.0), 0.05, bad)


def test_reachable_lets_the_robot_leave_a_blocked_start_and_refuses_a_blocked_goal():
    blocked = np.zeros((3, 3), dtype=bool)
    blocked[1, 1] = True
    grid = PlanningGrid(blocked, 1.0)
    assert reachable(grid, (1, 1), (0, 0)), "the robot stands on its own cell and may leave it"
    assert not reachable(grid, (0, 0), (1, 1)), "a blocked goal cannot be reached"
    assert reachable(grid, (0, 0), (0, 0))


def test_reachable_is_false_through_a_wall():
    blocked = np.zeros((5, 5), dtype=bool)
    blocked[:, 2] = True
    assert not reachable(PlanningGrid(blocked, 1.0), (2, 0), (2, 4))
    blocked[4, 2] = False
    assert reachable(PlanningGrid(blocked, 1.0), (2, 0), (2, 4))


@pytest.mark.parametrize("seed", range(40))
def test_reachable_agrees_with_eight_connected_search_without_corner_cutting(seed):
    """A diagonal move needs both orthogonal neighbours free, so it is two 4-connected moves:
    4-connected reachability equals the 8-connected planner's."""
    rng = np.random.default_rng(100 + seed)
    blocked = rng.random((8, 9)) < rng.uniform(0.1, 0.5)
    start, goal = tuple(rng.integers(0, 8, 2)), (int(rng.integers(0, 8)), int(rng.integers(0, 9)))
    start = (int(start[0]), int(start[1]))
    grid = PlanningGrid(blocked, 1.0)
    expected = bool(np.isfinite(bellman_ford(blocked, start, 1.0)[goal]))
    assert reachable(grid, start, goal) == expected, f"seed {seed}: {start} -> {goal}"


@pytest.mark.parametrize("seed", range(1, 11))
def test_reachable_on_the_inflated_true_map_agrees_with_path_exists(seed):
    params = LayoutParams()
    layout = generate_layout(np.random.default_rng(seed), params)
    resolution = params.grid_resolution
    grid = from_arena(layout.arena, resolution, params.robot_radius + resolution / 2.0)
    for goal in (layout.goal, np.array([0.3, 0.3]), np.array([4.7, 2.5])):
        expected = path_exists(
            layout.arena, layout.start[:2], goal, params.robot_radius, resolution
        )
        got = reachable(grid, grid.cell_of(layout.start[:2]), grid.cell_of(goal))
        assert got == expected, f"layout seed {seed}, goal {goal}: path_exists says {expected}"


def test_reachable_and_from_occupied_refuse_bad_input():
    grid = PlanningGrid(np.zeros((3, 3), dtype=bool), 1.0)
    with pytest.raises(ValueError, match="start cell"):
        reachable(grid, (3, 0), (0, 0))
    with pytest.raises(ValueError, match="goal cell"):
        reachable(grid, (0, 0), (0, -1))
    with pytest.raises(ValueError, match="from_occupied"):
        from_occupied(np.zeros(5, dtype=bool), 1.0, 0.1)
    with pytest.raises(ValueError, match="resolution"):
        inflation_offsets(0.0, 0.1)


def test_the_grids_keep_the_occupied_cells_apart_from_the_inflation():
    arena = Arena(2.0, 2.0, circle_centers=[[1.0, 1.0]], circle_radii=[0.3])
    grid = from_arena(arena, 0.05, 0.175)
    assert grid.occupied is not None
    np.testing.assert_array_equal(grid.occupied, occupancy_grid(arena, 0.05))
    assert (grid.blocked | grid.occupied == grid.blocked).all(), "occupied cells are blocked"
    assert grid.blocked.sum() > grid.occupied.sum()
    mask = np.zeros((8, 8), dtype=bool)
    mask[4, 4] = True
    built = from_occupied(mask, 0.05, 0.1)
    assert built.occupied is not None
    np.testing.assert_array_equal(built.occupied, mask)
    assert not built.occupied.flags.writeable and not built.blocked.flags.writeable
    mask[0, 0] = True
    assert not built.occupied[0, 0], "the grid must hold its own copy of the occupied cells"
    assert PlanningGrid(np.zeros((2, 2), dtype=bool), 1.0).occupied is None


def test_an_occupied_mask_must_match_the_grid_and_be_blocked():
    with pytest.raises(ValueError, match="occupied"):
        PlanningGrid(np.zeros((2, 2), dtype=bool), 1.0, occupied=np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="occupied"):
        PlanningGrid(np.zeros((2, 2), dtype=bool), 1.0, occupied=np.eye(2, dtype=bool))


def test_cells_of_agrees_with_cell_of_and_flags_points_outside():
    grid = PlanningGrid(np.zeros((4, 6), dtype=bool), 0.5, origin=(1.0, 2.0))
    points = np.array([[1.0, 2.0], [3.9, 3.6], [4.0, 4.0], [0.99, 2.5], [2.0, 4.01], [np.nan, 2.5]])
    cells, inside = grid.cells_of(points)
    assert inside.tolist() == [True, True, True, False, False, False]
    for point, cell, ok in zip(points, cells, inside, strict=True):
        if ok:
            assert tuple(cell) == grid.cell_of(point)


def test_cell_distances_are_from_each_cell_centre_to_the_point():
    grid = PlanningGrid(np.zeros((2, 3), dtype=bool), 0.5, origin=(1.0, 2.0))
    distances = cell_distances(grid, np.array([1.25, 2.25]))
    assert distances.shape == (2, 3)
    assert distances[0, 0] == pytest.approx(0.0), "the centre of cell (0, 0) is (1.25, 2.25)"
    assert distances[1, 2] == pytest.approx(np.hypot(1.0, 0.5)), "(2.25, 2.75) is (1.0, 0.5) away"


def test_the_escape_bubble_frees_inflation_cells_near_the_robot_and_never_an_obstacle():
    occupied = np.zeros((20, 20), dtype=bool)
    occupied[:, 5] = True  # a wall at x 0.25 to 0.30
    grid = from_occupied(occupied, 0.05, 0.125)
    position = np.array([0.39, 0.5])  # 0.09 m from the wall: its cell (10, 7) is in the band
    assert grid.blocked[10, 7] and grid.blocked[10, 6]
    freed = escape_bubble(grid, position, 0.125)
    assert not freed.blocked[10, 7] and not freed.blocked[10, 6], (
        "cells blocked only by inflation within the inflation of the robot are freed"
    )
    assert freed.blocked[10, 5], "a wall cell is never freed"
    assert freed.blocked[10, 0] and freed.blocked[2, 7], "cells beyond the bubble stay blocked"
    unknown_obstacles = PlanningGrid(grid.blocked, 0.05)
    assert escape_bubble(unknown_obstacles, position, 0.125) is unknown_obstacles, (
        "a grid that does not know its obstacles is returned unchanged"
    )


def test_the_base_inflation_is_the_ladders_smallest():
    params = NavigatorParams(robot_radius=0.1, margin=0.05)
    assert base_inflation(0.1, 0.05) == params.inflations(0.05)[-1] == pytest.approx(0.125)


# ---------------------------------------------------------------------------
# A grid k times finer than the planner's cell: the block view and the sub-cell inflation
# ---------------------------------------------------------------------------

#: The margin ladder's inflations at 5 cm, and the radius alone (the last resort).
LADDER = (0.175, 0.15, 0.125, 0.1)


def brute_force_subcell_blocked(obstacles, k, resolution, inflation, origin):
    """Per planning cell: its centre within ``inflation`` of an obstacle child's square or of
    the grid's edge, or an obstacle child in it."""
    child = resolution / k
    rows, cols = obstacles.shape[0] // k, obstacles.shape[1] // k
    squares = [
        (origin[0] + m * child, origin[1] + n * child)
        for n, m in zip(*np.nonzero(obstacles), strict=True)
    ]
    blocked = np.zeros((rows, cols), dtype=bool)
    for i in range(rows):
        for j in range(cols):
            centre = np.array(
                [origin[0] + (j + 0.5) * resolution, origin[1] + (i + 0.5) * resolution]
            )
            near = any(distance_to_square(centre, lo, child) <= inflation + 1e-9 for lo in squares)
            edge = min(
                centre[0] - origin[0],
                origin[0] + cols * resolution - centre[0],
                centre[1] - origin[1],
                origin[1] + rows * resolution - centre[1],
            )
            inside = obstacles[i * k : (i + 1) * k, j * k : (j + 1) * k].any()
            blocked[i, j] = near or edge <= inflation + 1e-9 or inside
    return blocked


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("seed", range(4))
def test_the_subcell_inflation_blocks_the_centres_within_reach_of_an_obstacle_childs_square(
    k, seed
):
    """Test 7: against the distance from each planning cell's centre to every obstacle child's
    square, the edges and the children inside the cell."""
    rng = np.random.default_rng(seed)
    obstacles = rng.random((8 * k, 10 * k)) < 0.03
    inflation = float(rng.uniform(0.0, 0.2))
    grid = from_subcells(obstacles, k, 0.05, inflation, origin=(1.0, -2.0))
    expected = brute_force_subcell_blocked(obstacles, k, 0.05, inflation, (1.0, -2.0))
    np.testing.assert_array_equal(grid.blocked, expected)
    np.testing.assert_array_equal(grid.occupied, block_any(obstacles, k))
    assert grid.resolution == 0.05 and grid.origin == (1.0, -2.0)


@pytest.mark.parametrize("inflation", (*LADDER, 0.0))
@pytest.mark.parametrize("seed", range(4))
def test_one_child_per_cell_is_todays_inflation(seed, inflation):
    """Test 6: with ``k = 1`` the sub-cell inflation is ``from_occupied``'s, cell for cell."""
    rng = np.random.default_rng(seed)
    occupied = rng.random((40, 50)) < [0.01, 0.05, 0.15, 0.3][seed]
    subcells = from_subcells(occupied, 1, 0.05, inflation, origin=(-1.0, -1.0))
    today = from_occupied(occupied, 0.05, inflation, origin=(-1.0, -1.0))
    np.testing.assert_array_equal(subcells.blocked, today.blocked)
    np.testing.assert_array_equal(subcells.occupied, today.occupied)


@pytest.mark.parametrize("inflation", LADDER)
@pytest.mark.parametrize("phase", [0, 1])
def test_a_wall_is_inflated_from_its_face_at_either_phase_of_the_children(phase, inflation):
    """Test 8: a wall filling the 2.5 cm columns from ``20 + phase`` on. A planning cell is blocked
    exactly when its centre is within ``inflation`` of the face, never where 5 cm squares would
    not block it."""
    obstacles = np.zeros((40, 40), dtype=bool)
    obstacles[:, 20 + phase :] = True
    grid = from_subcells(obstacles, 2, 0.05, inflation)
    face = (20 + phase) * 0.025
    centres = (np.arange(20) + 0.5) * 0.05
    row = grid.blocked[10]  # away from the top and bottom edges' band
    edge = centres <= inflation + 1e-9  # the left edge
    np.testing.assert_array_equal(row, (face - centres <= inflation + 1e-9) | edge)
    coarse = from_occupied(block_any(obstacles, 2), 0.05, inflation).blocked[10]
    assert not (row & ~coarse).any(), "never more than 5 cm squares block"


@pytest.mark.parametrize("inflation", [0.175, 0.125])
def test_a_face_in_a_cells_far_child_frees_a_cell_5cm_squares_block(inflation):
    """Test 8: the wall from 2.5 cm column 21, its face 0.525 m in, 5 cm squares put at 0.5 m.
    The centre ``inflation`` from 0.5 m is ``inflation + 0.025`` m from the true face: free."""
    obstacles = np.zeros((40, 40), dtype=bool)
    obstacles[:, 21:] = True
    row = from_subcells(obstacles, 2, 0.05, inflation).blocked[10]
    coarse = from_occupied(block_any(obstacles, 2), 0.05, inflation).blocked[10]
    centre = round((0.5 - inflation) / 0.05 - 0.5)  # the cell whose centre is I from 0.5 m
    assert coarse[centre] and not row[centre]
    np.testing.assert_array_equal(coarse & ~row, np.arange(20) == centre)


def test_gaps_too_short_for_the_inflation_are_refused():
    """Gaps searched 3 children out cannot place an obstacle 0.175 m away: refused, not an
    under-inflated grid; at their own reach they give the grid computed from scratch."""
    obstacles = np.zeros((40, 40), dtype=bool)
    obstacles[20, 20] = True
    short = (3, subcell_gaps(obstacles, 2, 3))
    with pytest.raises(ValueError, match="reach"):
        from_subcells(obstacles, 2, 0.05, 0.175, gaps=short)
    reach = subcell_reach(0.025, 0.175)
    shared = from_subcells(obstacles, 2, 0.05, 0.1, gaps=(reach, subcell_gaps(obstacles, 2, reach)))
    np.testing.assert_array_equal(shared.blocked, from_subcells(obstacles, 2, 0.05, 0.1).blocked)
    with pytest.raises(ValueError, match="shape"):
        from_subcells(obstacles, 2, 0.05, 0.1, gaps=(reach, np.zeros((3, 3))))


@pytest.mark.parametrize("phase", [0, 1])
@pytest.mark.parametrize("inflation", LADDER)
def test_a_gap_narrower_than_the_robot_stays_closed_at_every_phase(phase, inflation):
    """Test 9: ``E-edge``'s 0.15 m gap. Every centre in it is within 0.075 + 0.025 m of a face,
    within even the radius alone."""
    obstacles = np.ones((40, 40), dtype=bool)
    left = 14 + phase
    obstacles[:, left : left + 6] = False  # 6 children: 0.15 m
    grid = from_subcells(obstacles, 2, 0.05, inflation)
    assert grid.blocked[10].all()


def test_a_neck_the_5cm_squares_close_is_open_at_the_phase_where_its_faces_are_near_children():
    """Test 9: walls whose faces are 0.3 m apart, at 0.025 m and 0.325 m: the 5 cm centres at
    0.175 m are 0.15 m from both faces, beyond the base inflation 0.125 m, but 5 cm squares put
    the faces at 0.05 m and 0.3 m, closing the neck."""
    obstacles = np.zeros((40, 20), dtype=bool)
    obstacles[:, :1] = True  # the left wall's face at 0.025 m
    obstacles[:, 13:] = True  # the right wall's face at 0.325 m
    sub = from_subcells(obstacles, 2, 0.05, 0.125).blocked[10]
    coarse = from_occupied(block_any(obstacles, 2), 0.05, 0.125).blocked[10]
    assert not sub[3], "the centre at 0.175 m is free"
    assert coarse.all(), "5 cm squares close it"


@pytest.mark.parametrize("phase", [0, 1, 2, 3])
@pytest.mark.parametrize("thickness", [2, 4])
@pytest.mark.parametrize("inflation", (*LADDER, 0.0))
def test_a_thin_wall_stays_blocked_through_its_thickness_at_every_phase(
    phase, thickness, inflation
):
    """Test 10: a 5 cm and a 10 cm wall (2 and 4 children) at every 2.5 cm phase: every planning
    cell whose centre lies in the wall, and every cell holding a child of it, is blocked."""
    obstacles = np.zeros((40, 24), dtype=bool)
    start = 10 + phase
    obstacles[:, start : start + thickness] = True
    grid = from_subcells(obstacles, 2, 0.05, inflation)
    centres = (np.arange(12) + 0.5) * 0.05
    inside = (centres >= start * 0.025) & (centres <= (start + thickness) * 0.025)
    assert grid.blocked[10][inside].all()
    assert grid.blocked[10][block_any(obstacles, 2)[10]].all()


def test_a_cell_holding_an_obstacle_child_is_blocked_whatever_the_inflation():
    """With ``k = 3`` a cell's centre is in its middle child, 0.707 children from a corner
    child's square: at no inflation the corner child alone still blocks its cell (every
    ``occupied`` cell of a ``PlanningGrid`` is blocked)."""
    obstacles = np.zeros((30, 30), dtype=bool)
    obstacles[15, 15] = True  # the lower-left child of planning cell (5, 5)
    grid = from_subcells(obstacles, 3, 0.05, 0.0)
    assert grid.blocked[5, 5] and grid.occupied[5, 5]
    assert grid.blocked.sum() == 1, "nothing else: every centre is half a cell from the edges"


def test_the_block_view_follows_its_rules():
    """Test 11: observed if any child is; the largest log-odds of the observed children (occupied
    if any observed child is, free only if every observed one is); 0 where none is observed."""
    log_odds = np.array(
        [
            [-1.0, -2.0, 3.0, 9.0],
            [-1.0, -1.0, -2.0, 0.0],
            [5.0, -1.0, 0.0, 0.0],
            [-1.0, -1.0, 0.0, 7.0],
        ]
    )
    observed = np.array(
        [
            [True, True, True, False],
            [True, True, True, True],
            [False, True, False, False],
            [False, True, False, False],
        ]
    )
    view_log_odds, view_observed = block_view(log_odds, observed, 2)
    np.testing.assert_array_equal(view_observed, [[True, True], [True, False]])
    np.testing.assert_array_equal(view_log_odds, [[-1.0, 3.0], [-1.0, 0.0]])
    assert not view_log_odds.flags.writeable and not view_observed.flags.writeable
    one_logs, one_seen = block_view(log_odds, observed, 1)
    np.testing.assert_array_equal(one_logs, np.where(observed, log_odds, 0.0))
    np.testing.assert_array_equal(one_seen, observed)  # k = 1: each cell its own block


def test_block_any_marks_a_block_with_any_child_set():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, 1] = mask[2, 5] = True
    np.testing.assert_array_equal(block_any(mask, 2), [[True, False, False], [False, False, True]])


@pytest.mark.parametrize("shape", [(5, 4), (4, 5)])
def test_a_grid_that_is_not_whole_blocks_is_refused(shape):
    with pytest.raises(ValueError, match="whole"):
        block_any(np.zeros(shape, dtype=bool), 2)
    with pytest.raises(ValueError, match="whole"):
        block_view(np.zeros(shape), np.zeros(shape, dtype=bool), 2)
    with pytest.raises(ValueError, match="whole"):
        from_subcells(np.zeros(shape, dtype=bool), 2, 0.05, 0.1)
