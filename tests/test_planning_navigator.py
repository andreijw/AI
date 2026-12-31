"""rl_navigation.planning.navigator: plan, follow, replan; the margin ladder, the escape bubble,
the substitute goal, retries after "no_path", and the two maps."""

import math

import numpy as np
import pytest

from rl_navigation.exploration_comparison import rows as exploration_rows
from rl_navigation.exploration_comparison.records import DT as ROWS_DT
from rl_navigation.mapping.grid import HC_SR04_LOG_ODDS, LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.grid import (
    PlanningGrid,
    block_any,
    block_view,
    from_occupied,
    from_subcells,
    reachable,
)
from rl_navigation.planning.navigator import (
    NO_PATH,
    PLANNING_RESOLUTION,
    TUNED_SETTINGS,
    Navigator,
    NavigatorParams,
    OccupancyMap,
    OnlineMap,
    TrueMap,
    planning_resolution_for,
    tuned_params,
)
from rl_navigation.sim import Arena, World, hc_sr04, lidar
from tests.test_frontiers import centre, room_behind_a_gap
from tests.test_frontiers import world as mapped

V_MAX, OMEGA_MAX, DT, RES = 0.5, 2.0, 0.1, 0.05
FOLLOWER = FollowerParams(v_max=V_MAX, omega_max=OMEGA_MAX, dt=DT)
BOX_ARENA = Arena(5.0, 5.0, boxes=[[2.0, 1.0, 3.0, 4.0]])  # a box between start and goal


class FakeMap:
    """A map whose grid (at every inflation) and version the test sets by hand."""

    def __init__(self, blocked, occupied=None):
        self.version = 0
        self.resolution = RES
        self.set(blocked, occupied)

    def set(self, blocked, occupied=None):
        self._grid = PlanningGrid(blocked, RES, occupied=occupied)

    def grid(self, inflation):
        del inflation
        return self._grid


def drive(world, navigator, world_map, steps=400, online=False):
    rng = np.random.default_rng(0)
    for _ in range(steps):
        if online:
            readings, _ = world.read_sensors(rng)
            world_map.update(world.pose, readings)
        command = navigator.command(world.pose, world_map)
        motion = world.step(command.v, command.omega, rng)
        if motion.collided:
            return "collision"
        if world.at_goal:
            return "goal"
    return "timeout"


def test_on_the_true_map_it_drives_around_a_box_to_the_goal():
    world = World(BOX_ARENA, hc_sr04(), [1.0, 2.5, 0.0], [4.0, 2.5], dt=DT)
    navigator = Navigator(world.goal, NavigatorParams(margin=0.08), FOLLOWER)
    assert drive(world, navigator, TrueMap(BOX_ARENA, RES)) == "goal"
    assert navigator.inflation == pytest.approx(0.1 + RES / 2 + 0.08), "the full margin fits"


def test_on_an_online_map_it_finds_the_box_and_drives_around_it():
    world = World(BOX_ARENA, hc_sr04(), [1.0, 2.5, 0.0], [4.0, 2.5], dt=DT)
    occupancy = OccupancyGrid(hc_sr04(), (100, 100), RES, HC_SR04_LOG_ODDS)
    online = OnlineMap(occupancy)
    navigator = Navigator(world.goal, NavigatorParams(), FOLLOWER)
    assert drive(world, navigator, online, online=True) == "goal"
    assert online.version > 0 and navigator.plans > 1, "the box was seen and planned around"


def test_it_plans_once_then_waits_replan_every_steps():
    navigator = Navigator([2.0, 2.0], NavigatorParams(replan_every=4), FOLLOWER)
    world_map = FakeMap(np.zeros((60, 60), dtype=bool))
    for _ in range(4):
        navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.plans == 1
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.plans == 2, "the fifth step is due a new plan"


def test_a_new_map_replans_only_when_the_rest_of_the_path_is_blocked():
    navigator = Navigator([2.5, 0.5], NavigatorParams(replan_every=100), FOLLOWER)
    blocked = np.zeros((60, 60), dtype=bool)
    world_map = FakeMap(blocked)
    navigator.command([0.5, 0.5, 0.0], world_map)
    away = blocked.copy()
    away[50, 50] = True  # far from the straight path along y = 0.5
    world_map.set(away)
    world_map.version = 1
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.plans == 1, "the path is still free: no replan"
    across = away.copy()
    across[5:15, 30] = True  # a wall across y = 0.5 at x = 1.5
    world_map.set(across)
    world_map.version = 2
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.plans == 2, "the path is blocked: one replan"
    assert navigator.status == "following"


def test_after_no_path_it_spins_and_retries_only_on_a_new_map_or_when_due():
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[:, 30] = True  # a wall across the arena
    world_map = FakeMap(blocked)
    navigator = Navigator([2.5, 0.5], NavigatorParams(replan_every=5), FOLLOWER)
    command = navigator.command([0.5, 0.5, math.pi / 2], world_map)
    assert navigator.status == NO_PATH and navigator.plans == 1 and navigator.searches == 0
    assert command == Command(0.0, -OMEGA_MAX), "the goal is to the right: spin clockwise"
    for _ in range(4):
        navigator.command([0.5, 0.5, math.pi / 2], world_map)
    assert navigator.plans == 1, "no retry before replan_every steps on an unchanged map"
    world_map.version = 1
    navigator.command([0.5, 0.5, math.pi / 2], world_map)
    assert navigator.plans == 2, "a new map is retried at once"
    open_wall = blocked.copy()
    open_wall[40:45, 30] = False
    world_map.set(open_wall)
    navigator.command([0.5, 0.5, math.pi / 2], world_map)
    assert navigator.plans == 2, "the version did not change, so the map is not looked at"
    world_map.version = 2
    navigator.command([0.5, 0.5, math.pi / 2], world_map)
    assert navigator.status == "following" and navigator.plans == 3


def test_the_escape_bubble_frees_inflation_but_never_an_obstacle():
    occupied = np.zeros((60, 60), dtype=bool)
    occupied[10, 12] = True  # one obstacle cell 0.1 m right of the robot
    inflation = 0.1 + RES / 2 + 0.08
    grid = from_occupied(occupied, RES, inflation)
    world_map = FakeMap(grid.blocked, grid.occupied)
    navigator = Navigator([2.0, 2.0], NavigatorParams(), FOLLOWER)
    navigator.command([0.525, 0.525, 0.0], world_map)  # the centre of cell (10, 10), in the band
    assert navigator.status == "following", "the robot inside the band may leave it"
    unknown = FakeMap(grid.blocked)  # no occupied mask: nothing can be told apart
    stuck = Navigator([2.0, 2.0], NavigatorParams(), FOLLOWER)
    stuck.command([0.525, 0.525, 0.0], unknown)
    assert stuck.status == NO_PATH


def test_a_blocked_goal_is_replaced_by_a_free_cell_within_tolerance():
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[40:43, 40:43] = True  # the goal (2.075, 2.075) is in the middle cell (41, 41)
    navigator = Navigator([2.075, 2.075], NavigatorParams(), FOLLOWER)
    navigator.command([0.5, 0.5, 0.0], FakeMap(blocked))
    assert navigator.status == "following"
    end = navigator.path[-1]
    assert np.hypot(*(end - [2.075, 2.075])) == pytest.approx(2 * RES), (
        "the nearest free centres are two cells straight from the goal's (0.1 m; a diagonal is 0.14)"
    )
    blocked[36:47, 36:47] = True  # nothing free within 0.15 m
    far = Navigator([2.075, 2.075], NavigatorParams(), FOLLOWER)
    far.command([0.5, 0.5, 0.0], FakeMap(blocked))
    assert far.status == NO_PATH


def test_the_margin_steps_down_through_a_narrow_gap():
    # Two boxes leave a 0.4 m gap: with r + res/2 + 0.08 = 0.205 m on each side it is shut
    # (0.41 > 0.4); at r + res/2 + 0.04 = 0.165 m it is open.
    arena = Arena(5.0, 5.0, boxes=[[2.4, 0.0, 2.6, 2.3], [2.4, 2.7, 2.6, 5.0]])
    navigator = Navigator([4.0, 2.5], NavigatorParams(margin=0.08), FOLLOWER)
    navigator.command([1.0, 2.5, 0.0], TrueMap(arena, RES))
    assert navigator.inflation == pytest.approx(0.1 + RES / 2 + 0.04)


def test_the_online_map_hits_only_within_its_range_and_clears_beyond_it():
    sensor = hc_sr04()
    occupancy = OccupancyGrid(sensor, (100, 100), RES, HC_SR04_LOG_ODDS)
    online = OnlineMap(occupancy, map_range=1.5)
    pose = [2.5, 2.5, 0.0]
    online.update(pose, np.full(sensor.num_readings, 2.0))
    assert online.version == 0 and not occupancy.occupied().any(), "2 m readings mark no hit"
    assert occupancy.free().any(), "but they clear the cells within 1.5 m"
    online.update(pose, np.full(sensor.num_readings, 1.0))
    assert online.version == 1 and occupancy.occupied().any()
    first = online.grid(0.2)
    assert online.grid(0.2) is first, "a grid is kept until the map changes"
    online.update(pose, np.full(sensor.num_readings, np.nan))
    assert online.version == 1 and online.grid(0.2) is first


@pytest.mark.parametrize("near", [0.6, 1.0], ids=["inside-the-map-range", "at-the-map-range-edge"])
def test_far_readings_clear_a_false_wall_that_closed_the_route(near):
    """One scan reading ``near`` on every sonar, in a corridor 1.2 m wide, puts the five cones'
    arcs across it; their cells hold no obstacle. Far readings from the same pose clear them:
    ``ceil(l_occ / -l_free)`` of them (3 for the HC-SR04 model) reopen the corridor, one fewer
    does not. At 0.6 m this is the bug fixed on 2026-11-22 (CHANGELOG.md): readings beyond
    ``map_range`` were dropped and nothing cleared the arcs. At 1.0 m, exactly ``map_range``, the
    arcs lie in the cells a far reading's ``map_range`` falls in, which that fix left alone, so no
    number of far scans reopened it: the stall of tuning layout 10116 (CHANGELOG.md, 2026-11-29)."""
    sensor = hc_sr04()
    occupancy = OccupancyGrid(sensor, (100, 24), RES, HC_SR04_LOG_ODDS)
    online = OnlineMap(occupancy, map_range=1.0)
    pose, goal = np.array([0.6, 1.0, math.pi / 2]), np.array([0.6, 4.0])
    inflation = NavigatorParams().inflations(RES)[-1]

    def is_open():
        grid = online.grid(inflation)
        return reachable(grid, grid.cell_of(pose[:2]), grid.cell_of(goal))

    assert is_open()
    online.update(pose, np.full(sensor.num_readings, near))
    assert not is_open(), "the arcs close the corridor"
    model = HC_SR04_LOG_ODDS
    misses = math.ceil(model.l_occ / -model.l_free)
    for _ in range(misses - 1):
        online.update(pose, np.full(sensor.num_readings, 2.0))
    assert not is_open(), f"{misses - 1} far scans leave every arc cell above 0"
    online.update(pose, np.full(sensor.num_readings, 2.0))
    assert is_open(), f"{misses} far scans free the false wall"


def test_true_map_grids_are_the_arena_inflated_and_kept():
    world_map = TrueMap(BOX_ARENA, RES)
    grid = world_map.grid(0.2)
    assert world_map.grid(0.2) is grid and world_map.version == 0
    assert grid.blocked[50, 50] and not grid.blocked[50, 10]


def test_the_safety_grid_is_the_smallest_inflation():
    navigator = Navigator([1.0, 1.0], NavigatorParams(margin=0.1), FOLLOWER)
    world_map = TrueMap(BOX_ARENA, RES)
    assert navigator.safety_grid(world_map) is world_map.grid(0.1 + RES / 2)


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"robot_radius": 0.0}, "robot_radius"),
        ({"margin": -0.01}, "margin"),
        ({"replan_every": 0}, "replan_every"),
        ({"replan_every": 2.0}, "replan_every"),
        ({"goal_tolerance": math.nan}, "goal_tolerance"),
    ],
)
def test_navigator_params_refuse_bad_values(kwargs, name):
    with pytest.raises(ValueError, match=name):
        NavigatorParams(**kwargs)


def test_online_map_refuses_a_bad_range():
    occupancy = OccupancyGrid(hc_sr04(), (10, 10), RES, HC_SR04_LOG_ODDS)
    with pytest.raises(ValueError, match="map_range"):
        OnlineMap(occupancy, map_range=0.0)


def test_a_pose_or_goal_outside_the_map_has_no_path():
    world_map = FakeMap(np.zeros((20, 20), dtype=bool))
    navigator = Navigator([5.0, 5.0], NavigatorParams(), FOLLOWER)
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.status == NO_PATH and navigator.path is None


def test_prepare_builds_every_level_of_the_ladder_before_the_first_step():
    world_map = TrueMap(BOX_ARENA, RES)
    navigator = Navigator([4.0, 2.5], NavigatorParams(margin=0.06), FOLLOWER)
    grids = navigator.prepare(world_map)
    inflations = (0.1 + RES / 2 + 0.06, 0.1 + RES / 2 + 0.03, 0.1 + RES / 2)
    assert len(grids) == 3
    for grid, inflation in zip(grids, inflations, strict=True):
        assert world_map.grid(inflation) is grid, "the map keeps the prepared grid"


def test_a_retry_after_no_path_looks_at_the_smallest_inflation_first_and_stops_there():
    """While no path exists the map changes at almost every scan; a retry that fails must cost one
    grid and one flood fill, not the whole ladder."""
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[:, 30] = True
    world_map = FakeMap(blocked)
    asked = []
    original = world_map.grid
    world_map.grid = lambda inflation: asked.append(round(inflation, 4)) or original(inflation)
    navigator = Navigator([2.5, 0.5], NavigatorParams(margin=0.06), FOLLOWER)
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.status == NO_PATH and len(asked) == 3, "the first plan tries the ladder"
    asked.clear()
    world_map.version = 1
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert asked == [round(0.1 + RES / 2, 4)], f"a failing retry asked for {asked}"
    world_map.set(np.zeros((60, 60), dtype=bool))
    world_map.version = 2
    asked.clear()
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.status == "following"
    assert navigator.inflation == pytest.approx(0.1 + RES / 2 + 0.06), "then the full ladder"


def test_with_no_path_it_turns_a_full_circle_in_one_direction_to_rescan():
    """With no path the robot must sweep its sensors all round. Turning towards the goal's
    bearing dithers about it (the sign flips as the heading passes it), so the direction is
    chosen once, when "no_path" begins, and held until a path is found: two full turns take
    2 x 2 pi / (omega_max dt) = 62.8, so 63 steps of 0.2 rad, all one way."""
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[:, 30] = True
    world_map = FakeMap(blocked)
    navigator = Navigator([2.5, 0.5], NavigatorParams(replan_every=10), FOLLOWER)
    heading, turned = math.pi / 2, 0.0
    for _ in range(63):
        command = navigator.command([0.5, 0.5, heading], world_map)
        assert navigator.status == NO_PATH and command.v == 0.0
        heading += command.omega * DT
        turned += command.omega * DT
    assert abs(turned) >= 4 * math.pi - 1e-9, f"turned {turned:.2f} rad, not two full circles"


def test_discrete_actions_through_the_safety_check_reach_the_goal_round_a_box():
    from rl_navigation.planning.follower import safe_discrete_action

    rows = np.array([(1.0, 0.0), (0.5, 1.0), (0.5, -1.0), (0.0, 1.0), (0.0, -1.0)])
    follower = FollowerParams(V_MAX, OMEGA_MAX, DT, turn_in_place=math.radians(45.0))
    world = World(BOX_ARENA, hc_sr04(), [1.0, 2.5, 0.0], [4.0, 2.5], dt=DT)
    navigator = Navigator(world.goal, NavigatorParams(margin=0.06), follower)
    world_map = TrueMap(BOX_ARENA, RES)
    rng = np.random.default_rng(0)
    for _ in range(400):
        command = navigator.command(world.pose, world_map)
        row = safe_discrete_action(
            command, rows, V_MAX, OMEGA_MAX, world.pose, navigator.safety_grid(world_map), DT
        )
        motion = world.step(rows[row, 0] * V_MAX, rows[row, 1] * OMEGA_MAX, rng)
        assert not motion.collided
        if world.at_goal:
            break
    assert world.at_goal


def test_a_robot_inside_the_band_checks_its_path_from_where_it_leaves_the_band():
    """The robot's own cell is blocked by inflation only. On a new map version the rest of the
    path is checked from the band's edge on: a change that leaves it free causes no replan, one
    that blocks it beyond the band does."""
    occupied = np.zeros((60, 60), dtype=bool)
    occupied[12, 10] = True  # 0.1 m above the robot at (0.525, 0.525)
    inflation = 0.1 + RES / 2 + 0.05
    grid = from_occupied(occupied, RES, inflation)
    world_map = FakeMap(grid.blocked, grid.occupied)
    navigator = Navigator([2.525, 0.525], NavigatorParams(margin=0.05, replan_every=100), FOLLOWER)
    navigator.command([0.525, 0.525, 0.0], world_map)
    assert navigator.status == "following" and navigator.plans == 1
    world_map.version = 1
    navigator.command([0.525, 0.525, 0.0], world_map)
    assert navigator.plans == 1, "the path from the band's edge on is free: no replan"
    beyond = occupied.copy()
    beyond[8:13, 30] = True  # across the path at x = 1.5 m
    grid = from_occupied(beyond, RES, inflation)
    world_map.set(grid.blocked, grid.occupied)
    world_map.version = 2
    navigator.command([0.525, 0.525, 0.0], world_map)
    assert navigator.plans == 2, "blocked beyond the band: a replan"


def test_plans_made_below_the_full_margin_are_counted():
    arena = Arena(5.0, 5.0, boxes=[[2.4, 0.0, 2.6, 2.3], [2.4, 2.7, 2.6, 5.0]])
    navigator = Navigator([4.0, 2.5], NavigatorParams(margin=0.08, replan_every=2), FOLLOWER)
    world_map = TrueMap(arena, RES)
    assert navigator.reduced_margin_plans == 0
    for _ in range(5):  # plans at steps 1, 3 and 5, each through the 0.4 m gap
        navigator.command([1.0, 2.5, 0.0], world_map)
    assert navigator.plans == 3 and navigator.reduced_margin_plans == 3
    open_map = TrueMap(Arena(5.0, 5.0), RES)
    roomy = Navigator([4.0, 2.5], NavigatorParams(margin=0.08), FOLLOWER)
    roomy.command([1.0, 2.5, 0.0], open_map)
    assert roomy.reduced_margin_plans == 0


def test_a_successful_retry_searches_the_smallest_level_once():
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[:, 30] = True
    world_map = FakeMap(blocked)
    navigator = Navigator([2.5, 0.5], NavigatorParams(margin=0.06), FOLLOWER)
    navigator.command([0.5, 0.5, 0.0], world_map)
    assert navigator.status == NO_PATH
    # Open the wall only for the smallest inflation: larger levels still have no path.
    narrow = FakeMap(blocked)
    small = round(0.1 + RES / 2, 6)
    opened = blocked.copy()
    opened[40:45, 30] = False
    grids = {small: PlanningGrid(opened, RES)}
    narrow.grid = lambda inflation: grids.get(round(inflation, 6), PlanningGrid(blocked, RES))
    narrow.version = 1
    navigator.command([0.5, 0.5, 0.0], narrow)
    assert navigator.status == "following" and navigator.inflation == pytest.approx(small)
    assert navigator.searches == 1, f"{navigator.searches} A* searches: the retry's result is kept"


# ---------------------------------------------------------------------------
# OccupancyMap: a view of a grid another object writes, and its arena window
# ---------------------------------------------------------------------------


def _slam_like_grid():
    """A 7 x 7 m lidar grid at origin (-1, -1): a 5 m arena grown by 1 m, as a SLAM front end
    keeps it."""
    return OccupancyGrid(lidar(num_beams=4), (140, 140), RES, LIDAR_LOG_ODDS, origin=(-1.0, -1.0))


def _forward_scan(distance):
    """A 4-beam scan whose forward beam reads ``distance``; the others read nothing."""
    sensor = lidar(num_beams=4)
    return np.array([distance] + [sensor.max_range] * 3)


def test_an_occupancy_map_follows_the_grid_another_object_writes_only_on_refresh():
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy)
    first = view.grid(0.2)
    occupancy.update([2.5, 2.5, 0.0], _forward_scan(1.0))
    assert view.version == 0 and view.grid(0.2) is first, "nothing changes before refresh()"
    assert view.refresh() and view.version == 1, "a new occupied cell bumps the version"
    assert view.grid(0.2) is not first and view.grid(0.2).occupied.any()
    kept = view.grid(0.2)
    assert not view.refresh() and view.version == 1 and view.grid(0.2) is kept, (
        "a refresh with no change in the occupied cells keeps the version and the grids"
    )


def test_a_windowed_map_is_the_arena_box_whose_edges_are_the_walls():
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0))
    assert view.origin == (0.0, 0.0)
    grid = view.grid(0.15)
    assert grid.shape == (100, 100) and grid.origin == (0.0, 0.0), "the arena's 5 m at 5 cm"
    assert grid.blocked[50, 0] and grid.blocked[0, 50] and grid.blocked[99, 50], (
        "the window's edges stand for the arena's walls, scanned or not"
    )
    assert not grid.blocked[50, 50]
    unwindowed = OccupancyMap(occupancy).grid(0.15)
    assert not unwindowed.blocked[unwindowed.cell_of([2.5, -0.02])], (
        "without the window, the unscanned wall at y = 0 is free space"
    )


def test_a_windowed_map_ignores_cells_outside_the_window():
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0))
    occupancy.update([4.5, 2.5, 0.0], _forward_scan(0.9))  # a hit near x = 5.4, outside
    assert occupancy.occupied().any(), "the grid holds the outside hit"
    assert not view.refresh() and view.version == 0, "a hit outside the window changes nothing"
    occupancy.update([4.0, 2.5, 0.0], _forward_scan(0.5))  # a hit near x = 4.5, inside
    assert view.refresh() and view.version == 1
    np.testing.assert_array_equal(
        view.grid(0.15).occupied,
        occupancy.occupied()[20:120, 20:120],
        err_msg="the window is the grid's rows and columns 20 to 119",
    )


@pytest.mark.parametrize(
    "box",
    [
        (0.02, 0.0, 5.0, 5.0),
        (0.0, 0.0, 5.03, 5.0),
        (-2.0, 0.0, 5.0, 5.0),
        (0.0, 0.0, 6.5, 5.0),
        (1.0, 0.0, 1.0, 5.0),
    ],
    ids=["off-cell-corner", "off-cell-size", "below-the-grid", "beyond-the-grid", "empty"],
)
def test_an_occupancy_map_refuses_a_box_that_is_not_whole_cells_of_the_grid(box):
    with pytest.raises(ValueError, match="box"):
        OccupancyMap(_slam_like_grid(), box=box)


def test_an_occupancy_maps_box_is_its_window_in_metres_or_the_whole_grid():
    occupancy = _slam_like_grid()  # 140 x 140 cells of 5 cm from (-1, -1)
    assert OccupancyMap(occupancy, box=(0.0, 0.5, 5.0, 4.0)).box == (0.0, 0.5, 5.0, 4.0)
    # -1 + 7 x 0.05 is -0.6499999999999999: the box given, not one rebuilt from its cells
    assert OccupancyMap(occupancy, box=(-0.65, 0.5, 5.0, 4.0)).box == (-0.65, 0.5, 5.0, 4.0)
    assert OccupancyMap(occupancy).box == pytest.approx((-1.0, -1.0, 6.0, 6.0))
    wide = OccupancyGrid(lidar(num_beams=4), (40, 100), RES, LIDAR_LOG_ODDS, origin=(1.0, 2.0))
    assert OccupancyMap(wide).box == pytest.approx((1.0, 2.0, 6.0, 4.0)), "x spans the columns"


def test_an_occupancy_map_with_unknown_blocked_blocks_the_unobserved_cells_too():
    """A localize loop's frozen map: the planner must not drive where no scan has been."""
    occupancy = _slam_like_grid()
    occupancy.update([2.5, 2.5, 0.0], _forward_scan(1.0))
    occupied, observed = occupancy.occupied()[20:120, 20:120], occupancy.observed[20:120, 20:120]
    assert observed.any() and (~observed).any() and occupied.any()
    blocked = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0), unknown_blocked=True)
    np.testing.assert_array_equal(blocked.grid(0.15).occupied, occupied | ~observed)
    default = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0))
    np.testing.assert_array_equal(default.grid(0.15).occupied, occupied, "unknown is free")


def test_a_map_with_unknown_blocked_changes_version_when_a_cell_is_first_observed():
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0), unknown_blocked=True)
    occupancy.update([2.5, 2.5, 0.0], np.full(4, 1.0), hit_range=0.5)  # free cells only
    assert not occupancy.occupied().any()
    assert view.refresh() and view.version == 1, "newly observed free cells unblock the planner"


def test_an_online_map_update_is_the_grid_update_then_a_refresh():
    sensor = hc_sr04()
    scans = [np.full(sensor.num_readings, d) for d in (2.0, 1.0, 0.7, np.nan, 1.2)]
    poses = [[2.5, 2.5, 0.0], [2.5, 2.5, 0.3], [2.0, 2.4, 1.0], [2.0, 2.4, 1.0], [3.0, 3.0, -2.0]]
    online = OnlineMap(OccupancyGrid(sensor, (100, 100), RES, HC_SR04_LOG_ODDS), map_range=1.0)
    occupancy = OccupancyGrid(sensor, (100, 100), RES, HC_SR04_LOG_ODDS)
    view = OccupancyMap(occupancy)
    for pose, scan in zip(poses, scans, strict=True):
        online.update(pose, scan)
        occupancy.update(pose, scan, hit_range=1.0)
        view.refresh()
        assert online.version == view.version
        np.testing.assert_array_equal(online.grid(0.15).blocked, view.grid(0.15).blocked)


# ---------------------------------------------------------------------------
# Navigator.invalidate
# ---------------------------------------------------------------------------


def test_invalidate_forces_a_plan_on_the_next_command_and_nothing_more():
    world_map = FakeMap(np.zeros((100, 100), dtype=bool))
    navigator = Navigator([4.0, 2.5], NavigatorParams(), FOLLOWER)
    navigator.command([1.0, 2.5, 0.0], world_map)
    navigator.command([1.05, 2.5, 0.0], world_map)
    assert navigator.plans == 1, "the plan is kept between replan periods"
    navigator.invalidate()
    navigator.command([1.6, 2.6, 0.0], world_map)
    assert navigator.plans == 2, "an invalidated plan is replaced on the next command"
    np.testing.assert_allclose(navigator.path[0], [1.6, 2.6], err_msg="from the pose given")
    for x in (1.65, 1.7, 1.75):
        navigator.command([x, 2.6, 0.0], world_map)
    assert navigator.plans == 2, "and the plan after it is kept for a replan period again"


def test_invalidate_before_the_first_plan_plans_once():
    world_map = FakeMap(np.zeros((100, 100), dtype=bool))
    navigator = Navigator([4.0, 2.5], NavigatorParams(), FOLLOWER)
    navigator.invalidate()
    navigator.command([1.0, 2.5, 0.0], world_map)
    navigator.command([1.05, 2.5, 0.0], world_map)
    assert navigator.plans == 1, "an invalidate before any plan only asks for the first one"


def test_a_new_map_that_blocks_the_last_point_of_the_path_replans_without_error():
    """At the path's end the rest is one point; when a new map version puts it in the band, the
    navigator replans (it once indexed the rest's second point; found by S-slam-c-noisy)."""
    occupied = np.zeros((60, 60), dtype=bool)
    inflation = 0.1 + RES / 2 + 0.05
    world_map = FakeMap(np.zeros((60, 60), dtype=bool), occupied)
    navigator = Navigator([1.025, 0.525], NavigatorParams(margin=0.05, replan_every=100), FOLLOWER)
    for x in (0.525, 0.675, 0.825, 0.975, 1.1, 1.2):
        navigator.command([x, 0.525, 0.0], world_map)
    assert navigator.plans == 1, "past the goal: the rest of the path is its last point"
    near = occupied.copy()
    near[12, 20] = True  # 0.1 m above the goal at (1.025, 0.525)
    grid = from_occupied(near, RES, inflation)
    world_map.set(grid.blocked, grid.occupied)
    world_map.version = 1
    navigator.command([1.2, 0.525, 0.0], world_map)
    assert navigator.plans == 2


def test_the_window_state_is_the_grids_log_odds_and_observed_cells_in_the_window():
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0))
    occupancy.update([2.5, 2.5, 0.0], _forward_scan(1.0))  # a hit near x = 3.5
    log_odds, observed = view.window_state()
    assert log_odds.shape == observed.shape == (100, 100), "the arena's 5 m at 5 cm"
    np.testing.assert_array_equal(log_odds, occupancy.log_odds[20:120, 20:120])
    np.testing.assert_array_equal(observed, occupancy.observed[20:120, 20:120])
    assert observed.any() and (log_odds > 0).any(), "the scan is in the window"
    assert not log_odds.flags.writeable and not observed.flags.writeable, "a read-only view"


def test_the_grid_window_state_is_the_grids_own_cells_in_the_window():
    """What a scorer reads: the map itself, whatever the planner's cells are. While the planner's
    cell is the grid's, it is the window state."""
    occupancy = _slam_like_grid()
    view = OccupancyMap(occupancy, box=(0.0, 0.0, 5.0, 5.0))
    occupancy.update([2.5, 2.5, 0.0], _forward_scan(1.0))
    log_odds, observed = view.grid_window_state()
    np.testing.assert_array_equal(log_odds, occupancy.log_odds[20:120, 20:120])
    np.testing.assert_array_equal(observed, occupancy.observed[20:120, 20:120])
    assert not log_odds.flags.writeable and not observed.flags.writeable, "a read-only view"
    for grid_state, state in zip(view.grid_window_state(), view.window_state(), strict=True):
        np.testing.assert_array_equal(grid_state, state)


# ---------------------------------------------------------------------------
# The planner's 5 cm view of a finer grid
# ---------------------------------------------------------------------------


def _fine_grid(log_odds=None, observed=None):
    """``_slam_like_grid`` at 2.5 cm: 280 x 280 cells from (-1, -1)."""
    return OccupancyGrid(
        lidar(num_beams=4),
        (280, 280),
        0.025,
        LIDAR_LOG_ODDS,
        origin=(-1.0, -1.0),
        log_odds=log_odds,
        observed=observed,
    )


def _scanned(occupancy):
    occupancy.update([2.5, 2.5, 0.0], _forward_scan(1.0))
    occupancy.update([1.0, 1.0, 1.2], _forward_scan(0.6))
    return occupancy


@pytest.mark.parametrize("unknown_blocked", [False, True])
def test_a_map_planning_at_its_grids_own_cells_is_todays(unknown_blocked):
    """Test 6: ``planning_resolution`` equal to the grid's (``k = 1``) changes nothing: the same
    grids at every ladder level, the same live window."""
    occupancy = _scanned(_slam_like_grid())
    box = (0.0, 0.0, 5.0, 5.0)
    today = OccupancyMap(occupancy, box, unknown_blocked=unknown_blocked)
    same = OccupancyMap(occupancy, box, unknown_blocked=unknown_blocked, planning_resolution=RES)
    assert same.resolution == today.resolution == RES
    for inflation in (*NavigatorParams().inflations(RES), 0.1):
        np.testing.assert_array_equal(same.grid(inflation).blocked, today.grid(inflation).blocked)
        np.testing.assert_array_equal(same.grid(inflation).occupied, today.grid(inflation).occupied)
    log_odds, observed = same.window_state()
    assert np.shares_memory(log_odds, occupancy.log_odds), "the grid's live cells, as today"
    np.testing.assert_array_equal(observed, today.window_state()[1])


@pytest.mark.parametrize("unknown_blocked", [False, True])
def test_a_finer_grid_is_planned_on_5cm_cells_inflated_from_its_own_squares(unknown_blocked):
    """Tests 11 and 12: the planner's cells are 5 cm, its view is the block view of the grid's
    window, and its grids are the sub-cell inflation of the window's obstacle children
    (``occupied | ~observed`` with ``unknown_blocked``), each 5 cm cell with one of them
    occupied."""
    occupancy = _scanned(_fine_grid())
    view = OccupancyMap(
        occupancy, (0.0, 0.0, 5.0, 5.0), unknown_blocked=unknown_blocked, planning_resolution=0.05
    )
    assert view.resolution == 0.05 and view.origin == (0.0, 0.0)
    fine_logs, fine_seen = view.grid_window_state()
    assert fine_logs.shape == (200, 200), "the map itself, at 2.5 cm"
    obstacles = (fine_logs > 0.0) | (~fine_seen if unknown_blocked else False)
    for inflation in (*NavigatorParams().inflations(0.05), 0.1):
        grid = view.grid(inflation)
        expected = from_subcells(obstacles, 2, 0.05, inflation, (0.0, 0.0))
        assert grid.shape == (100, 100) and grid.resolution == 0.05
        np.testing.assert_array_equal(grid.blocked, expected.blocked)
        np.testing.assert_array_equal(grid.occupied, block_any(obstacles, 2))
    log_odds, observed = view.window_state()
    expected_logs, expected_seen = block_view(fine_logs, fine_seen, 2)
    np.testing.assert_array_equal(log_odds, expected_logs)
    np.testing.assert_array_equal(observed, expected_seen)
    assert not log_odds.flags.writeable and not observed.flags.writeable


def test_a_finer_grids_inflations_do_not_depend_on_the_order_they_are_asked_in():
    """The sub-cell gaps are kept per version for every inflation up to the largest asked: a
    small inflation asked first must not leave a larger one short of reach."""
    occupancy = _scanned(_fine_grid())
    ladder = (*NavigatorParams().inflations(0.05), 0.1)
    largest_first = OccupancyMap(occupancy, planning_resolution=0.05)
    smallest_first = OccupancyMap(occupancy, planning_resolution=0.05)
    expected = [largest_first.grid(inflation).blocked for inflation in ladder]
    for inflation, blocked in reversed(list(zip(ladder, expected, strict=True))):
        np.testing.assert_array_equal(smallest_first.grid(inflation).blocked, blocked)


def test_the_5cm_view_follows_the_grid_on_refresh_and_a_childs_change_moves_the_version():
    """Test 13: a new occupied 2.5 cm cell in a 5 cm cell that already held one leaves the 5 cm
    occupied cells as they were, but not the inflation: the version moves. New free cells alone
    keep the version, but the view is read again."""
    occupancy = _fine_grid()
    view = OccupancyMap(occupancy, planning_resolution=0.05)
    occupancy.update([2.0, 2.5125, 0.0], _forward_scan(0.5125))  # a hit in child (140, 140)
    assert view.refresh() and view.version == 1
    before = view.grid(0.125)
    assert before.occupied[70, 70] and before.occupied.sum() == 1
    occupancy.update([2.0, 2.5375, 0.0], _forward_scan(0.5375))  # and in child (141, 141)
    assert occupancy.occupied()[140:142, 140:142].sum() == 2
    assert view.version == 1 and view.grid(0.125) is before, "nothing before refresh()"
    assert view.refresh() and view.version == 2, "a child's change moves the version"
    np.testing.assert_array_equal(view.grid(0.125).occupied, before.occupied)
    assert (view.grid(0.125).blocked & ~before.blocked).any(), "the inflation grew"
    seen = int(view.window_state()[1].sum())
    occupancy.update([4.0, 4.0, 0.5], np.full(4, 0.4), hit_range=0.1)  # free cells only
    assert not view.refresh() and view.version == 2, "no obstacle changed"
    assert view.window_state()[1].sum() > seen, "the view is read again on refresh"
    np.testing.assert_array_equal(
        view.window_state()[1], block_view(*view.grid_window_state(), 2)[1]
    )


@pytest.mark.parametrize(
    ("planning_resolution", "box", "match"),
    [
        (0.06, None, "whole"),  # not a whole number of 2.5 cm cells
        (0.0125, None, "whole"),  # finer than the grid
        (0.05, (0.0, 0.0, 5.025, 5.0), "planning cells"),  # 201 children: not whole 5 cm cells
    ],
)
def test_a_planning_resolution_or_box_off_the_planning_cells_is_refused(
    planning_resolution, box, match
):
    """Test 13: the planner's cells are whole blocks of the grid's, and its window whole
    planning cells."""
    with pytest.raises(ValueError, match=match):
        OccupancyMap(_fine_grid(), box, planning_resolution=planning_resolution)


def test_the_planning_cells_start_at_the_windows_corner_not_the_grids():
    """A window of 200 children that starts on an odd child is 100 whole planning cells."""
    view = OccupancyMap(_fine_grid(), (0.025, 0.0, 5.025, 5.0), planning_resolution=0.05)
    assert view.origin == pytest.approx((0.025, 0.0))
    assert view.grid(0.125).shape == (100, 100)


def test_an_online_map_plans_on_its_own_grids_cells():
    """An online map writes the grid it plans on: no block view."""
    online = OnlineMap(OccupancyGrid(hc_sr04(), (100, 100), 0.025, HC_SR04_LOG_ODDS))
    assert online.resolution == 0.025


@pytest.mark.parametrize(
    ("grid_resolution", "expected"),
    [(0.05, 0.05), (0.025, 0.05), (0.01, 0.05), (0.04, 0.04), (0.1, 0.1)],
)
def test_the_planner_plans_at_5cm_on_a_grid_that_divides_it_and_on_the_grids_own_otherwise(
    grid_resolution, expected
):
    assert planning_resolution_for(grid_resolution) == expected
    assert PLANNING_RESOLUTION == 0.05


# ---------------------------------------------------------------------------
# Navigator.retarget and a navigator without a goal
# ---------------------------------------------------------------------------


def test_retarget_drops_the_plan_and_the_spin_and_keeps_the_counters():
    blocked = np.zeros((60, 100), dtype=bool)
    blocked[:, 50] = True  # the first goal is cut off: "no_path", spinning
    world_map = FakeMap(blocked)
    navigator = Navigator([4.0, 1.5], NavigatorParams(), FOLLOWER)
    navigator.command([1.0, 1.5, 0.0], world_map)
    assert navigator.status == NO_PATH and navigator.plans == 1
    counters = (navigator.searches, navigator.plans, navigator.reduced_margin_plans)
    navigator.retarget([1.0, 0.5])
    assert navigator.status == NO_PATH and navigator.path is None and navigator.inflation is None
    assert (navigator.searches, navigator.plans, navigator.reduced_margin_plans) == counters
    np.testing.assert_array_equal(navigator.goal, [1.0, 0.5])
    command = navigator.command([1.0, 1.5, 0.0], world_map)
    assert navigator.plans == 2, "a new goal is planned to on the next command, not when due"
    assert navigator.status == "following" and command.v >= 0.0
    np.testing.assert_allclose(navigator.path[-1], [1.0, 0.5])


def test_retarget_chooses_the_spin_direction_afresh():
    """The spin direction is held while "no_path" lasts; a new goal's bearing chooses it again."""
    blocked = np.zeros((60, 100), dtype=bool)
    blocked[:, 50] = True
    world_map = FakeMap(blocked)
    navigator = Navigator([4.0, 2.0], NavigatorParams(), FOLLOWER)  # to the left of heading -x
    assert navigator.command([1.0, 1.5, math.pi], world_map).omega < 0.0
    navigator.retarget([4.0, 1.0])  # now to the right
    assert navigator.command([1.0, 1.5, math.pi], world_map).omega > 0.0


def _through_the_gap(gap_cells, squeeze, pose=(30, 30)):
    """A navigator given a goal behind a mapped gap of ``gap_cells`` cells, after one command."""
    navigator = Navigator(None, NavigatorParams(), FOLLOWER)
    navigator.retarget(centre(30, 55), squeeze=squeeze)
    navigator.command([*centre(*pose), 0.0], mapped(room_behind_a_gap(gap_cells)))
    return navigator


def test_squeeze_adds_the_robots_radius_below_the_ladder():
    """A 6-cell gap (0.30 m) holds no path at r + res/2 and one at r."""
    plain, squeezed = (_through_the_gap(6, squeeze) for squeeze in (False, True))
    assert plain.status == NO_PATH and not plain.squeezing
    assert squeezed.status == "following" and squeezed.squeezing
    assert squeezed.inflation == pytest.approx(0.1) and squeezed.reduced_margin_plans == 1
    assert _through_the_gap(4, True).status == NO_PATH, "never a gap as wide as the robot"


def test_a_squeeze_is_taken_only_when_every_wider_level_fails():
    navigator = _through_the_gap(7, True)
    assert navigator.inflation == pytest.approx(0.1 + RES / 2 + 0.025), "the second level"
    assert not navigator.squeezing


def test_a_plain_retarget_ends_the_squeeze():
    navigator = _through_the_gap(6, True)
    navigator.retarget(centre(30, 55))
    navigator.command([*centre(30, 30), 0.0], mapped(room_behind_a_gap(6)))
    assert navigator.status == NO_PATH and not navigator.squeezing


def test_a_failing_retry_of_a_squeeze_looks_at_the_robots_radius_only():
    navigator = Navigator(None, NavigatorParams(), FOLLOWER)
    navigator.retarget(centre(30, 55), squeeze=True)
    world_map, pose = mapped(room_behind_a_gap(4)), [*centre(30, 30), 0.0]
    navigator.command(pose, world_map)
    asked, original = [], world_map.grid
    world_map.grid = lambda inflation: asked.append(inflation) or original(inflation)
    for _ in range(navigator.params.replan_every):
        navigator.command(pose, world_map)
    assert asked == [pytest.approx(0.1)]


def test_a_squeeze_lasts_until_the_robot_is_out_of_the_band():
    """Off the gap's middle, where the tight grid blocks its cell as a tracking error may leave it,
    the robot still plans through, at its radius: the escape bubble would let the widest level
    plan there too, and that plan cuts the corner of the jamb. Once its cell is free at r + res/2
    the widest level comes first again."""
    navigator = Navigator(None, NavigatorParams(), FOLLOWER)
    navigator.retarget(centre(30, 55), squeeze=True)
    world_map = mapped(room_behind_a_gap(5))  # rows 28 to 32
    assert world_map.grid(0.1).blocked[31, 40], "the scene's premise"
    states = []
    for row, col in ((30, 30), (31, 40), (30, 46)):
        navigator.invalidate()
        navigator.command([*centre(row, col), 0.0], world_map)
        states.append((navigator.status, navigator.squeezing, navigator.inflation))
    widest = NavigatorParams().inflations(RES)[0]
    assert states == [
        ("following", True, 0.1),
        ("following", True, 0.1),
        ("following", False, widest),
    ]


def test_a_new_goal_in_the_gap_goes_on_at_the_robots_radius():
    """The explorer changes its target while the robot is between the walls."""
    navigator = _through_the_gap(5, True)
    navigator.retarget(centre(45, 44), squeeze=True)
    navigator.command([*centre(30, 40), 0.0], mapped(room_behind_a_gap(5)))
    assert navigator.inflation == pytest.approx(0.1) and navigator.squeezing


def test_in_a_squeeze_no_wider_level_plans_through_what_the_robots_radius_cannot():
    """The gap turns out too narrow: the widest level's larger escape bubble would still reach past
    the jambs, through cells that the robot does not fit in."""
    navigator = _through_the_gap(5, True)
    navigator.invalidate()
    navigator.command([*centre(30, 40), 0.0], mapped(room_behind_a_gap(2)))
    assert navigator.status == NO_PATH


def test_after_a_squeeze_the_wider_levels_come_back_once_they_need_no_escape_bubble():
    """Out of the smallest level's band but not of the widest's: the smallest plans, and the squeeze
    lasts; out of both, it ends."""
    navigator, world_map = _through_the_gap(5, True), mapped(room_behind_a_gap(5))
    base, _, widest = sorted(NavigatorParams().inflations(RES))
    seen = []
    for col in (42, 46):
        blocked = [bool(world_map.grid(i).blocked[30, col]) for i in (base, widest)]
        navigator.invalidate()
        navigator.command([*centre(30, col), 0.0], world_map)
        seen.append((blocked, navigator.inflation, navigator.squeezing))
    assert navigator.reduced_margin_plans == 2, "the tight one and the smallest level's"
    assert seen == [([False, True], base, True), ([False, False], widest, False)]


def test_a_plain_goal_given_between_the_walls_may_still_leave_the_gap():
    navigator = _through_the_gap(5, True)
    navigator.retarget(centre(30, 55))
    navigator.command([*centre(30, 40), 0.0], mapped(room_behind_a_gap(5)))
    assert navigator.status == "following" and navigator.inflation == pytest.approx(0.1)


def test_a_wide_plan_in_the_band_is_no_squeeze():
    """Beside a wall with no squeeze before: the escape bubble alone."""
    navigator = Navigator(None, NavigatorParams(), FOLLOWER)
    navigator.retarget(centre(30, 20), squeeze=True)
    navigator.command([*centre(10, 38), 0.0], mapped(room_behind_a_gap(5)))
    assert navigator.status == "following" and not navigator.squeezing


def test_the_safety_grid_and_the_prepared_grids_leave_the_squeeze_out():
    navigator = _through_the_gap(6, True)
    world_map = mapped(room_behind_a_gap(6))
    assert navigator.safety_grid(world_map) is world_map.grid(NavigatorParams().inflations(RES)[-1])
    assert len(navigator.prepare(world_map)) == 3


def test_a_navigator_without_a_goal_commands_zero_and_never_plans():
    world_map = FakeMap(np.zeros((60, 60), dtype=bool))
    navigator = Navigator(None, NavigatorParams(), FOLLOWER)
    assert navigator.goal is None
    assert navigator.command([1.0, 1.0, 0.0], world_map) == Command(0.0, 0.0)
    navigator.retarget([2.0, 1.0])
    assert navigator.command([1.0, 1.0, 0.0], world_map).v > 0.0
    navigator.retarget(None)
    assert navigator.command([1.0, 1.0, 0.0], world_map) == Command(0.0, 0.0)
    assert navigator.plans == 1 and navigator.path is None


@pytest.mark.parametrize("kind", ["continuous", "discrete"])
def test_tuned_params_are_the_robot_settings_with_the_action_kinds_tuning(kind):
    params, follower = tuned_params(0.4, 1.5, 0.2, kind=kind, robot_radius=0.12)
    settings = TUNED_SETTINGS[kind]
    assert params == NavigatorParams(robot_radius=0.12, margin=settings.margin)
    assert follower == FollowerParams(0.4, 1.5, 0.2, turn_in_place=settings.turn_in_place)


def test_tuned_params_default_to_continuous_actions_and_the_default_radius():
    params, follower = tuned_params(V_MAX, OMEGA_MAX, DT)
    assert params == NavigatorParams()
    assert follower == FollowerParams(V_MAX, OMEGA_MAX, DT)


def test_the_exploration_rows_play_the_settings_they_had_before_tuned_params():
    """The rows' settings as rows.py built them before tuned_params, so the judged E rows play
    on unchanged."""
    settings = TUNED_SETTINGS["continuous"]
    navigator, follower = exploration_rows.NAVIGATOR, exploration_rows.FOLLOWER
    assert navigator == NavigatorParams(margin=settings.margin)
    assert follower == FollowerParams(
        v_max=exploration_rows.V_MAX,
        omega_max=exploration_rows.OMEGA_MAX,
        dt=ROWS_DT,
        turn_in_place=settings.turn_in_place,
    )
