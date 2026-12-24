"""rl_navigation.autonomy.map_navigator: the localize loop. ``MapNavigator`` runs MCL on a saved
map, trusts its estimate only while the scan agrees with the map (``LocalizationCheck``), and
drives to a goal with the same ``GoalDrive`` as the SLAM loop.

The map comes from a ``SlamExplorer`` pass on the navigation simulator; the second session runs
on noise independent of the first (other seeds of the world and the encoders)."""

import math

import numpy as np
import pytest

from rl_navigation.autonomy.driving import STOP
from rl_navigation.autonomy.map_navigator import (
    UNREACHABLE,
    LocalizationCheck,
    MapNavigator,
    MapNavigatorParams,
    explained_share,
    place_refusal,
    planning_map,
)
from rl_navigation.estimation.mcl import GRID_MAP_SETTINGS
from rl_navigation.mapping.likelihood_field import FrozenGridMap, field_reach
from rl_navigation.planning import tuned_params
from rl_navigation.planning.navigator import OccupancyMap
from rl_navigation.sim import WheelOdometry, World, hc_sr04, lidar
from tests import saved_maps
from tests.saved_maps import DT, MAP_SEED, OTHER_SEED, SESSION_TWO, explored_map
from tests.saved_maps import hidden as _hidden
from tests.saved_maps import layout as _layout

NAVIGATOR, FOLLOWER = tuned_params(0.5, 2.0, DT)
SENSOR = lidar(num_beams=360)
PARAMS = MapNavigatorParams()
# The follower's window (0.15 + 0.05 m) plus the margin: a larger move in one update is lost.
JUMP = FOLLOWER.lookahead + FOLLOWER.v_max * FOLLOWER.dt + PARAMS.jump_margin
# The maintainer's start-error rule (2026-12-23): lost, or settled within 0.1 m of the truth,
# before any motion over 5 cm.
SETTLED_ERROR, START_MOTION = 0.1, 0.05


# ---------------------------------------------------------------------------
# MapNavigatorParams
# ---------------------------------------------------------------------------


def test_the_defaults_are_the_probes_values():
    assert (PARAMS.settle_min, PARAMS.track_min, PARAMS.explained_distance) == (0.95, 0.85, 0.10)
    assert (PARAMS.settle_after, PARAMS.settle_budget, PARAMS.lost_after) == (3, 50, 5)
    assert (PARAMS.jump_margin, PARAMS.goal_radius) == (0.3, 0.2)


@pytest.mark.parametrize(
    "field, value",
    [
        ("settle_min", 0.0),
        ("settle_min", 1.01),
        ("track_min", -0.1),
        ("track_min", math.nan),
        ("explained_distance", 0.0),
        ("explained_distance", math.inf),
        ("settle_after", 0),
        ("settle_after", 2.0),
        ("settle_budget", 2),
        ("lost_after", True),
        ("jump_margin", -0.01),
        ("jump_margin", math.nan),
        ("goal_radius", 0.0),
    ],
)
def test_the_params_refuse_values_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        MapNavigatorParams(**{field: value})


def test_a_budget_of_exactly_settle_after_updates_is_allowed():
    assert MapNavigatorParams(settle_after=3, settle_budget=3).settle_budget == 3


# ---------------------------------------------------------------------------
# LocalizationCheck
# ---------------------------------------------------------------------------


def _check(**changes):
    params = MapNavigatorParams(**changes)
    return LocalizationCheck(params, jump_limit=0.5)


def _settled(check):
    for _ in range(PARAMS.settle_after):
        check.observe(1.0, 0.0)
    assert check.settled
    return check


def test_it_settles_on_the_third_good_share_in_a_row():
    check = _check()
    settled = []
    for _ in range(3):
        assert not check.observe(0.96, 0.0)
        settled.append(check.settled)
    assert settled == [False, False, True]


def test_exactly_settle_min_counts_towards_settling():
    check = _check()
    for _ in range(3):
        check.observe(0.95, 0.0)
    assert check.settled


def test_a_poor_share_restarts_the_settling_run():
    check = _check()
    shares = [0.96, 0.96, 0.94, 0.96, 0.96, 0.96]
    settled = []
    for share in shares:
        check.observe(share, 0.0)
        settled.append(check.settled)
    assert settled == [False] * 5 + [True]


def test_a_scan_with_no_usable_beam_restarts_the_settling_run():
    check = _check()
    for share in (0.99, 0.99, None, 0.99, 0.99):
        check.observe(share, 0.0)
    assert not check.settled


def test_a_loop_that_never_settles_is_lost_at_the_budget():
    check = _check()
    states = [check.observe(0.9, 0.0) for _ in range(50)]
    assert states == [False] * 49 + [True]
    assert check.lost and not check.settled


def test_settling_on_the_budgets_last_update_is_in_time():
    check = _check()
    for _ in range(47):
        check.observe(0.5, 0.0)
    states = [check.observe(0.99, 0.0) for _ in range(3)]
    assert states == [False] * 3 and check.settled


def test_a_settling_loop_ignores_how_far_the_estimate_moves():
    check = _check()
    check.observe(0.99, 2.0)
    assert not check.lost


def test_tracking_is_lost_after_lost_after_poor_shares_in_a_row():
    check = _settled(_check())
    states = [check.observe(0.80, 0.0) for _ in range(5)]
    assert states == [False] * 4 + [True]


def test_a_good_share_resets_the_tracking_run_and_track_min_itself_is_good():
    check = _settled(_check())
    for share in [0.8] * 4 + [0.85] + [0.8] * 4:
        assert not check.observe(share, 0.0)


def test_a_scan_with_no_usable_beam_counts_as_poor_while_tracking():
    check = _settled(_check())
    states = [check.observe(None, 0.0) for _ in range(5)]
    assert states[-1] and check.lost


@pytest.mark.parametrize("moved, lost", [(0.5, False), (0.5 + 1e-9, True)])
def test_an_estimate_that_jumps_past_the_limit_while_tracking_is_lost(moved, lost):
    check = _settled(_check())
    assert check.observe(1.0, moved) is lost


def test_lost_is_latched():
    check = _settled(_check(lost_after=1))
    assert check.observe(0.1, 0.0)
    assert check.observe(1.0, 0.0) and check.lost, "a good update after lost stays lost"


def test_lost_by_a_jump_or_the_budget_is_latched_too():
    """Lost on a jump, the tracking run is still clean, and lost at the budget, the settling run
    can still complete: the latch keeps both lost."""
    jumped = _settled(_check())
    assert jumped.observe(1.0, 0.6)
    assert jumped.observe(1.0, 0.0) and jumped.lost
    timed_out = _check()
    for _ in range(PARAMS.settle_budget):
        timed_out.observe(0.1, 0.0)
    for _ in range(PARAMS.settle_after):
        assert timed_out.observe(1.0, 0.0)
    assert timed_out.lost and not timed_out.settled


# ---------------------------------------------------------------------------
# The map: one exploration of a tuning layout
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def saved():
    """``SlamExplorer``'s map of layout ``MAP_SEED``, explored to completion."""
    return explored_map(MAP_SEED, SENSOR, NAVIGATOR, FOLLOWER)


def _frozen(saved_map):
    reach = field_reach(SENSOR.noise_std, GRID_MAP_SETTINGS.model_std)
    return FrozenGridMap.from_grid(saved_map.grid(SENSOR), reach=reach)


def _goals(saved_map, count, seed=0, margin=0.3):
    """``count`` observed free places at least ``margin`` clear, drawn with ``seed``."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.3, 4.7, size=(4000, 2))
    return points[_frozen(saved_map).free(points, margin)][:count]


class Session(saved_maps.Session):
    """The second session on ``layout``, run by a loop's own ``step``."""

    def __init__(self, layout, seed, start=None):
        super().__init__(layout, SENSOR, seed, start)

    def run(self, loop, steps, stop=lambda loop: False):
        """Up to ``steps`` steps; every command, and the loop's status after each."""
        commands, statuses = [], []
        for _ in range(steps):
            readings, travel = self.sense()
            command = loop.step(travel, readings)
            commands.append(command)
            statuses.append(loop.status)
            if stop(loop):
                break
            self.move(command.v, command.omega)
        return commands, statuses


def _build(saved_map, start, seed=0, **params):
    return MapNavigator.build(
        saved_map,
        SENSOR,
        WheelOdometry(),
        start,
        NAVIGATOR,
        FOLLOWER,
        rng=np.random.default_rng(SESSION_TWO + seed),
        params=MapNavigatorParams(**params),
    )


def _ended(loop):
    return loop.status in ("reached", "lost", "no_path")


# ---------------------------------------------------------------------------
# MapNavigator on MCL, on the simulator
# ---------------------------------------------------------------------------


def test_from_the_true_start_it_settles_then_reaches_a_goal(saved):
    layout = _layout(MAP_SEED)
    loop = _build(saved, layout.start)
    goal = _goals(saved, 1)[0]
    assert loop.go_to(goal) is None and loop.status == "settling"
    session = Session(layout, MAP_SEED)
    commands, statuses = session.run(loop, 400, _ended)
    settle = statuses.index("driving")
    assert settle == PARAMS.settle_after - 1, "settled on the third update"
    assert commands[:settle] == [STOP] * settle, "exactly zero while settling"
    assert statuses[-1] == "reached" and loop.reached
    assert math.hypot(*(session.world.pose[:2] - goal)) < 0.3


def start_rule_holds(lost, settled, error, moved):
    """The maintainer's rule for a start the loop was told wrong (2026-12-23): it is declared
    lost, or settles within ``SETTLED_ERROR`` of the true pose, before any motion over
    ``START_MOTION``. ``error`` is the estimate's distance from the truth when it settled, ``moved``
    the robot's travel before it was lost or settled."""
    on_the_truth = settled and error is not None and error <= SETTLED_ERROR
    return (lost or on_the_truth) and moved <= START_MOTION


@pytest.mark.parametrize(
    ("lost", "settled", "error", "moved", "holds"),
    [
        (True, False, None, 0.0, True),  # lost without moving
        (True, False, None, START_MOTION, True),
        (True, False, None, START_MOTION + 0.01, False),  # lost, but only after driving
        (False, True, 0.068, 0.0, True),  # settled on the truth: room 10039's recovery
        (False, True, SETTLED_ERROR, START_MOTION, True),
        (False, True, SETTLED_ERROR + 0.01, 0.0, False),  # settled on a wrong pose
        (False, True, 0.05, START_MOTION + 0.01, False),  # moved before it settled
        (False, False, None, 0.0, False),  # still settling: neither
    ],
)
def test_the_start_rule_takes_lost_or_a_settle_on_the_truth_before_motion(
    lost, settled, error, moved, holds
):
    assert start_rule_holds(lost, settled, error, moved) is holds


def _told_one_metre_off(saved_map, layout):
    """The layout's start moved 1 m: +x, else -x, +y, -y, the first the map has free."""
    offsets = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])
    told_poses = [np.asarray(layout.start) + offset for offset in offsets]
    free = _frozen(saved_map).free(np.array(told_poses)[:, :2], 0.2)
    assert free.any(), "no free pose 1 m from the start"
    return told_poses[int(np.argmax(free))]


def test_a_start_one_metre_off_is_lost_or_settles_on_the_truth_before_moving(saved):
    """Told a start 1 m from the truth, the loop does not drive on it: it is lost, or the filter
    finds the true pose while the robot stands still, and only then settles."""
    layout = _layout(MAP_SEED)
    loop = _build(saved, _told_one_metre_off(saved, layout))
    loop.go_to(_goals(saved, 1)[0])
    session = Session(layout, MAP_SEED)
    session.run(loop, PARAMS.settle_budget + 10, lambda loop: loop.halted or loop.settled)
    error = math.hypot(*(loop.pose[:2] - session.world.pose[:2])) if loop.settled else None
    assert start_rule_holds(loop.halted, loop.settled, error, session.moved), (
        f"status {loop.status}, error {error}, moved {session.moved}"
    )


def test_the_map_of_another_room_is_lost_without_moving(saved):
    """The map of another room: the scans never agree with it, so the loop never settles, never
    commands, and is lost at the budget."""
    world_layout = _layout(OTHER_SEED)
    loop = _build(saved, world_layout.start)
    loop.go_to(_goals(saved, 1)[0])
    session = Session(world_layout, MAP_SEED)
    commands, statuses = session.run(loop, 60, lambda loop: loop.halted)
    assert statuses[-1] == "lost" and len(statuses) == PARAMS.settle_budget
    assert commands == [STOP] * len(commands) and session.moved == 0.0


def test_a_kidnapped_robot_is_lost_within_ten_updates_and_stays_lost(saved):
    layout = _layout(MAP_SEED)
    loop = _build(saved, layout.start)
    places = _goals(saved, 200)
    start = np.asarray(layout.start)[:2]
    loop.go_to(places[np.argmax(np.hypot(*(places - start).T))])  # the farthest: still driving
    session = Session(layout, MAP_SEED)
    session.run(loop, 20)
    assert loop.status == "driving"
    here = session.world.pose[:2]
    far = np.hypot(*(places - here).T) > 1.5
    assert far.any(), "no place over 1.5 m away to carry the robot to"
    carried = np.array([*places[np.argmax(far)], 0.0])
    session.world = World(layout.arena, SENSOR, carried, (0, 0))
    _, statuses = session.run(loop, 10, lambda loop: loop.halted)
    assert statuses[-1] == "lost", f"still {statuses[-1]} after 10 updates"
    session.world = World(layout.arena, SENSOR, loop.pose, (0, 0))  # its estimate now true
    commands, statuses = session.run(loop, 5)
    assert commands == [STOP] * 5 and statuses == ["lost"] * 5, "lost for good"


def test_a_goal_inside_the_inflation_band_with_footprint_clearance_is_accepted_and_reached(saved):
    """A "here" mark: a place where the robot stood, closer to an obstacle than the planner's
    widest inflation but clear of its footprint. The navigator drives to the nearest free cell
    within its goal tolerance."""
    layout = _layout(MAP_SEED)
    frozen = _frozen(saved)
    widest = max(NAVIGATOR.inflations(saved.resolution))
    points = np.random.default_rng(1).uniform(0.3, 4.7, size=(20000, 2))
    band = frozen.free(points, NAVIGATOR.robot_radius + 0.02) & ~frozen.free(points, widest)
    candidates = points[band]
    start = np.asarray(layout.start)[:2]
    far = np.hypot(*(candidates - start).T) > 1.0
    assert far.any(), "no band goal over 1 m from the start"
    goal = candidates[np.argmax(far)]
    assert saved.place_problem(goal, NAVIGATOR.robot_radius) is None
    loop = _build(saved, layout.start)
    assert loop.go_to(goal) is None
    session = Session(layout, MAP_SEED)
    _, statuses = session.run(loop, 400, _ended)
    assert statuses[-1] == "reached"


def test_build_refuses_a_sensor_with_cones(saved):
    with pytest.raises(ValueError, match="cone|ray"):
        MapNavigator.build(
            saved,
            hc_sr04(),
            WheelOdometry(),
            _layout(MAP_SEED).start,
            NAVIGATOR,
            FOLLOWER,
            rng=np.random.default_rng(0),
        )


# ---------------------------------------------------------------------------
# MapNavigator through a scripted localizer
# ---------------------------------------------------------------------------


class ScriptedLocalizer:
    """A localizer whose estimates the test scripts, on a real frozen map. ``predict`` moves the
    estimate by the travel's mean along x; ``update`` takes the next scripted estimate, if any."""

    def __init__(self, range_map, start, estimates=()):
        self.range_map = range_map
        self._pose = np.array(start, dtype=float)
        self._estimates = [np.array(e, dtype=float) for e in estimates]
        self.predicted = 0
        self.updated = 0

    @property
    def pose(self):
        return self._pose.copy()

    @property
    def covariance(self):
        return np.eye(3) * 1e-4

    def predict(self, wheel_travel):
        self.predicted += 1
        self._pose = self._pose + [float(np.mean(wheel_travel)), 0.0, 0.0]

    def update(self, readings):
        del readings
        self.updated += 1
        if self._estimates:
            self._pose = self._estimates.pop(0)
        return "update"


def _scripted(saved_map, start, estimates=(), **params):
    localizer = ScriptedLocalizer(_frozen(saved_map), start, estimates)
    world_map = OccupancyMap(
        saved_map.grid(SENSOR), box=saved_map.planning_box, unknown_blocked=True
    )
    loop = MapNavigator(
        localizer, world_map, NAVIGATOR, FOLLOWER, params=MapNavigatorParams(**params)
    )
    return loop, localizer


def _scan(layout, pose, seed=0):
    readings, _ = SENSOR.read(layout.arena, pose, np.random.default_rng(seed))
    return readings


def _straight_run(layout, length):
    """Poses 0.05 m apart along a free straight line of ``length`` m on ``layout``, heading +x,
    found by search: the scripted robot drives along it."""
    for y in np.arange(0.5, 4.5, 0.05):
        for x0 in np.arange(0.4, 4.6 - length, 0.1):
            xs = np.arange(x0, x0 + length + 1e-9, 0.05)
            poses = np.column_stack([xs, np.full_like(xs, y), np.zeros_like(xs)])
            try:
                for pose in poses:
                    World(layout.arena, SENSOR, pose, (0, 0), robot_radius=0.4)
            except ValueError:
                continue
            return poses
    raise AssertionError("no free straight run")  # pragma: no cover


TRAVEL = np.array([0.05, 0.05])


def test_the_scripted_loop_settles_on_true_estimates_and_drives(saved):
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.0)
    loop, localizer = _scripted(saved, run[0], [run[0]] * 3)
    loop.go_to(run[-1][:2])
    commands = [loop.step(TRAVEL, _scan(layout, run[0], k)) for k in range(3)]
    assert commands[:2] == [STOP, STOP] and commands[2] != STOP
    assert localizer.predicted == 2 and localizer.updated == 3, "no predict on the first step"


def test_command_called_alone_is_zero_while_settling(saved):
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.0)
    loop, _ = _scripted(saved, run[0], [run[0]] * 3)
    loop.go_to(run[-1][:2])
    assert not loop.perceive(TRAVEL, _scan(layout, run[0]))
    assert loop.command() == STOP and loop.status == "settling"


@pytest.mark.parametrize(
    "move, replans",
    [(0.22, True), (0.19, False)],
    ids=["past-the-window", "inside-it"],
)
def test_a_jump_past_the_followers_window_replans_from_the_estimate_before_the_step(
    saved, move, replans
):
    """The window is 0.20 m, measured from the estimate before the step, not from this step's
    prediction: the prediction moves 0.05 m, so a 0.22 m jump is only 0.17 m from it, and a
    loop that remembered the prediction would not replan. Below the lost limit (0.5 m), a jump
    replans and drives on."""
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.5)
    settle = [run[0]] * 3
    jumped = run[0] + [move, 0.0, 0.0]
    loop, _ = _scripted(saved, run[0], settle + [jumped])
    loop.go_to(run[-1][:2])
    for k in range(3):
        loop.step(TRAVEL, _scan(layout, run[0], k))
    plans = loop.navigator.plans
    command = loop.step(TRAVEL, _scan(layout, jumped, 3))
    assert (loop.navigator.plans == plans + 1) is replans
    assert not loop.halted and command != STOP


def test_an_estimate_that_jumps_past_the_lost_limit_is_lost(saved):
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.5)
    jumped = run[0] + [JUMP + 0.05, 0.0, 0.0]
    loop, localizer = _scripted(saved, run[0], [run[0]] * 3 + [jumped])
    loop.go_to(run[-1][:2])
    for k in range(3):
        loop.step(TRAVEL, _scan(layout, run[0], k))
    assert loop.step(TRAVEL, _scan(layout, jumped, 3)) == STOP
    assert loop.halted and loop.status == "lost"
    assert loop.step(TRAVEL, _scan(layout, jumped, 4)) == STOP
    assert localizer.updated == 4, "a lost loop runs the filter no more"


def test_the_check_judges_the_estimate_not_the_truth(saved):
    """The robot stands where the scan is taken, but the localizer's estimate is 1 m off: the map
    does not explain the scan at the estimate, so the loop never settles."""
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.0)
    wrong = run[0] + [0.0, 1.0, 0.0]
    loop, _ = _scripted(saved, wrong, [wrong] * 60)
    for k in range(PARAMS.settle_budget):
        assert loop.step(TRAVEL, _scan(layout, run[0], k)) == STOP
    assert loop.halted
    assert loop.last_share is not None and loop.last_share < PARAMS.settle_min


def test_the_arrival_latch_is_the_drives(saved):
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 0.4)
    near, beside = run[-1] - [0.1, 0.0, 0.0], run[-1] - [0.3, 0.0, 0.0]
    loop, _ = _scripted(saved, run[0], [run[0]] * 3 + [near, beside, beside])
    loop.go_to(run[-1][:2])
    for k in range(3):
        loop.step(TRAVEL, _scan(layout, run[0], k))
    assert loop.step(TRAVEL, _scan(layout, near, 3)) == STOP and loop.status == "reached"
    assert loop.step(TRAVEL, _scan(layout, beside, 4)) == STOP and loop.reached
    loop.go_to(run[-1][:2])
    assert loop.step(TRAVEL, _scan(layout, beside, 5)) != STOP, "the same goal again drives"


def test_build_plans_with_the_unobserved_cells_blocked(saved):
    """The ring of never-scanned cells around an island blocks the planner of a built loop."""
    layout = _layout(MAP_SEED)
    goal = _straight_run(layout, 1.5)[-1][:2]
    island = _hidden(saved, goal, 0.25, 0.45)
    loop = _build(island, layout.start)
    grid = loop.world_map.grid(min(NAVIGATOR.inflations(saved.resolution)))
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = goal + 0.35 * np.column_stack([np.cos(angles), np.sin(angles)])
    on_the_saved_map = OccupancyMap(saved.grid(SENSOR), box=saved.planning_box)
    narrowest = on_the_saved_map.grid(min(NAVIGATOR.inflations(saved.resolution)))
    open_there = [xy for xy in ring if not narrowest.blocked[narrowest.cell_of(xy)]]
    assert len(open_there) >= 4, "the ring crosses open floor on the saved map"
    assert all(grid.blocked[grid.cell_of(xy)] for xy in open_there)


def test_a_goal_behind_unobserved_cells_is_no_path_and_zero_without_turning(saved):
    """An island of observed cells ringed by unobserved ones: the place is fine, the planner
    (unknown blocked) finds no way in, and on a frozen map the loop stops rather than turn."""
    layout = _layout(MAP_SEED)
    run = _straight_run(layout, 1.5)
    goal = run[-1][:2]
    island = _hidden(saved, goal, 0.25, 0.45)
    loop, _ = _scripted(island, run[0], [run[0]] * 4)
    assert loop.go_to(goal) is None, "the place itself is observed and clear"
    commands = [loop.step(TRAVEL, _scan(layout, run[0], k)) for k in range(4)]
    assert loop.status == "no_path"
    assert commands[2:] == [STOP, STOP], "zero, not the navigator's rescan turn"


def _ruled_out(saved_map):
    """``saved_map`` with a free place hidden, and by problem a place off it, in an occupied
    cell and the hidden one."""
    free = _goals(saved_map, 1)[0]
    occupied = np.argwhere(saved_map.log_odds > 0.0)
    places = {
        "off": (saved_map.planning_box[2] + 0.5, 1.0),
        "obstacle": tuple(
            np.array(saved_map.origin)
            + (occupied[len(occupied) // 2][::-1] + 0.5) * saved_map.resolution
        ),
        "unscanned": tuple(free),
    }
    return _hidden(saved_map, free, 0.0, 0.1), places


@pytest.mark.parametrize(
    "where, problem",
    [("off", "off_map"), ("obstacle", "occupied"), ("unscanned", "unobserved")],
)
def test_go_to_refuses_a_place_the_map_rules_out_and_sets_no_goal(saved, where, problem):
    layout = _layout(MAP_SEED)
    hidden, places = _ruled_out(saved)
    loop, _ = _scripted(hidden, layout.start)
    assert loop.go_to(places[where]) == problem
    assert loop.navigator.goal is None and loop.status == "settling"


def test_go_to_refuses_a_place_too_close_for_the_footprint(saved):
    loop, _ = _scripted(saved, _layout(MAP_SEED).start)
    box = saved.planning_box
    assert loop.go_to((box[0] + NAVIGATOR.robot_radius / 2, 2.5)) == "too_close"


def test_explained_share_is_the_share_of_usable_beams_the_map_explains(saved):
    layout = _layout(MAP_SEED)
    frozen = _frozen(saved)
    pose = np.asarray(layout.start)
    readings = _scan(layout, pose)
    assert explained_share(frozen, pose, readings, 0.10) > 0.95
    assert explained_share(frozen, pose + [1.0, 0.0, 0.0], readings, 0.10) < 0.85
    assert explained_share(frozen, pose, np.full(360, np.nan), 0.10) is None


def test_a_beam_is_explained_only_strictly_under_the_distance(saved):
    """At an estimate 0.15 m off, the residuals spread over the distance: the share counts the
    beams whose residual is strictly under it, and no others."""
    layout = _layout(MAP_SEED)
    frozen = _frozen(saved)
    pose = np.asarray(layout.start)
    readings = _scan(layout, pose)
    off = pose + [0.15, 0.0, 0.0]
    beams = np.flatnonzero(np.isfinite(readings) & (readings < SENSOR.max_range))
    residuals = np.abs(frozen.beam_residuals(off, readings[beams], beams)[0])
    share = explained_share(frozen, off, readings, 0.10)
    assert 0.0 < share < 1.0
    assert share == pytest.approx(np.mean(residuals < 0.10))


# ---------------------------------------------------------------------------
# Whether a later session can go to a place: the checks a place is saved with
# ---------------------------------------------------------------------------


def _refusal(saved_map, start, xy):
    return place_refusal(saved_map, SENSOR, start, xy, NAVIGATOR, FOLLOWER)


def test_the_planning_map_is_the_one_build_plans_on(saved):
    layout = _layout(MAP_SEED)
    built = _build(saved, layout.start).world_map
    made = planning_map(saved, SENSOR)
    assert made.box == built.box == saved.planning_box
    for inflation in NAVIGATOR.inflations(saved.resolution):
        np.testing.assert_array_equal(made.grid(inflation).blocked, built.grid(inflation).blocked)


def test_a_place_the_loop_can_plan_to_from_the_start_is_not_refused(saved):
    layout = _layout(MAP_SEED)
    goal = _goals(saved, 1)[0]
    assert _refusal(saved, layout.start, goal) is None


def test_the_start_itself_is_not_refused(saved):
    """Within the arrival radius of the start the drive has arrived: nothing to plan."""
    start = np.asarray(_layout(MAP_SEED).start)
    assert _refusal(saved, start, start[:2]) is None


@pytest.mark.parametrize(
    "where, problem",
    [("off", "off_map"), ("obstacle", "occupied"), ("unscanned", "unobserved")],
)
def test_a_place_the_map_rules_out_is_refused_with_go_tos_problem(saved, where, problem):
    hidden, places = _ruled_out(saved)
    assert _refusal(hidden, _layout(MAP_SEED).start, places[where]) == problem


def test_a_place_ringed_by_unscanned_cells_is_unreachable(saved):
    """The place itself is observed and clear, but the planner of the loop that would drive there
    (unknown cells blocked) finds no way in from the start: refused, not saved to fail later."""
    layout = _layout(MAP_SEED)
    goal = _straight_run(layout, 1.5)[-1][:2]
    island = _hidden(saved, goal, 0.25, 0.45)
    assert island.place_problem(goal, NAVIGATOR.robot_radius) is None
    assert _refusal(island, layout.start, goal) == UNREACHABLE == "unreachable"
    assert _refusal(saved, layout.start, goal) is None, "reachable on the map without the ring"


def test_a_place_closer_to_the_box_than_the_footprint_is_too_close(saved):
    box = saved.planning_box
    near = (box[0] + NAVIGATOR.robot_radius / 2, 2.5)
    assert _refusal(saved, _layout(MAP_SEED).start, near) == "too_close"
