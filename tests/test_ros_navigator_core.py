"""rl_ros.navigator_core: the navigator node's logic over rl_navigation.autonomy, with no ROS and
no clock: odometry paired with each scan by its stamp, the goal, the modes, the watchdog and the
lost rules.

Runs with ``--noconftest`` (no tests/helpers.py import), as the Packages job's NumPy-floor leg runs it.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from rl_navigation.planning import Command, tuned_params
from rl_navigation.planning.explorer import ExplorerParams
from rl_navigation.sim import lidar
from rl_ros.convert import compose
from rl_ros.messages import Goal, Odom, Scan
from rl_ros.navigator_core import (
    ExploreMode,
    NavigateMode,
    NavigatorCore,
    NavigatorCoreParams,
    build_mode,
)

MS = 1_000_000  # nanoseconds
STOP = Command(0.0, 0.0)
DRIVE = Command(0.3, 0.1)
START = (1.0, 2.0, 0.5)
ARENA = (5.0, 4.0)
BEAMS = 8


def _params(**kwargs):
    return NavigatorCoreParams(**{"start_pose": START, "arena_size": ARENA, **kwargs})


def _scan(stamp_ms, beams=BEAMS, ranges=None):
    ranges = np.full(beams, 1.5) if ranges is None else np.asarray(ranges, dtype=float)
    return Scan(stamp_ms * MS, 0.0, 2.0 * math.pi / beams, 0.05, 4.0, ranges)


def _odom(stamp_ms, x=0.0, y=0.0, yaw=0.0):
    return Odom(stamp_ms * MS, np.array([x, y, yaw]))


class FakeMode:
    """A mode that records what it was given and drives at ``DRIVE``; its loop holds a fixed
    SLAM pose, so the outputs can be checked."""

    def __init__(self, sensor, params):
        self.sensor, self.params = sensor, params
        self.steps = []
        self.goals = []
        self.pose = np.array([2.0, 1.0, 0.3])
        self.loop = SimpleNamespace(
            pose=self.pose,
            covariance=np.eye(3) * 1e-4,
            navigator=SimpleNamespace(path=np.array([[2.0, 1.0], [3.0, 1.0]])),
            world_map=SimpleNamespace(version=4),
        )
        self.status = "following"

    def set_goal(self, goal):
        self.goals.append(np.asarray(goal, dtype=float))

    def step(self, wheel_travel, readings):
        self.steps.append((np.asarray(wheel_travel, dtype=float), np.asarray(readings)))
        return DRIVE


def _core(**kwargs):
    made = []

    def factory(sensor, params):
        made.append(FakeMode(sensor, params))
        return made[-1]

    return NavigatorCore(_params(**kwargs), loop_factory=factory), made


# ---------------------------------------------------------------------------
# Odometry paired with the scan by stamp
# ---------------------------------------------------------------------------


def test_a_scan_waits_for_odometry_at_its_stamp_then_steps():
    core, made = _core()
    assert core.on_odometry(_odom(0), now_ns=0) is None
    assert core.on_scan(_scan(100), now_ns=100 * MS) is None, "no odometry at 100 ms yet"
    assert made[0].steps == []
    output = core.on_odometry(_odom(100, x=0.05), now_ns=105 * MS)
    assert output is not None and output.command == DRIVE and output.stamp_ns == 100 * MS
    assert len(made[0].steps) == 1


def test_the_first_step_gives_no_travel():
    core, made = _core()
    core.on_odometry(_odom(0, x=3.0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    np.testing.assert_array_equal(made[0].steps[0][0], [0.0, 0.0])


def test_odometry_faster_than_the_scans_is_interpolated_at_the_scans_stamp():
    """Odometry every 30 ms, speeding up along x; the scan at 100 ms lies between the poses at 90
    ms (0.06 m) and 120 ms (0.12 m), so the travel since the scan at 0 is 0.08 m on each wheel
    (bracketed by 0 and 120 ms instead, it would be 0.1 m)."""
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    for t, x in ((30, 0.01), (60, 0.03), (90, 0.06), (120, 0.12)):
        core.on_odometry(_odom(t, x=x), now_ns=t * MS)
    output = core.on_scan(_scan(100), now_ns=125 * MS)
    assert output is not None
    np.testing.assert_allclose(made[0].steps[1][0], [0.08, 0.08], atol=1e-12)


def test_map_to_odom_uses_the_odometry_pose_at_the_scans_stamp():
    core, made = _core()
    core.on_odometry(_odom(0, x=0.1, yaw=0.2), now_ns=0)
    core.on_odometry(_odom(100, x=0.2, y=0.1, yaw=0.4), now_ns=100 * MS)
    output = core.on_scan(_scan(50), now_ns=110 * MS)
    at_stamp = np.array([0.15, 0.05, 0.3])
    np.testing.assert_allclose(compose(output.map_to_odom, at_stamp), made[0].pose, atol=1e-12)


def test_a_scan_with_no_odometry_within_one_period_is_dropped():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(200), now_ns=200 * MS)
    assert core.on_tick(now_ns=299 * MS) is not None  # nothing has stepped: zero, but still held
    assert core.on_odometry(_odom(200), now_ns=299 * MS) is not None, "within the period: steps"
    core.on_scan(_scan(300), now_ns=300 * MS)
    core.on_tick(now_ns=401 * MS)
    assert core.on_odometry(_odom(300), now_ns=402 * MS) is None, "held longer than a period"
    assert core.dropped["no_odometry"] == 1 and len(made[0].steps) == 1


def test_a_scan_waits_for_its_odometry_for_exactly_one_period():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(200), now_ns=200 * MS)
    assert core.on_odometry(_odom(200), now_ns=300 * MS) is not None, "a period to the ns: steps"
    assert core.dropped["no_odometry"] == 0 and len(made[0].steps) == 1


def test_a_scan_older_than_the_odometry_buffer_is_dropped():
    core, _ = _core(odom_buffer=0.5)
    for t in range(0, 1001, 100):
        core.on_odometry(_odom(t), now_ns=t * MS)
    assert core.on_scan(_scan(200), now_ns=1000 * MS) is None
    assert core.dropped["no_odometry"] == 1


def test_after_a_scan_too_old_for_the_buffer_the_next_travel_spans_from_the_last_stepped_one():
    core, made = _core(odom_buffer=0.5)
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    for t in range(100, 1001, 100):
        core.on_odometry(_odom(t, x=0.04 * t / 100), now_ns=t * MS)
    assert core.on_scan(_scan(200), now_ns=1000 * MS) is None  # older than the buffer
    assert core.on_scan(_scan(1000), now_ns=1000 * MS) is not None
    np.testing.assert_allclose(made[0].steps[1][0], [0.4, 0.4], atol=1e-12)


@pytest.mark.parametrize("pose", [[math.nan, 0.0, 0.0], [0.0, math.inf, 0.0], [0.0, 0.0, math.nan]])
def test_odometry_that_is_not_finite_is_dropped(pose):
    """A NaN pose passes the jump check (NaN > x is False) and would reach SLAM's prediction."""
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    assert core.on_odometry(Odom(100 * MS, np.array(pose)), now_ns=100 * MS) is None
    assert core.dropped["odometry_not_finite"] == 1
    core.on_odometry(_odom(100, x=0.05), now_ns=100 * MS)
    assert core.on_scan(_scan(100), now_ns=100 * MS) is not None
    np.testing.assert_allclose(made[0].steps[1][0], [0.05, 0.05], atol=1e-12)
    assert core.status != "lost"


def test_a_scan_no_newer_than_the_last_is_dropped():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_odometry(_odom(100), now_ns=100 * MS)
    core.on_scan(_scan(100), now_ns=100 * MS)
    assert core.on_scan(_scan(100), now_ns=101 * MS) is None
    assert core.on_scan(_scan(50), now_ns=102 * MS) is None
    assert core.dropped["out_of_order"] == 2 and len(made[0].steps) == 1


def test_a_scan_of_another_geometry_is_dropped():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_odometry(_odom(100), now_ns=100 * MS)
    core.on_scan(_scan(0), now_ns=0)
    assert core.on_scan(_scan(100, beams=BEAMS + 1), now_ns=100 * MS) is None
    assert core.dropped["geometry"] == 1 and len(made[0].steps) == 1
    assert made[0].sensor.num_readings == BEAMS, "the first scan's geometry is the sensor model"


def test_the_travel_accumulates_across_a_dropped_scan():
    core, made = _core()
    for t, x in ((0, 0.0), (100, 0.05), (200, 0.1)):
        core.on_odometry(_odom(t, x=x), now_ns=t * MS)
    core.on_scan(_scan(0), now_ns=0)
    core.on_scan(_scan(100, beams=BEAMS + 1), now_ns=200 * MS)  # dropped
    core.on_scan(_scan(200), now_ns=200 * MS)
    np.testing.assert_allclose(made[0].steps[1][0], [0.1, 0.1], atol=1e-12)


def test_a_newer_scan_replaces_one_still_waiting():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(40), now_ns=40 * MS)
    core.on_scan(_scan(80), now_ns=80 * MS)
    core.on_odometry(_odom(100), now_ns=100 * MS)
    assert len(made[0].steps) == 1 and core.dropped["superseded"] == 1


def test_out_of_order_odometry_is_ignored():
    core, made = _core()
    core.on_odometry(_odom(100, x=0.05), now_ns=100 * MS)
    core.on_odometry(_odom(50, x=9.0), now_ns=101 * MS)
    core.on_scan(_scan(100), now_ns=102 * MS)
    assert core.status == "following" and core.dropped["odometry_out_of_order"] == 1
    assert len(made[0].steps) == 1


# ---------------------------------------------------------------------------
# Readings, outputs and the scan period
# ---------------------------------------------------------------------------


def test_the_mode_gets_the_scans_readings_with_unusable_ones_as_nan_and_the_count_is_output():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    ranges = [1.0, -math.inf, math.inf, 2.0, 0.5, 0.5, -math.inf, 3.0]
    output = core.on_scan(_scan(0, ranges=ranges), now_ns=0)
    np.testing.assert_array_equal(
        made[0].steps[0][1], [1.0, math.nan, math.nan, 2.0, 0.5, 0.5, math.nan, 3.0]
    )
    assert output.too_close == 2


def test_the_output_carries_the_loops_estimate_plan_and_map_version():
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    output = core.on_scan(_scan(0), now_ns=0)
    np.testing.assert_array_equal(output.pose, made[0].pose)
    np.testing.assert_array_equal(output.covariance, np.eye(3) * 1e-4)
    np.testing.assert_array_equal(output.path, [[2.0, 1.0], [3.0, 1.0]])
    assert output.map_version == 4 and output.status == "following"


def test_a_scan_period_far_from_the_control_period_is_warned_about():
    core, _ = _core(control_period=0.1)
    for k in range(6):
        core.on_odometry(_odom(150 * k), now_ns=150 * k * MS)
        core.on_scan(_scan(150 * k), now_ns=150 * k * MS)
    assert "0.15" in core.period_warning()
    fine, _ = _core(control_period=0.1)
    for k in range(6):
        fine.on_odometry(_odom(110 * k), now_ns=110 * k * MS)
        fine.on_scan(_scan(110 * k), now_ns=110 * k * MS)
    assert fine.period_warning() is None, "10 % off is within 20 %"


# ---------------------------------------------------------------------------
# Stop wins: the watchdog and the lost rules
# ---------------------------------------------------------------------------


def test_before_any_scan_the_watchdog_commands_zero():
    core, _ = _core()
    assert core.on_tick(now_ns=0) == STOP and core.status == "starting"


def test_the_watchdog_stops_at_scan_timeout_and_not_before_then_a_scan_resumes():
    core, _ = _core(scan_timeout=0.3)
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    assert core.on_tick(now_ns=299 * MS) is None and core.status == "following"
    assert core.on_tick(now_ns=300 * MS) == STOP and core.status == "stale"
    core.on_odometry(_odom(400), now_ns=400 * MS)
    output = core.on_scan(_scan(400), now_ns=400 * MS)
    assert output.command == DRIVE and core.status == "following"
    assert core.on_tick(now_ns=500 * MS) is None


def test_the_watchdog_deadline_is_the_last_stepped_scans_receipt_plus_scan_timeout():
    core, _ = _core(scan_timeout=0.3)
    assert core.watchdog_deadline() is None  # nothing stepped: the tick zeroes already
    core.on_odometry(_odom(0), now_ns=10 * MS)
    core.on_scan(_scan(0), now_ns=40 * MS)  # received at 40 ms, stepped then
    assert core.watchdog_deadline() == 340 * MS
    assert core.on_tick(now_ns=core.watchdog_deadline()) == STOP


def test_the_watchdog_measures_from_when_the_scan_was_received_not_its_stamp():
    core, _ = _core(scan_timeout=0.3)
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=250 * MS)  # a late scan
    assert core.on_tick(now_ns=549 * MS) is None
    assert core.on_tick(now_ns=550 * MS) == STOP


def test_scans_without_odometry_stop_the_robot_through_the_watchdog():
    core, _ = _core(scan_timeout=0.3)
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    for t in (100, 200, 300):
        core.on_scan(_scan(t), now_ns=t * MS)  # their odometry never comes
        core.on_tick(now_ns=t * MS + 50 * MS)
    assert core.on_tick(now_ns=350 * MS) == STOP


def test_an_odometry_jump_means_lost_for_good():
    """0.5 m/s for 0.1 s is 0.05 m, plus the 0.05 m margin: a 0.2 m jump is a restarted base."""
    core, made = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    core.on_odometry(_odom(100, x=0.2), now_ns=100 * MS)
    output = core.on_scan(_scan(100), now_ns=100 * MS)
    assert output.command == STOP and core.status == "lost"
    assert len(made[0].steps) == 1, "the loop is stepped no more"
    core.on_odometry(_odom(200, x=0.2), now_ns=200 * MS)
    assert core.on_scan(_scan(200), now_ns=200 * MS).command == STOP and core.status == "lost"


@pytest.mark.parametrize("gap_ms", [100, 300])
def test_a_move_within_the_speed_and_margin_is_no_jump(gap_ms):
    """Under the cap (0.4 s with the defaults) the allowance is ``v_max`` for the gap, plus
    ``jump_margin``: a move 1 cm short of it is no jump."""
    params = _params()
    move = params.v_max * gap_ms / 1000 + params.jump_margin - 0.01
    core, _ = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_odometry(_odom(gap_ms, x=move), now_ns=gap_ms * MS)
    assert core.on_scan(_scan(gap_ms), now_ns=gap_ms * MS).command == DRIVE


@pytest.mark.parametrize("scan_first", [False, True], ids=["odometry_first", "scan_first"])
def test_a_restarted_base_after_a_long_gap_is_lost_before_any_command(scan_first):
    """TESTING.md ROS-3, 2027-01-01: the bridge down 6.2 s, its odometry back at its origin 2.2 m
    away. Uncapped, 0.5 m/s for 6.2 s allowed 3.15 m, and the restarted bridge got commands. The
    restarted scan may come before its odometry (it waits) or after it."""
    core, made = _core()
    core.on_odometry(_odom(0, x=2.2), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    if scan_first:
        assert core.on_scan(_scan(6200), now_ns=6200 * MS) is None, "it waits for its odometry"
        output = core.on_odometry(_odom(6200), now_ns=6200 * MS)
    else:
        assert core.on_odometry(_odom(6200), now_ns=6200 * MS) is None
        output = core.on_scan(_scan(6200), now_ns=6200 * MS)
    assert output.command == STOP and core.status == "lost"
    assert len(made[0].steps) == 1, "the loop is stepped no more"


@pytest.mark.parametrize(("excess", "lost"), [(0.01, True), (-0.01, False)])
def test_after_any_gap_the_allowance_is_capped_at_the_timeout_and_one_period(excess, lost):
    """Without odometry no scan steps, and the watchdog zeroes ``scan_timeout`` after the last
    stepped scan: after a 5 s gap a move may span ``v_max`` for ``scan_timeout`` plus one
    ``control_period`` of slack, plus ``jump_margin`` (0.25 m with the defaults)."""
    params = _params()
    allowance = params.v_max * (params.scan_timeout + params.control_period) + params.jump_margin
    core, _ = _core()
    core.on_odometry(_odom(0), now_ns=0)
    core.on_odometry(_odom(5000, x=allowance + excess), now_ns=5000 * MS)
    assert (core.status == "lost") is lost


# ---------------------------------------------------------------------------
# Goals
# ---------------------------------------------------------------------------


def test_a_goal_in_the_map_frame_inside_the_arena_goes_to_the_mode():
    core, made = _core()
    assert core.on_goal(Goal("map", 3.0, 1.0)) is None, "a goal before the first scan is held"
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    assert core.on_goal(Goal("map", 4.0, 3.5)) is None
    np.testing.assert_array_equal(np.array(made[0].goals), [[3.0, 1.0], [4.0, 3.5]])


@pytest.mark.parametrize(
    "goal, reason",
    [
        (Goal("odom", 3.0, 1.0), "frame"),
        (Goal("map", 5.5, 1.0), "arena"),
        (Goal("map", 1.0, -0.1), "arena"),
        (Goal("map", math.nan, 1.0), "arena"),
    ],
)
def test_a_goal_in_another_frame_or_outside_the_arena_is_rejected(goal, reason):
    core, made = _core()
    assert reason in core.on_goal(goal)
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    assert made[0].goals == []


def test_an_exploring_navigator_ignores_goals():
    core, made = _core(mode="explore")
    core.on_odometry(_odom(0), now_ns=0)
    core.on_scan(_scan(0), now_ns=0)
    assert "explor" in core.on_goal(Goal("map", 3.0, 1.0))
    assert made[0].goals == []


# ---------------------------------------------------------------------------
# The params and the modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"mode": "wander"}, "mode"),
        ({"control_period": 0.0}, "control_period"),
        ({"scan_timeout": -1.0}, "scan_timeout"),
        ({"odom_buffer": 0.0}, "odom_buffer"),
        ({"jump_margin": -0.1}, "jump_margin"),
        ({"goal_radius": 0.0}, "goal_radius"),
        ({"v_max": math.nan}, "v_max"),
        ({"arena_size": (5.0, 0.0)}, "arena_size"),
    ],
)
def test_the_params_refuse_bad_values(kwargs, field):
    with pytest.raises(ValueError, match=field):
        _params(**kwargs)


class SpyLoop:
    """A SlamNavigator stand-in that records the order of perceive, retarget and command."""

    def __init__(self, ready=True):
        self.calls = []
        self.ready, self.halted, self.reached = ready, False, False
        self.navigator = SimpleNamespace(goal=None, status="following", retarget=self._retarget)

    def _retarget(self, goal):
        self.calls.append(("retarget", tuple(goal)))
        self.navigator.goal = np.asarray(goal)

    def perceive(self, wheel_travel, readings):
        self.calls.append(("perceive",))
        return self.ready

    def command(self):
        self.calls.append(("command",))
        return DRIVE


def test_navigate_mode_retargets_between_perceive_and_command_once_per_new_goal():
    loop = SpyLoop()
    mode = NavigateMode(loop)
    mode.set_goal([3.0, 1.0])
    assert mode.step([0.0, 0.0], np.ones(4)) == DRIVE
    mode.step([0.0, 0.0], np.ones(4))
    assert loop.calls == [
        ("perceive",),
        ("retarget", (3.0, 1.0)),
        ("command",),
        ("perceive",),
        ("command",),
    ], "a retarget drops the plan, so it happens only for a new goal"


def test_navigate_mode_commands_zero_while_the_loop_may_not_command():
    loop = SpyLoop(ready=False)
    mode = NavigateMode(loop)
    assert mode.step([0.0, 0.0], np.ones(4)) == STOP
    assert ("command",) not in loop.calls


@pytest.mark.parametrize(
    "state, status",
    [
        ({"ready": False}, "starting"),
        ({"halted": True}, "lost"),
        ({"reached": True}, "reached"),
        ({"goal": None}, "idle"),
        ({}, "following"),
    ],
)
def test_navigate_modes_status(state, status):
    loop = SpyLoop(ready=state.get("ready", True))
    loop.halted = state.get("halted", False)
    loop.reached = state.get("reached", False)
    loop.navigator.goal = state.get("goal", np.array([1.0, 1.0]))
    assert NavigateMode(loop).status == status


def test_build_mode_navigates_with_the_tuned_settings_and_the_goal_radius():
    params = _params(goal_radius=0.25, v_max=0.4, omega_max=1.5, control_period=0.2)
    mode = build_mode(lidar(num_beams=36), params)
    assert isinstance(mode, NavigateMode)
    expected_navigator, expected_follower = tuned_params(0.4, 1.5, 0.2)
    navigator = mode.loop.navigator
    assert navigator.params == expected_navigator
    assert navigator.follower_params == expected_follower
    assert mode.loop.params.goal_radius == 0.25 and navigator.goal is None
    np.testing.assert_allclose(mode.loop.pose, START)


def test_build_mode_explores_without_a_goal_radius():
    mode = build_mode(lidar(num_beams=36), _params(mode="explore"))
    assert isinstance(mode, ExploreMode)
    assert mode.loop.params.goal_radius is None and mode.status == "starting"
    with pytest.raises(ValueError, match="explor"):
        mode.set_goal([1.0, 1.0])


@pytest.mark.parametrize("last_resort", [False, True])
def test_the_explorers_last_resort_is_off_unless_asked_for(last_resort):
    """It squeezes through gaps with about a centimetre to spare: not before the robot's tracking
    error is measured (the maintainer's choice, 2026-12-13)."""
    given = {"last_resort": True} if last_resort else {}
    mode = build_mode(lidar(num_beams=36), _params(mode="explore", **given))
    area = mode.explorer.params.last_resort_area
    assert area == (ExplorerParams().last_resort_area if last_resort else None)
