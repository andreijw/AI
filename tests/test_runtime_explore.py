"""The robot runtime's exploring step: SLAM and the frontier explorer from a configured start pose
and arena, stepped on a grid of its own whatever the runner's period (``rl_hardware.runtime.explore``).

These run without MuJoCo: the scans and the wheel travel come from ``rl_navigation.sim`` on a seeded
layout, with a robot that moves exactly as commanded.
"""

import dataclasses
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.runtime import Sensors
from rl_hardware.runtime import explore as runtime_explore
from rl_hardware.runtime.executive import TaskEnd, TaskResult
from rl_hardware.runtime.explore import (
    HERE,
    HERE_STALE_TRAVEL,
    ROLL_OUT_LIMIT,
    ExploreStep,
    ExploreStepParams,
    ExploreTask,
    parse_place,
    save_exploration_map,
    slam_map,
)
from rl_hardware.runtime.navigation import (
    EXPLORE_PERIOD_NS,
    check_watchdog,
    navigation_params,
    speed_limits,
)
from rl_navigation.mapping.saved_map import SavedMap
from rl_navigation.planning import Command
from rl_navigation.sim.kinematics import unicycle_step
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, lidar
from rl_navigation.sim.streams import LAYOUT_STREAM
from tests.runtime_helpers import EndingSteering

MS = 1_000_000
LAYOUT_SEED = 10007
SENSOR = lidar(num_beams=ROBOT_LIDAR_BEAMS)
ODOMETRY = WheelOdometry(wheel_base=0.2, noise_per_metre=0.0)
DRIVE = DriveParams(
    max_wheel_speed=0.5,
    max_accel=1.0,
    watchdog_ns=500 * MS,
    period_ns=20 * MS,
    odometry=ODOMETRY,
)
RADIUS = 0.136  # about the packaged robot's footprint
FORWARD = Command(0.3, 0.0)


def layout():
    rng = np.random.default_rng(np.random.SeedSequence([LAYOUT_SEED, LAYOUT_STREAM]))
    return generate_layout(rng, LayoutParams())


def step_params(start=(1.0, 1.5, 0.0), arena_size=(3.0, 3.0), **overrides):
    values = {
        "start_pose": start,
        "arena_size": arena_size,
        "robot_radius": RADIUS,
        "drive": DRIVE,
    }
    values.update(overrides)
    return ExploreStepParams(**values)


class SpySteering:
    """Records each step's travel and scan and answers with ``command``; its status turns
    ``complete`` after ``steps_to_end`` steps (never by default)."""

    def __init__(self, command=FORWARD, steps_to_end=None):
        self.command = command
        self.steps_to_end = steps_to_end
        self.calls = []

    @property
    def status(self):
        if self.steps_to_end is not None and len(self.calls) >= self.steps_to_end:
            return "complete"
        return "exploring" if self.calls else "starting"

    def step(self, wheel_travel, readings):
        self.calls.append((np.array(wheel_travel, dtype=float), np.array(readings, dtype=float)))
        return self.command


def scan(value=1.0):
    return np.full(4, value)


def travel(left, right):
    return np.array([left, right])


def run_ticks(step, ticks):
    """Step ``step`` at each ``(now_ms, sensors)``; returns each tick's outputs."""
    return [step.step(now_ms * MS, sensors) for now_ms, sensors in ticks]


# --- Building ------------------------------------------------------------------------------------


def spy_slam_explorer(built):
    """A stand-in for ``SlamExplorer`` whose ``build`` records its arguments in ``built``."""

    def build(sensor, odometry, start, navigator, follower, arena_size, **kwargs):
        built.append(
            SimpleNamespace(
                sensor=sensor,
                odometry=odometry,
                start=np.asarray(start, dtype=float),
                navigator=navigator,
                follower=follower,
                arena_size=arena_size,
                explorer=kwargs["explorer"],
            )
        )
        return SpySteering()

    return SimpleNamespace(build=build)


def test_explore_step_builds_from_the_configured_start_and_arena_not_truth(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime_explore, "SlamExplorer", spy_slam_explorer(calls))
    params = step_params(start=(0.7, 2.1, 0.4), arena_size=(4.0, 5.0), max_steps=123)
    ExploreStep.build(SENSOR, ODOMETRY, params)
    (built,) = calls
    np.testing.assert_array_equal(built.start, [0.7, 2.1, 0.4], "the configured start pose")
    assert built.arena_size == (4.0, 5.0), "the configured arena, not the simulator's"
    assert built.sensor is SENSOR and built.odometry is ODOMETRY
    assert built.navigator.robot_radius == RADIUS, "the planner keeps the footprint clear"
    assert built.explorer.frontier.robot_radius == RADIUS, "the frontiers too"
    assert built.explorer.last_resort_area is None, "no last resort frontier"
    assert built.explorer.max_steps == 123
    assert (built.follower.v_max, built.follower.omega_max) == speed_limits(DRIVE)
    assert built.follower.dt == EXPLORE_PERIOD_NS / 1e9, "the follower is tuned for the step's grid"


def test_the_follower_is_tuned_for_a_grid_other_than_the_default(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime_explore, "SlamExplorer", spy_slam_explorer(calls))
    ExploreStep.build(SENSOR, ODOMETRY, step_params(period_ns=200 * MS))
    (built,) = calls
    assert built.follower.dt == 0.2, "a 200 ms grid needs a follower tuned for 0.2 s"


def test_a_built_explore_step_starts_its_estimate_at_the_configured_start():
    step = ExploreStep.build(SENSOR, ODOMETRY, step_params(start=(0.7, 2.1, 0.4)))
    np.testing.assert_allclose(step.steering.loop.pose, [0.7, 2.1, 0.4])
    assert step.status == "starting" and not step.ended


@pytest.mark.parametrize(
    ("field", "value"),
    [("period_ns", 0), ("period_ns", -1), ("scan_timeout_ns", 0), ("max_steps", 0)],
)
def test_explore_step_params_refuse_a_value_that_is_not_positive(field, value):
    with pytest.raises(ValueError, match=field):
        step_params(**{field: value})


def test_a_short_watchdog_is_refused():
    check_watchdog(dataclasses.replace(DRIVE, watchdog_ns=200 * MS))
    short = dataclasses.replace(DRIVE, watchdog_ns=199 * MS)
    with pytest.raises(ValueError, match=r"at least 200 ms, got 199 ms"):
        check_watchdog(short)
    with pytest.raises(ValueError, match=r"at least 200 ms, got 199 ms"):
        step_params(drive=short)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, (0.5, 2.0)),  # sqrt(2 * 1.0 * 0.15) = 0.548 > 0.5: the top speed; 2 * 0.5 / 0.2 = 5
        ({"max_accel": 0.25}, (math.sqrt(0.075), 2.0)),  # sqrt(2 * 0.25 * 0.15) = 0.274
        (
            {"max_wheel_speed": 0.15, "odometry": WheelOdometry(wheel_base=0.3)},
            (0.15, 1.0),  # 2 * 0.15 / 0.3 = 1.0 rad/s, a turn in place at the top wheel speed
        ),
    ],
)
def test_the_speed_limits_follow_the_drives_settings(overrides, expected):
    drive = dataclasses.replace(DRIVE, **overrides)
    assert speed_limits(drive) == pytest.approx(expected, rel=1e-12)


def test_slam_map_is_the_map_slam_has_built_and_none_for_another_steering():
    step = ExploreStep.build(SENSOR, ODOMETRY, step_params())
    world_map = step.steering.loop.world_map
    assert slam_map(step) == world_map.window_state, "the map SLAM builds, read when called"
    assert slam_map(ExploreStep(SpySteering(), step_params())) is None


def test_the_exploration_map_is_saved_in_the_arena_with_its_meta(tmp_path):
    step = ExploreStep.build(SENSOR, ODOMETRY, step_params())
    grid = step.steering.loop.slam.grid
    path = tmp_path / "room.npz"
    written = save_exploration_map(step, path, {"seed": 4})
    assert isinstance(written, SavedMap), "the map it saved, not a reason"
    saved = SavedMap.load(path)
    np.testing.assert_array_equal(saved.log_odds, grid.log_odds)
    np.testing.assert_array_equal(written.log_odds, grid.log_odds)
    assert saved.planning_box == (0.0, 0.0, 3.0, 3.0), "the configured arena"
    assert dict(saved.meta) == {"seed": 4}


@pytest.mark.parametrize(
    ("steering", "reason"),
    [
        (EndingSteering("lost"), "SLAM lost the robot"),
        (EndingSteering("complete"), "keeps no SLAM map"),
    ],
    ids=["lost", "not SLAM"],
)
def test_no_map_is_saved_from_a_lost_run_or_a_steering_without_one(tmp_path, steering, reason):
    path = tmp_path / "room.npz"
    assert reason in save_exploration_map(ExploreStep(steering, step_params()), path, {})
    assert not path.exists() and list(tmp_path.iterdir()) == [], "nothing written"


# --- Places saved with the map -------------------------------------------------------------------


def explored_step(max_steps=8, drive=DRIVE):
    """An exploring step on the layout that has ended (timed out after ``max_steps`` steps) with
    the room around its start mapped, its kinematic robot, and the next tick's time. SLAM reads
    the encoders with ``ODOMETRY`` whatever ``drive`` says."""
    room = layout()
    params = step_params(
        start=tuple(room.start),
        arena_size=(room.arena.width, room.arena.height),
        max_steps=max_steps,
        drive=drive,
    )
    step = ExploreStep.build(SENSOR, ODOMETRY, params)
    robot = Kinematic(room)
    tick = 0
    while not step.ended:
        robot.apply(step.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
        tick += 1
    return step, robot, tick


def drive_after_the_end(step, tick, left, right):
    """One tick of the wheels turning by ``left`` and ``right`` metres (rolling out, or the keys)."""
    step.step(tick * EXPLORE_PERIOD_NS, Sensors(wheel_travel=travel(left, right)))


def roll_out(step, tick, travels):
    """The wheels' travel tick by tick after the end; returns the next tick."""
    for left, right in travels:
        drive_after_the_end(step, tick, left, right)
        tick += 1
    return tick


def advanced(pose, distance, turn=0.0):
    """``pose`` moved ``distance`` along its heading, then turned on the spot by ``turn``."""
    x, y, theta = pose
    heading = (theta + turn + math.pi) % (2.0 * math.pi) - math.pi
    return (x + distance * math.cos(theta), y + distance * math.sin(theta), heading)


def test_here_is_saved_at_slams_estimate_when_exploring_ended(tmp_path):
    step, _, _ = explored_step()
    path = tmp_path / "room.npz"
    written = save_exploration_map(step, path, {}, places={"dock": HERE})
    assert isinstance(written, SavedMap), written
    end = step.steering.loop.pose
    assert SavedMap.load(path).places["dock"] == pytest.approx(tuple(end))


def test_a_place_given_by_its_pose_is_saved_as_given(tmp_path):
    step, _, _ = explored_step()
    x, y, _ = step.params.start_pose
    written = save_exploration_map(
        step, tmp_path / "room.npz", {}, places={"desk": (x + 0.3, y, 1.0)}
    )
    assert isinstance(written, SavedMap), written
    assert written.places["desk"] == pytest.approx((x + 0.3, y, 1.0))


@pytest.mark.parametrize(
    ("keys", "stale"),
    [
        ([(HERE_STALE_TRAVEL, -HERE_STALE_TRAVEL)], False),
        ([(HERE_STALE_TRAVEL + 0.01, 0.0)], True),
        ([(0.0, -(HERE_STALE_TRAVEL + 0.01))], True),
        ([(0.06, 0.06)], True),  # the approved plan's 5 cm, in numbers
        ([(0.03, 0.03), (-0.03, -0.03)], True),  # forth and back: 6 cm turned, none net
    ],
    ids=["at the bound", "left past it", "right past it", "both past it", "forth and back"],
)
def test_here_is_refused_once_either_wheel_has_turned_too_far_since_rest(tmp_path, keys, stale):
    """The keys drive after the robot came to rest: once either wheel has turned more than
    ``HERE_STALE_TRAVEL``, either way, ``here`` is stale."""
    step, _, tick = explored_step()
    tick = roll_out(step, tick, [(0.03, 0.03), (0.0, 0.0)])
    assert step.at_rest
    roll_out(step, tick, keys)
    path = tmp_path / "room.npz"
    result = save_exploration_map(step, path, {}, places={"dock": HERE})
    if stale:
        moved = f"{HERE_STALE_TRAVEL + 0.01:.2f} m"
        assert isinstance(result, str) and "would be stale" in result and moved in result
        assert list(tmp_path.iterdir()) == [], "nothing written"
    else:
        assert isinstance(result, SavedMap)


def test_here_is_where_the_robot_came_to_rest_after_rolling_out(tmp_path):
    """The exploration may end while the robot drives (rooms 10001, 10040 and 10044 rolled 0.05 to
    0.06 m): the roll-out to rest is not stale, and ``here`` is SLAM's end estimate advanced over it
    by the drive's own odometry, tick by tick. The encoders here are noise-free and the travel is
    straight, then a spin on the spot, so the rest pose is exact (1e-9)."""
    step, _, tick = explored_step()
    end = tuple(step.steering.loop.pose)
    spin = 0.05 * math.pi * ODOMETRY.wheel_base  # each wheel's travel for a 0.1 pi turn
    roll_out(step, tick, [(0.03, 0.03), (0.03, 0.03), (-spin, spin), (-spin, spin), (0.0, 0.0)])
    assert step.at_rest
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"dock": HERE})
    assert isinstance(result, SavedMap), result
    assert result.places["dock"] == pytest.approx(advanced(end, 0.06, 0.2 * math.pi), abs=1e-9)


def test_here_is_advanced_with_the_odometry_slam_was_built_with(tmp_path):
    """The roll-out is dead-reckoned as SLAM would have predicted it: with its own encoders'
    model, not a drive whose wheel base differs (0.3 m against SLAM's 0.2 m)."""
    other = dataclasses.replace(DRIVE, odometry=WheelOdometry(wheel_base=0.3, noise_per_metre=0.0))
    step, _, tick = explored_step(drive=other)
    end = tuple(step.steering.loop.pose)
    spin = 0.05 * math.pi * ODOMETRY.wheel_base  # a 0.1 pi turn on SLAM's wheel base
    roll_out(step, tick, [(-spin, spin), (0.0, 0.0)])
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"dock": HERE})
    assert isinstance(result, SavedMap), result
    assert result.places["dock"] == pytest.approx(advanced(end, 0.0, 0.1 * math.pi), abs=1e-9)


def test_here_is_the_latest_pose_when_the_robot_has_not_come_to_rest_yet(tmp_path):
    """A run that ends as the drive reports its wheels stopped can end a tick before the encoders
    read nothing: the roll-out so far is the robot's pose."""
    step, _, tick = explored_step()
    end = tuple(step.steering.loop.pose)
    roll_out(step, tick, [(0.03, 0.03), (0.03, 0.03)])
    assert not step.at_rest
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"dock": HERE})
    assert isinstance(result, SavedMap), result
    assert result.places["dock"] == pytest.approx(advanced(end, 0.06), abs=1e-9)


def test_a_roll_out_of_exactly_the_limit_is_not_stale(tmp_path):
    step, _, tick = explored_step()
    half = ROLL_OUT_LIMIT / 2
    roll_out(step, tick, [(half, half), (half, half), (0.0, 0.0)])
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"dock": HERE})
    assert isinstance(result, SavedMap), result


@pytest.mark.parametrize("rest", [True, False], ids=["then at rest", "still rolling"])
def test_a_roll_out_longer_than_the_stop_takes_is_stale(tmp_path, rest):
    """Past ``ROLL_OUT_LIMIT`` the keys were driving as exploring ended: dead reckoning that far is
    not the map's estimate."""
    step, _, tick = explored_step()
    third = ROLL_OUT_LIMIT / 3 + 0.01
    roll_out(step, tick, [(third, third)] * 3 + [(0.0, 0.0)] * rest)
    path = tmp_path / "room.npz"
    result = save_exploration_map(step, path, {}, places={"dock": HERE})
    assert isinstance(result, str) and "more than its stop takes" in result, result
    assert "would be stale" in result and not path.exists()


def test_a_pose_given_place_is_not_stale_after_driving(tmp_path):
    step, _, tick = explored_step()
    drive_after_the_end(step, tick, 0.5, 0.5)
    x, y, _ = step.params.start_pose
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"desk": (x, y, 0.0)})
    assert isinstance(result, SavedMap), result


def test_a_place_in_an_occupied_cell_is_refused_and_nothing_is_written(tmp_path):
    step, _, _ = explored_step()
    saved = step.steering.loop.saved_map()
    box = saved.planning_box
    cells = np.argwhere(saved.log_odds > 0.0)
    centres = np.array(saved.origin) + (cells[:, ::-1] + 0.5) * saved.resolution
    inside = centres[
        (centres[:, 0] > box[0] + 0.5)
        & (centres[:, 0] < box[2] - 0.5)
        & (centres[:, 1] > box[1] + 0.5)
        & (centres[:, 1] < box[3] - 0.5)
    ]
    x, y = inside[0]
    result = save_exploration_map(step, tmp_path / "room.npz", {}, places={"wall": (x, y, 0.0)})
    assert isinstance(result, str) and "'wall'" in result and "occupied" in result
    assert list(tmp_path.iterdir()) == [], "nothing written"


def test_each_place_is_checked_as_the_go_to_step_will_plan_it_from_the_maps_start(
    tmp_path, monkeypatch
):
    """The check is ``place_refusal`` on the map with the go-to step's navigation settings, from
    the configured start: an unreachable place is refused by name, and nothing is written."""
    step, _, _ = explored_step()
    calls = []

    def refusal(saved, sensor, start, xy, navigator, follower):
        calls.append((saved, sensor, start, tuple(xy), navigator, follower))
        return "unreachable"

    monkeypatch.setattr(runtime_explore, "place_refusal", refusal)
    x, y, _ = step.params.start_pose
    path = tmp_path / "room.npz"
    result = save_exploration_map(step, path, {}, places={"far": (x, y, 0.0)})
    assert isinstance(result, str) and "'far'" in result and "no path" in result
    assert list(tmp_path.iterdir()) == []
    ((saved, sensor, start, xy, navigator, follower),) = calls
    expected = navigation_params(DRIVE, EXPLORE_PERIOD_NS, RADIUS)
    assert (navigator, follower) == expected
    assert start == step.params.start_pose and xy == pytest.approx((x, y))
    assert sensor is step.steering.loop.slam.grid.sensor
    np.testing.assert_array_equal(saved.log_odds, step.steering.loop.slam.grid.log_odds)


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("dock=here", ("dock", HERE)),
        ("dock=1.5,2", ("dock", (1.5, 2.0, 0.0))),
        ("charging bay=1,-2.5,3.1", ("charging bay", (1.0, -2.5, 3.1))),
        ("here=0,0", ("here", (0.0, 0.0, 0.0))),
    ],
)
def test_a_place_is_a_name_and_here_or_a_position_with_an_optional_heading(text, place):
    assert parse_place(text) == place


@pytest.mark.parametrize(
    ("text", "complaint"),
    [
        ("dock", "NAME=here or NAME=X,Y"),
        ("dock=", "NAME=here or NAME=X,Y"),
        ("dock=1", "NAME=here or NAME=X,Y"),
        ("dock=1,2,3,4", "NAME=here or NAME=X,Y"),
        ("dock=a,2", "NAME=here or NAME=X,Y"),
        ("dock=nan,2", "finite"),
        ("dock=1,inf", "finite"),
        ("=1,2", "non-empty"),
        (" dock=1,2", "leading or trailing space"),
        ("d" * 65 + "=1,2", "longer than 64"),
        ("dock=HERE", "NAME=here or NAME=X,Y"),
    ],
)
def test_a_place_that_is_not_well_formed_is_refused_with_the_rule(text, complaint):
    with pytest.raises(ValueError, match=complaint):
        parse_place(text)


def test_a_lost_run_is_refused_before_its_places_are_looked_at(tmp_path):
    path = tmp_path / "room.npz"
    result = save_exploration_map(
        ExploreStep(EndingSteering("lost"), step_params()), path, {}, places={"dock": HERE}
    )
    assert "SLAM lost the robot" in result


# --- Its grid --------------------------------------------------------------------------------------


def test_a_20ms_runner_still_steps_slam_every_100ms():
    steering = SpySteering()
    step = ExploreStep(steering, step_params())
    ticks = [(t, Sensors(scan=scan(), wheel_travel=travel(0.01, 0.01))) for t in range(0, 520, 20)]
    outputs = run_ticks(step, ticks)
    assert len(steering.calls) == 6, "a step at 0, 100, 200, 300, 400 and 500 ms"
    for wheels, _ in steering.calls[1:]:
        np.testing.assert_allclose(wheels, [0.05, 0.05], err_msg="five ticks' travel per step")
    assert all(out.command == FORWARD for out in outputs), (
        "every tick sends the last command, which keeps the drive's watchdog fed"
    )


def test_a_late_step_skips_the_grid_times_it_missed_rather_than_catching_up():
    steering = SpySteering()
    step = ExploreStep(steering, step_params())
    scans = {0, 350, 370, 390, 400, 420}
    run_ticks(
        step,
        [(t, Sensors(scan=scan(t) if t in scans else None)) for t in range(0, 440, 10)],
    )
    stepped = [readings[0] for _, readings in steering.calls]
    assert stepped == [0, 350, 400], (
        "after a gap, one step on the late scan, then the grid's next time (phase kept), not a "
        "step on every tick until it has caught up"
    )


def test_slam_is_not_stepped_without_a_new_scan_and_travel_accumulates():
    steering = SpySteering()
    step = ExploreStep(steering, step_params())
    run_ticks(
        step,
        [
            (0, Sensors(scan=scan(1.0), wheel_travel=travel(0.0, 0.0))),
            (100, Sensors(scan=None, wheel_travel=travel(0.02, 0.01))),  # due, but no scan
            (120, Sensors(scan=scan(2.0), wheel_travel=travel(0.03, 0.02))),
            (140, Sensors(scan=scan(3.0), wheel_travel=travel(0.01, 0.01))),  # not due
            (200, Sensors(scan=scan(4.0), wheel_travel=travel(0.01, 0.01))),  # the grid kept
        ],
    )
    stepped = [(wheels.tolist(), readings[0]) for wheels, readings in steering.calls]
    assert stepped == [
        ([0.0, 0.0], 1.0),
        (pytest.approx([0.05, 0.03]), 2.0),
        (pytest.approx([0.02, 0.02]), 4.0),
    ], "SLAM steps on the first new scan once due, with all the travel since its last step"


def test_travel_accumulates_while_halted_and_the_budgets_wait():
    steering = SpySteering()
    step = ExploreStep(steering, step_params())
    outputs = run_ticks(
        step,
        [
            (0, Sensors(scan=scan(), wheel_travel=travel(0.0, 0.0))),
            (100, Sensors(scan=scan(), wheel_travel=travel(0.01, 0.0), drive_halted=True)),
            (200, Sensors(scan=scan(), wheel_travel=travel(0.01, 0.0), drive_halted=True)),
            (300, Sensors(scan=scan(), wheel_travel=travel(0.01, 0.0))),
        ],
    )
    assert len(steering.calls) == 2, "no step while halted: the exploration's budgets wait"
    np.testing.assert_allclose(steering.calls[1][0], [0.03, 0.0], err_msg="the halt's travel too")
    assert [out.command for out in outputs[1:3]] == [None, None], "nothing sent while halted"
    assert outputs[3].command == FORWARD


def test_a_stop_follows_scan_timeout():
    steering = SpySteering()
    step = ExploreStep(steering, step_params(scan_timeout_ns=300 * MS))
    outputs = run_ticks(
        step,
        [
            (0, Sensors(scan=scan())),
            (100, Sensors(scan=scan())),
            (200, Sensors()),
            (300, Sensors()),
            (390, Sensors()),
            (400, Sensors()),  # 300 ms since the last scan
            (500, Sensors(scan=scan())),
        ],
    )
    commands = [out.command for out in outputs]
    assert commands[:5] == [FORWARD] * 5, "the last command holds within the timeout"
    assert commands[5] == (0.0, 0.0), "no scan for scan_timeout_ns: stop"
    assert commands[6] == FORWARD, "a fresh scan steps again"


def test_once_the_exploration_ends_it_stops_for_good():
    steering = SpySteering(steps_to_end=2)
    step = ExploreStep(steering, step_params())
    outputs = run_ticks(step, [(t, Sensors(scan=scan())) for t in range(0, 600, 100)])
    assert len(steering.calls) == 2, "an ended exploration is not stepped again"
    assert step.ended and step.status == "complete"
    assert [out.command for out in outputs] == [FORWARD] + [(0.0, 0.0)] * 5


def test_the_travel_after_the_exploration_ended_is_its_roll_out():
    """Once exploring has ended the wheels' travel, tick by tick, is the roll-out: how far SLAM's
    end estimate is behind the robot."""
    steering = SpySteering(steps_to_end=1)
    step = ExploreStep(steering, step_params())
    run_ticks(step, [(0, Sensors(scan=scan(), wheel_travel=travel(0.0, 0.0)))])
    assert step.ended
    run_ticks(
        step,
        [(t, Sensors(scan=scan(), wheel_travel=travel(0.1, 0.12))) for t in range(100, 400, 100)],
    )
    np.testing.assert_allclose(step.roll_out, [[0.1, 0.12]] * 3)
    assert len(steering.calls) == 1 and step.steps == 1


def test_the_step_shows_the_params_it_was_given():
    params = step_params()
    assert ExploreStep(SpySteering(), params).params is params


# --- Purity ------------------------------------------------------------------------------------------

CLOCKS = ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns")


def no_clock(name):
    def read(*_args):
        raise AssertionError(f"a step read the clock: time.{name}")

    return read


class Kinematic:
    """A robot that moves exactly as commanded, scanned from its true pose: sensors without MuJoCo."""

    def __init__(self, layout, seed=0):
        self.arena = layout.arena
        self.pose = np.asarray(layout.start, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.command = (0.0, 0.0)

    def sensors(self, dt_s):
        v, omega = self.command
        wheels = ODOMETRY.wheel_travel(v, omega, dt_s)
        self.pose = unicycle_step(self.pose, v, omega, dt_s)
        readings, _ = SENSOR.read(self.arena, self.pose, self.rng)
        return Sensors(scan=readings, wheel_travel=wheels)

    def apply(self, outputs):
        if outputs.command is not None:
            self.command = tuple(outputs.command)


def test_a_steps_outputs_are_a_pure_function_of_its_time_and_sensors(monkeypatch):
    room = layout()
    params = step_params(start=tuple(room.start), arena_size=(room.arena.width, room.arena.height))
    step = ExploreStep.build(SENSOR, ODOMETRY, params)
    robot = Kinematic(room)
    tape = []
    for tick in range(40):  # 4 s at 100 ms
        sensors = robot.sensors(0.1 if tick else 0.0)
        with monkeypatch.context() as patched:
            for name in CLOCKS:
                patched.setattr(time, name, no_clock(name))
            outputs = step.step(tick * EXPLORE_PERIOD_NS, sensors)
        robot.apply(outputs)
        tape.append((tick * EXPLORE_PERIOD_NS, sensors, outputs))
    assert any(out.command not in (None, (0.0, 0.0)) for _, _, out in tape), "it should move"

    replay = ExploreStep.build(SENSOR, ODOMETRY, params)
    for now_ns, sensors, outputs in tape:
        assert replay.step(now_ns, sensors) == outputs, f"the replay differs at {now_ns / 1e6} ms"


# --- The exploring task ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "result"),
    [
        ("complete", TaskResult(TaskEnd.SUCCEEDED, "complete (2 steps)")),
        ("timeout", TaskResult(TaskEnd.TIMED_OUT, "the explorer's budget ran out (2 steps)")),
        ("lost", TaskResult(TaskEnd.FAILED, "SLAM lost the robot (2 steps)")),
    ],
)
def test_the_exploring_task_ends_as_the_exploration_did(status, result):
    step = ExploreStep(EndingSteering(status, steps=2), step_params())
    task = ExploreTask(step)
    assert task.name == "room" and task.start(0) is None
    scan = np.full(ROBOT_LIDAR_BEAMS, 1.0)
    for tick in range(3):
        step.step(tick * EXPLORE_PERIOD_NS, Sensors(scan=scan))
        if tick < 1:
            assert task.poll() is None, "exploring"
    assert task.poll() == result
    task.abandon()  # the step stops itself: nothing to let go of


def test_the_exploring_tasks_timeout_is_twice_its_budget_of_running_time():
    step = ExploreStep(EndingSteering("complete", steps=99), step_params(max_steps=50))
    assert ExploreTask(step).timeout_ns == 2 * 50 * EXPLORE_PERIOD_NS
