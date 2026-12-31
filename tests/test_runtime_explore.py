"""The robot runtime's exploring step: SLAM and the frontier explorer from a configured start pose
and arena, stepped on a grid of its own whatever the runner's period (``rl_hardware.runtime.explore``).

These run without MuJoCo: the scans and the wheel travel come from ``rl_navigation.sim`` on a seeded
layout, with a robot that moves exactly as commanded.
"""

import dataclasses
import math
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.runtime import Sensors
from rl_hardware.runtime import explore as runtime_explore
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.runtime.executive import (
    Append,
    Executive,
    Refused,
    Replace,
    TaskEnd,
    TaskResult,
)
from rl_hardware.runtime.explore import (
    EXPLORE_AGAIN,
    EXPLORING_ALREADY,
    HERE,
    ExploreStep,
    ExploreStepParams,
    ExploreTask,
    SlamSession,
    explore_order,
    exploring_events,
    parse_place,
    save_exploration_map,
    slam_leg,
    slam_legs,
    slam_map,
)
from rl_hardware.runtime.localize import go_to_order
from rl_hardware.runtime.navigation import (
    EXPLORE_PERIOD_NS,
    check_watchdog,
    navigation_params,
    speed_limits,
)
from rl_navigation.autonomy import SlamNavigator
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
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    assert slam_map(session) == session.loop.world_map.grid_window_state, "read when called"
    step = ExploreStep.build(SENSOR, ODOMETRY, step_params())
    assert slam_map(step) == step.steering.loop.world_map.grid_window_state
    assert slam_map(ExploreStep(SpySteering(), step_params())) is None


def test_the_exploration_map_is_saved_in_the_arena_with_its_meta(tmp_path):
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    grid = session.loop.slam.grid
    path = tmp_path / "room.npz"
    written = save_exploration_map(session, path, {"seed": 4})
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


def test_no_map_is_saved_once_slam_has_lost_the_robot_whatever_the_explorer_says(
    tmp_path, monkeypatch
):
    """A loop lost during a leg or the keys' driving leaves the explorer ``complete``."""
    session, _, _ = explored_session()
    monkeypatch.setattr(SlamNavigator, "halted", property(lambda _: True))
    path = tmp_path / "room.npz"
    result = save_exploration_map(session, path, {}, places={"dock": HERE})
    assert isinstance(result, str) and "SLAM lost the robot" in result and not path.exists()


# --- Places saved with the map -------------------------------------------------------------------


def explored_session(max_steps=8, drive=DRIVE):
    """A SLAM session on the layout whose exploration has ended (timed out after ``max_steps``
    steps) with the room around its start mapped, its kinematic robot, and the next tick."""
    room = layout()
    params = step_params(
        start=tuple(room.start),
        arena_size=(room.arena.width, room.arena.height),
        max_steps=max_steps,
        drive=drive,
    )
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    assert session.explore() is None
    robot = Kinematic(room)
    tick = 0
    while not session.ended:
        robot.apply(session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
        tick += 1
    return session, robot, tick


def drive_on(session, robot, tick, command, ticks, halted=False):
    """The robot driven by ``command`` for ``ticks`` ticks (the keys, after exploring), the
    session stepped on each; returns the next tick."""
    robot.command = command
    for _ in range(ticks):
        sensors = dataclasses.replace(robot.sensors(0.1), drive_halted=halted)
        session.step(tick * EXPLORE_PERIOD_NS, sensors)
        tick += 1
    return tick


def test_here_is_saved_at_slams_estimate_when_the_run_ends(tmp_path):
    session, _, _ = explored_session()
    path = tmp_path / "room.npz"
    written = save_exploration_map(session, path, {}, places={"dock": HERE})
    assert isinstance(written, SavedMap), written
    assert SavedMap.load(path).places["dock"] == pytest.approx(tuple(session.loop.pose))


def test_here_follows_the_robot_the_keys_drove_after_exploring(tmp_path):
    """SLAM runs for the whole run (the maintainer's, 2026-12-24): driven 0.3 m on after exploring,
    the robot's ``here`` is where it went, not where exploring left it."""
    session, robot, tick = explored_session()
    tick = drive_on(session, robot, tick, (0.1, 0.0), 30)
    drive_on(session, robot, tick, (0.0, 0.0), 2)
    result = save_exploration_map(session, tmp_path / "room.npz", {}, places={"dock": HERE})
    assert isinstance(result, SavedMap), result
    assert result.places["dock"][:2] == pytest.approx(tuple(robot.pose[:2]), abs=0.05)


def test_a_halted_robot_pushed_on_is_still_followed():
    """The brake's roll after a halt: perceived on the halted ticks, with no step."""
    session, robot, tick = explored_session()
    steps = session.loop_steps
    drive_on(session, robot, tick, (0.1, 0.0), 10, halted=True)
    assert session.loop_steps == steps, "no step while halted"
    assert session.loop.pose[:2] == pytest.approx(robot.pose[:2], abs=0.05)


def test_the_session_tells_slam_its_halted_ticks_are_halted(monkeypatch):
    """So the pose-jump replan measures the motion while halted from the pose last commanded
    from (``SlamNavigator.perceive(halted=True)``), not from each halted tick's estimate."""
    session, robot, tick = explored_session()
    perceived = []
    real = session.loop.perceive

    def spy(wheel_travel, readings, **flags):
        perceived.append(flags)
        return real(wheel_travel, readings, **flags)

    monkeypatch.setattr(session.loop, "perceive", spy)
    drive_on(session, robot, tick, (0.1, 0.0), 3, halted=True)
    assert perceived and all(flags == {"halted": True} for flags in perceived)


def test_a_place_given_by_its_pose_is_saved_as_given(tmp_path):
    session, _, _ = explored_session()
    x, y, _ = session.params.start_pose
    written = save_exploration_map(
        session, tmp_path / "room.npz", {}, places={"desk": (x + 0.3, y, 1.0)}
    )
    assert isinstance(written, SavedMap), written
    assert written.places["desk"] == pytest.approx((x + 0.3, y, 1.0))


def test_a_place_in_an_occupied_cell_is_refused_and_nothing_is_written(tmp_path):
    session, _, _ = explored_session()
    saved = session.loop.saved_map()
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
    result = save_exploration_map(session, tmp_path / "room.npz", {}, places={"wall": (x, y, 0.0)})
    assert isinstance(result, str) and "'wall'" in result and "occupied" in result
    assert list(tmp_path.iterdir()) == [], "nothing written"


def test_each_place_is_checked_as_the_go_to_step_will_plan_it_from_the_maps_start(
    tmp_path, monkeypatch
):
    """The check is ``place_refusal`` on the map with the go-to step's navigation settings, from
    the configured start: an unreachable place is refused by name, and nothing is written."""
    session, _, _ = explored_session()
    calls = []

    def refusal(saved, sensor, start, xy, navigator, follower):
        calls.append((saved, sensor, start, tuple(xy), navigator, follower))
        return "unreachable"

    monkeypatch.setattr(runtime_explore, "place_refusal", refusal)
    x, y, _ = session.params.start_pose
    path = tmp_path / "room.npz"
    result = save_exploration_map(session, path, {}, places={"far": (x, y, 0.0)})
    assert isinstance(result, str) and "'far'" in result and "no path" in result
    assert list(tmp_path.iterdir()) == []
    ((saved, sensor, start, xy, navigator, follower),) = calls
    expected = navigation_params(DRIVE, EXPLORE_PERIOD_NS, RADIUS)
    assert (navigator, follower) == expected
    assert start == session.params.start_pose and xy == pytest.approx((x, y))
    assert sensor is session.loop.slam.grid.sensor
    np.testing.assert_array_equal(saved.log_odds, session.loop.slam.grid.log_odds)


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("dock=here", ("dock", HERE)),
        ("dock=1.5,2", ("dock", (1.5, 2.0, 0.0))),
        ("charging bay=1,-2.5,3.1", ("charging bay", (1.0, -2.5, 3.1))),
        ("here=0,0", ("here", (0.0, 0.0, 0.0))),
        ("starts=0,0", ("starts", (0.0, 0.0, 0.0))),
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
        ("start=1,2", "reserved"),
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
        (
            "timeout",
            TaskResult(TaskEnd.TIMED_OUT, "the explorer's budget ran out (2 steps)", goes_on=True),
        ),
        ("lost", TaskResult(TaskEnd.FAILED, "SLAM lost the robot (2 steps)")),
    ],
)
def test_the_exploring_task_ends_as_the_exploration_did(status, result):
    """A budget run out leaves a map the legs can use (the maintainer's, 2026-12-24): the list goes
    on."""
    step = ExploreStep(EndingSteering(status, steps=2), step_params())
    task = ExploreTask(step)
    assert task.name == "room" and task.start(0) is None
    scan = np.full(ROBOT_LIDAR_BEAMS, 1.0)
    for tick in range(3):
        step.step(tick * EXPLORE_PERIOD_NS, Sensors(scan=scan))
        if tick < 1:
            assert task.poll() is None, "exploring"
    assert task.poll() == result
    task.abandon()  # an exploring step stops itself: nothing to let go of


def test_the_exploring_tasks_timeout_is_twice_its_budget_of_running_time():
    step = ExploreStep(EndingSteering("complete", steps=99), step_params(max_steps=50))
    assert ExploreTask(step).timeout_ns == 2 * 50 * EXPLORE_PERIOD_NS


def test_a_failed_exploration_asks_for_zero_rather_than_halting():
    assert not ExploreTask(ExploreStep(SpySteering(), step_params())).halt_on_failure


class Exploration:
    """An exploration as the task sees it."""

    params = step_params()
    status, steps, ended = "starting", 0, False

    def __init__(self):
        self.calls = []

    def explore(self):
        self.calls.append("explore")

    def stop_exploring(self):
        self.calls.append("stop")


def test_the_task_starts_the_exploration_and_stops_it_when_abandoned():
    exploration = Exploration()
    task = ExploreTask(exploration)
    assert task.start(0) is None
    task.abandon()
    assert exploration.calls == ["explore", "stop"]


# --- The SLAM session ------------------------------------------------------------------------------


def room_params(**overrides):
    room = layout()
    return room, step_params(
        start=tuple(room.start), arena_size=(room.arena.width, room.arena.height), **overrides
    )


def test_the_session_explores_exactly_as_the_exploring_step_does():
    """The same SLAM, explorer and grid: the same commands tick for tick until the end, the same
    status and steps (``VR-5``'s line), and (0, 0) after it."""
    room, params = room_params(max_steps=30)
    step = ExploreStep.build(SENSOR, ODOMETRY, params)
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    assert session.explore() is None
    robots = Kinematic(room), Kinematic(room)
    tick = 0
    while not step.ended or tick < 35:
        dt = 0.1 if tick else 0.0
        old = step.step(tick * EXPLORE_PERIOD_NS, robots[0].sensors(dt))
        new = session.step(tick * EXPLORE_PERIOD_NS, robots[1].sensors(dt))
        assert new == old, f"tick {tick}"
        robots[0].apply(old)
        robots[1].apply(new)
        tick += 1
    assert session.ended and (session.status, session.steps) == (step.status, step.steps)
    assert not session.exploring


def test_a_session_not_asked_to_explore_maps_and_stands_still():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    robot = Kinematic(room)
    outputs = [
        session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0))
        for tick in range(5)
    ]
    assert all(out.command in (None, (0.0, 0.0)) for out in outputs)
    assert not session.exploring and session.explorer is None and session.steps == 0
    assert session.loop.slam.grid.observed.any(), "SLAM maps from the first tick"


def test_stop_exploring_hands_the_loop_back_with_no_goal():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    session.explore()
    robot = Kinematic(room)
    for tick in range(5):
        robot.apply(session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
    steps = session.steps
    session.stop_exploring()
    assert not session.exploring and session.loop.navigator.goal is None
    out = session.step(5 * EXPLORE_PERIOD_NS, robot.sensors(0.1))
    assert session.steps == steps and out.command == (0.0, 0.0), "the explorer is not stepped"


def test_stop_exploring_cancels_an_exploration_asked_for_but_not_yet_started():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    session.explore()
    assert session.exploring, "asked for: exploring from the next step"
    session.stop_exploring()
    robot = Kinematic(room)
    session.step(0, robot.sensors(0.0))
    assert not session.exploring and session.explorer is None


def lost_session():
    """:func:`explored_session` whose lidar then read no echo until SLAM lost the robot (a scan
    with nothing to match counts as a miss); its robot and the next tick."""
    session, robot, tick = explored_session()
    while not session.loop.halted:
        blind = robot.sensors(0.1)
        blind = dataclasses.replace(blind, scan=np.full(len(blind.scan), np.nan))
        session.step(tick * EXPLORE_PERIOD_NS, blind)
        tick += 1
        assert tick < 100, "SLAM should lose a robot whose lidar reads nothing"
    return session, robot, tick


def carried_back(session, robot, tick):
    """``robot`` put back at the session's start pose, as the viewer's Reset does, and the
    sensors of the tick ``tick`` that bring the news (:class:`AtStart`)."""
    robot.pose = np.asarray(session.params.start_pose, dtype=float)
    robot.command = (0.0, 0.0)
    return dataclasses.replace(robot.sensors(0.1), events=(AtStart(tick * EXPLORE_PERIOD_NS),))


def test_an_exploration_asked_of_a_lost_session_fails_at_its_step_not_at_the_ask():
    """The ask is acted on in the session's step, after a Reset there (``AtStart``): asked of a
    lost session with no Reset, the exploration fails then, and its task with it."""
    session, robot, tick = lost_session()
    task = ExploreTask(session)
    assert task.start(tick * EXPLORE_PERIOD_NS) is None
    assert session.status == "starting" and not session.ended
    session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1))
    assert session.status == "lost" and session.ended and not session.exploring
    assert task.poll() == TaskResult(TaskEnd.FAILED, "SLAM lost the robot (0 steps)")


def test_a_reset_finds_a_lost_session_and_an_exploration_asked_on_its_tick_starts():
    session, robot, tick = lost_session()
    session.explore()
    session.step(tick * EXPLORE_PERIOD_NS, carried_back(session, robot, tick))
    assert not session.loop.halted
    assert session.exploring and session.status in ("starting", "exploring")
    assert session.loop.pose[:2] == pytest.approx(session.params.start_pose[:2], abs=0.05)


def test_no_map_is_saved_once_slam_has_lost_the_robot_even_after_a_reset_found_it(tmp_path):
    """The scans mapped while SLAM was losing the robot stay in the map: a Reset lifts the halt and
    a new exploration runs, but the map is still refused."""
    session, robot, tick = lost_session()
    session.explore()
    session.step(tick * EXPLORE_PERIOD_NS, carried_back(session, robot, tick))
    assert session.status != "lost" and not session.loop.halted
    path = tmp_path / "room.npz"
    result = save_exploration_map(session, path, {})
    assert isinstance(result, str) and "SLAM lost the robot" in result and not path.exists()


def test_a_reset_puts_slams_estimate_back_at_the_configured_start_pose():
    """Driven 0.3 m on, then carried back: without the news SLAM would keep the estimate where the
    robot was (the match is gated off), with it the estimate is the start pose."""
    session, robot, tick = explored_session()
    tick = drive_on(session, robot, tick, (0.1, 0.0), 30)
    session.step(tick * EXPLORE_PERIOD_NS, carried_back(session, robot, tick))
    start = session.params.start_pose
    assert session.loop.pose[:2] == pytest.approx(start[:2], abs=0.03)
    assert not session.loop.halted


def test_a_reset_while_exploring_carries_the_same_exploration_on():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    session.explore()
    robot = Kinematic(room)
    for tick in range(10):
        robot.apply(session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
    explorer, steps = session.explorer, session.steps
    session.step(10 * EXPLORE_PERIOD_NS, carried_back(session, robot, 10))
    assert session.explorer is explorer and session.exploring and session.steps == steps + 1


def test_the_travel_of_a_reset_tick_and_before_it_is_not_given_to_slam(monkeypatch):
    """A 20 ms runner: the travel added up toward the next grid step is from before the robot was
    carried back, so it is dropped, with the Reset tick's own; what comes after is kept."""
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    given = []
    real = session.loop.step

    def spy(wheel_travel, readings):
        given.append(np.array(wheel_travel, dtype=float))
        return real(wheel_travel, readings)

    monkeypatch.setattr(session.loop, "step", spy)
    robot = Kinematic(room)
    for now_ms, wheels, events in [
        (0, (0.0, 0.0), ()),
        (20, (0.01, 0.01), ()),
        (40, (0.02, 0.02), (AtStart(40 * MS),)),
        (60, (0.004, 0.004), ()),
        (100, (0.001, 0.001), ()),
    ]:
        sensors = dataclasses.replace(robot.sensors(0.0), wheel_travel=wheels, events=events)
        session.step(now_ms * MS, sensors)
    np.testing.assert_allclose(given[-1], [0.005, 0.005])


def test_insert_adds_an_exploration_after_the_rest_and_is_refused_while_one_runs_or_waits():
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    explore_again = exploring_events(session)[ExploreAgain]
    order = explore_again(ExploreAgain(0), ())
    assert isinstance(order, Append) and isinstance(order.task, ExploreTask)
    assert order.task.exploration is session
    leg = object()
    assert isinstance(explore_again(ExploreAgain(0), (leg,)), Append), "after the legs"
    assert explore_again(ExploreAgain(0), (leg, order.task)) == Refused(
        EXPLORE_AGAIN, EXPLORING_ALREADY
    ), "recorded with its reason"


def test_a_reset_adds_an_exploration_only_once_the_list_has_ended():
    """A Reset alone carries exploring on once it has ended (the maintainer's, 2026-12-24); while
    the list runs (a leg, an exploration) it only re-anchors SLAM, and nothing is refused: the
    Reset did its job."""
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    tasks = exploring_events(session)
    assert set(tasks) == {AtStart, ExploreAgain}
    order = tasks[AtStart](AtStart(0), ())
    assert isinstance(order, Append) and isinstance(order.task, ExploreTask)
    assert order.task.exploration is session
    assert tasks[AtStart](AtStart(0), (object(),)) is None


def test_an_exploration_asked_for_replaces_the_running_task_unless_one_runs_or_waits():
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    order = explore_order(session, (object(),))
    assert isinstance(order, Replace) and isinstance(order.task, ExploreTask)
    assert order.task.exploration is session
    assert isinstance(explore_order(session, ()), Replace), "the list ended: it runs again"
    waiting = ExploreTask(session)
    assert explore_order(session, (object(), waiting)) == Refused(EXPLORE_AGAIN, EXPLORING_ALREADY)


def test_a_go_to_asked_while_exploring_replaces_the_exploration_and_reaches_the_place():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    x, y, _ = params.start_pose
    places = {"start": (x, y, 0.0)}
    executive = Executive(
        session,
        [ExploreTask(session)],
        event_tasks={
            Asked: lambda event, remaining: go_to_order(places, "start", partial(slam_leg, session))
        },
    )
    robot = Kinematic(room)
    for tick in range(30):
        robot.apply(executive.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
    assert session.exploring
    asked = dataclasses.replace(robot.sensors(0.1), events=(Asked(),))
    robot.apply(executive.step(30 * EXPLORE_PERIOD_NS, asked))
    assert not session.exploring, "the exploration let go"
    for tick in range(31, 400):
        robot.apply(executive.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1)))
        if executive.ended:
            break
    assert [(r.name, r.result.end) for r in executive.results] == [
        ("room", TaskEnd.REPLACED),
        ("start", TaskEnd.SUCCEEDED),
    ]
    assert robot.pose[:2] == pytest.approx((x, y), abs=0.25)


def test_a_go_to_a_place_slam_has_not_observed_fails_at_its_start_and_halts():
    session, robot, tick = explored_session()
    far = (session.params.arena_size[0] - 0.3, session.params.arena_size[1] - 0.3, 0.0)
    order = go_to_order({"far": far}, "far", partial(slam_leg, session))
    executive = Executive(session, [order.task])
    outputs = executive.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1))
    [report] = executive.results
    assert report.result == TaskResult(TaskEnd.FAILED, "the map refuses the place (unobserved)")
    assert outputs.halt, "a failed leg halts the drive, held as the executive's stop"


class Asked:
    """An event a test posts."""


def test_a_leg_on_the_session_reaches_its_place_on_slams_map_and_stops():
    session, robot, tick = explored_session(max_steps=40)
    x, y, _ = session.params.start_pose
    (leg,) = slam_legs(session, [("start", (x, y, 0.0))])
    executive = Executive(session, [leg])
    for k in range(tick, tick + 300):
        robot.apply(executive.step(k * EXPLORE_PERIOD_NS, robot.sensors(0.1)))
        if executive.ended:
            break
    assert [report.result.end for report in executive.results] == [TaskEnd.SUCCEEDED]
    assert leg.status == "reached" and robot.pose[:2] == pytest.approx((x, y), abs=0.25)


def test_a_goal_while_exploring_stops_the_exploration_first():
    room, params = room_params()
    session = SlamSession.build(SENSOR, ODOMETRY, params)
    session.explore()
    robot = Kinematic(room)
    for tick in range(3):
        robot.apply(session.step(tick * EXPLORE_PERIOD_NS, robot.sensors(0.1 if tick else 0.0)))
    x, y, _ = params.start_pose
    session.goals.go_to((x, y))
    assert not session.exploring
    np.testing.assert_allclose(session.loop.navigator.goal, (x, y))


def test_a_slam_leg_waits_a_rescan_turn_before_no_path_fails_it():
    session = SlamSession.build(SENSOR, ODOMETRY, step_params())
    _, follower = navigation_params(DRIVE, EXPLORE_PERIOD_NS, RADIUS)
    turn = math.ceil(2.0 * math.pi / (follower.omega_max * follower.dt))
    (leg,) = slam_legs(session, [("desk", (1.0, 1.0, 0.0))])
    assert leg.no_path_steps == turn and leg.session is session.goals and leg.name == "desk"
    np.testing.assert_allclose(leg.goal, (1.0, 1.0, 0.0))
