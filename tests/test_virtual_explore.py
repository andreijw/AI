"""The virtual robot's lidar and encoders, and the explorer that drives it on them (``--explore``)."""

import dataclasses
import io
import math
import queue
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.virtual import DEFAULT_PARAMS, VirtualRobot, cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual.explore import (
    EXPLORE_PERIOD_NS,
    Explorer,
    check_watchdog,
    explorer_for,
    speed_limits,
)
from rl_hardware.virtual.sensors import VirtualEncoders, VirtualLidar
from rl_navigation.planning import Command
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, hc_sr04, lidar
from rl_navigation.sim.streams import LAYOUT_STREAM
from tests.helpers import documented_drive_settings, needs_mujoco
from tests.virtual_helpers import MODELS, MS, drive_for, model_robot, params, robot, sonar

FRAME_NS = cli.FRAME_NS
EXACT = WheelOdometry(noise_per_metre=0.0)
FORWARD = Command(0.3, 0.0)


def keys(*names):
    pressed = queue.SimpleQueue()
    for name in names:
        pressed.put(cli.KEYS[name])
    return pressed


# --- The lidar ----------------------------------------------------------------------------------


@needs_mujoco
def test_a_scan_is_the_range_sensors_reading_from_the_true_pose():
    with robot() as bot:
        drive_for(bot, 0.3, 0.8, 600 * MS)
        scan = VirtualLidar(bot, rng=np.random.default_rng(4)).read()
        expected, _ = lidar(num_beams=ROBOT_LIDAR_BEAMS).read(
            bot.arena, bot.true_pose(), np.random.default_rng(4)
        )
    np.testing.assert_array_equal(
        scan, expected, err_msg="A scan should be the robot lidar's reading from the base's pose."
    )


@needs_mujoco
def test_the_lidar_and_encoders_draw_from_the_robots_next_streams():
    with robot(seed=9) as bot, robot(seed=9) as twin:
        scanner, encoders = VirtualLidar(bot), VirtualEncoders(bot)
        lidar_rng, encoder_rng = twin.spawn_rng(), twin.spawn_rng()  # the same seed's next two
        drive_for(bot, 0.2, 0.5, 400 * MS)
        scan, reading = scanner.read(), encoders.read()
        expected_scan, _ = lidar(num_beams=ROBOT_LIDAR_BEAMS).read(
            bot.arena, bot.true_pose(), lidar_rng
        )
        travel = bot.wheel_angles() * bot.geometry.wheel_radius  # the angles start at 0
        expected_reading = bot.params.odometry.noisy(travel, encoder_rng)
    np.testing.assert_array_equal(
        scan, expected_scan, err_msg="The lidar's noise should come from the robot's next stream."
    )
    np.testing.assert_array_equal(
        reading,
        expected_reading,
        err_msg="The encoders should add the drive odometry's noise from the stream after it.",
    )


@needs_mujoco
def test_a_sensor_off_the_base_centre_is_refused():
    with robot() as bot, pytest.raises(ValueError, match="mount_radius must be 0"):
        VirtualLidar(bot, hc_sr04())


@needs_mujoco
def test_the_lidar_and_encoders_leave_the_sonars_streams_as_they_were():
    def front_ranges(build_sensors):
        with robot(seed=3) as bot:
            if build_sensors:
                VirtualLidar(bot).read()
                VirtualEncoders(bot).read()
            ranges = []
            front = sonar(bot, "front")
            for _ in range(5):
                ranges.append(front.measure().range_m)
                bot.advance(60 * MS)
            front.close()
            return ranges

    assert front_ranges(True) == front_ranges(False), (
        "Adding the lidar and the encoders should leave the sonars' readings as they were."
    )


# --- The encoders -------------------------------------------------------------------------------

DIRECTIONS = {
    "forward": (0.3, 0.0, (1, 1)),
    "back": (-0.3, 0.0, (-1, -1)),
    "left": (0.0, 2.0, (-1, 1)),
}


@needs_mujoco
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_the_encoders_read_each_wheels_travel_since_the_last_read(model, direction):
    v, omega, signs = DIRECTIONS[direction]
    with model_robot(model) as bot:
        encoders = VirtualEncoders(bot, EXACT)
        drive_for(bot, v, omega, 300 * MS)
        encoders.read()
        angles, start = bot.wheel_angles(), bot.true_pose()
        drive_for(bot, v, omega, 500 * MS)
        reading = encoders.read()
        expected = (bot.wheel_angles() - angles) * bot.geometry.wheel_radius
        moved = bot.true_pose()[:2] - start[:2]
    np.testing.assert_allclose(
        reading, expected, rtol=1e-12, err_msg="A read should be the wheels' roll since the last."
    )
    assert tuple(np.sign(reading)) == signs, (
        f"Driving {direction}, the wheels should read {signs} in sign (forward positive), got {reading}."
    )
    if omega == 0.0:
        assert reading.mean() == pytest.approx(math.copysign(np.hypot(*moved), v), abs=2e-3), (
            "Driving straight, the wheels' mean travel should be the base's, within 2 mm."
        )


@needs_mujoco
def test_a_still_robot_reads_no_travel():
    with robot() as bot:
        encoders = VirtualEncoders(bot)
        bot.advance(500 * MS)
        np.testing.assert_allclose(  # the base settles on the floor: well under a micrometre
            encoders.read(), [0.0, 0.0], atol=1e-6, err_msg="A still robot's wheels read no travel."
        )


# --- The explorer, on a scripted steering --------------------------------------------------------


class Scripted:
    """A steering that drives at ``command`` for ``steps`` steps, then ends with ``ending`` (still
    asking to drive on the step it ends, which the explorer must not do)."""

    def __init__(self, bot, steps=10, ending="complete", command=FORWARD, fail_at=None):
        self.bot = bot
        self.clock = bot.clock
        self.steps = steps
        self.ending = ending
        self.command = command
        self.fail_at = fail_at
        self.status = "starting"
        self.calls = []
        self.angles = []  # the wheel angles at each step

    def step(self, wheel_travel, readings):
        self.calls.append((self.clock.now_ns(), np.array(wheel_travel), np.array(readings)))
        self.angles.append(self.bot.wheel_angles())
        if len(self.calls) == self.fail_at:
            raise RuntimeError("the steering failed")
        self.status = "exploring" if len(self.calls) < self.steps else self.ending
        return self.command


def scripted(bot, **kwargs):
    steering = Scripted(bot, **kwargs)
    lidar_reader = VirtualLidar(bot)
    encoders = VirtualEncoders(bot, EXACT)
    return Explorer(bot.drive, bot.clock, lidar_reader, encoders, steering), steering


@needs_mujoco
@pytest.mark.parametrize("ending", ["complete", "lost", "timeout"])
def test_each_ending_stops_the_wheels_and_ends_the_run(ending):
    with robot() as bot:
        explorer, steering = scripted(bot, ending=ending)
        cli.run(bot, 10.0, keys(), source=explorer)
        assert explorer.done, "the run should end once the exploration has and the wheels stopped"
        assert bot.clock.now_ns() < 2_000 * MS, "the run should not go on to its 10 s"
        assert bot.drive.duties == (0.0, 0.0), "an ended exploration should leave the motors at 0"
        assert len(steering.calls) == 10, "an ended steering should not be stepped again"
        assert explorer.status == ending, "the explorer's status should be its steering's"


@needs_mujoco
def test_the_steering_steps_every_period_with_the_travel_and_a_scan():
    with robot() as bot:
        explorer, steering = scripted(bot, steps=100, command=Command(0.1, 0.0))
        angles = bot.wheel_angles()
        cli.run(bot, 6.0, keys(), source=explorer, out=io.StringIO())  # the sonars pause it
        times = np.array([time for time, _, _ in steering.calls])
        travel = np.sum([travel for _, travel, _ in steering.calls], axis=0)
        last_scan = steering.calls[-1][2]
    assert times[0] == 0, "the first step should be at once"
    assert len(times) == 60, (
        "6 s should hold 60 steps: a step delayed by a frame or a sonar's reading is caught up, "
        f"got them at {times / 1e6} ms"
    )
    rolled = (steering.angles[-1] - angles) * bot.geometry.wheel_radius
    assert travel.sum() > 0.2, "the robot should have driven"
    np.testing.assert_allclose(
        travel,
        rolled,
        rtol=1e-9,
        err_msg="the steps' travel should add up to what the wheels rolled up to the last step",
    )
    assert last_scan.shape == (ROBOT_LIDAR_BEAMS,), "each step should get a full scan"


@needs_mujoco
def test_a_halt_pauses_the_steering_and_a_resume_steps_at_once_then_a_period_later():
    with robot() as bot:
        explorer, steering = scripted(bot, steps=100)
        cli.run(bot, 1.0, keys(), source=explorer)
        cli.run(bot, 120 * FRAME_NS / 1e9, keys("halt"), source=explorer)  # whole frames
        held = len(steering.calls)
        assert bot.drive.halted and bot.drive.duties == (0.0, 0.0), "halt should stop the motors"
        assert held <= 11, "no step should come while halted, so the budgets do not run down"
        resumed_at = bot.clock.now_ns()
        cli.run(bot, FRAME_NS / 1e9, keys("resume"), source=explorer)
        assert len(steering.calls) == held + 1, "a resume after a long halt should step at once"
        assert steering.calls[-1][0] == resumed_at
        cli.run(bot, (EXPLORE_PERIOD_NS - FRAME_NS) / 1e9, keys(), source=explorer)
        assert len(steering.calls) == held + 1, "the step after a resume should wait a period"
        cli.run(bot, 2 * FRAME_NS / 1e9, keys(), source=explorer)
        assert len(steering.calls) == held + 2, "and come once the period is up"
        cli.run(bot, 0.5, keys(), source=explorer)
        assert bot.drive.speeds[0] > 0.0, "after a resume the steering's command should drive"


@needs_mujoco
def test_a_resume_after_a_short_halt_steps_at_once():
    with robot() as bot:
        explorer, steering = scripted(bot, steps=100)
        cli.run(bot, FRAME_NS / 1e9, keys(), source=explorer)  # the first step, at 0
        cli.run(bot, 2 * FRAME_NS / 1e9, keys("halt"), source=explorer)  # under a period
        resumed_at = bot.clock.now_ns()
        cli.run(bot, FRAME_NS / 1e9, keys("resume"), source=explorer)
    assert [time for time, _, _ in steering.calls] == [0, resumed_at], (
        "a resume should step at once, even before the period the halt interrupted is up"
    )


@needs_mujoco
def test_the_explorer_plans_for_the_robots_footprint_at_the_drives_limits():
    drive = params(max_accel=0.25)
    with robot(params=drive) as bot:
        steering = explorer_for(bot).steering
    navigator = steering.loop.navigator
    footprint = bot.geometry.footprint_radius
    assert footprint > 0.13, "the packaged robot's footprint is about 0.136 m, wider than 0.1 m"
    assert navigator.params.robot_radius == footprint, "the planner should keep the footprint clear"
    assert steering.explorer.params.frontier.robot_radius == footprint, "the frontiers too"
    assert steering.explorer.params.last_resort_area is None, "no last resort frontier"
    follower = navigator.follower_params
    assert (follower.v_max, follower.omega_max) == speed_limits(drive), "the drive's limits"
    assert follower.dt == EXPLORE_PERIOD_NS / 1e9, "the follower's period should be the steps'"


class SpyDrive:
    """A drive that records what it is told."""

    def __init__(self):
        self.calls = []
        self.halted = False
        self.speeds = (0.0, 0.0)

    def command(self, v, omega):
        self.calls.append(("command", v, omega))

    def halt(self):
        self.calls.append(("halt",))
        self.halted = True
        return True

    def resume(self):
        self.calls.append(("resume",))
        self.halted = False


class Unread:
    def read(self):
        raise AssertionError("a key should not read a sensor")


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("forward", []),
        ("back", []),
        ("left", []),
        ("right", []),
        ("halt", [("halt",)]),
        ("resume", [("resume",)]),
    ],
)
def test_a_key_reaches_the_drive_only_to_halt_or_resume(key, expected):
    drive = SpyDrive()
    explorer = Explorer(
        drive, VirtualClock(), Unread(), Unread(), SimpleNamespace(status="starting")
    )
    assert explorer.press(cli.KEYS[key]) == key
    assert drive.calls == expected, f"{key} should send {expected} to the drive, sent {drive.calls}"


@needs_mujoco
def test_a_blink_stops_the_robot_while_the_pattern_plays():
    with robot() as bot:
        explorer, steering = scripted(bot, steps=100)
        cli.run(bot, 1.0, keys(), source=explorer)
        speeds = []
        bot.every(10 * MS, lambda: speeds.append((bot.clock.now_ns(), bot.drive.speeds)))
        blink_at = bot.clock.now_ns()
        cli.run(bot, FRAME_NS / 1e9, keys("blink"), source=explorer)  # the pattern blocks 400 ms
        cli.run(bot, 0.3, keys(), source=explorer)
    pattern_end = blink_at + 400 * MS
    stepped = [time for time, _, _ in steering.calls if blink_at < time < pattern_end]
    assert stepped == [], f"nothing should be stepped while the LED blinks: {stepped}"
    assert speeds[0][1][0] > 0.0, "the robot was driving when End was pressed"
    late = [speed for time, speed in speeds if pattern_end - 50 * MS <= time < pattern_end]
    assert late and all(speed == (0.0, 0.0) for speed in late), (
        f"the robot should have stopped for the blink, not driven on blind: {late}"
    )
    assert speeds[-1][1][0] > 0.0, "after the blink the steering should drive again"


@needs_mujoco
def test_an_error_in_the_steering_reaches_the_caller():
    with robot() as bot:
        explorer, _ = scripted(bot, fail_at=3)
        with pytest.raises(RuntimeError, match="the steering failed"):
            cli.run(bot, 2.0, keys(), source=explorer)


# --- Limits from the drive's settings -----------------------------------------------------------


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
    assert speed_limits(params(**overrides)) == pytest.approx(expected, rel=1e-12)


def test_a_watchdog_under_two_periods_is_refused():
    check_watchdog(params(watchdog_ns=200 * MS))
    with pytest.raises(ValueError, match="at least 200 ms, got 199 ms"):
        check_watchdog(params(watchdog_ns=199 * MS))


# --- The command line ----------------------------------------------------------------------------


class ScriptedExplorers:
    """``--explore`` on a scripted steering: ``built`` holds each explorer with its robot."""

    def __init__(self, **steering):
        self.steering = steering
        self.built = []

    def __call__(self, bot, steering=None):
        explorer = explorer_for(bot, Scripted(bot, **self.steering))
        self.built.append((explorer, bot))
        return explorer


@pytest.fixture
def scripted_explorers(monkeypatch):
    explorers = ScriptedExplorers()
    monkeypatch.setattr(explore_module, "explorer_for", explorers)
    return explorers


@needs_mujoco
def test_headless_exploring_runs_until_it_ends_and_says_how(scripted_explorers, capsys):
    assert cli.main(["--headless", "--explore", "--seed", "2"]) == 0
    explorer, bot = scripted_explorers.built[0]
    assert explorer.done, "headless exploring should run until the exploration has ended"
    assert bot.closed, "the robot should be closed afterwards"
    out = capsys.readouterr().out
    assert "exploration complete at " in out and "(10 steps)" in out, f"how it ended: {out[-200:]}"


@needs_mujoco
def test_an_error_while_exploring_closes_the_robot(scripted_explorers):
    scripted_explorers.steering = {"fail_at": 4}
    with pytest.raises(RuntimeError, match="the steering failed"):
        cli.main(["--headless", "--explore", "--seed", "2"])
    assert scripted_explorers.built[0][1].closed, "the robot should be closed on the way out"


@pytest.mark.parametrize("script", [["--demo"], ["--keys", "keys.txt"]])
def test_exploring_refuses_a_key_script(script, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless", "--explore", *script])
    assert exit_info.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_exploring_refuses_a_short_watchdog(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "VirtualRobot", None)  # nothing may run
    path = tmp_path / "robot.toml"
    path.write_text(
        documented_drive_settings().replace("watchdog_ms = 250", "watchdog_ms = 150"), "utf-8"
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless", "--explore", "--drive-config", str(path)])
    assert exit_info.value.code == 2
    assert "at least 200 ms, got 150 ms" in capsys.readouterr().err


# --- Exploring a room ----------------------------------------------------------------------------

#: A tuning layout of the plan's probes (seeds 10000-10047), on which a robot whose planner kept a
#: 0.1 m radius touched an obstacle when braking at 0.25 m/s^2.
LAYOUT_SEED = 10007


def contacts(bot):
    """A list that collects, every 10 ms of the robot's clock, the robot's contacts with the room."""
    touches = []
    bot.every(10 * MS, lambda: touches.extend(bot.room_contacts()))
    return touches


@needs_mujoco
def test_room_contacts_name_what_the_robot_touches_and_never_the_floor():
    with robot() as bot:  # facing the boundary at x = 3 m, 2 m away
        assert bot.room_contacts() == [], (
            "a robot standing on the floor touches nothing of the room"
        )
        drive_for(bot, 0.4, 0.0, 7000 * MS)
        touches = bot.room_contacts()
    assert touches, "a robot driven into the boundary should touch it"
    for robot_geom, room_geom in touches:
        assert room_geom.startswith("boundary_"), f"it touched {room_geom}, not the boundary"
        assert not robot_geom.startswith(("boundary_", "floor")), f"{robot_geom} is not the robot's"


@needs_mujoco
@pytest.mark.parametrize("max_accel", [1.0, 0.25])
def test_the_robot_explores_a_room_on_its_lidar_without_touching_anything(max_accel):
    rng = np.random.default_rng(np.random.SeedSequence([LAYOUT_SEED, LAYOUT_STREAM]))
    layout = generate_layout(rng, LayoutParams())
    drive = dataclasses.replace(DEFAULT_PARAMS, max_accel=max_accel)
    with VirtualRobot(layout.arena, layout.start, params=drive, seed=LAYOUT_SEED) as bot:
        touches = contacts(bot)
        explorer = explorer_for(bot)
        cli.run(bot, None, keys(), source=explorer)
        assert explorer.status == "complete", f"the exploration ended {explorer.status}"
        assert touches == [], f"the robot touched the room: {touches[:3]}"
        assert bot.drive.duties == (0.0, 0.0), "the motors should be at 0 when it ends"
