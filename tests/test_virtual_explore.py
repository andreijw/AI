"""The virtual robot's lidar and encoders, and exploring on them (``--explore``): the robot runtime's
exploring step on the virtual robot's hardware, the viewer's keys reaching it through an inbox."""

import contextlib
import dataclasses
import io
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.drive_config import load_drive_config
from rl_hardware.range_finder import Reading, Status
from rl_hardware.runtime import Inbox, Outputs, Sensors, run_virtual
from rl_hardware.runtime.explore import (
    EXPLORE_PERIOD_NS,
    ExploreStep,
    ExploreStepParams,
    speed_limits,
)
from rl_hardware.virtual import DEFAULT_PARAMS, cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual.explore import KeyedStep, exploring_params, exploring_step, finished
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.sensors import VirtualEncoders, VirtualLidar
from rl_navigation.planning import Command
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, hc_sr04, lidar
from rl_navigation.sim.streams import LAYOUT_STREAM
from tests.helpers import documented_drive_settings, needs_mujoco
from tests.virtual_helpers import (
    MODELS,
    MS,
    ROOM,
    START,
    drive_for,
    model_robot,
    params,
    robot,
    sonar,
)

EXACT = WheelOdometry(noise_per_metre=0.0)
FORWARD = Command(0.3, 0.0)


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


# --- The viewer's keys, around a step -------------------------------------------------------------


class Constant:
    """A step that asks for ``outputs`` every tick and keeps each tick it was given."""

    def __init__(self, outputs=None):
        self.outputs = Outputs(command=(0.3, 0.0)) if outputs is None else outputs
        self.seen = []

    def step(self, now_ns, sensors):
        self.seen.append((now_ns, sensors))
        return self.outputs


def pressed(*names, extra=()):
    return Sensors(events=(*(cli.KEYS[name] for name in names), *extra))


@pytest.mark.parametrize(
    ("key", "halt", "resume"),
    [
        ("forward", False, False),
        ("back", False, False),
        ("left", False, False),
        ("right", False, False),
        ("halt", True, False),
        ("resume", False, True),
    ],
)
def test_a_key_halts_or_resumes_the_drive_and_the_motion_keys_are_ignored(key, halt, resume):
    inner = Constant()
    outputs = KeyedStep(inner, cli.BLINK, "status").step(5 * MS, pressed(key))
    assert (outputs.halt, outputs.resume) == (halt, resume), f"{key}: halt and resume"
    assert outputs.command == (0.3, 0.0), "the step's own command stands"
    assert outputs.lights == {}, f"{key} should light nothing"
    assert inner.seen == [(5 * MS, pressed(key))], "the step sees the tick as it came"


def test_blink_plays_the_pattern_on_the_light_while_the_robot_drives_on():
    outputs = KeyedStep(Constant(), cli.BLINK, "status").step(0, pressed("blink"))
    assert outputs.lights == {"status": cli.BLINK}
    assert outputs.command == (0.3, 0.0) and not outputs.halt, "the blink does not stop the robot"


def test_blink_on_a_robot_without_a_light_does_nothing():
    assert KeyedStep(Constant(), cli.BLINK, None).step(0, pressed("blink")) == Outputs(
        command=(0.3, 0.0)
    )


def test_the_steps_own_outputs_and_other_events_pass_through():
    own = Outputs(command=(0.1, 0.2), halt=True, lights={"other": True}, actuators={"arm": 1})
    keyed = KeyedStep(Constant(own), cli.BLINK, "status")
    assert keyed.step(0, pressed(extra=("a voice intent", 999))) == own
    both = keyed.step(0, pressed("blink"))
    assert both.lights == {"other": True, "status": cli.BLINK}, "the blink joins the step's lights"
    assert both.halt and both.command == (0.1, 0.2) and both.actuators == {"arm": 1}


# --- The sonar lines ------------------------------------------------------------------------------


def reading(range_m, status=Status.OK):
    return Reading(range_m, None, status, 0, 0)


def test_a_sonar_line_is_printed_once_every_sonar_has_been_read_since_the_last():
    out = io.StringIO()
    inner = Constant()
    lines = cli.SonarLines(inner, out, ["front", "left"])
    assert lines.step(0, Sensors(ranges={"front": reading(1.0)})) == inner.outputs
    assert out.getvalue() == "", "not until every sonar has been read"
    lines.step(100 * MS, Sensors(ranges={"left": reading(0.5)}))
    lines.step(200 * MS, Sensors(ranges={"left": reading(0.75)}))
    lines.step(300 * MS, Sensors(ranges={"front": reading(4.0, Status.NO_ECHO)}))
    assert out.getvalue().splitlines() == [
        "   0.10 s  front 1.00 m, left 0.50 m",
        "   0.30 s  front 4.00 m (no_echo), left 0.75 m",
    ]
    assert [now for now, _ in inner.seen] == [0, 100 * MS, 200 * MS, 300 * MS], "every tick stepped"


# --- What exploring is told ----------------------------------------------------------------------


def test_exploring_is_told_the_rooms_start_and_size_and_the_robots_footprint_and_drive():
    drive = params(max_accel=0.25)
    robot_ = SimpleNamespace(geometry=SimpleNamespace(footprint_radius=0.136), params=drive)
    told = exploring_params(SimpleNamespace(robot=robot_), np.array([0.7, 2.1, 0.4]), Arena(4, 5))
    assert told == ExploreStepParams(
        start_pose=(0.7, 2.1, 0.4), arena_size=(4.0, 5.0), robot_radius=0.136, drive=drive
    ), "never the simulator's truth: the robot fake has no true_pose"
    assert all(type(value) is float for value in (*told.start_pose, *told.arena_size))


@needs_mujoco
def test_the_explorer_plans_for_the_packaged_robots_footprint_at_the_drives_limits():
    drive = params(max_accel=0.25)
    with SimHardware.build(ROOM, START, drive) as sim:
        steering = exploring_step(sim, START, ROOM).steering
        footprint = sim.robot.geometry.footprint_radius
    navigator = steering.loop.navigator
    assert footprint > 0.13, "the packaged robot's footprint is about 0.136 m, wider than 0.1 m"
    assert navigator.params.robot_radius == footprint, "the planner should keep the footprint clear"
    assert steering.explorer.params.frontier.robot_radius == footprint, "the frontiers too"
    follower = navigator.follower_params
    assert (follower.v_max, follower.omega_max) == speed_limits(drive), "the drive's limits"


def test_exploring_is_finished_once_it_has_ended_and_the_wheels_have_stopped():
    def state(status, speeds):
        return SimpleNamespace(ended=status not in ("starting", "exploring")), SimpleNamespace(
            speeds=speeds
        )

    assert finished(*state("complete", (0.0, 0.0)))
    assert not finished(*state("complete", (0.0, 0.1))), "not while a wheel still turns"
    assert not finished(*state("exploring", (0.0, 0.0))), "not while it explores, even still"


# --- Exploring on the virtual robot, on a scripted steering --------------------------------------


class Scripted:
    """A steering that drives at ``command`` for ``steps`` steps, then ends with ``ending`` (still
    asking to drive on the step it ends, which the exploring step must not do)."""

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


def scripted(sim, **kwargs):
    steering = Scripted(sim.robot, **kwargs)
    return ExploreStep(steering, exploring_params(sim, START, ROOM)), steering


def step_times(steering):
    return [time for time, _, _ in steering.calls]


@needs_mujoco
def test_each_step_gets_the_wheels_travel_since_the_last_and_a_full_scan():
    exact = params(odometry=WheelOdometry(wheel_base=0.2, noise_per_metre=0.0))
    with SimHardware.build(ROOM, START, exact) as sim:
        step, steering = scripted(sim, steps=100, command=Command(0.1, 0.0))
        angles = sim.robot.wheel_angles()
        bundle = dataclasses.replace(sim.bundle, range_finders={})  # no sonar between the reads
        run_virtual(step, bundle, sim.robot, max_ns=6000 * MS)
        radius = sim.robot.geometry.wheel_radius
    assert step_times(steering) == [k * EXPLORE_PERIOD_NS for k in range(60)], "every 100 ms"
    travel = np.sum([travel for _, travel, _ in steering.calls], axis=0)
    assert travel.sum() > 0.2, "the robot should have driven"
    np.testing.assert_allclose(
        travel,
        (steering.angles[-1] - angles) * radius,
        rtol=1e-9,
        err_msg="the steps' travel should add up to what the wheels rolled up to the last step",
    )
    assert steering.calls[-1][2].shape == (ROBOT_LIDAR_BEAMS,), "each step should get a full scan"


@needs_mujoco
def test_enter_halts_the_robot_until_home_and_nothing_is_stepped_meanwhile():
    with SimHardware.build(ROOM, START, params()) as sim:
        bot = sim.robot
        step, steering = scripted(sim, steps=100)
        inbox = Inbox()
        bot.clock.schedule(1050 * MS, lambda: inbox.post(cli.KEYS["halt"]))
        bot.clock.schedule(2050 * MS, lambda: inbox.post(cli.KEYS["resume"]))
        speeds = []
        bot.every(10 * MS, lambda: speeds.append((bot.clock.now_ns(), bot.drive.speeds)))
        cli.explore(sim, step, 3.0, inbox=inbox)
    times = step_times(steering)
    # The halt is read at the 1.1 s tick, the resume at 2.1 s, where the drive is still halted.
    assert [t for t in times if 1150 * MS < t < 2200 * MS] == [], "no step while halted"
    assert [t for t in times if 2200 * MS <= t < 2300 * MS], "the tick after the resume steps"
    halted = [speed for time, speed in speeds if 1150 * MS <= time <= 2100 * MS]
    assert halted and all(speed == (0.0, 0.0) for speed in halted), "Enter should stop the motors"
    assert max(speed[0] for time, speed in speeds if time > 2500 * MS) > 0.0, "and Home resume"


@needs_mujoco
def test_end_blinks_the_led_while_the_robot_drives_on():
    with SimHardware.build(ROOM, START, params()) as sim:
        bot = sim.robot
        led = next(iter(sim.bundle.lights.values()))
        step, steering = scripted(sim, steps=100)
        inbox = Inbox()
        bot.clock.schedule(1050 * MS, lambda: inbox.post(cli.KEYS["blink"]))
        seen = []
        bot.every(10 * MS, lambda: seen.append((bot.clock.now_ns(), led.state, bot.drive.speeds)))
        cli.explore(sim, step, 2.0, inbox=inbox)
    blinking = [(lit, speed) for time, lit, speed in seen if 1100 * MS <= time < 1500 * MS]
    assert not any(lit for time, lit, _ in seen if time < 1100 * MS), "dark before End"
    assert {lit for lit, _ in blinking} == {True, False}, "the LED blinks"
    assert all(speed[0] > 0.0 for _, speed in blinking), "the robot drives on while it blinks"
    assert len([t for t in step_times(steering) if 1100 * MS <= t < 1500 * MS]) == 4, (
        "the steering is stepped every 100 ms while the LED blinks"
    )


# --- The command line ----------------------------------------------------------------------------


class ScriptedExplorers:
    """``--explore`` on a scripted steering: ``built`` holds each step with its hardware."""

    def __init__(self, **steering):
        self.steering = steering
        self.built = []

    def __call__(self, hardware, start, arena):
        steering = Scripted(hardware.robot, **self.steering)
        step = ExploreStep(steering, exploring_params(hardware, start, arena))
        self.built.append((step, hardware))
        return step


@pytest.fixture
def scripted_explorers(monkeypatch):
    explorers = ScriptedExplorers()
    monkeypatch.setattr(explore_module, "exploring_step", explorers)
    return explorers


@needs_mujoco
@pytest.mark.parametrize(
    ("ending", "limit"),
    [("complete", []), ("lost", ["--seconds", "30"]), ("timeout", ["--seconds", "30"])],
)
def test_headless_exploring_runs_until_it_ends_and_says_how(
    scripted_explorers, capsys, ending, limit
):
    # With a limit, a run that never ends fails in 30 s of virtual time rather than hanging.
    scripted_explorers.steering = {"ending": ending}
    assert cli.main(["--headless", "--explore", "--seed", "2", *limit]) == 0
    step, hardware = scripted_explorers.built[0]
    bot = hardware.robot
    assert step.status == ending, "the step's status is its steering's"
    assert len(step.steering.calls) == 10, "an ended steering should not be stepped again"
    assert bot.drive.duties == (0.0, 0.0), "an ended exploration should leave the motors at 0"
    assert bot.closed, "the robot should be closed afterwards"
    out = capsys.readouterr().out
    ended = re.search(rf"exploration {ending} at (\d+\.\d) s \(10 steps\)", out)
    assert ended, f"how it ended: {out[-200:]}"
    assert float(ended.group(1)) < 2.0, "the run ends once the wheels have stopped"
    sonar_line = next(line for line in out.splitlines() if line.endswith(" m") and " s  " in line)
    assert all(name in sonar_line for name in bot.sonar_pins), f"every sonar: {sonar_line}"


class FakeViewer:
    """MuJoCo's passive viewer, without a window: it presses ``key`` on its first poll, then stays open
    for ``polls`` polls (each before a tick)."""

    def __init__(self, key, polls):
        self.key, self.polls, self.callback = key, polls, None
        self.cam = SimpleNamespace()

    def launch(self, model, data, key_callback):
        self.callback = key_callback
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def lock(self):
        return contextlib.nullcontext()

    def sync(self):
        pass

    def is_running(self):
        if self.key is not None:
            self.callback(self.key)
            self.key = None
        self.polls -= 1
        return self.polls >= 0


@needs_mujoco
def test_the_viewers_keys_reach_the_exploring_step(scripted_explorers, monkeypatch):
    import mujoco.viewer

    viewer = FakeViewer(cli.KEYS["halt"], polls=10)
    monkeypatch.setattr(mujoco.viewer, "launch_passive", viewer.launch)
    monkeypatch.setenv("DISPLAY", ":99")  # a display, on Linux; Windows always has one
    monkeypatch.setattr(cli, "paced", lambda viewer, robot: lambda: None)  # no wall-clock wait
    scripted_explorers.steering = {"steps": 100}
    assert cli.main(["--explore", "--seed", "2"]) == 0
    step, _ = scripted_explorers.built[0]
    assert len(step.steering.calls) == 1, (
        "Enter, pressed before the first tick, should halt the robot after its first step"
    )


@needs_mujoco
def test_an_error_while_exploring_closes_the_robot(scripted_explorers):
    scripted_explorers.steering = {"fail_at": 4}
    with pytest.raises(RuntimeError, match="the steering failed"):
        cli.main(["--headless", "--explore", "--seed", "2"])
    assert scripted_explorers.built[0][1].robot.closed, "the robot should be closed on the way out"


@needs_mujoco
def test_exploring_drives_on_the_models_own_wheel_base_without_a_drive_config(
    scripted_explorers,
):
    model = MODELS["second"]
    assert cli.main(["--headless", "--explore", "--robot-xml", str(model.path)]) == 0
    _, hardware = scripted_explorers.built[0]
    expected = dataclasses.replace(
        DEFAULT_PARAMS, odometry=WheelOdometry(wheel_base=model.wheel_base)
    )
    assert hardware.robot.params == expected, "the built-in settings with the model's wheel base"


@needs_mujoco
def test_exploring_drives_on_the_drive_config(scripted_explorers, tmp_path):
    path = tmp_path / "robot.toml"
    path.write_text(documented_drive_settings(), "utf-8")
    assert cli.main(["--headless", "--explore", "--drive-config", str(path)]) == 0
    _, hardware = scripted_explorers.built[0]
    assert hardware.robot.params == load_drive_config(path).params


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
def test_the_robot_explores_a_room_on_its_lidar_without_touching_anything():
    rng = np.random.default_rng(np.random.SeedSequence([LAYOUT_SEED, LAYOUT_STREAM]))
    layout = generate_layout(rng, LayoutParams())
    with SimHardware.build(layout.arena, layout.start, DEFAULT_PARAMS, seed=LAYOUT_SEED) as sim:
        touches = contacts(sim.robot)
        step = exploring_step(sim, layout.start, layout.arena)
        cli.explore(sim, step, None)  # as --explore --headless runs it, the sonars read
        assert step.status == "complete", f"the exploration ended {step.status}"
        assert touches == [], f"the robot touched the room: {touches[:3]}"
        assert sim.robot.drive.duties == (0.0, 0.0), "the motors should be at 0 when it ends"
