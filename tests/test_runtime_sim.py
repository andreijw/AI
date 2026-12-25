"""The virtual robot as a robot runtime's hardware (``rl_hardware.virtual.hardware.SimHardware``): the
same step runs on it under both runners, on the robot's drive settings, and explores a room from a
configured start pose and arena."""

import dataclasses

import numpy as np
import pytest

from rl_hardware.audio.fake_speaker import FakeSpeaker
from rl_hardware.audio.speaker import Clip, SpeakerError
from rl_hardware.fake_gpio import PacedClock
from rl_hardware.runtime import Outputs, RunParams, run_robot, run_virtual
from rl_hardware.runtime.explore import ExploreStep, ExploreStepParams
from rl_hardware.virtual import DEFAULT_PARAMS
from rl_hardware.virtual import hardware as hardware_module
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.sensors import VirtualEncoders, VirtualLidar
from rl_navigation.planning.explorer import ExplorerParams
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.streams import LAYOUT_STREAM
from tests.helpers import needs_mujoco
from tests.virtual_helpers import MS, ROOM, START, params

#: A tuning layout of the virtual robot's explorer (``tests/test_virtual_explore.py``).
LAYOUT_SEED = 10007


class Constant:
    """A step that asks for the same command every tick."""

    def __init__(self, v, omega):
        self.command = (v, omega)

    def step(self, now_ns, sensors):
        return Outputs(command=self.command)


def test_sim_hardware_needs_drive_params():
    with pytest.raises(TypeError, match="params"):
        SimHardware.build(ROOM, START)  # no DEFAULT_PARAMS fallback: the robot's own settings


@needs_mujoco
def test_sim_hardware_bundles_the_robots_parts():
    with SimHardware.build(ROOM, START, params()) as sim:
        bundle, robot = sim.bundle, sim.robot
        assert bundle.drive is robot.drive
        assert isinstance(bundle.lidar, VirtualLidar) and bundle.lidar is sim.lidar
        assert isinstance(bundle.encoders, VirtualEncoders) and bundle.encoders is sim.encoders
        assert set(bundle.range_finders) == set(robot.sonar_pins), "every sonar, by name"
        assert set(bundle.lights) == set(robot.led_pins), "every LED, by name"
        assert bundle.actuators == {}
    assert robot.closed, "closing the hardware closes the robot"


@needs_mujoco
def test_sim_hardware_has_a_recording_fake_speaker_on_the_robots_clock_and_closes_it():
    with SimHardware.build(ROOM, START, params()) as sim:
        speaker = sim.bundle.speaker
        assert isinstance(speaker, FakeSpeaker) and sim.bundle.microphone is None
        sim.robot.advance(100 * MS)
        speaker.play(Clip(bytes(3200), speaker.format))
        assert speaker.played[0].start_ns == 100 * MS
    with pytest.raises(SpeakerError, match="closed"):
        speaker.poll()


@needs_mujoco
def test_sim_hardware_leaves_a_speaker_it_is_given_to_its_owner():
    speaker = FakeSpeaker(PacedClock())
    with SimHardware.build(ROOM, START, params(), speaker=speaker) as sim:
        assert sim.bundle.speaker is speaker
    assert not speaker.poll(), "still open"


@needs_mujoco
def test_sim_hardware_ramps_at_the_robots_max_accel():
    speeds = []

    class Watched(Constant):  # what the wheels do at each tick (the run halts them at its end)
        def step(self, now_ns, sensors):
            speeds.append(sim.robot.drive.speeds)
            return super().step(now_ns, sensors)

    with SimHardware.build(ROOM, START, params(max_accel=0.25)) as sim:
        run_virtual(Watched(0.5, 0.0), sim.bundle, sim.robot, max_ns=500 * MS)
    left, right = speeds[4]
    # 400 ms at 0.25 m/s^2 reach 0.1 m/s; DEFAULT_PARAMS' 1.0 m/s^2 would reach 0.4.
    assert left == pytest.approx(0.1, abs=0.03) and right == pytest.approx(0.1, abs=0.03)


@needs_mujoco
def test_one_step_runs_on_sim_hardware_under_run_robot_on_the_robots_clock():
    poses = {}
    for runner in ("virtual", "robot"):
        with SimHardware.build(ROOM, START, params(), seed=3) as sim:
            step = Constant(0.3, 0.5)
            if runner == "virtual":
                report = run_virtual(step, sim.bundle, sim.robot, max_ns=1000 * MS)
            else:  # the robot's clock runs the physics while the runner waits on it
                report = run_robot(
                    step, sim.bundle, clock=sim.robot.clock, max_ns=1000 * MS, on_overrun=None
                )
            assert report.ticks == 10
            assert sim.robot.drive.halted, "the run ends with the drive halted"
            poses[runner] = sim.robot.true_pose()
    assert poses["virtual"][0] > START[0] + 0.1, "the robot should have driven forward"
    np.testing.assert_array_equal(
        poses["robot"], poses["virtual"], "the same step on the same robot under either runner"
    )


@needs_mujoco
def test_a_paced_sim_run_holds_the_wall_clock():
    wall = [0.0]

    def sleep(seconds):
        wall[0] += seconds

    clock = PacedClock(monotonic=lambda: wall[0], sleep=sleep)
    with SimHardware.build(ROOM, START, params(), clock=clock) as sim:
        assert sim.robot.clock is clock
        run_virtual(Constant(0.2, 0.0), sim.bundle, sim.robot, max_ns=500 * MS)
        virtual_s = clock.now_ns() / 1e9
    assert virtual_s > 0.4
    assert wall[0] == pytest.approx(virtual_s, abs=1e-6), "the wall clock kept pace throughout"


def test_the_virtual_robot_refuses_a_clock_that_has_run():  # before MuJoCo is needed
    clock = PacedClock(start_ns=5 * MS)
    with pytest.raises(ValueError, match="clock"):
        SimHardware.build(ROOM, START, params(), clock=clock)


@needs_mujoco
def test_a_failed_build_closes_the_robot(monkeypatch):
    built = []
    real = hardware_module.VirtualRobot

    def robot(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]

    def broken_drivers(_robot):
        raise OSError("a line is busy")

    monkeypatch.setattr(hardware_module, "VirtualRobot", robot)
    monkeypatch.setattr(hardware_module, "robot_drivers", broken_drivers)
    with pytest.raises(OSError, match="busy"):
        SimHardware.build(ROOM, START, params())
    assert built[0].closed, "a build that fails part way closes the robot it made"


def contacts(robot):
    touches = []
    robot.every(10 * MS, lambda: touches.extend(robot.room_contacts()))
    return touches


@needs_mujoco
def test_the_virtual_robot_explores_to_complete_from_a_configured_start_and_arena():
    rng = np.random.default_rng(np.random.SeedSequence([LAYOUT_SEED, LAYOUT_STREAM]))
    layout = generate_layout(rng, LayoutParams())
    drive = dataclasses.replace(DEFAULT_PARAMS, max_accel=0.25)
    with SimHardware.build(layout.arena, layout.start, drive, seed=LAYOUT_SEED) as sim:
        robot = sim.robot
        touches = contacts(robot)
        step = ExploreStep.build(
            sim.lidar.sensor,
            sim.encoders.odometry,
            ExploreStepParams(
                start_pose=tuple(float(x) for x in layout.start),
                arena_size=(layout.arena.width, layout.arena.height),
                robot_radius=robot.geometry.footprint_radius,
                drive=drive,
            ),
        )
        run_virtual(
            step,
            sim.bundle,
            robot,
            RunParams(),
            until=lambda: step.ended and robot.drive.speeds == (0.0, 0.0),
            max_ns=(ExplorerParams.max_steps + 100) * 100 * MS,
        )
        assert step.status == "complete", f"the exploration ended {step.status}"
        assert touches == [], f"the robot touched the room: {touches[:3]}"
        assert robot.drive.duties == (0.0, 0.0), "the motors should be at 0 when it ends"
