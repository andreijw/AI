"""Shared setup of the virtual robot's tests (tests/test_virtual_robot*.py): the room, the start, the
drive's settings, the two robot models, the robot as the runtime's hardware and keys posted to it,
driving with the watchdog fed, a sonar's driver and an LED's colour."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from rl_hardware.drive import DriveParams
from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.runtime import Inbox
from rl_hardware.virtual import VirtualRobot
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.odometry import WheelOdometry

ROBOT_XML = Path(__file__).parents[1] / "packages/rl-hardware/src/rl_hardware/virtual/robot.xml"
# A second model, built every other way the contract allows (see its header).
TEST_MODEL = Path(__file__).parent / "data/virtual_robot/robot.xml"


class Model(NamedTuple):
    """A robot model the motion and sonar tests run on, with what they need to know of it."""

    path: Path | None  # None: the packaged base
    wheel_base: float
    front_sonar_x: float  # how far ahead of the base's origin the front sonar is, in metres


MODELS = {"packaged": Model(None, 0.2, 0.1), "second": Model(TEST_MODEL, 0.3, 0.15)}
PERIOD_NS = 20_000_000
MS = 1_000_000
ROOM = Arena(3.0, 3.0)
START = (1.0, 1.5, 0.0)


def mujoco():
    import mujoco as module

    return module


def seeded_room(seed):
    """The room ``--seed`` draws for the packaged robot, the seed of the robot's own noise and the
    robot's default drive settings, as ``python -m rl_hardware.virtual --seed`` makes them without a
    model or a drive config."""
    from rl_hardware.virtual.robot import default_params
    from rl_hardware.virtual.world import build_world, robot_geometry
    from rl_navigation.sim.layouts import generate_layout

    layout_seed, robot_seed = np.random.SeedSequence(seed).spawn(2)
    layout = generate_layout(np.random.default_rng(layout_seed))
    drive = default_params(robot_geometry(build_world(Arena(1.0, 1.0), None)))
    return layout, robot_seed, drive


def params(**overrides):
    values = {
        "max_wheel_speed": 0.5,
        "max_accel": 2.0,
        "watchdog_ns": 500 * MS,
        "period_ns": PERIOD_NS,
        "odometry": WheelOdometry(wheel_base=0.2),
    }
    values.update(overrides)
    return DriveParams(**values)


def robot(arena=ROOM, start=START, **kwargs):
    kwargs.setdefault("params", params())
    return VirtualRobot(arena, np.array(start), **kwargs)


def hardware(arena=ROOM, start=START, drive=None, **kwargs):
    """The robot of :func:`robot` as the robot runtime's hardware (``SimHardware``), on
    :func:`params` unless given ``drive``."""
    from rl_hardware.virtual.hardware import SimHardware

    return SimHardware.build(arena, np.array(start), params() if drive is None else drive, **kwargs)


def posted(*names):
    """An inbox holding the key codes of ``names``, as the viewer posts them."""
    from rl_hardware.virtual.key_script import KEYS

    inbox = Inbox()
    for name in names:
        inbox.post(KEYS[name])
    return inbox


def into(inbox):
    """Where ``key_script.play_keys`` puts a script's keys so that they reach ``inbox``."""
    return SimpleNamespace(put=inbox.post)


def drive_for(bot, v, omega, duration_ns, refresh_ns=100 * MS):
    """Command ``(v, omega)`` and keep the watchdog fed for ``duration_ns``."""
    end = bot.clock.now_ns() + duration_ns
    while bot.clock.now_ns() < end:
        bot.drive.command(v, omega)
        bot.advance(min(refresh_ns, end - bot.clock.now_ns()))


def wrapped(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def model_robot(model, **kwargs):
    """A robot of ``model`` whose drive believes the model's wheel base."""
    kwargs.setdefault("params", params(odometry=WheelOdometry(wheel_base=model.wheel_base)))
    return robot(robot_xml=model.path, **kwargs)


def sonar(bot, name, **settings):
    trigger, echo = bot.sonar_pins[name]
    return HcSr04(bot.chip, bot.clock, HcSr04Settings(trigger, echo, **settings))


def led_colour(bot, name):
    mj = mujoco()
    return bot.model.geom_rgba[mj.mj_name2id(bot.model, mj.mjtObj.mjOBJ_GEOM, f"led_{name}")].copy()


def must_not_run(*args, **kwargs):
    raise AssertionError("a run started: the arguments were not refused")


def nothing_may_run(monkeypatch):
    """No robot can be built: every refusal here comes before one is. Every run, the viewer's and a
    recording's too, opens its session (``_session``, which may build a MuJoCo world for the robot's
    geometry first) and builds its robot through ``SimHardware.build``, so an argument a refusal let
    through fails the test here rather than open MuJoCo's viewer and wait on it, run a task that
    never ends, or need MuJoCo where CI's Unit Tests job has none."""
    from rl_hardware.virtual import cli

    monkeypatch.setattr(cli, "_session", must_not_run)
    monkeypatch.setattr(cli, "VirtualRobot", must_not_run)
    monkeypatch.setattr(cli.SimHardware, "build", must_not_run)
