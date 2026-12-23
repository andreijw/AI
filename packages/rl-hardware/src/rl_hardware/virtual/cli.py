"""``python -m rl_hardware.virtual``: drive the virtual robot from the keyboard in MuJoCo's viewer.

The robot is in a room drawn by seed, as the navigation simulator draws them. The keys nudge a
target speed and turn rate that is sent to the drive every frame, which keeps its watchdog fed:

- Up / Down: faster / slower (backward below zero);
- Left / Right: turn more to the left / right;
- Enter: halt (zero now; commands and motion keys ignored until resumed); Home: resume, still;
- End: blink the first LED (``Led.play``, which runs the world on while it plays).

These keys are outside the viewer's own shortcuts, but the viewer still steps a paused simulation on
Left and Right. Every 250 ms of virtual time the sonars are read and their ranges printed. ``--headless``
runs without a window for ``--seconds`` of virtual time, as fast as it can.

``--keys FILE`` presses keys from a key script (:mod:`rl_hardware.virtual.key_script`) at their
times, through the same loop. ``--record OUT.mp4`` renders the run offscreen to an MP4 instead of
opening the viewer (no display needed; :mod:`rl_hardware.virtual.recording`), and ``--demo`` plays
the packaged demo script in its room.

``--robot-xml FILE`` drives your robot's model instead of the packaged one, in a room whose start
keeps the model's footprint clear. ``--check-model`` loads the model, prints what the drivers will
find in it (its geometry, each sonar's pins and mount, each LED's pin) and runs nothing. A model that
breaks the contract (:mod:`rl_hardware.virtual.world`) is refused with every problem named and exit
status :data:`MODEL_REFUSED_EXIT`.

``--drive-config ROBOT.toml`` drives with your robot's settings file (:mod:`rl_hardware.drive_config`),
on wheels wired as it says (:func:`~rl_hardware.virtual.robot.believed_wheels`). Its ``[motorplate]``
section is checked but has no effect: the virtual robot has its own motor board. The watchdog is the
file's too. This loop sends no command while the sonars are read (up to about 130 ms with three) or the
LED blinks (400 ms), so a shorter one stops the motors meanwhile, as it would on the robot.

``--explore`` runs the robot runtime's exploring step on the robot instead (:func:`explore`;
:mod:`rl_hardware.virtual.explore`): SLAM and the frontier explorer map the room from the robot's lidar
and wheel encoders and drive to its frontiers, told the room's start pose and size as a robot is. It
runs on the runtime's 100 ms tick, which reads one sonar a tick in turn; a sonar line is printed once
every sonar has been read (:class:`SonarLines`). The keys and the explorer share the drive through the
command arbiter (:mod:`rl_hardware.runtime.arbiter`): the arrows take it from the explorer and hand it
back once speed and turn are both back at zero, Enter halts and Home resumes, and the robot drives on
while the LED blinks. Who has the drive, and every refusal, is printed as it changes
(:class:`ArbiterLines`). ``--headless`` and ``--record`` end once the exploration has ended and the
wheels have stopped (or at ``--seconds``), and print how it ended; the viewer stays open on the stopped
robot. ``--keys`` presses its keys into the same loop (``--headless`` then needs ``--seconds``: a script
can leave the keys driving); the demo script (``--demo``) is refused, and so is a drive config whose
watchdog is under 200 ms (:data:`~rl_hardware.runtime.explore.MIN_WATCHDOG_NS`).

``--explore --save-map FILE.npz`` saves the map SLAM built, in the room's box, once the exploration
has stopped (:func:`~rl_hardware.runtime.explore.save_exploration_map`; a later session loads it with
:meth:`rl_navigation.mapping.saved_map.SavedMap.load`). It saves nothing when SLAM lost the robot,
says why and exits with :data:`MAP_NOT_SAVED_EXIT`, and saves nothing when interrupted. An existing
file, a missing folder and a ``.partial`` file left by a save that did not finish are refused
before the robot starts.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from rl_hardware.cli_args import INTERRUPTED
from rl_hardware.drive_config import load_drive_config
from rl_hardware.hcsr04 import HcSr04
from rl_hardware.led import Led, Pattern
from rl_hardware.linux_gpio import exit_on_signals
from rl_hardware.motors import Commands
from rl_hardware.range_finder import Reading, Status
from rl_hardware.runtime import Inbox, Outputs, RobotStep, RunReport, Sensors, run_virtual
from rl_hardware.runtime.arbiter import Arbiter, ArbiterStep, Priority
from rl_hardware.virtual.drivers import robot_drivers
from rl_hardware.virtual.key_script import (
    DEMO_SECONDS,
    DEMO_SEED,
    KEYS,
    KeyEvent,
    demo_script,
    parse_key_script,
    play_keys,
)
from rl_hardware.virtual.keys import KeySource, KeyTarget
from rl_hardware.virtual.robot import VirtualRobot, default_params
from rl_hardware.virtual.world import WHEELS, RobotModelError, build_world, robot_geometry
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import Layout, LayoutParams, generate_layout
from rl_navigation.video import VideoWriter, require_imageio_ffmpeg, taken

if TYPE_CHECKING:
    import mujoco

    from rl_hardware.runtime.explore import ExploreStep
    from rl_hardware.virtual.hardware import SimHardware

FRAME_NS = 16_666_667  # 60 frames a second
MODEL_REFUSED_EXIT = 3  # not 2: argparse exits with 2 on a usage error
MAP_NOT_SAVED_EXIT = 4  # --save-map: the run ended but its map was not saved
SAVE_MAP_SOURCE = "python -m rl_hardware.virtual --explore"
SONAR_PERIOD_NS = 250_000_000
BLINK = Pattern.blink(5.0, repeat=2)


class Lines(Protocol):
    """Where :func:`run` prints the sonar lines: a text stream, or anything ``print`` can write to."""

    def write(self, text: str, /) -> int: ...


class Teleop:
    """Keys to a target ``(v, omega)``, nudged a step per key press and held between presses.

    Args:
        drive: Receives the target on :meth:`feed`, and :meth:`press`'s halt and resume.
        step_v: Speed change per key, m/s.
        step_omega: Turn-rate change per key, rad/s.
        max_v: The speed's limit either way.
        max_omega: The turn rate's limit either way.
    """

    def __init__(
        self,
        drive: Commands,
        step_v: float = 0.05,
        step_omega: float = 0.25,
        max_v: float = 0.5,
        max_omega: float = 3.0,
    ) -> None:
        self.drive = drive
        self.step_v = step_v
        self.step_omega = step_omega
        self.max_v = max_v
        self.max_omega = max_omega
        self.v = 0.0
        self.omega = 0.0
        self.halted = False

    def press(self, key: int) -> str | None:
        """Act on ``key``; returns its name in :data:`KEYS`, or None for a key that is not bound.

        While halted the motion keys are dropped, so a resume leaves the robot still: a stop wins.
        """
        name = next((name for name, code in KEYS.items() if code == key), None)
        if self.halted and name in ("forward", "back", "left", "right"):
            return name
        if name in ("forward", "back"):
            step = self.step_v if name == "forward" else -self.step_v
            self.v = min(max(self.v + step, -self.max_v), self.max_v)
        elif name in ("left", "right"):
            step = self.step_omega if name == "left" else -self.step_omega
            self.omega = min(max(self.omega + step, -self.max_omega), self.max_omega)
        elif name == "halt":
            self.v = self.omega = 0.0
            self.halted = True
            self.drive.halt()
        elif name == "resume":
            self.halted = False
            self.drive.resume()
        return name

    def feed(self) -> None:
        """Send the target to the drive (ignored by a halted drive)."""
        self.drive.command(self.v, self.omega)


@contextlib.contextmanager
def _drivers(robot: VirtualRobot) -> Iterator[tuple[dict[str, HcSr04], Led | None]]:
    """The robot's sonars and its first LED (:func:`~rl_hardware.virtual.drivers.robot_drivers`)."""
    with robot_drivers(robot) as (sonars, leds):
        yield sonars, next(iter(leds.values()), None)


def _shown(name: str, reading: Reading) -> str:
    lost = "" if reading.status is Status.OK else f" ({reading.status.value})"
    return f"{name} {reading.range_m:.2f} m{lost}"


def _line(now_ns: int, readings: Sequence[tuple[str, Reading]]) -> str:
    return f"{now_ns / 1e9:7.2f} s  " + ", ".join(_shown(name, value) for name, value in readings)


def run(
    robot: VirtualRobot,
    seconds: float | None,
    keys: queue.SimpleQueue[int],
    *,
    running: Callable[[], bool] = lambda: True,
    out: Lines | None = None,
) -> None:
    """Drive ``robot`` from ``keys`` for ``seconds`` of virtual time (None: while ``running()``).

    Each frame drains the key queue into a :class:`Teleop`, whose speed stops at the drive's
    ``max_wheel_speed``, has it feed the drive and advances the robot a frame. With ``out``, every
    :data:`SONAR_PERIOD_NS` the sonars are read and their ranges written to it.
    """
    teleop = Teleop(robot.drive, max_v=robot.params.max_wheel_speed)
    clock = robot.clock
    end = None if seconds is None else clock.now_ns() + round(seconds * 1e9)
    next_reading = clock.now_ns()
    with _drivers(robot) as (sonars, led):
        while running() and (end is None or clock.now_ns() < end):
            while True:
                try:
                    key = keys.get_nowait()
                except queue.Empty:
                    break
                if teleop.press(key) == "blink" and led is not None:
                    teleop.feed()  # the pattern blocks; the watchdog counts from this command
                    led.play(BLINK)
            teleop.feed()
            if out is not None and sonars and clock.now_ns() >= next_reading:
                now = clock.now_ns()
                print(
                    _line(now, [(name, sonar.measure()) for name, sonar in sonars.items()]),
                    file=out,
                )
                next_reading += SONAR_PERIOD_NS
            frame = FRAME_NS if end is None else min(FRAME_NS, end - clock.now_ns())
            if frame > 0:
                robot.advance(frame)


class SonarLines:
    """A robot step that writes the sonars' ranges to ``out`` around ``step``: the runner reads one
    range finder a tick, in turn, so a line is written at the tick that completes a round, once every
    one of ``names`` has been read since the last line, each with its latest reading.

    Args:
        step: The step that drives.
        out: Where the lines go.
        names: The sonars, in the order a line shows them.
    """

    def __init__(self, step: RobotStep, out: Lines, names: Sequence[str]) -> None:
        self._step = step
        self._out = out
        self._names = tuple(names)
        self._latest: dict[str, Reading] = {}

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after writing a line if this tick completes a round."""
        self._latest.update(sensors.ranges)
        if self._names and all(name in self._latest for name in self._names):
            print(
                _line(now_ns, [(name, self._latest[name]) for name in self._names]), file=self._out
            )
            self._latest.clear()
        return self._step.step(now_ns, sensors)


class ArbiterLines:
    """A robot step that writes the arbiter's decisions to ``out`` after ``step``, one line each, as
    they are made (:meth:`~rl_hardware.runtime.arbiter.Arbiter.decisions`).

    Args:
        step: The step that drives.
        arbiter: Whose decisions are written.
        out: Where the lines go.
    """

    def __init__(self, step: RobotStep, arbiter: Arbiter, out: Lines) -> None:
        self._step = step
        self._arbiter = arbiter
        self._out = out

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after writing the decisions it made."""
        outputs = self._step.step(now_ns, sensors)
        for decision in self._arbiter.decisions():
            print(
                f"{decision.time_ns / 1e9:7.2f} s  {decision.source} {decision.kind} "
                f"{decision.outcome.value}: {decision.reason}",
                file=self._out,
            )
        return outputs


class _Posted:
    """A key script's way into the run's inbox: :func:`play_keys` puts, the inbox is posted to."""

    def __init__(self, inbox: Inbox) -> None:
        self.put = inbox.post


def explore(
    hardware: SimHardware,
    step: ExploreStep,
    seconds: float | None,
    *,
    inbox: Inbox | None = None,
    running: Callable[[], bool] = lambda: True,
    out: Lines | None = None,
    decisions: Lines | None = None,
    until_done: bool = True,
) -> RunReport:
    """Run the exploring ``step`` on ``hardware`` with
    :func:`~rl_hardware.runtime.runner.run_virtual`, as ``--explore`` does, for ``seconds`` of
    virtual time (None: no limit) while ``running()``.

    The viewer's keys posted to ``inbox`` and the exploring step share the drive through an
    :class:`~rl_hardware.runtime.arbiter.ArbiterStep`: the keys
    (:class:`~rl_hardware.virtual.keys.KeySource`, End blinking the robot's first LED with
    :data:`BLINK`) as the user, the step as autonomy. With ``out``, the sonar lines
    (:class:`SonarLines`) are written to it, and the arbiter's decisions (:class:`ArbiterLines`) to
    ``decisions``, or to ``out`` when it is None (a recording shows ``out``'s last line as its sonars).
    ``until_done`` ends the run once the exploration has ended and the wheels have stopped
    (:func:`~rl_hardware.virtual.explore.finished`). The run ends with the drive halted.
    """
    from rl_hardware.virtual.explore import finished

    bundle, robot = hardware.bundle, hardware.robot
    keys = KeySource(
        KeyTarget(max_v=robot.params.max_wheel_speed), BLINK, next(iter(bundle.lights), None)
    )
    arbitrated = ArbiterStep({"keys": (Priority.USER, keys), "explore": (Priority.AUTONOMY, step)})
    keyed: RobotStep = arbitrated
    decisions = out if decisions is None else decisions
    if decisions is not None:
        keyed = ArbiterLines(keyed, arbitrated.arbiter, decisions)
    if out is not None:
        keyed = SonarLines(keyed, out, list(bundle.range_finders))

    def until() -> bool:
        return not running() or (until_done and finished(step, robot.drive))

    max_ns = None if seconds is None else round(seconds * 1e9)
    return run_virtual(keyed, bundle, robot, inbox=inbox, until=until, max_ns=max_ns)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.virtual",
        description="Drive the virtual robot from the keyboard in MuJoCo's viewer.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="draws the room and the sonars' noise (default 0)"
    )
    parser.add_argument(
        "--robot-xml", help="your robot's MJCF model (the contract: rl_hardware.virtual.world)"
    )
    parser.add_argument(
        "--drive-config",
        type=Path,
        metavar="ROBOT.toml",
        help="your robot's drive settings (rl_hardware.drive_config), [motorplate] ignored "
        "(default: built-in settings with the model's wheel base)",
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="print the model's geometry, sonars and LEDs, or every problem with it, and exit",
    )
    parser.add_argument("--headless", action="store_true", help="no window; run --seconds and exit")
    parser.add_argument(
        "--seconds",
        type=_positive,
        default=None,
        help="virtual seconds to run (default: until closed)",
    )
    script = parser.add_mutually_exclusive_group()
    script.add_argument("--keys", type=Path, help="a key script to press keys at set times")
    script.add_argument(
        "--demo",
        action="store_true",
        help=f"play the packaged demo key script (seed {DEMO_SEED}, {DEMO_SECONDS:g} s unless given)",
    )
    parser.add_argument(
        "--explore",
        action="store_true",
        help="explore the room on the lidar: SLAM and the frontier explorer drive, the arrow keys "
        "take over until both are back at zero; --headless runs until the exploration ends unless "
        "--seconds is given (which it needs with --keys)",
    )
    parser.add_argument(
        "--record", type=Path, metavar="OUT.mp4", help="render to a new MP4 instead of the viewer"
    )
    parser.add_argument(
        "--save-map",
        type=Path,
        metavar="FILE.npz",
        help="with --explore: save the map SLAM built to a new file once the exploration stops "
        "(not when SLAM lost the robot)",
    )
    parser.add_argument("--fps", type=_positive, default=30.0, help="--record's frames per second")
    parser.add_argument(
        "--size", type=_size, default=(1280, 720), metavar="WxH", help="--record's frame size"
    )
    return parser


MIN_FRAME_SIDE = 64  # pixels: room for the map inset (a third of the shorter side) and its margins


def _size(text: str) -> tuple[int, int]:
    """``--size``: even sides (H.264 in yuv420p needs them; an odd one would be padded), each at
    least :data:`MIN_FRAME_SIDE`."""
    width, _, height = text.lower().partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise argparse.ArgumentTypeError(
            f"expected WIDTHxHEIGHT in pixels, such as 1280x720, not {text!r}"
        )
    sides = int(width), int(height)
    if min(sides) < MIN_FRAME_SIDE or any(side % 2 for side in sides):
        raise argparse.ArgumentTypeError(
            f"{text!r}: both sides must be even and at least {MIN_FRAME_SIDE} pixels"
        )
    return sides


def _positive(text: str) -> float:
    """``--seconds`` and ``--fps``: a positive finite number."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"expected a positive finite number, not {text!r}")
    return value


FOLLOW_DISTANCE = 1.2  # metres from the robot
FOLLOW_ELEVATION = -35.0  # degrees: looking down at it


def follow(camera: mujoco.MjvCamera, model: mujoco.MjModel) -> None:
    """Point the viewer's ``camera`` at the robot's base and keep it there as it drives (the mouse
    still orbits and zooms)."""
    import mujoco

    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("base").id
    camera.distance = FOLLOW_DISTANCE
    camera.elevation = FOLLOW_ELEVATION


class Viewer(Protocol):
    """What :func:`paced` needs of MuJoCo's passive viewer."""

    def sync(self) -> None: ...


def paced(
    viewer: Viewer,
    robot: VirtualRobot,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[], None]:
    """A frame action: hand the state to the viewer, then sleep until the wall clock catches up with
    the virtual one (never to catch up a wall clock that is ahead)."""
    wall_start = monotonic()
    virtual_start = robot.clock.now_ns()

    def show() -> None:
        viewer.sync()
        ahead = (robot.clock.now_ns() - virtual_start) / 1e9 - (monotonic() - wall_start)
        if ahead > 0:
            sleep(ahead)

    return show


VIEWER_JOIN_S = 5.0  # how long to wait for the viewer's thread to finish after closing it


@contextlib.contextmanager
def viewer_session[Session: contextlib.AbstractContextManager[Any]](
    launch: Callable[[], Session],
) -> Iterator[Session]:
    """Open the viewer with ``launch`` and, after closing it, wait for the threads the launch started.

    MuJoCo's passive viewer renders on a thread of its own, and closing its handle only asks that
    thread to stop. Returning before it has stopped lets the interpreter's exit (``glfw.terminate``)
    race the render loop, which hangs or crashes the process.
    """
    before = set(threading.enumerate())
    handle = launch()
    started = set(threading.enumerate()) - before
    try:
        with handle:
            yield handle
    finally:
        for thread in started:
            thread.join(VIEWER_JOIN_S)


NO_DISPLAY_EXIT = 2
NO_DISPLAY = (
    "no display: the viewer needs a desktop session (DISPLAY or WAYLAND_DISPLAY is not set, as over SSH). "
    "Run it from a terminal on the desktop, use --headless --seconds N, or start a virtual screen "
    "(Xvfb :99 -screen 0 1280x800x24 +extension GLX &) and run with DISPLAY=:99."
)


def _has_display() -> bool:
    """Whether a window can open: always on Windows and macOS; on Linux, an X or Wayland display.
    Without one MuJoCo's viewer ends the process from C, with no exception to catch."""
    if not sys.platform.startswith("linux"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


VIRTUAL_EXTRA = 'rl-hardware\'s virtual extra (pip install -e "./packages/rl-hardware[virtual]")'
NO_RENDERER = (
    "cannot render offscreen ({error}). With no GPU driver for EGL, install OSMesa and run with "
    "MUJOCO_GL=osmesa."
)


def _events(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[KeyEvent]:
    """The key script's events (none without one), checked against ``--seconds``."""
    if args.demo:
        source, text = "the demo script", demo_script()
    elif args.keys is not None:
        source = str(args.keys)
        try:
            text = args.keys.read_text(encoding="utf-8")
        except OSError as error:
            parser.error(f"--keys {source}: {error.strerror}.")
        except UnicodeDecodeError:
            parser.error(f"--keys {source}: not UTF-8 text.")
    else:
        return []
    try:
        events = parse_key_script(text)
    except ValueError as error:
        parser.error(f"{source}: {error}")
    if events and args.seconds is not None and events[-1].time_ns > round(args.seconds * 1e9):
        parser.error(
            f"{source}: a key at {events[-1].time_ns / 1e9:g} s, after the {args.seconds:g} s run."
        )
    return events


CHECK_ROOM = Arena(1.0, 1.0)  # an empty room: a model is checked at the corner, facing along x


def room(seed: int, robot_xml: str | Path | None) -> tuple[Layout, np.random.SeedSequence]:
    """The room drawn by ``seed`` for a robot model, and the seed of the robot's own noise.

    With ``robot_xml`` the start keeps the model's footprint clear (``LayoutParams.robot_radius``);
    without it (the packaged robot) the room is the default one, so a seed draws the room it always
    did. Giving the packaged file's path sizes the room to its footprint like any other model's.

    Raises:
        RobotModelError: ``robot_xml`` does not load, breaks the contract, or is too big for the room.
    """
    layout_seed, robot_seed = np.random.SeedSequence(seed).spawn(2)
    if robot_xml is None:
        return generate_layout(np.random.default_rng(layout_seed)), robot_seed
    footprint = robot_geometry(build_world(CHECK_ROOM, robot_xml)).footprint_radius
    try:
        params = LayoutParams(robot_radius=footprint)
        return generate_layout(np.random.default_rng(layout_seed), params), robot_seed
    except (ValueError, RuntimeError) as error:
        size = LayoutParams()
        raise RobotModelError(
            f"The robot's footprint, {footprint:.2f} m, does not fit the {size.width:g} x "
            f"{size.height:g} m room: check the model's units (metres) and that only the robot "
            f"collides ({error})"
        ) from error


def _fixed(value: float, digits: int) -> str:
    """``value`` to ``digits`` decimals, never ``-0.000``."""
    return f"{round(value, digits) + 0.0:.{digits}f}"


def check_model(robot_xml: str | Path | None, out: Lines) -> None:
    """Print to ``out`` what the drivers will find in a robot model: the drive's geometry, each
    sonar's trigger and echo offsets and its mount in the base's frame, each LED's offset; and a
    note, not a refusal, on wheel joints without armature, whose wheels slip.

    The model is also given seed 0's room, as a run would be, so a model too big for the room is
    refused here too.

    Raises:
        RobotModelError: The model does not load, breaks the contract, or is too big for the room.
    """
    room(0, robot_xml)
    with VirtualRobot(CHECK_ROOM, (0.0, 0.0, 0.0), robot_xml=robot_xml) as robot:
        geometry = robot.geometry
        left, right = geometry.wheel_scale
        source = "the packaged robot.xml" if robot_xml is None else str(robot_xml)
        print(f"robot model: {source}", file=out)
        print(
            f"wheel radius {geometry.wheel_radius:.4f} m, wheel base {geometry.wheel_base:.4f} m, "
            f"wheel scale left {left:+g}, right {right:+g}",
            file=out,
        )
        print(f"footprint radius {geometry.footprint_radius:.4f} m", file=out)
        print("sonars (fake chip offsets; mount in the base's frame):", file=out)
        for name, (trigger, echo) in robot.sonar_pins.items():
            origin, heading = robot.sonar_pose(name)
            print(
                f"  {name}: trigger {trigger}, echo {echo}, at ({_fixed(origin[0], 3)}, "
                f"{_fixed(origin[1], 3)}) m facing {_fixed(math.degrees(heading), 1)} degrees",
                file=out,
            )
        print("LEDs (fake chip offsets):", file=out)
        for name, pin in robot.led_pins.items():
            print(f"  {name}: pin {pin}", file=out)
        bare = [wheel for wheel in WHEELS if robot.model.joint(wheel).armature[0] == 0.0]
        if bare:
            print(
                f"note: no armature on {' and '.join(bare)}: the wheels may slip on the floor as the "
                "drive ramps or reverses",
                file=out,
            )
        print("the model follows the contract.", file=out)


class _Exploring(NamedTuple):
    """``--explore``'s parts: the robot's hardware, the exploring step and the keys' inbox."""

    hardware: SimHardware
    step: ExploreStep
    inbox: Inbox
    save_map: Path | None = None
    seed: int = 0


@contextlib.contextmanager
def _session(args: argparse.Namespace) -> Iterator[tuple[VirtualRobot, _Exploring | None]]:
    """The robot the arguments ask for, in the room its seed draws, and with ``--explore`` its
    exploring parts (imported only then: SLAM and the planner), closed together."""
    layout, robot_seed = room(args.seed, args.robot_xml)
    params = None if args.drive_config is None else args.drive_config.params
    if not args.explore:
        with VirtualRobot(
            layout.arena, layout.start, params=params, robot_xml=args.robot_xml, seed=robot_seed
        ) as robot:
            yield robot, None
        return
    from rl_hardware.virtual import explore as explore_module
    from rl_hardware.virtual.hardware import SimHardware

    if params is None:
        params = default_params(robot_geometry(build_world(CHECK_ROOM, args.robot_xml)))
    with SimHardware.build(
        layout.arena, layout.start, params, robot_xml=args.robot_xml, seed=robot_seed
    ) as hardware:
        step = explore_module.exploring_step(hardware, layout.start, layout.arena)
        yield hardware.robot, _Exploring(hardware, step, Inbox(), args.save_map, args.seed)


def _drive(
    robot: VirtualRobot,
    exploring: _Exploring | None,
    seconds: float | None,
    keys: queue.SimpleQueue[int],
    out: Lines,
    *,
    running: Callable[[], bool] = lambda: True,
    until_done: bool = True,
) -> int:
    """Drive from the keys (:func:`run`), or explore (:func:`explore`), print how it ended and save
    its map if asked; returns the exit status."""
    if exploring is None:
        run(robot, seconds, keys, running=running, out=out)
        return 0
    hardware, step, inbox, save_map, seed = exploring
    explore(
        hardware,
        step,
        seconds,
        inbox=inbox,
        running=running,
        out=out,
        decisions=sys.stdout,  # not a recording's sonar caption
        until_done=until_done,
    )
    print(f"exploration {step.status} at {robot.clock.now_ns() / 1e9:.1f} s ({step.steps} steps)")
    if save_map is None:
        return 0
    return _save_map(step, save_map, seed)


def _save_map(step: ExploreStep, path: Path, seed: int) -> int:
    """``--save-map``: save the exploration's map and say so, or say why not."""
    from rl_hardware.runtime.explore import save_exploration_map

    meta = {
        "source": SAVE_MAP_SOURCE,
        "seed": seed,
        "explorer_status": step.status,
        "steps": step.steps,
    }
    try:
        saved = save_exploration_map(step, path, meta)
    except OSError as error:  # FileExistsError among them: made since the start
        saved = str(error)
    if isinstance(saved, str):
        print(f"map not saved to {path}: {saved}", file=sys.stderr)
        return MAP_NOT_SAVED_EXIT
    rows, cols = saved.log_odds.shape
    print(f"map saved to {path} ({rows} x {cols} cells at {saved.resolution:g} m)")
    return 0


def _record(args: argparse.Namespace, events: list[KeyEvent]) -> int:
    """Run ``--seconds`` with the scripted keys, rendering every frame to ``--record``."""
    from rl_hardware.virtual import recording  # it imports this module's follow

    backend = recording.gl_backend(os.environ, sys.platform)
    if backend is not None:
        os.environ["MUJOCO_GL"] = backend  # before MuJoCo is imported
    with (
        exit_on_signals(),
        _session(args) as (robot, exploring),
        VideoWriter(args.record, fps=args.fps, extra=VIRTUAL_EXTRA) as writer,
    ):
        try:
            recorder = recording.Recorder(
                robot, robot.arena, writer.append, size=args.size, fps=args.fps
            )
        except recording.RenderError as error:
            print(NO_RENDERER.format(error=error), file=sys.stderr)
            return NO_DISPLAY_EXIT
        with recorder:
            keys: queue.SimpleQueue[int] = queue.SimpleQueue()
            pressed = keys if exploring is None else _Posted(exploring.inbox)
            play_keys(robot, events, pressed, partial(setattr, recorder, "caption"))
            if exploring is not None:
                from rl_hardware.runtime.explore import slam_map

                recorder.slam_map = slam_map(exploring.step)
            recorder.start(args.seconds)
            status = _drive(robot, exploring, args.seconds, keys, recorder.out)
    print(f"wrote {writer.count} frames to {args.record}")
    return status


def main(argv: list[str] | None = None) -> int:
    """Run the virtual robot; returns the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.check_model:
        given = [
            flag
            for flag, value in (
                ("--headless", args.headless),
                ("--seconds", args.seconds is not None),
                ("--keys", args.keys is not None),
                ("--demo", args.demo),
                ("--explore", args.explore),
                ("--record", args.record is not None),
                ("--save-map", args.save_map is not None),
                ("--seed", args.seed is not None),
                ("--drive-config", args.drive_config is not None),
            )
            if value
        ]
        if given:
            parser.error(f"--check-model runs nothing: drop {', '.join(given)}.")
        return _refused_or(partial(check_model, args.robot_xml, sys.stdout))
    if args.demo:
        args.seed = DEMO_SEED if args.seed is None else args.seed
        args.seconds = DEMO_SECONDS if args.seconds is None else args.seconds
    args.seed = 0 if args.seed is None else args.seed
    if args.explore and args.demo:
        parser.error("argument --demo: not allowed with argument --explore")
    if args.headless and args.seconds is None and not args.explore:
        parser.error("--headless needs --seconds")
    if args.headless and args.explore and args.keys is not None and args.seconds is None:
        parser.error(
            "--headless --explore --keys needs --seconds: a key script can leave the keys driving."
        )
    if args.record is not None:
        if args.seconds is None:
            parser.error("--record needs --seconds")
        if taken(args.record):
            parser.error(f"--record {args.record} already exists; choose a new file.")
    if args.save_map is not None:
        if not args.explore:
            parser.error("--save-map needs --explore")
        if args.save_map.suffix.lower() != ".npz":
            parser.error(f"--save-map {args.save_map}: a map file's name must end in .npz")
        if taken(args.save_map):
            parser.error(f"--save-map {args.save_map} already exists; choose a new file.")
        if not args.save_map.parent.is_dir():
            parser.error(f"--save-map {args.save_map}: no folder {args.save_map.parent}.")
        unfinished = args.save_map.with_name(args.save_map.name + ".partial")
        if taken(unfinished):
            parser.error(
                f"--save-map: {unfinished} is left from a save that did not finish; move or delete it."
            )
    events = _events(parser, args)
    if args.drive_config is not None:
        try:
            args.drive_config = load_drive_config(args.drive_config)
        except (ValueError, OSError) as error:
            parser.error(f"--drive-config: {error}")
        if args.explore:
            from rl_hardware.runtime.explore import check_watchdog

            try:
                check_watchdog(args.drive_config.params)
            except ValueError as error:
                parser.error(f"--explore with this --drive-config: {error}")
    if args.record is not None:
        try:
            require_imageio_ffmpeg(VIRTUAL_EXTRA)
        except ImportError as error:
            parser.error(str(error))
    elif not args.headless and not _has_display():
        print(NO_DISPLAY, file=sys.stderr)
        return NO_DISPLAY_EXIT
    return _refused_or(partial(_run, args, events))


def _refused_or(action: Callable[[], int | None]) -> int:
    """Run ``action`` and return its exit status (0 for None), or print why the robot model was
    refused and return :data:`MODEL_REFUSED_EXIT`."""
    try:
        return action() or 0
    except RobotModelError as error:
        print(f"the robot model was refused:\n{error}", file=sys.stderr)
        return MODEL_REFUSED_EXIT


def _run(args: argparse.Namespace, events: list[KeyEvent]) -> int:
    """Record, run headless or open the viewer, as the arguments ask."""
    try:
        if args.record is not None:
            return _record(args, events)
        with exit_on_signals(), _session(args) as (robot, exploring):
            keys: queue.SimpleQueue[int] = queue.SimpleQueue()
            play_keys(robot, events, keys if exploring is None else _Posted(exploring.inbox))
            if args.headless:
                return _drive(robot, exploring, args.seconds, keys, sys.stdout)
            import mujoco.viewer

            pressed = keys.put if exploring is None else exploring.inbox.post
            launch = partial(
                mujoco.viewer.launch_passive, robot.model, robot.data, key_callback=pressed
            )
            with viewer_session(launch) as viewer:
                with viewer.lock():
                    follow(viewer.cam, robot.model)
                robot.every(FRAME_NS, paced(viewer, robot))
                return _drive(
                    robot,
                    exploring,
                    args.seconds,
                    keys,
                    sys.stdout,
                    running=viewer.is_running,
                    until_done=False,  # the window stays open on the stopped robot
                )
    except KeyboardInterrupt:
        print("interrupted: the motors are stopped and the robot closed.", file=sys.stderr)
        if args.record is not None and taken(args.record):
            print(f"the recording so far is in {args.record}.", file=sys.stderr)
        return INTERRUPTED
