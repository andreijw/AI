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
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.led import Led, Pattern
from rl_hardware.linux_gpio import exit_on_signals
from rl_hardware.range_finder import Reading, Status
from rl_hardware.virtual.key_script import (
    DEMO_SECONDS,
    DEMO_SEED,
    KEYS,
    KeyEvent,
    demo_script,
    parse_key_script,
    play_keys,
)
from rl_hardware.virtual.robot import VirtualRobot
from rl_navigation.sim.layouts import Layout, generate_layout
from rl_navigation.video import VideoWriter, require_imageio_ffmpeg, taken

if TYPE_CHECKING:
    import mujoco

FRAME_NS = 16_666_667  # 60 frames a second
INTERRUPTED = 130  # the shell's code for Ctrl-C
SONAR_PERIOD_NS = 250_000_000
BLINK = Pattern.blink(5.0, repeat=2)


class Lines(Protocol):
    """Where :func:`run` prints the sonar lines: a text stream, or anything ``print`` can write to."""

    def write(self, text: str, /) -> int: ...


class Commands(Protocol):
    """What :class:`Teleop` needs of a drive."""

    def command(self, v: float, omega: float) -> None: ...

    def halt(self) -> None: ...

    def resume(self) -> None: ...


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
    """The robot code's own drivers on the robot's hardware, released afterwards, unless the robot
    closed first (an error or a stop in :meth:`VirtualRobot.advance`): its chip released their lines."""

    def unless_closed(close: Callable[[], None]) -> Callable[[], None]:
        return lambda: None if robot.closed else close()

    with contextlib.ExitStack() as stack:
        sonars = {}
        for name, (trigger, echo) in robot.sonar_pins.items():
            sonars[name] = HcSr04(robot.chip, robot.clock, HcSr04Settings(trigger, echo))
            stack.callback(unless_closed(sonars[name].close))
        led = None
        if robot.led_pins:
            led = Led.on_chip(robot.chip, next(iter(robot.led_pins.values())), robot.clock)
            stack.callback(unless_closed(led.close))
        yield sonars, led


def _shown(name: str, reading: Reading) -> str:
    lost = "" if reading.status is Status.OK else f" ({reading.status.value})"
    return f"{name} {reading.range_m:.2f} m{lost}"


def run(
    robot: VirtualRobot,
    seconds: float | None,
    keys: queue.SimpleQueue[int],
    *,
    running: Callable[[], bool] = lambda: True,
    out: Lines | None = None,
) -> None:
    """Drive ``robot`` from ``keys`` for ``seconds`` of virtual time (None: while ``running()``).

    Each frame drains the key queue, feeds the drive and advances the robot a frame. With ``out``,
    every :data:`SONAR_PERIOD_NS` the sonars are read and their ranges written to it.
    """
    teleop = Teleop(robot.drive)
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
                ranges = ", ".join(_shown(name, sonar.measure()) for name, sonar in sonars.items())
                print(f"{clock.now_ns() / 1e9:7.2f} s  {ranges}", file=out)
                next_reading += SONAR_PERIOD_NS
            frame = FRAME_NS if end is None else min(FRAME_NS, end - clock.now_ns())
            if frame > 0:
                robot.advance(frame)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.virtual",
        description="Drive the virtual robot from the keyboard in MuJoCo's viewer.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="draws the room and the sonars' noise (default 0)"
    )
    parser.add_argument("--robot-xml", help="a robot MJCF with the packaged model's named elements")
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
        "--record", type=Path, metavar="OUT.mp4", help="render to a new MP4 instead of the viewer"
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


def _layout(args: argparse.Namespace) -> tuple[Layout, np.random.SeedSequence]:
    """The room drawn by ``--seed``, and the seed of the robot's own noise."""
    layout_seed, robot_seed = np.random.SeedSequence(args.seed).spawn(2)
    return generate_layout(np.random.default_rng(layout_seed)), robot_seed


def _record(args: argparse.Namespace, events: list[KeyEvent]) -> int:
    """Run ``--seconds`` with the scripted keys, rendering every frame to ``--record``."""
    from rl_hardware.virtual import recording  # it imports this module's follow

    backend = recording.gl_backend(os.environ, sys.platform)
    if backend is not None:
        os.environ["MUJOCO_GL"] = backend  # before MuJoCo is imported
    layout, robot_seed = _layout(args)
    with (
        exit_on_signals(),
        VirtualRobot(
            layout.arena, layout.start, robot_xml=args.robot_xml, seed=robot_seed
        ) as robot,
        VideoWriter(args.record, fps=args.fps, extra=VIRTUAL_EXTRA) as writer,
    ):
        try:
            recorder = recording.Recorder(
                robot, layout.arena, writer.append, size=args.size, fps=args.fps
            )
        except recording.RenderError as error:
            print(NO_RENDERER.format(error=error), file=sys.stderr)
            return NO_DISPLAY_EXIT
        with recorder:
            keys: queue.SimpleQueue[int] = queue.SimpleQueue()
            play_keys(robot, events, keys, partial(setattr, recorder, "caption"))
            recorder.start(args.seconds)
            run(robot, args.seconds, keys, out=recorder.out)
    print(f"wrote {writer.count} frames to {args.record}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the virtual robot; returns the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.demo:
        args.seed = DEMO_SEED if args.seed is None else args.seed
        args.seconds = DEMO_SECONDS if args.seconds is None else args.seconds
    args.seed = 0 if args.seed is None else args.seed
    if args.headless and args.seconds is None:
        parser.error("--headless needs --seconds")
    if args.record is not None:
        if args.seconds is None:
            parser.error("--record needs --seconds")
        if taken(args.record):
            parser.error(f"--record {args.record} already exists; choose a new file.")
    events = _events(parser, args)
    if args.record is not None:
        try:
            require_imageio_ffmpeg(VIRTUAL_EXTRA)
        except ImportError as error:
            parser.error(str(error))
    elif not args.headless and not _has_display():
        print(NO_DISPLAY, file=sys.stderr)
        return NO_DISPLAY_EXIT
    try:
        if args.record is not None:
            return _record(args, events)
        layout, robot_seed = _layout(args)
        with (
            exit_on_signals(),
            VirtualRobot(
                layout.arena, layout.start, robot_xml=args.robot_xml, seed=robot_seed
            ) as robot,
        ):
            keys: queue.SimpleQueue[int] = queue.SimpleQueue()
            play_keys(robot, events, keys)
            if args.headless:
                run(robot, args.seconds, keys, out=sys.stdout)
                return 0
            import mujoco.viewer

            launch = partial(
                mujoco.viewer.launch_passive, robot.model, robot.data, key_callback=keys.put
            )
            with viewer_session(launch) as viewer:
                with viewer.lock():
                    follow(viewer.cam, robot.model)
                robot.every(FRAME_NS, paced(viewer, robot))
                run(robot, args.seconds, keys, running=viewer.is_running, out=sys.stdout)
    except KeyboardInterrupt:
        print("interrupted: the motors are stopped and the robot closed.", file=sys.stderr)
        if args.record is not None and taken(args.record):
            print(f"the recording so far is in {args.record}.", file=sys.stderr)
        return INTERRUPTED
    return 0
