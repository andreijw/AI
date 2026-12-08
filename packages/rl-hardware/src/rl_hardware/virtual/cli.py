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
"""

from __future__ import annotations

import argparse
import contextlib
import queue
import sys
import time
from collections.abc import Callable, Iterator
from typing import Protocol, TextIO

import numpy as np

from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.led import Led, Pattern
from rl_hardware.linux_gpio import exit_on_signals
from rl_hardware.range_finder import Reading, Status
from rl_hardware.virtual.robot import VirtualRobot
from rl_navigation.sim.layouts import generate_layout

# GLFW key codes, as the viewer's key callback receives them.
KEYS = {
    "forward": 265,  # Up
    "back": 264,  # Down
    "left": 263,  # Left
    "right": 262,  # Right
    "halt": 257,  # Enter
    "resume": 268,  # Home
    "blink": 269,  # End
}
FRAME_NS = 16_666_667  # 60 frames a second
SONAR_PERIOD_NS = 250_000_000
BLINK = Pattern.blink(5.0, repeat=2)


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
    """The robot code's own drivers on the robot's hardware, released afterwards."""
    with contextlib.ExitStack() as stack:
        sonars = {}
        for name, (trigger, echo) in robot.sonar_pins.items():
            sonars[name] = HcSr04(robot.chip, robot.clock, HcSr04Settings(trigger, echo))
            stack.callback(sonars[name].close)
        led = None
        if robot.led_pins:
            led = Led.on_chip(robot.chip, next(iter(robot.led_pins.values())), robot.clock)
            stack.callback(led.close)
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
    out: TextIO | None = None,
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
    parser.add_argument("--seed", type=int, default=0, help="draws the room and the sonars' noise")
    parser.add_argument("--robot-xml", help="a robot MJCF with the packaged model's named elements")
    parser.add_argument("--headless", action="store_true", help="no window; run --seconds and exit")
    parser.add_argument(
        "--seconds", type=float, default=None, help="virtual seconds to run (default: until closed)"
    )
    return parser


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


def main(argv: list[str] | None = None) -> int:
    """Run the virtual robot; returns the exit code."""
    args = _parser().parse_args(argv)
    if args.headless and args.seconds is None:
        _parser().error("--headless needs --seconds")
    layout_seed, robot_seed = np.random.SeedSequence(args.seed).spawn(2)
    layout = generate_layout(np.random.default_rng(layout_seed))
    with (
        exit_on_signals(),
        VirtualRobot(
            layout.arena, layout.start, robot_xml=args.robot_xml, seed=robot_seed
        ) as robot,
    ):
        if args.headless:
            run(robot, args.seconds, queue.SimpleQueue(), out=sys.stdout)
            return 0
        import mujoco.viewer

        pressed: queue.SimpleQueue[int] = queue.SimpleQueue()
        with mujoco.viewer.launch_passive(
            robot.model, robot.data, key_callback=pressed.put
        ) as viewer:
            robot.every(FRAME_NS, paced(viewer, robot))
            run(robot, args.seconds, pressed, running=viewer.is_running, out=sys.stdout)
    return 0
