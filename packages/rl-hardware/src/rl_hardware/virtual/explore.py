"""The virtual robot explores on its own: SLAM and the frontier explorer drive it from its lidar and
wheel encoders (``python -m rl_hardware.virtual --explore``).

:class:`Explorer` is a command source for :func:`rl_hardware.virtual.cli.run`, as the keys are. Every
:data:`EXPLORE_PERIOD_NS` of the robot's clock it reads the encoders and the lidar, gives both to its
steering (a :class:`~rl_navigation.autonomy.SlamExplorer`) and drives the command it returns; every
frame between it sends that command again, which keeps the drive's watchdog fed. It holds the drive,
the clock and the two readers, never the robot: it sees only what the robot's code would see.

While the drive is halted the steering is not stepped, so the exploration's budgets do not run down;
on resume it steps at once, with the encoders' travel since its last step, and a period later. A step
delayed otherwise (by the sonars' readings in :func:`~rl_hardware.virtual.cli.run`) is caught up, so
the steps keep their rate. The blink key (End) stops the robot for the pattern's 400 ms, during
which nothing is stepped or sent: it would otherwise drive on blind, farther than the speed cap
allows. On a model without an LED it stops the robot for one frame. Once the exploration has
ended (complete, timed out or lost) it commands a stop, and it is :attr:`~Explorer.done` when the
wheels have stopped.

:func:`explorer_for` builds it on a robot: the robot's own lidar and encoders, the navigation planned
for its footprint, and speed limits the drive's settings allow (:func:`speed_limits`). The steering
starts at the robot's start pose, in the arena's frame, as the navigation benchmarks do.

The settings it shares with the robot runtime's exploring step (:data:`EXPLORE_PERIOD_NS`,
:data:`MIN_WATCHDOG_NS`, :func:`speed_limits`, :func:`check_watchdog`, :class:`Steering`) come from
:mod:`rl_hardware.runtime.explore`, and :func:`slam_steering` is its
:func:`~rl_hardware.runtime.explore.explore_steering` given the simulator's truth.

One of the two modules of ``rl_hardware`` allowed to import ``rl_navigation.autonomy`` and
``rl_navigation.planning`` (``tests/test_source_conventions.py``): imported only for ``--explore``,
so the rest of the virtual robot loads no planner and no SLAM.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from rl_hardware.drive import DifferentialDrive
from rl_hardware.gpio import Clock
from rl_hardware.runtime.explore import (
    EXPLORE_PERIOD_NS,
    MIN_WATCHDOG_NS,
    Steering,
    check_watchdog,
    explore_steering,
    speed_limits,
)
from rl_hardware.runtime.hardware import Reader
from rl_hardware.virtual.key_script import KEYS
from rl_hardware.virtual.sensors import VirtualEncoders, VirtualLidar
from rl_navigation.autonomy import SlamExplorer
from rl_navigation.planning import Command, ExplorerParams
from rl_navigation.planning.explorer import EXPLORING, STARTING

if TYPE_CHECKING:
    from rl_hardware.virtual.robot import VirtualRobot

__all__ = [
    "EXPLORE_PERIOD_NS",
    "MIN_WATCHDOG_NS",
    "Explorer",
    "Steering",
    "check_watchdog",
    "explorer_for",
    "slam_map",
    "slam_steering",
    "speed_limits",
]

_STOP = Command(0.0, 0.0)


class Explorer:
    """Steers a drive from a lidar and encoders (see the module docstring).

    Args:
        drive: The drive it commands, halts and resumes.
        clock: The drive's clock, which times the steering's steps.
        lidar: The scans.
        encoders: The wheels' travel since the last read.
        steering: Turns each step's travel and scan into a command.
        period_ns: Time between two steps.

    Raises:
        ValueError: A period that is not positive.
    """

    def __init__(
        self,
        drive: DifferentialDrive,
        clock: Clock,
        lidar: Reader,
        encoders: Reader,
        steering: Steering,
        period_ns: int = EXPLORE_PERIOD_NS,
    ) -> None:
        if period_ns <= 0:
            raise ValueError(f"The explorer's period must be positive, got {period_ns} ns.")
        self._drive = drive
        self._clock = clock
        self._lidar = lidar
        self._encoders = encoders
        self._steering = steering
        self._period_ns = period_ns
        self._next_step_ns = clock.now_ns()
        self._command = _STOP
        self._blinking = False  # the next feed stops the robot for the blink
        self._resumed = False  # halted since the last step: step at once, then a period on
        self.steps = 0

    @property
    def steering(self) -> Steering:
        """The steering (read it; :meth:`feed` is its only caller)."""
        return self._steering

    @property
    def status(self) -> str:
        """The steering's status."""
        return self._steering.status

    @property
    def ended(self) -> bool:
        """Whether the exploration has ended: complete, timed out or lost."""
        return self.status not in (STARTING, EXPLORING)

    @property
    def done(self) -> bool:
        """Whether the exploration has ended and the wheels have stopped."""
        return self.ended and self._drive.speeds == (0.0, 0.0)

    def press(self, key: int) -> str | None:
        """Act on ``key``: halt and resume reach the drive, blink stops the robot at the next feed (the
        one :func:`~rl_hardware.virtual.cli.run` sends before the pattern blocks), the motion keys are
        ignored. Returns its name in :data:`~rl_hardware.virtual.key_script.KEYS`, or None for a key
        that is not bound."""
        name = next((name for name, code in KEYS.items() if code == key), None)
        if name == "halt":
            self._drive.halt()
        elif name == "resume":
            self._drive.resume()
        elif name == "blink":
            self._blinking = True
        return name

    def feed(self) -> None:
        """Step the steering if a period is due, then send its command to the drive (ignored by a
        halted drive)."""
        now = self._clock.now_ns()
        if self._drive.halted:  # the budgets wait; step at once on resume
            self._command = _STOP
            self._resumed = True
            return
        if self._blinking:
            self._blinking = False
            self._drive.command(0.0, 0.0)
            return
        if not self.ended and (self._resumed or now >= self._next_step_ns):
            self._command = self._steering.step(self._encoders.read(), self._lidar.read())
            self.steps += 1
            if self._resumed:
                self._next_step_ns = now + self._period_ns
                self._resumed = False
            else:  # catch up a step that came late
                self._next_step_ns = max(self._next_step_ns + self._period_ns, now)
        if self.ended:
            self._command = _STOP
        self._drive.command(self._command.v, self._command.omega)


def slam_steering(
    robot: VirtualRobot,
    lidar: VirtualLidar,
    encoders: VirtualEncoders,
    *,
    max_steps: int = ExplorerParams.max_steps,
) -> SlamExplorer:
    """:func:`~rl_hardware.runtime.explore.explore_steering` for ``robot`` from its true pose now
    and its arena, on the sensor and odometry of ``lidar`` and ``encoders``, planning for the robot's
    footprint at its drive's settings, with ``max_steps`` steps before it times out."""
    return explore_steering(
        lidar.sensor,
        encoders.odometry,
        robot.true_pose(),
        (robot.arena.width, robot.arena.height),
        robot.params,
        robot.geometry.footprint_radius,
        max_steps,
    )


def explorer_for(robot: VirtualRobot, steering: Steering | None = None) -> Explorer:
    """An :class:`Explorer` on ``robot``'s drive, clock, a :class:`VirtualLidar` and
    :class:`VirtualEncoders` (in that order from the robot's streams).

    Args:
        robot: The robot to explore with.
        steering: None for :func:`slam_steering` with its defaults.
    """
    lidar = VirtualLidar(robot)
    encoders = VirtualEncoders(robot)
    if steering is None:
        steering = slam_steering(robot, lidar, encoders)
    return Explorer(robot.drive, robot.clock, lidar, encoders, steering)


def slam_map(
    explorer: Explorer,
) -> Callable[[], tuple[NDArray[np.float64], NDArray[np.bool_]]] | None:
    """A function giving the map ``explorer``'s SLAM has built so far, ``(log_odds, observed)`` over
    the room (for :attr:`~rl_hardware.virtual.recording.Recorder.slam_map`); None for a steering
    that is not a :class:`~rl_navigation.autonomy.SlamExplorer`."""
    steering = explorer.steering
    if isinstance(steering, SlamExplorer):
        return steering.loop.world_map.window_state
    return None
