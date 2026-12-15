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

The one module of ``rl_hardware`` allowed to import ``rl_navigation.autonomy`` and
``rl_navigation.planning`` (``tests/test_source_conventions.py``): imported only for ``--explore``,
so the rest of the virtual robot loads no planner and no SLAM.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.gpio import Clock
from rl_hardware.virtual.key_script import KEYS
from rl_hardware.virtual.sensors import VirtualEncoders, VirtualLidar
from rl_navigation.autonomy import SlamExplorer
from rl_navigation.planning import Command, ExplorerParams, tuned_params
from rl_navigation.planning.explorer import EXPLORING, STARTING

if TYPE_CHECKING:
    from rl_hardware.virtual.robot import VirtualRobot

#: How often the steering is stepped: SLAM's and the follower's control period.
EXPLORE_PERIOD_NS = 100_000_000
#: The shortest watchdog ``--explore`` accepts. The command is sent every frame, but not while the
#: sonars are read (up to about 130 ms with three, :mod:`rl_hardware.virtual.cli`), and a watchdog
#: that fires then stops the robot between two of the steering's steps.
MIN_WATCHDOG_NS = 2 * EXPLORE_PERIOD_NS
#: The distance in metres the robot may need to stop from its top speed: about the follower's
#: lookahead, so it stops within the stretch of path it has checked.
STOPPING_DISTANCE = 0.15
#: The fastest turn the steering asks for, rad/s.
MAX_TURN_RATE = 2.0

_STOP = Command(0.0, 0.0)


class Reader(Protocol):
    """A sensor read on demand: the lidar or the encoders."""

    def read(self) -> NDArray[np.float64]: ...


class Steering(Protocol):
    """What drives the exploration: :class:`~rl_navigation.autonomy.SlamExplorer` is one."""

    @property
    def status(self) -> str:
        """``"starting"`` and ``"exploring"`` while it runs; anything else once it has ended."""
        ...

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This period's command from the encoders' travel since the last step and a scan."""
        ...


def speed_limits(
    params: DriveParams, stopping_distance: float = STOPPING_DISTANCE
) -> tuple[float, float]:
    """The top speed and turn rate ``(v_max, omega_max)`` to explore at with a drive's settings.

    ``v_max`` is the drive's top speed, capped where the drive cannot stop within
    ``stopping_distance``: ``sqrt(2 max_accel stopping_distance)``. ``omega_max`` is
    :data:`MAX_TURN_RATE`, capped at a turn in place at the top wheel speed,
    ``2 max_wheel_speed / wheel_base``.
    """
    v_max = min(params.max_wheel_speed, math.sqrt(2.0 * params.max_accel * stopping_distance))
    omega_max = min(MAX_TURN_RATE, 2.0 * params.max_wheel_speed / params.odometry.wheel_base)
    return v_max, omega_max


def check_watchdog(params: DriveParams) -> None:
    """Refuse a drive whose watchdog is shorter than :data:`MIN_WATCHDOG_NS`.

    Raises:
        ValueError: The watchdog is too short, with the shortest one accepted.
    """
    if params.watchdog_ns < MIN_WATCHDOG_NS:
        raise ValueError(
            f"exploring needs a watchdog of at least {MIN_WATCHDOG_NS // 1_000_000} ms, got "
            f"{params.watchdog_ns / 1e6:g} ms: the sonars' readings pause the commands for up to "
            "about 130 ms."
        )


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
    """A :class:`~rl_navigation.autonomy.SlamExplorer` for ``robot`` from its pose now, on the
    sensor and odometry of ``lidar`` and ``encoders``: SLAM's default settings, planning for the
    robot's footprint, no last resort frontier, :func:`speed_limits` of the drive's settings, and
    ``max_steps`` steps before it times out."""
    radius = robot.geometry.footprint_radius
    v_max, omega_max = speed_limits(robot.params)
    navigator, follower = tuned_params(
        v_max, omega_max, EXPLORE_PERIOD_NS / 1e9, robot_radius=radius
    )
    defaults = ExplorerParams()
    params = dataclasses.replace(
        defaults,
        frontier=dataclasses.replace(defaults.frontier, robot_radius=radius),
        last_resort_area=None,
        max_steps=max_steps,
    )
    return SlamExplorer.build(
        lidar.sensor,
        encoders.odometry,
        robot.true_pose(),
        navigator,
        follower,
        (robot.arena.width, robot.arena.height),
        explorer=params,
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
