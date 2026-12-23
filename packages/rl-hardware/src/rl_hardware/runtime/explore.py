"""The exploring step: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) that explores a
room with SLAM and the frontier explorer, from its lidar and wheel encoders.

:class:`ExploreStep` drives a :class:`~rl_navigation.autonomy.SlamExplorer` built from a *configured*
start pose and arena size (:class:`ExploreStepParams`), as ``rl_ros.navigator_core``'s explore mode
is, never from a simulator's truth, so the same step runs on the virtual robot and on the robot.

**Its own grid.** SLAM and the follower are tuned for one control period
(:data:`EXPLORE_PERIOD_NS`, the follower's ``dt``), so the step keeps a grid of its own, anchored at
its first tick, whatever the runner's period: it steps the explorer on the first tick at or after
each grid time that brings a new scan, then moves to the next grid time after that tick (a late step
skips the times it missed; the phase is kept). A 20 ms runner still steps SLAM every 100 ms. The
wheels' travel of every tick in between, halted ones included, is added up and given to the next
step.

**What it sends.** Every tick it sends the explorer's last command again, which keeps the drive's
watchdog fed. While the drive is halted it sends nothing and does not step, so the exploration's
budgets wait; the next scan once resumed and due steps it. With no scan for ``scan_timeout_ns`` it
asks for a stop until one comes; once the exploration has ended (complete, timed out or lost) it
asks for a stop every tick and never steps again.

The virtual robot's ``--explore`` runs this step (:mod:`rl_hardware.virtual.explore`), and its
recording shows the map SLAM builds (:func:`slam_map`). :func:`save_exploration_map` saves that map
for a later session, unless SLAM lost the robot.

One of the two modules of ``rl_hardware`` allowed to import ``rl_navigation.autonomy`` and
``rl_navigation.planning``, and the one allowed ``rl_navigation.mapping.saved_map``
(``tests/test_source_conventions.py``): ``rl_hardware.runtime`` does not import it, so a robot's loop
loads SLAM and the planner only when it explores.
"""

import dataclasses
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.drive import DriveParams
from rl_hardware.runtime.contract import FloatArray, Outputs, Sensors
from rl_hardware.values import check_positive, check_positive_int
from rl_navigation.autonomy import SlamExplorer
from rl_navigation.mapping.saved_map import SavedMap
from rl_navigation.planning import Command, ExplorerParams, tuned_params
from rl_navigation.planning.explorer import EXPLORING, LOST, STARTING
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor

#: How often the explorer is stepped by default: SLAM's and the follower's control period. It is its
#: own value, not the runner's default period, so a change to the runner does not retune the follower.
EXPLORE_PERIOD_NS = 100_000_000
#: The shortest drive watchdog exploring accepts: two of the explorer's periods. Its command is sent
#: every tick, but a tick can be delayed (a sonar's reading, a slow SLAM step), and a watchdog that
#: fires then stops the robot between two of the explorer's steps.
MIN_WATCHDOG_NS = 2 * EXPLORE_PERIOD_NS
#: The distance in metres the robot may need to stop from its top speed: about the follower's
#: lookahead, so it stops within the stretch of path it has checked.
STOPPING_DISTANCE = 0.15
#: The fastest turn the explorer asks for, rad/s.
MAX_TURN_RATE = 2.0
#: How long without a scan before the step asks for a stop: ``rl_ros``'s ``scan_timeout``.
DEFAULT_SCAN_TIMEOUT_NS = 300_000_000

_STOP = Command(0.0, 0.0)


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
            f"{params.watchdog_ns / 1e6:g} ms: a tick delayed by a sensor's reading would let it "
            "stop the robot between two of the explorer's steps."
        )


@dataclass(frozen=True)
class ExploreStepParams:
    """What :class:`ExploreStep` is told about its robot and room, rather than reading a simulator.

    Args:
        start_pose: Where the robot starts, ``(x, y, theta)`` in metres and radians, in the arena's
            frame.
        arena_size: The room's ``(width, height)`` in metres, from the origin.
        robot_radius: The robot's footprint radius in metres: the planner keeps it clear.
        drive: The drive's settings: its speed limits (:func:`speed_limits`) and its watchdog
            (:func:`check_watchdog`).
        period_ns: The explorer's grid, which the follower is tuned for (:data:`EXPLORE_PERIOD_NS`).
        scan_timeout_ns: How long without a new scan before the step asks for a stop.
        max_steps: Explorer steps before the exploration times out.

    Raises:
        ValueError: A value that is not positive, or a watchdog under :data:`MIN_WATCHDOG_NS`.
    """

    start_pose: tuple[float, float, float]
    arena_size: tuple[float, float]
    robot_radius: float
    drive: DriveParams
    period_ns: int = EXPLORE_PERIOD_NS
    scan_timeout_ns: int = DEFAULT_SCAN_TIMEOUT_NS
    max_steps: int = ExplorerParams.max_steps

    def __post_init__(self) -> None:
        check_positive("ExploreStepParams", "robot_radius", self.robot_radius)
        check_positive_int("ExploreStepParams", "period_ns", self.period_ns)
        check_positive_int("ExploreStepParams", "scan_timeout_ns", self.scan_timeout_ns)
        check_positive_int("ExploreStepParams", "max_steps", self.max_steps)
        check_watchdog(self.drive)


def explore_steering(
    sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
) -> SlamExplorer:
    """A :class:`~rl_navigation.autonomy.SlamExplorer` from ``params``' start pose in an arena of
    its size, on ``sensor``'s scans and ``odometry``'s encoders: SLAM's default settings, planning
    for a robot of its radius, no last resort frontier, :func:`speed_limits` of its drive, tuned for
    a step every ``period_ns``, and ``max_steps`` steps before it times out."""
    radius = params.robot_radius
    v_max, omega_max = speed_limits(params.drive)
    navigator, follower = tuned_params(
        v_max, omega_max, params.period_ns / 1e9, robot_radius=radius
    )
    defaults = ExplorerParams()
    explorer = dataclasses.replace(
        defaults,
        frontier=dataclasses.replace(defaults.frontier, robot_radius=radius),
        last_resort_area=None,
        max_steps=params.max_steps,
    )
    return SlamExplorer.build(
        sensor,
        odometry,
        params.start_pose,
        navigator,
        follower,
        params.arena_size,
        explorer=explorer,
    )


class ExploreStep:
    """Explores with ``steering`` on its own grid (see the module docstring).

    Args:
        steering: Turns each step's travel and scan into a command.
        params: The grid, the scan timeout (the rest is :meth:`build`'s).
    """

    def __init__(self, steering: Steering, params: ExploreStepParams) -> None:
        self._steering = steering
        self._params = params
        self._due_ns: int | None = None  # the next grid time; None before the first tick
        self._last_scan_ns = 0
        self._travel = np.zeros(2)
        self._command = _STOP
        self.steps = 0

    @classmethod
    def build(
        cls, sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
    ) -> "ExploreStep":
        """The step on :func:`explore_steering` from ``params``' start pose and arena, for the
        lidar ``sensor`` and the encoders' ``odometry``."""
        return cls(explore_steering(sensor, odometry, params), params)

    @property
    def steering(self) -> Steering:
        """The steering (read it; :meth:`step` is its only caller)."""
        return self._steering

    @property
    def status(self) -> str:
        """The steering's status."""
        return self._steering.status

    @property
    def ended(self) -> bool:
        """Whether the exploration has ended: complete, timed out or lost."""
        return self.status not in (STARTING, EXPLORING)

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring)."""
        if self._due_ns is None:
            self._due_ns = self._last_scan_ns = now_ns
        if sensors.wheel_travel is not None:
            self._travel = self._travel + sensors.wheel_travel
        if sensors.scan is not None:
            self._last_scan_ns = now_ns
        if self.ended:
            return Outputs(command=_STOP)
        if sensors.drive_halted:  # the budgets wait
            return Outputs()
        if sensors.scan is not None and now_ns >= self._due_ns:
            self._command = self._step(sensors.scan)
            periods = (now_ns - self._due_ns) // self._params.period_ns + 1
            self._due_ns += periods * self._params.period_ns
            if self.ended:
                return Outputs(command=_STOP)
        if now_ns - self._last_scan_ns >= self._params.scan_timeout_ns:
            return Outputs(command=_STOP)
        return Outputs(command=self._command)

    def _step(self, scan: FloatArray) -> Command:
        travel, self._travel = self._travel, np.zeros(2)
        self.steps += 1
        return self._steering.step(travel, scan)


def slam_map(step: ExploreStep) -> Callable[[], tuple[FloatArray, NDArray[np.bool_]]] | None:
    """A function giving the map ``step``'s SLAM has built so far, ``(log_odds, observed)`` over the
    room (the virtual robot's recording shows it); None for a steering that is not a
    :class:`~rl_navigation.autonomy.SlamExplorer`."""
    steering = step.steering
    if isinstance(steering, SlamExplorer):
        return steering.loop.world_map.window_state
    return None


def save_exploration_map(
    step: ExploreStep, path: str | os.PathLike[str], meta: Mapping[str, Any]
) -> SavedMap | str:
    """Save the map ``step``'s SLAM has built to ``path`` (a new ``.npz``; see
    :meth:`~rl_navigation.mapping.saved_map.SavedMap.save`), in the configured arena's box, with
    ``meta``. Returns the map saved, or why nothing was written: a lost run's map may hold scans
    mapped at wrong poses, and a steering that is not a
    :class:`~rl_navigation.autonomy.SlamExplorer` keeps no map.

    Raises:
        ValueError: A name that does not end in ``.npz``, or ``meta`` that is not JSON.
        FileExistsError: ``path`` exists.
        OSError: The file cannot be written.
    """
    if step.status == LOST:
        return "SLAM lost the robot; its map may hold scans at wrong poses"
    steering = step.steering
    if not isinstance(steering, SlamExplorer):
        return f"{type(steering).__name__} keeps no SLAM map"
    saved = steering.loop.saved_map(meta=meta)
    saved.save(path)
    return saved
