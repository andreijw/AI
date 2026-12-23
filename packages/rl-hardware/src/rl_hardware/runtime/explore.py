"""The exploring step: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) that explores a
room with SLAM and the frontier explorer, from its lidar and wheel encoders.

:class:`ExploreStep` drives a :class:`~rl_navigation.autonomy.SlamExplorer` built from a *configured*
start pose and arena size (:class:`ExploreStepParams`), as ``rl_ros.navigator_core``'s explore mode
is, never from a simulator's truth, so the same step runs on the virtual robot and on the robot.

**Its own grid.** SLAM and the follower are tuned for one control period
(:data:`EXPLORE_PERIOD_NS`, the follower's ``dt``), so the step runs the explorer on a
:class:`~rl_hardware.runtime.steering.SteeringStep`: stepped on its own grid whatever the runner's
period, its last command sent every tick, nothing sent and no step while the drive is halted (the
exploration's budgets wait), a stop after ``scan_timeout_ns`` without a scan, and a stop every tick
once the exploration has ended (complete, timed out or lost). The wheels' travel after that is
:attr:`ExploreStep.travel_since_end`: the roll-out to rest, then the keys'
(:attr:`ExploreStep.roll_out`, :attr:`ExploreStep.at_rest`, :attr:`ExploreStep.travel_since_rest`).

The virtual robot's ``--explore`` runs this step (:mod:`rl_hardware.virtual.explore`), and its
recording shows the map SLAM builds (:func:`slam_map`). :func:`save_exploration_map` saves that map
for a later session, unless SLAM lost the robot.

One of the navigation-task modules of ``rl_hardware`` (with :mod:`~rl_hardware.runtime.localize`)
allowed to import ``rl_navigation.autonomy``, ``rl_navigation.planning`` and
``rl_navigation.mapping.saved_map`` (``tests/test_source_conventions.py``): ``rl_hardware.runtime``
does not import it, so a robot's loop loads SLAM and the planner only when it explores.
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
from rl_hardware.runtime.steering import SteeringStep
from rl_hardware.values import check_positive, check_positive_int
from rl_navigation.autonomy import SlamExplorer, SlamNavigator
from rl_navigation.autonomy.map_navigator import UNREACHABLE, place_refusal
from rl_navigation.mapping.saved_map import (
    OCCUPIED,
    OFF_MAP,
    TOO_CLOSE,
    UNOBSERVED,
    SavedMap,
    check_place_name,
)
from rl_navigation.planning import (
    Command,
    ExplorerParams,
    FollowerParams,
    NavigatorParams,
    tuned_params,
)
from rl_navigation.planning.explorer import EXPLORING, LOST, STARTING
from rl_navigation.sim.kinematics import unicycle_step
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
#: The place name's stand-in for where the robot came to rest after exploring: SLAM's estimate when
#: exploring ended, advanced over the roll-out by the drive's odometry (:func:`save_exploration_map`).
HERE = "here"
#: How far in metres either wheel may have turned since the robot came to rest after exploring for
#: :data:`HERE` to be saved: past it the keys have driven the robot away (the dev team's call).
HERE_STALE_TRAVEL = 0.05
#: How far in metres either wheel may roll from the end of the exploration to rest for :data:`HERE`
#: to be saved: the drive's stop from its top speed (:data:`STOPPING_DISTANCE`) and
#: :data:`HERE_STALE_TRAVEL` more. Past it the keys were driving as exploring ended, and dead
#: reckoning that far is no longer the map's estimate (rooms 10000 to 10047 rolled at most 0.06 m).
ROLL_OUT_LIMIT = STOPPING_DISTANCE + HERE_STALE_TRAVEL
#: Why a place is refused, by :func:`~rl_navigation.autonomy.map_navigator.place_refusal`'s answer.
PLACE_REFUSALS = {
    OFF_MAP: "outside the map's box",
    UNOBSERVED: "in a cell no scan reached",
    OCCUPIED: "in an occupied cell",
    TOO_CLOSE: "closer to a wall than the robot's footprint",
    UNREACHABLE: "where no path reaches from the start",
}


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


def navigation_params(
    drive: DriveParams, period_ns: int, robot_radius: float
) -> tuple[NavigatorParams, FollowerParams]:
    """The navigator's and the follower's settings for a robot of ``robot_radius`` on ``drive``,
    stepped every ``period_ns``: :func:`~rl_navigation.planning.tuned_params` at the drive's
    :func:`speed_limits`. Exploring, going to a place and checking a place a later session will go
    to all plan with these."""
    v_max, omega_max = speed_limits(drive)
    return tuned_params(v_max, omega_max, period_ns / 1e9, robot_radius=robot_radius)


def explore_steering(
    sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
) -> SlamExplorer:
    """A :class:`~rl_navigation.autonomy.SlamExplorer` from ``params``' start pose in an arena of
    its size, on ``sensor``'s scans and ``odometry``'s encoders: SLAM's default settings, planning
    for a robot of its radius, no last resort frontier, :func:`speed_limits` of its drive, tuned for
    a step every ``period_ns``, and ``max_steps`` steps before it times out."""
    radius = params.robot_radius
    navigator, follower = navigation_params(params.drive, params.period_ns, radius)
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
    """Explores with ``steering`` on its own grid: a
    :class:`~rl_hardware.runtime.steering.SteeringStep` on ``params``' period and scan timeout,
    the exploration ended once complete, timed out or lost.

    Args:
        steering: Turns each step's travel and scan into a command.
        params: The grid, the scan timeout (the rest is :meth:`build`'s).
    """

    def __init__(self, steering: Steering, params: ExploreStepParams) -> None:
        self._steering = steering
        self.params = params
        self._clock = SteeringStep(_Exploring(steering), params.period_ns, params.scan_timeout_ns)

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
        return self._clock.ended

    @property
    def steps(self) -> int:
        """How many times the explorer has been stepped."""
        return self._clock.steps

    @property
    def travel_since_end(self) -> FloatArray:
        """``(left, right)`` wheel travel in metres since the exploration ended (zero before): how
        far SLAM's last estimate is behind the robot, as the keys may drive it afterwards."""
        return self._clock.travel_since_end

    @property
    def at_rest(self) -> bool:
        """Whether the robot has come to rest since the exploration ended (see
        :class:`~rl_hardware.runtime.steering.SteeringStep`)."""
        return self._clock.at_rest

    @property
    def roll_out(self) -> FloatArray:
        """``(N, 2)``: each tick's wheel travel from the end of the exploration to rest (so far,
        before rest): SLAM is not stepped after the end, so its estimate is behind by this."""
        return self._clock.roll_out

    @property
    def travel_since_rest(self) -> FloatArray:
        """``(left, right)`` wheel travel in metres since the robot came to rest; zero before."""
        return self._clock.travel_since_rest

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring)."""
        return self._clock.step(now_ns, sensors)


class _Exploring:
    """An exploring steering as a :class:`~rl_hardware.runtime.steering.SteeringStep` steps it:
    ended once its status is neither starting nor exploring."""

    def __init__(self, steering: Steering) -> None:
        self._steering = steering

    @property
    def status(self) -> str:
        return self._steering.status

    @property
    def ended(self) -> bool:
        return self._steering.status not in (STARTING, EXPLORING)

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        return self._steering.step(wheel_travel, readings)


def slam_map(step: ExploreStep) -> Callable[[], tuple[FloatArray, NDArray[np.bool_]]] | None:
    """A function giving the map ``step``'s SLAM has built so far, ``(log_odds, observed)`` over the
    room (the virtual robot's recording shows it); None for a steering that is not a
    :class:`~rl_navigation.autonomy.SlamExplorer`."""
    steering = step.steering
    if isinstance(steering, SlamExplorer):
        return steering.loop.world_map.window_state
    return None


def rest_pose(end: ArrayLike, roll_out: ArrayLike, odometry: WheelOdometry) -> FloatArray:
    """The pose ``end`` advanced tick by tick over ``roll_out``'s ``(N, 2)`` wheel travel by
    ``odometry``'s increments, as SLAM's motion model predicts one (a unicycle arc a tick)."""
    pose = np.array(end, dtype=np.float64).reshape(3)
    for wheel_travel in np.asarray(roll_out, dtype=np.float64).reshape(-1, 2):
        distance, turn = odometry.increments(wheel_travel)
        pose = unicycle_step(pose, distance, turn, 1.0)
    return pose


def _stale_here(step: ExploreStep) -> str | None:
    """Why :data:`HERE` would be stale (:func:`save_exploration_map`), or None."""
    rolled = float(np.max(np.sum(np.abs(step.roll_out), axis=0)))
    if rolled > ROLL_OUT_LIMIT:
        return (
            f"the robot moved {rolled:.2f} m before it came to rest after exploring, more than "
            f"its stop takes; {HERE!r} would be stale"
        )
    moved = float(np.max(np.abs(step.travel_since_rest)))
    if moved > HERE_STALE_TRAVEL:
        return (
            f"the robot moved {moved:.2f} m since it came to rest after exploring; {HERE!r} "
            "would be stale"
        )
    return None


def parse_place(text: str) -> tuple[str, tuple[float, float, float] | str]:
    """A place as a command line gives it, ``NAME=here`` (:data:`HERE`) or ``NAME=X,Y[,THETA]``
    (metres and radians in the map's frame; the heading 0 when left out), as ``(name, place)`` for
    :func:`save_exploration_map`. Only the form and the name are checked here; where the place is,
    when the map is saved.

    Raises:
        ValueError: Text of another form, a number that is not finite, or a name a saved map would
            not hold (:func:`~rl_navigation.mapping.saved_map.check_place_name`).
    """
    name, equals, value = text.partition("=")
    form = f"a place is NAME=here or NAME=X,Y[,THETA], got {text!r}"
    if not equals:
        raise ValueError(form)
    check_place_name(name)
    if value == HERE:
        return name, HERE
    parts = value.split(",")
    if len(parts) not in (2, 3):
        raise ValueError(form)
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        raise ValueError(form) from None
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"a place's numbers must be finite, got {text!r}")
    x, y, theta = (*numbers, 0.0)[:3]
    return name, (x, y, theta)


def save_exploration_map(
    step: ExploreStep,
    path: str | os.PathLike[str],
    meta: Mapping[str, Any],
    places: Mapping[str, ArrayLike | str] | None = None,
) -> SavedMap | str:
    """Save the map ``step``'s SLAM has built to ``path`` (a new ``.npz``; see
    :meth:`~rl_navigation.mapping.saved_map.SavedMap.save`), in the configured arena's box, with
    ``places`` (name to ``(x, y, theta)`` or :data:`HERE`, where the robot came to rest) and
    ``meta``. Returns the map saved, or why nothing was written: a lost run's map may hold scans
    mapped at wrong poses, a steering that is not a :class:`~rl_navigation.autonomy.SlamExplorer`
    keeps no map, :data:`HERE` is stale once either wheel has turned more than
    :data:`HERE_STALE_TRAVEL` since rest or more than :data:`ROLL_OUT_LIMIT` before it, and a
    place a later session could not go to is refused
    (:func:`~rl_navigation.autonomy.map_navigator.place_refusal` from the configured start, with
    the go-to step's :func:`navigation_params`; :data:`PLACE_REFUSALS` says why).

    Raises:
        ValueError: A name that does not end in ``.npz``, ``meta`` that is not JSON, a place name
            :class:`~rl_navigation.mapping.saved_map.SavedMap` refuses, or a place that is neither
            :data:`HERE` nor three numbers.
        FileExistsError: ``path`` exists.
        OSError: The file cannot be written.
    """
    if step.status == LOST:
        return "SLAM lost the robot; its map may hold scans at wrong poses"
    steering = step.steering
    if not isinstance(steering, SlamExplorer):
        return f"{type(steering).__name__} keeps no SLAM map"
    checked = _checked_places(step, steering.loop, places or {}, meta)
    if isinstance(checked, str):
        return checked
    saved = steering.loop.saved_map(places=checked, meta=meta)
    saved.save(path)
    return saved


def _checked_places(
    step: ExploreStep,
    loop: SlamNavigator,
    places: Mapping[str, ArrayLike | str],
    meta: Mapping[str, Any],
) -> dict[str, tuple[float, float, float]] | str:
    """``places`` checked for a later session that goes to them on the map ``loop`` has built
    (:func:`save_exploration_map`); or why one is refused, in order:

    - :data:`HERE` stands for where the robot came to rest: SLAM's estimate when exploring ended
      (SLAM is not stepped after it), advanced tick by tick over :attr:`ExploreStep.roll_out` by
      the drive's odometry, as SLAM predicts a pose; before rest, over the roll-out so far (a run
      can end as the drive reports its wheels stopped, a tick before the encoders read nothing).
      It is refused as stale once either wheel has turned more than :data:`HERE_STALE_TRAVEL`
      since rest (:attr:`ExploreStep.travel_since_rest`), or more than :data:`ROLL_OUT_LIMIT`
      in the roll-out;
    - every place, :data:`HERE` included, goes through
      :func:`~rl_navigation.autonomy.map_navigator.place_refusal` from the configured start, with
      the go-to step's :func:`navigation_params`: the map refuses it, or no path reaches it.

    Raises:
        ValueError: A place that is neither :data:`HERE` nor three numbers.
    """
    saved = loop.saved_map(meta=meta)
    params = step.params
    navigator, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
    checked: dict[str, tuple[float, float, float]] = {}
    for name, place in places.items():
        if isinstance(place, str):
            if place != HERE:
                raise ValueError(
                    f"place {name!r} must be {HERE!r} or (x, y, theta), got {place!r}."
                )
            stale = _stale_here(step)
            if stale is not None:
                return stale
            values = rest_pose(loop.pose, step.roll_out, params.drive.odometry)
        else:
            values = np.asarray(place, dtype=np.float64)
            if values.shape != (3,):
                raise ValueError(
                    f"place {name!r} must be {HERE!r} or (x, y, theta), got {place!r}."
                )
        x, y, theta = (float(value) for value in values)
        refusal = place_refusal(
            saved, loop.slam.grid.sensor, params.start_pose, (x, y), navigator, follower
        )
        if refusal is not None:
            return f"place {name!r} at ({x:.2f}, {y:.2f}) is {PLACE_REFUSALS[refusal]}"
        checked[name] = (x, y, theta)
    return checked
