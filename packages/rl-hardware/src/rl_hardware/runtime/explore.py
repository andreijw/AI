"""Exploring with SLAM: the SLAM session and the exploring step, robot steps
(:class:`~rl_hardware.runtime.contract.RobotStep`) that explore a room with SLAM and the frontier
explorer from the lidar and wheel encoders, and the exploring task the executive runs over them.

Both build a :class:`~rl_navigation.autonomy.SlamExplorer`'s parts from a *configured* start pose and
arena size (:class:`ExploreStepParams`), as ``rl_ros.navigator_core``'s explore mode does, never from
a simulator's truth, so the same steps run on the virtual robot and on the robot.

**Their own grid.** SLAM and the follower are tuned for one control period
(:data:`EXPLORE_PERIOD_NS`, the follower's ``dt``), so both run on a
:class:`~rl_hardware.runtime.steering.SteeringStep`: stepped on its own grid whatever the runner's
period, the last command sent every tick, a stop after ``scan_timeout_ns`` without a scan.

**The SLAM session** (:class:`SlamSession`) is one SLAM loop for the whole run, the keys' driving and
halts included: SLAM is never left behind the robot. It explores when asked (:meth:`SlamSession.explore`,
a fresh explorer on the map so far) until the exploration ends or is stopped; otherwise it steps the
loop, commanding zero with no goal and driving a leg's goal (:attr:`SlamSession.goals`, a
:class:`~rl_hardware.runtime.localize.GoalSession` for :class:`~rl_hardware.runtime.localize.GoToTask`;
:func:`slam_legs`). A halted tick on the grid is perceived (SLAM only: no explorer step, no budget, no
command), so the brake's roll and a push are mapped. Each tick it reads its events first: on
:class:`~rl_hardware.runtime.events.AtStart` (the robot carried back to its start) SLAM is re-anchored
at the configured start pose, the map kept and a lost robot found again
(:meth:`~rl_navigation.autonomy.SlamNavigator.reanchor`), and the travel added up since the last
step is dropped; then an exploration asked for since the last tick starts (refused, ``lost``, while
SLAM has lost the robot), so a Reset and an ask on one tick explore from the start.
:func:`exploring_events` gives what a Reset and Insert add to the executive's list, and
:func:`explore_order` what an exploration asked for by another source (voice) does to it. The virtual robot's ``--explore`` runs it
(:mod:`rl_hardware.virtual.explore`), and its recording shows the map SLAM builds (:func:`slam_map`).
:func:`save_exploration_map` saves that map for a later session, with :data:`HERE`, SLAM's estimate
when the map is saved, unless SLAM has lost the robot.

**The exploring step** (:class:`ExploreStep`) runs one exploring steering and ends with it: nothing
is sent but a stop, and SLAM is not stepped, once the exploration has ended (complete, timed out or
lost); while the drive is halted it does nothing. ``evaluate_virtual_explorer.py`` scores the explorer
through it.

:class:`ExploreTask` is an exploration as a task the executive (:mod:`~rl_hardware.runtime.executive`)
runs over either.

One of the navigation-task modules of ``rl_hardware`` (with :mod:`~rl_hardware.runtime.localize`)
allowed to import ``rl_navigation.autonomy``, ``rl_navigation.planning`` and
``rl_navigation.mapping.saved_map`` (``tests/test_source_conventions.py``): ``rl_hardware.runtime``
does not import it, so a robot's loop loads SLAM and the planner only when it explores.
"""

import dataclasses
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.drive import DriveParams
from rl_hardware.runtime.contract import FloatArray, Outputs, Sensors
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.runtime.executive import (
    Append,
    EventTask,
    Refused,
    Replace,
    Task,
    TaskEnd,
    TaskResult,
)
from rl_hardware.runtime.localize import GoalSession, GoToTask
from rl_hardware.runtime.navigation import (
    DEFAULT_SCAN_TIMEOUT_NS,
    EXPLORE_PERIOD_NS,
    check_watchdog,
    navigation_params,
)
from rl_hardware.runtime.steering import SteeringStep
from rl_hardware.values import check_positive, check_positive_int
from rl_navigation.autonomy import SlamExplorer, SlamNavigator
from rl_navigation.autonomy.map_navigator import ARRIVAL_RADIUS, UNREACHABLE, place_refusal
from rl_navigation.mapping.saved_map import (
    OCCUPIED,
    OFF_MAP,
    TOO_CLOSE,
    UNOBSERVED,
    PlaceProblem,
    SavedMap,
    check_place_name,
)
from rl_navigation.planning import (
    Command,
    ExplorerParams,
)
from rl_navigation.planning.explorer import (
    COMPLETE,
    EXPLORING,
    LOST,
    STARTING,
    TIMEOUT,
    rescan_steps,
)
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor

#: The place name's stand-in for where the robot is: SLAM's estimate when the map is saved
#: (:func:`save_exploration_map`).
HERE = "here"
#: The name a leg back to the configured start pose goes by, so no place may take it.
START = "start"
#: Why an exploration failed: SLAM lost the robot while it explored, or had lost it when it was
#: to start (only the robot carried back to its start, :class:`~rl_hardware.runtime.events.AtStart`,
#: finds it again).
LOST_REASON = "SLAM lost the robot"
#: What an exploration asked for is called in a refusal's line.
EXPLORE_AGAIN = "exploring again"
#: Why an exploration asked for is refused: one is running, or still to run.
EXPLORING_ALREADY = "an exploration is running or waiting"
#: Why a place is refused, by :func:`~rl_navigation.autonomy.map_navigator.place_refusal`'s answer.
PLACE_REFUSALS = {
    OFF_MAP: "outside the map's box",
    UNOBSERVED: "in a cell no scan reached",
    OCCUPIED: "in an occupied cell",
    TOO_CLOSE: "closer to a wall than the robot's footprint",
    UNREACHABLE: "where no path reaches from the start",
}


class ExploreSteering(Protocol):
    """What drives the exploration: :class:`~rl_navigation.autonomy.SlamExplorer` is one."""

    @property
    def status(self) -> str:
        """``"starting"`` and ``"exploring"`` while it runs; anything else once it has ended."""
        ...

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This period's command from the encoders' travel since the last step and a scan."""
        ...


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


def explorer_params(params: ExploreStepParams) -> ExplorerParams:
    """The explorer's settings for ``params``' robot: the defaults, planning for its radius, no
    last resort frontier, and ``max_steps`` steps before it times out."""
    defaults = ExplorerParams()
    return dataclasses.replace(
        defaults,
        frontier=dataclasses.replace(defaults.frontier, robot_radius=params.robot_radius),
        last_resort_area=None,
        max_steps=params.max_steps,
    )


def _slam_loop(
    sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
) -> SlamNavigator:
    """The SLAM loop a :class:`~rl_navigation.autonomy.SlamExplorer` builds, with no goal, from
    ``params``' start pose in an arena of its size: SLAM's default settings and
    :func:`navigation_params` of its drive, period and radius."""
    navigator, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
    return SlamNavigator.build(
        sensor, odometry, params.start_pose, None, navigator, follower, params.arena_size
    )


def explore_steering(
    sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
) -> SlamExplorer:
    """A :class:`~rl_navigation.autonomy.SlamExplorer` from ``params``' start pose in an arena of
    its size, on ``sensor``'s scans and ``odometry``'s encoders: SLAM's default settings, planning
    for a robot of its radius, no last resort frontier, :func:`speed_limits` of its drive, tuned for
    a step every ``period_ns``, and ``max_steps`` steps before it times out."""
    radius = params.robot_radius
    navigator, follower = navigation_params(params.drive, params.period_ns, radius)
    return SlamExplorer.build(
        sensor,
        odometry,
        params.start_pose,
        navigator,
        follower,
        params.arena_size,
        explorer=explorer_params(params),
    )


class ExploreStep:
    """Explores with ``steering`` on its own grid: a
    :class:`~rl_hardware.runtime.steering.SteeringStep` on ``params``' period and scan timeout,
    the exploration ended once complete, timed out or lost (see the module docstring).

    Args:
        steering: Turns each step's travel and scan into a command.
        params: The grid, the scan timeout (the rest is :meth:`build`'s).
    """

    def __init__(self, steering: ExploreSteering, params: ExploreStepParams) -> None:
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
    def steering(self) -> ExploreSteering:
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

    def explore(self) -> None:
        """Nothing to start: the step explores from its first tick."""

    def stop_exploring(self) -> None:
        """Nothing to stop: the steering runs until it ends."""

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring)."""
        return self._clock.step(now_ns, sensors)


class Exploration(Protocol):
    """What an :class:`ExploreTask` drives, a robot step: :class:`SlamSession` and
    :class:`ExploreStep` are ones."""

    @property
    def params(self) -> ExploreStepParams:
        """What the exploration was told about its robot and room."""
        ...

    @property
    def status(self) -> str:
        """The explorer's status (``rl_navigation.planning.explorer``'s)."""
        ...

    @property
    def steps(self) -> int:
        """How many times the explorer has been stepped in this exploration."""
        ...

    @property
    def ended(self) -> bool:
        """Whether the exploration has ended: complete, timed out or lost."""
        ...

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command."""
        ...

    def explore(self) -> None:
        """Explore from this tick's step on; an exploration that cannot start (SLAM has lost the
        robot) ends ``lost`` in that step."""
        ...

    def stop_exploring(self) -> None:
        """Stop exploring, the robot's goal let go."""
        ...


class ExploreTask:
    """An exploration as an executive :class:`~rl_hardware.runtime.executive.Task`: ``complete``
    succeeds; the explorer's own budget running out times it out, the rest of the list going on (the
    map so far is the legs', the maintainer's decision of 2026-12-24); ``lost`` fails. A failure asks
    for ``(0, 0)`` rather than a halt, so the keys can drive on (likewise).

    Args:
        exploration: What explores: the SLAM session, or an exploring step.
        timeout_ns: The most running time; None for twice the explorer's budget
            (``2 * max_steps * period_ns``), a backstop for a scan stream that stops, since the
            budget counts steps and a step needs a scan.
    """

    name = "room"
    halt_on_failure = False

    def __init__(self, exploration: Exploration, timeout_ns: int | None = None) -> None:
        self.exploration = exploration
        params = exploration.params
        self.timeout_ns = (
            2 * params.max_steps * params.period_ns if timeout_ns is None else timeout_ns
        )

    def start(self, now_ns: int) -> TaskResult | None:
        """Ask to explore from this tick's step on (after the step has read the tick's events: a
        Reset there finds a lost robot first); one that cannot start fails at its first poll."""
        self.exploration.explore()
        return None

    def poll(self) -> TaskResult | None:
        """How the exploration ended, or None while it runs."""
        status, steps = self.exploration.status, self.exploration.steps
        if status == COMPLETE:
            return TaskResult(TaskEnd.SUCCEEDED, f"complete ({steps} steps)")
        if status == TIMEOUT:
            reason = f"the explorer's budget ran out ({steps} steps)"
            return TaskResult(TaskEnd.TIMED_OUT, reason, goes_on=True)
        if status == LOST:
            return TaskResult(TaskEnd.FAILED, f"{LOST_REASON} ({steps} steps)")
        return None

    def abandon(self) -> None:
        """Stop exploring (an exploring step runs on until its steering ends, under the
        executive's ``(0, 0)``)."""
        self.exploration.stop_exploring()


class SlamSession:
    """One SLAM loop for the whole run, exploring when asked (see the module docstring).

    Args:
        loop: The SLAM loop, built with no goal and no ``goal_radius``; this session is its only
            caller.
        params: The grid, the scan timeout and the explorer's budget, robot and room.
    """

    def __init__(self, loop: SlamNavigator, params: ExploreStepParams) -> None:
        self._loop = loop
        self.params = params
        self._explorer: SlamExplorer | None = None
        self._exploring = False
        self._asked = False  # explore() called, acted on in the next step
        self._refused = False  # the latest exploration could not start: SLAM had lost the robot
        self._lost_once = False  # SLAM has lost the robot in this run; a Reset does not clear it
        self._steps = 0  # the explorer's, in this exploration
        self._clock = SteeringStep(
            _Session(self._drive, lambda: self.status),
            params.period_ns,
            params.scan_timeout_ns,
            perceive=self._perceive,
        )
        _, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
        #: The explorer's rescan turn, which a leg's ``no_path`` may last (:func:`slam_legs`).
        self.no_path_steps = rescan_steps(follower)
        self.goals: GoalSession = _SlamGoals(self)

    @classmethod
    def build(
        cls, sensor: RangeSensor, odometry: WheelOdometry, params: ExploreStepParams
    ) -> "SlamSession":
        """The session on :class:`~rl_navigation.autonomy.SlamExplorer`'s loop from ``params``'
        start pose and arena, for the lidar ``sensor`` and the encoders' ``odometry``."""
        return cls(_slam_loop(sensor, odometry, params), params)

    @property
    def loop(self) -> SlamNavigator:
        """The SLAM loop (read it; the session and its legs are its only callers)."""
        return self._loop

    @property
    def explorer(self) -> SlamExplorer | None:
        """The latest exploration's explorer, or None before the first."""
        return self._explorer

    @property
    def exploring(self) -> bool:
        """Whether the explorer drives, or is asked to from the next step: neither ended nor
        stopped."""
        return self._asked or self._exploring

    @property
    def status(self) -> str:
        """The latest exploration's status: ``"starting"`` before the first and while one is asked
        for, ``"lost"`` for one that could not start."""
        if self._refused:
            return LOST
        return STARTING if self._explorer is None else self._explorer.status

    @property
    def lost_once(self) -> bool:
        """Whether SLAM has lost the robot at any time in this run: a Reset finds it again, but the
        scans mapped while it was being lost stay in the map."""
        return self._lost_once or self._loop.halted

    @property
    def ended(self) -> bool:
        """Whether the latest exploration has ended: complete, timed out or lost."""
        return self.status not in (STARTING, EXPLORING)

    @property
    def steps(self) -> int:
        """How many times the explorer has been stepped in the latest exploration."""
        return self._steps

    @property
    def loop_steps(self) -> int:
        """How many times the session has stepped on its grid, exploring or not (halted ticks
        perceived are not steps)."""
        return self._clock.steps

    def explore(self) -> None:
        """Explore from the next step on, from where the robot is then, with a fresh explorer on the
        map so far, the loop's goal let go. The step acts on it after the tick's events (a Reset),
        and while SLAM has lost the robot the exploration ends ``lost`` there instead. A new
        explorer keeps nothing of an earlier one's (its banned targets, its budget)."""
        self._asked, self._refused = True, False
        self._explorer, self._exploring, self._steps = None, False, 0

    def stop_exploring(self) -> None:
        """The explorer drives no more: the loop's goal is let go, and SLAM runs on."""
        self._asked = False
        if self._exploring:
            self._exploring = False
            self._loop.navigator.retarget(None)

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring): a Reset in the tick's events first, then
        an exploration asked for, then the grid's step."""
        if any(isinstance(event, AtStart) for event in sensors.events):
            self._loop.reanchor(self.params.start_pose)
            self._clock.discard_travel()  # from before the robot was carried back
            sensors = dataclasses.replace(sensors, wheel_travel=None)
        if self._asked:
            self._asked = False
            self._start_exploring()
        outputs = self._clock.step(now_ns, sensors)
        self._lost_once = self._lost_once or self._loop.halted
        return outputs

    def _start_exploring(self) -> None:
        if self._loop.halted:
            self._refused = True
            return
        self._loop.navigator.retarget(None)
        self._explorer = SlamExplorer(self._loop, explorer_params(self.params))
        self._exploring = True

    def _drive(self, wheel_travel: FloatArray, readings: FloatArray) -> Command:
        """One step on the grid: the explorer's while it explores, else the loop's."""
        explorer = self._explorer
        if not self._exploring or explorer is None:
            return self._loop.step(wheel_travel, readings)
        self._steps += 1
        command = explorer.step(wheel_travel, readings)
        if explorer.status not in (STARTING, EXPLORING):
            self._exploring = False
        return command

    def _perceive(self, wheel_travel: FloatArray, readings: FloatArray) -> None:
        """A halted tick on the grid: SLAM only."""
        self._loop.perceive(wheel_travel, readings, halted=True)


class _Session:
    """A :class:`SlamSession` as its :class:`~rl_hardware.runtime.steering.SteeringStep` steps it:
    ``drive`` each grid step, ``status`` its status, never ended."""

    def __init__(
        self, drive: Callable[[FloatArray, FloatArray], Command], status: Callable[[], str]
    ) -> None:
        self._drive = drive
        self._status = status

    @property
    def status(self) -> str:
        return self._status()

    @property
    def ended(self) -> bool:
        return False

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        travel = np.asarray(wheel_travel, dtype=np.float64)
        return self._drive(travel, np.asarray(readings, dtype=np.float64))


class _SlamGoals:
    """A :class:`SlamSession`'s loop as a :class:`~rl_hardware.runtime.localize.GoalSession`: the
    legs' goals, arrived within :data:`~rl_navigation.autonomy.map_navigator.ARRIVAL_RADIUS` as a
    saved map's legs are."""

    def __init__(self, session: SlamSession) -> None:
        self._session = session

    @property
    def status(self) -> str:
        return self._session.loop.status

    @property
    def steps(self) -> int:
        return self._session.loop_steps

    def go_to(self, goal: ArrayLike) -> PlaceProblem | None:
        self._session.stop_exploring()
        xy = np.array(goal, dtype=np.float64).reshape(-1)[:2]
        return self._session.loop.go_to(xy, goal_radius=ARRIVAL_RADIUS)

    def idle(self) -> None:
        self._session.loop.navigator.retarget(None)


def slam_leg(session: SlamSession, name: str, goal: ArrayLike) -> GoToTask:
    """A leg on ``session``'s map to ``goal`` ``(x, y[, theta])``, called ``name``, waiting the
    session's rescan turn before ``no_path`` fails it (the map is still growing)."""
    return GoToTask(session.goals, name, goal, no_path_steps=session.no_path_steps)


def slam_legs(session: SlamSession, places: Sequence[tuple[str, ArrayLike]]) -> list[GoToTask]:
    """A leg on ``session``'s map for each ``(name, (x, y[, theta]))`` of ``places``, in order
    (:func:`slam_leg`)."""
    return [slam_leg(session, name, goal) for name, goal in places]


class _Exploring:
    """An exploring steering as a :class:`~rl_hardware.runtime.steering.SteeringStep` steps it:
    ended once its status is neither starting nor exploring."""

    def __init__(self, steering: ExploreSteering) -> None:
        self._steering = steering

    @property
    def status(self) -> str:
        return self._steering.status

    @property
    def ended(self) -> bool:
        return self._steering.status not in (STARTING, EXPLORING)

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        return self._steering.step(wheel_travel, readings)


def slam_map(
    exploration: Exploration,
) -> Callable[[], tuple[FloatArray, NDArray[np.bool_]]] | None:
    """A function giving the map the exploration's SLAM has built so far, ``(log_odds, observed)``
    over the room (the virtual robot's recording shows it); None for an exploring step whose
    steering is not a :class:`~rl_navigation.autonomy.SlamExplorer`."""
    if isinstance(exploration, SlamSession):
        return exploration.loop.world_map.grid_window_state
    steering = exploration.steering if isinstance(exploration, ExploreStep) else None
    if isinstance(steering, SlamExplorer):
        return steering.loop.world_map.grid_window_state
    return None


def parse_place(text: str) -> tuple[str, tuple[float, float, float] | str]:
    """A place as a command line gives it, ``NAME=here`` (:data:`HERE`) or ``NAME=X,Y[,THETA]``
    (metres and radians in the map's frame; the heading 0 when left out), as ``(name, place)`` for
    :func:`save_exploration_map`. Only the form and the name are checked here; where the place is,
    when the map is saved.

    Raises:
        ValueError: Text of another form, a number that is not finite, a name a saved map would
            not hold (:func:`~rl_navigation.mapping.saved_map.check_place_name`), or :data:`START`.
    """
    name, equals, value = text.partition("=")
    form = f"a place is NAME=here or NAME=X,Y[,THETA], got {text!r}"
    if not equals:
        raise ValueError(form)
    check_place_name(name)
    if name == START:
        raise ValueError(f"{START!r} is reserved: --go-to {START} goes back to the start pose")
    if value == HERE:
        return name, HERE
    return name, _pose(value, text, form, "a place's")


def parse_leg(text: str) -> tuple[str, tuple[float, float, float] | str]:
    """A leg after exploring as a command line gives it, :data:`START` (the configured start pose)
    or ``X,Y[,THETA]`` (metres and radians in the map's frame; the heading 0 when left out), as
    ``(name, pose)``: the leg is named as written.

    Raises:
        ValueError: Text of another form, or a number that is not finite.
    """
    if text == START:
        return START, START
    return text, _pose(text, text, f"a leg is X,Y[,THETA] or {START}, got {text!r}", "a leg's")


def _pose(value: str, text: str, form: str, whose: str) -> tuple[float, float, float]:
    """``value``, ``X,Y[,THETA]``, as a pose; ``form`` the complaint for another form."""
    parts = value.split(",")
    if len(parts) not in (2, 3):
        raise ValueError(form)
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        raise ValueError(form) from None
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{whose} numbers must be finite, got {text!r}")
    x, y, theta = (*numbers, 0.0)[:3]
    return x, y, theta


def save_exploration_map(
    exploration: Exploration,
    path: str | os.PathLike[str],
    meta: Mapping[str, Any],
    places: Mapping[str, ArrayLike | str] | None = None,
) -> SavedMap | str:
    """Save the map the session's SLAM has built to ``path`` (a new ``.npz``; see
    :meth:`~rl_navigation.mapping.saved_map.SavedMap.save`), in the configured arena's box, with
    ``places`` (name to ``(x, y, theta)`` or :data:`HERE`, SLAM's estimate now) and ``meta``.
    Returns the map saved, or why nothing was written: a lost run's map may hold scans mapped at
    wrong poses (the exploration lost, or SLAM at any time, even if a Reset found the robot again
    since: :attr:`SlamSession.lost_once`), an exploring step keeps no session's map,
    and a place a later session could not go to is refused
    (:func:`~rl_navigation.autonomy.map_navigator.place_refusal` from the configured start, with
    the go-to step's :func:`navigation_params`; :data:`PLACE_REFUSALS` says why).

    Raises:
        ValueError: A name that does not end in ``.npz``, ``meta`` that is not JSON, a place name
            :class:`~rl_navigation.mapping.saved_map.SavedMap` refuses, or a place that is neither
            :data:`HERE` nor three numbers.
        FileExistsError: ``path`` exists.
        OSError: The file cannot be written.
    """
    session = exploration if isinstance(exploration, SlamSession) else None
    if exploration.status == LOST or (session is not None and session.lost_once):
        return f"{LOST_REASON}; its map may hold scans at wrong poses"
    if session is None:
        return f"{type(exploration).__name__} keeps no SLAM map"
    checked = _checked_places(session, places or {}, meta)
    if isinstance(checked, str):
        return checked
    saved = session.loop.saved_map(places=checked, meta=meta)
    saved.save(path)
    return saved


def _checked_places(
    session: SlamSession,
    places: Mapping[str, ArrayLike | str],
    meta: Mapping[str, Any],
) -> dict[str, tuple[float, float, float]] | str:
    """``places`` checked for a later session that goes to them on the map ``session``'s loop has
    built (:func:`save_exploration_map`), :data:`HERE` read as SLAM's estimate now; or why one is
    refused: every place, :data:`HERE` included, goes through
      :func:`~rl_navigation.autonomy.map_navigator.place_refusal` from the configured start, with
      the go-to step's :func:`navigation_params`: the map refuses it, or no path reaches it.

    Raises:
        ValueError: A place that is neither :data:`HERE` nor three numbers.
    """
    loop = session.loop
    saved = loop.saved_map(meta=meta)
    params = session.params
    navigator, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
    checked: dict[str, tuple[float, float, float]] = {}
    for name, place in places.items():
        if isinstance(place, str):
            if place != HERE:
                raise ValueError(
                    f"place {name!r} must be {HERE!r} or (x, y, theta), got {place!r}."
                )
            values = loop.pose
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


def exploring_events(session: SlamSession) -> dict[type, EventTask]:
    """What the viewer's Reset (:class:`~rl_hardware.runtime.events.AtStart`) and Insert
    (:class:`~rl_hardware.runtime.events.ExploreAgain`) add to an executive's list over
    ``session``: an exploration (:class:`ExploreTask`). A Reset appends one only once the list has
    ended (the maintainer's decision of 2026-12-24: a Reset alone carries exploring on once it has
    ended; while the list runs it only re-anchors SLAM, and nothing is refused: it did its job);
    Insert appends one after the rest, refused (:data:`EXPLORING_ALREADY`) while one is running or
    still to run."""

    def after_reset(event: object, remaining: tuple[Task, ...]) -> Append | None:
        del event
        return None if remaining else Append(ExploreTask(session))

    def explore_again(event: object, remaining: tuple[Task, ...]) -> Append | Refused:
        del event
        if _exploring_in(remaining):
            return Refused(EXPLORE_AGAIN, EXPLORING_ALREADY)
        return Append(ExploreTask(session))

    return {AtStart: after_reset, ExploreAgain: explore_again}


def explore_order(session: SlamSession, remaining: tuple[Task, ...]) -> Replace | Refused:
    """An exploration asked for by a source that replaces the running task (voice's "robot
    explore", the maintainer's decision of 2026-12-24), with ``remaining`` still to run: it replaces
    it, refused (:data:`EXPLORING_ALREADY`) while an exploration is running or still to run."""
    if _exploring_in(remaining):
        return Refused(EXPLORE_AGAIN, EXPLORING_ALREADY)
    return Replace(ExploreTask(session))


def _exploring_in(tasks: tuple[Task, ...]) -> bool:
    return any(isinstance(task, ExploreTask) for task in tasks)
