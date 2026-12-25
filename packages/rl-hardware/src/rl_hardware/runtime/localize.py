"""Going to places on a saved map: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`)
that localizes with MCL on a map made in an earlier session, and the go-to tasks the executive
(:mod:`~rl_hardware.runtime.executive`) runs over it, from the lidar and wheel encoders.

:func:`go_to_session` builds a :class:`MapSession`: a :class:`~rl_navigation.autonomy.MapNavigator`
from a *configured* start pose (:class:`LocalizeStepParams`), never from a simulator's truth, so the
same step runs on the virtual robot and on the robot, run on a
:class:`~rl_hardware.runtime.steering.SteeringStep` on the explorer's period. The session goes on
until the loop is lost (then it asks for a stop every tick); while the loop settles, and with no
goal, it commands zero.

Each :class:`GoToTask` is one leg of a route: a goal over the session, ended ``reached``, ``lost`` or
``no_path``, or at its start when the map refuses the place (see
:func:`~rl_navigation.mapping.saved_map.place_problem`). A leg runs over any :class:`GoalSession`:
this module's, or the SLAM session of :mod:`~rl_hardware.runtime.explore`, whose growing map may open
a path after a rescan turn (``no_path_steps``). The legs share the session, so the wheels'
travel between two legs reaches MCL, and each leg starts from where the last one left the estimate.
The executive times each leg (:data:`GO_TO_TIMEOUT_NS` of running time by default) and, after a
failure, abandons it: the session lets go of the goal and commands zero.
:meth:`MapSession.problem` checks a place against the map without changing the goal, so a command
line can refuse a route before the robot moves.

:func:`load_saved_map` reads a map for a command line, which then imports no mapping module itself.

One of the modules of ``rl_hardware`` allowed to import ``rl_navigation.autonomy``,
``rl_navigation.planning`` and ``rl_navigation.mapping.saved_map``
(``tests/test_source_conventions.py``): ``rl_hardware.runtime`` does not import it, so a robot's loop
loads MCL and the planner only when it goes to a place.
"""

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.drive import DriveParams
from rl_hardware.runtime.contract import Outputs, Sensors
from rl_hardware.runtime.executive import Refused, Replace, Task, TaskEnd, TaskResult
from rl_hardware.runtime.navigation import (
    DEFAULT_SCAN_TIMEOUT_NS,
    EXPLORE_PERIOD_NS,
    check_watchdog,
    navigation_params,
)
from rl_hardware.runtime.steering import SteeringStep
from rl_hardware.values import check_non_negative, check_positive, check_positive_int, is_whole
from rl_navigation.autonomy import MapNavigator
from rl_navigation.autonomy.driving import LOST, NO_PATH, REACHED, place_problem_on
from rl_navigation.mapping.saved_map import PlaceProblem, SavedMap
from rl_navigation.planning import Command
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor

#: The most running time a go-to leg takes by default: 300 s, the 3000 steps at the explorer's
#: period that the saved-maps probe's go-tos never came near (at most 241 steps; the dev team's call).
GO_TO_TIMEOUT_NS = 300_000_000_000
#: How a leg the map refuses ends, before the map's problem with the place.
REFUSED = "the map refuses the place"
#: The status a leg the map refused ends on.
REFUSED_STATUS = "refused"
#: A leg's reason by the loop's status once it has ended without reaching its place.
FAILURES = {LOST: "localization lost", NO_PATH: "no path"}


@dataclass(frozen=True)
class LocalizeStepParams:
    """What :func:`go_to_session` is told about its robot, rather than reading a simulator; the room
    is the map's planning box.

    Args:
        start_pose: Where the robot is told it starts, ``(x, y, theta)`` in metres and radians, in
            the map's frame.
        robot_radius: The robot's footprint radius in metres: the planner keeps it clear, and a
            place closer to a wall is refused.
        drive: The drive's settings: its speed limits and its watchdog
            (:func:`~rl_hardware.runtime.navigation.check_watchdog`).
        period_ns: The loop's grid, which the follower is tuned for.
        scan_timeout_ns: How long without a new scan before the step asks for a stop.

    Raises:
        ValueError: A start that is not three finite numbers, a value that is not positive, or a
            watchdog under :data:`~rl_hardware.runtime.navigation.MIN_WATCHDOG_NS`.
    """

    start_pose: tuple[float, float, float]
    robot_radius: float
    drive: DriveParams
    period_ns: int = EXPLORE_PERIOD_NS
    scan_timeout_ns: int = DEFAULT_SCAN_TIMEOUT_NS

    def __post_init__(self) -> None:
        if len(self.start_pose) != 3 or not all(math.isfinite(v) for v in self.start_pose):
            raise ValueError(
                f"LocalizeStepParams start_pose must be three finite numbers, got {self.start_pose}."
            )
        check_positive("LocalizeStepParams", "robot_radius", self.robot_radius)
        check_positive_int("LocalizeStepParams", "period_ns", self.period_ns)
        check_positive_int("LocalizeStepParams", "scan_timeout_ns", self.scan_timeout_ns)
        check_watchdog(self.drive)


class _Localizing:
    """The localize loop as a :class:`~rl_hardware.runtime.steering.SteeringStep` steps it: ended only
    once it is lost, so the legs of a route share one grid and one count of the wheels' travel."""

    def __init__(self, loop: MapNavigator) -> None:
        self.loop = loop

    @property
    def status(self) -> str:
        return self.loop.status

    @property
    def ended(self) -> bool:
        return self.loop.status == LOST

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        return self.loop.step(wheel_travel, readings)


class GoalSession(Protocol):
    """What a :class:`GoToTask` drives: a loop's status and step count, a place's check, a goal and
    letting go of it (:class:`MapSession` is one)."""

    @property
    def status(self) -> str:
        """The loop's status (``rl_navigation.autonomy.driving``'s)."""
        ...

    @property
    def steps(self) -> int:
        """How many times the loop has been stepped."""
        ...

    def go_to(self, goal: ArrayLike) -> PlaceProblem | None:
        """Drive to ``goal`` unless the map refuses it (then the problem)."""
        ...

    def idle(self) -> None:
        """Let go of the goal."""
        ...


class MapSession:
    """A :class:`~rl_navigation.autonomy.MapNavigator` stepped as a robot step on its own grid (see
    the module docstring); :class:`GoToTask` sets its goals.

    Args:
        loop: The localize loop; this session is its only caller.
        params: The grid and the scan timeout.
    """

    def __init__(self, loop: MapNavigator, params: "LocalizeStepParams") -> None:
        self._loop = loop
        self._clock = SteeringStep(_Localizing(loop), params.period_ns, params.scan_timeout_ns)

    @property
    def loop(self) -> MapNavigator:
        """The localize loop (read it; :meth:`step` and the legs' goals are its only callers)."""
        return self._loop

    @property
    def status(self) -> str:
        """The loop's: ``"settling"``, then ``"idle"``, ``"driving"``, ``"reached"`` or
        ``"no_path"``; ``"lost"`` for good."""
        return self._loop.status

    @property
    def steps(self) -> int:
        """How many times the loop has been stepped."""
        return self._clock.steps

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see :class:`~rl_hardware.runtime.steering.SteeringStep`)."""
        return self._clock.step(now_ns, sensors)

    def problem(self, goal: ArrayLike) -> PlaceProblem | None:
        """The map's problem with the place ``goal`` ``(x, y)`` or ``(x, y, theta)`` for the robot's
        footprint, or None; the goal is left as it is."""
        xy = np.asarray(goal, dtype=np.float64).reshape(-1)[:2]
        return place_problem_on(self._loop.world_map, xy, self._loop.navigator.params.robot_radius)

    def go_to(self, goal: ArrayLike) -> PlaceProblem | None:
        """Drive to ``goal`` ``(x, y)`` or a place's ``(x, y, theta)`` (the heading is not driven
        to), unless the map refuses it: then the goal is unchanged and the problem returned. A goal
        is a new array each time, so the same place again clears the loop's arrival."""
        return self._loop.go_to(np.array(goal, dtype=np.float64).reshape(-1)[:2])

    def idle(self) -> None:
        """Let go of the goal: the loop commands zero, localizing on."""
        self._loop.navigator.retarget(None)


class GoToTask:
    """One leg of a route: a goal over ``session`` (see the module docstring), an executive
    :class:`~rl_hardware.runtime.executive.Task`.

    Args:
        session: The session the route's legs share.
        name: The place's name, for the leg's line.
        goal: ``(x, y)`` or a place's ``(x, y, theta)`` in the map's frame.
        timeout_ns: The most running time the leg takes.
        no_path_steps: How many of the loop's steps in a row may find no path before the leg fails:
            0 (a saved map never changes) fails on the first; a SLAM session's legs wait a rescan
            turn, as the explorer does.

    Raises:
        ValueError: A ``no_path_steps`` that is not a whole number at or above zero.
    """

    #: A failed leg halts the drive, held as the executive's stop (the maintainer's, 2026-12-24).
    halt_on_failure = True

    def __init__(
        self,
        session: GoalSession,
        name: str,
        goal: ArrayLike,
        timeout_ns: int = GO_TO_TIMEOUT_NS,
        *,
        no_path_steps: int = 0,
    ) -> None:
        if not is_whole(no_path_steps):
            raise ValueError(
                f"GoToTask no_path_steps must be a whole number, got {no_path_steps!r}."
            )
        check_non_negative("GoToTask", "no_path_steps", no_path_steps)
        self.session = session
        self.name = name
        self.goal = np.array(goal, dtype=np.float64).reshape(-1)
        self.timeout_ns = timeout_ns
        self.no_path_steps = no_path_steps
        self._no_path_from: int | None = None  # the step the run of no_path began on
        self._from: int | None = None
        self._steps: int | None = None  # kept once the leg has ended
        self._status: str | None = None  # likewise

    @property
    def steps(self) -> int:
        """How many times the loop has been stepped since the leg started (until it ended)."""
        if self._steps is not None:
            return self._steps
        return 0 if self._from is None else self.session.steps - self._from

    @property
    def status(self) -> str:
        """The session's status while the leg runs; once it has ended, the status it ended on
        (:data:`REFUSED_STATUS` for a place the map refused)."""
        return self.session.status if self._status is None else self._status

    def _ended(self, status: str) -> None:
        if self._status is None:
            self._steps, self._status = self.steps, status

    def start(self, now_ns: int) -> TaskResult | None:
        """Set the goal; a place the map refuses fails the leg at once."""
        self._from = self.session.steps
        problem = self.session.go_to(self.goal)
        if problem is not None:
            self._ended(REFUSED_STATUS)
            return TaskResult(TaskEnd.FAILED, f"{REFUSED} ({problem})")
        return None

    def poll(self) -> TaskResult | None:
        """``reached`` succeeds; ``lost`` fails, and ``no_path`` once it has held for more than
        ``no_path_steps`` steps; None while the leg runs."""
        status = self.session.status
        if status == REACHED:
            self._ended(status)
            return TaskResult(TaskEnd.SUCCEEDED, f"reached ({self._steps} steps)")
        if status == NO_PATH:
            steps = self.session.steps
            if self._no_path_from is None:
                self._no_path_from = steps
            if steps - self._no_path_from < self.no_path_steps:
                return None
        else:
            self._no_path_from = None
        if status in FAILURES:
            self._ended(status)
            return TaskResult(TaskEnd.FAILED, FAILURES[status])
        return None

    def abandon(self) -> None:
        """The session lets go of the goal; the leg keeps the status it ended on."""
        self._ended(self.session.status)
        self.session.idle()


def load_saved_map(path: str | os.PathLike[str]) -> SavedMap:
    """The map saved at ``path`` (see :meth:`~rl_navigation.mapping.saved_map.SavedMap.load`).

    Raises:
        MapFileError: Any file that is not a saved map, named in the message (a ``ValueError``).
    """
    return SavedMap.load(path)


def go_to_session(
    saved: SavedMap,
    sensor: RangeSensor,
    odometry: WheelOdometry,
    params: LocalizeStepParams,
    rng: np.random.Generator,
) -> MapSession:
    """A session on ``saved`` (see the module docstring): a
    :class:`~rl_navigation.autonomy.MapNavigator` built on the lidar ``sensor`` and the encoders'
    ``odometry`` from ``params``' start, planning with
    :func:`~rl_hardware.runtime.navigation.navigation_params` of its drive, period and radius;
    ``rng`` is the filter's own.

    Raises:
        ValueError: A sensor with cones (see :meth:`MapNavigator.build`).
    """
    navigator, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
    loop = MapNavigator.build(
        saved, sensor, odometry, params.start_pose, navigator, follower, rng=rng
    )
    return MapSession(loop, params)


def go_to_tasks(session: MapSession, places: Sequence[tuple[str, ArrayLike]]) -> list[GoToTask]:
    """One :class:`GoToTask` on ``session`` for each ``(name, place)``, in order."""
    return [GoToTask(session, name, place) for name, place in places]


def go_to_order[Leg: Task](
    places: Mapping[str, ArrayLike], name: str, leg: Callable[[str, ArrayLike], Leg]
) -> Replace | Refused:
    """A go-to asked for by a source that replaces the running task (voice's "robot go to
    <place>"): a leg to the place called ``name`` among ``places``, built by ``leg(name, place)``
    (a saved map's :class:`GoToTask`, a SLAM session's leg), replacing it; refused when no place
    has that name. Where the leg can go is its own business: a place outside the map, or in a cell
    no scan reached, fails it at its start (:meth:`GoToTask.start`), the drive halted."""
    place = places.get(name)
    if place is None:
        return Refused(f"go to {name}", f"no place named {name}")
    return Replace(leg(name, place))
