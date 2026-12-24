"""Going to a place on a saved map: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`)
that localizes with MCL on a map made in an earlier session and drives to one place, from its lidar
and wheel encoders.

:func:`go_to_step` builds a :class:`~rl_navigation.autonomy.MapNavigator` from a *configured* start
pose (:class:`LocalizeStepParams`), never from a simulator's truth, so the same step runs on the
virtual robot and on the robot, and runs it on a :class:`~rl_hardware.runtime.steering.SteeringStep`
on the explorer's period. The step ends once the loop has reached the place, is lost or finds no
path on the frozen map, after ``max_steps`` steps (:data:`TIMEOUT`), or at once when the map
refuses the place (``"refused:<problem>"``, see
:func:`~rl_navigation.mapping.saved_map.place_problem`); then it asks for a stop every tick. While
the loop settles it commands zero.

:func:`load_saved_map` reads a map for a command line, which then imports no mapping module itself.

One of the modules of ``rl_hardware`` allowed to import ``rl_navigation.autonomy``,
``rl_navigation.planning`` and ``rl_navigation.mapping.saved_map``
(``tests/test_source_conventions.py``): ``rl_hardware.runtime`` does not import it, so a robot's loop
loads MCL and the planner only when it goes to a place.
"""

import math
import os
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.drive import DriveParams
from rl_hardware.runtime.navigation import (
    DEFAULT_SCAN_TIMEOUT_NS,
    EXPLORE_PERIOD_NS,
    check_watchdog,
    navigation_params,
)
from rl_hardware.runtime.steering import SteeringStep
from rl_hardware.values import check_positive, check_positive_int
from rl_navigation.autonomy import MapNavigator
from rl_navigation.autonomy.driving import LOST, NO_PATH, REACHED
from rl_navigation.mapping.saved_map import SavedMap
from rl_navigation.planning import Command
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor

#: A go-to's status once it has not ended within its step budget.
TIMEOUT = "timeout"
#: The ends of a go-to besides a refused place.
ENDS = (REACHED, LOST, NO_PATH, TIMEOUT)
#: The most steps a go-to takes by default: 300 s at the explorer's period, more than any go-to of
#: the saved-maps probe needed (at most 241 steps; the dev team's call).
GO_TO_MAX_STEPS = 3000
#: The prefix of a refused place's status, before the map's problem with it.
REFUSED = "refused:"


@dataclass(frozen=True)
class LocalizeStepParams:
    """What :func:`go_to_step` is told about its robot, rather than reading a simulator; the room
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
        max_steps: Steps of the loop before the go-to ends :data:`TIMEOUT`.

    Raises:
        ValueError: A start that is not three finite numbers, a value that is not positive, or a
            watchdog under :data:`~rl_hardware.runtime.navigation.MIN_WATCHDOG_NS`.
    """

    start_pose: tuple[float, float, float]
    robot_radius: float
    drive: DriveParams
    period_ns: int = EXPLORE_PERIOD_NS
    scan_timeout_ns: int = DEFAULT_SCAN_TIMEOUT_NS
    max_steps: int = GO_TO_MAX_STEPS

    def __post_init__(self) -> None:
        if len(self.start_pose) != 3 or not all(math.isfinite(v) for v in self.start_pose):
            raise ValueError(
                f"LocalizeStepParams start_pose must be three finite numbers, got {self.start_pose}."
            )
        check_positive("LocalizeStepParams", "robot_radius", self.robot_radius)
        check_positive_int("LocalizeStepParams", "period_ns", self.period_ns)
        check_positive_int("LocalizeStepParams", "scan_timeout_ns", self.scan_timeout_ns)
        check_positive_int("LocalizeStepParams", "max_steps", self.max_steps)
        check_watchdog(self.drive)


class GoTo:
    """A :class:`~rl_navigation.autonomy.MapNavigator` going to one place, as a
    :class:`~rl_hardware.runtime.steering.SteeringStep` steps it.

    Args:
        loop: The localize loop; this steering is its only caller.
        goal: ``(x, y)`` or a place's ``(x, y, theta)``, in the map's frame: the heading is not
            driven to.
        max_steps: Steps before the go-to ends :data:`TIMEOUT`, if it has not ended by then.
    """

    def __init__(
        self, loop: MapNavigator, goal: ArrayLike, max_steps: int = GO_TO_MAX_STEPS
    ) -> None:
        self._loop = loop
        self._max_steps = max_steps
        self._steps = 0
        problem = loop.go_to(np.asarray(goal, dtype=np.float64).reshape(-1)[:2])
        self._refused = None if problem is None else f"{REFUSED}{problem}"

    @property
    def loop(self) -> MapNavigator:
        """The localize loop (read it)."""
        return self._loop

    @property
    def status(self) -> str:
        """``"refused:<problem>"``, else the loop's: ``"settling"``, ``"driving"``, then
        ``"reached"``, ``"lost"`` or ``"no_path"``; :data:`TIMEOUT` once ``max_steps`` steps have
        not ended it."""
        if self._refused is not None:
            return self._refused
        status = self._loop.status
        if status not in ENDS and self._steps >= self._max_steps:
            return TIMEOUT
        return status

    @property
    def ended(self) -> bool:
        """Whether the go-to has ended: reached, lost, no path, timed out or refused."""
        return self._refused is not None or self.status in ENDS

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """The loop's command this period."""
        self._steps += 1
        return self._loop.step(wheel_travel, readings)


def load_saved_map(path: str | os.PathLike[str]) -> SavedMap:
    """The map saved at ``path`` (see :meth:`~rl_navigation.mapping.saved_map.SavedMap.load`).

    Raises:
        MapFileError: Any file that is not a saved map, named in the message (a ``ValueError``).
    """
    return SavedMap.load(path)


def go_to_step(
    saved: SavedMap,
    goal: ArrayLike,
    sensor: RangeSensor,
    odometry: WheelOdometry,
    params: LocalizeStepParams,
    rng: np.random.Generator,
) -> SteeringStep:
    """A step going to ``goal`` on ``saved`` (see the module docstring): a
    :class:`~rl_navigation.autonomy.MapNavigator` built on the lidar ``sensor`` and the encoders'
    ``odometry`` from ``params``' start, planning with
    :func:`~rl_hardware.runtime.navigation.navigation_params` of its drive, period and radius;
    ``rng`` is the filter's own. :attr:`SteeringStep.steering` is the :class:`GoTo`.

    Raises:
        ValueError: A sensor with cones (see :meth:`MapNavigator.build`).
    """
    navigator, follower = navigation_params(params.drive, params.period_ns, params.robot_radius)
    loop = MapNavigator.build(
        saved, sensor, odometry, params.start_pose, navigator, follower, rng=rng
    )
    return SteeringStep(
        GoTo(loop, goal, params.max_steps), params.period_ns, params.scan_timeout_ns
    )
