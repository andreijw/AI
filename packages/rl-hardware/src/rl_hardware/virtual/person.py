"""The virtual robot's simulated person, for ``--follow``: a :class:`WalkingPerson` walks a route of
waypoints at a steady speed, its position a pure function of the clock's time, so that the camera
(:class:`~rl_hardware.virtual.sensors.VirtualPersonSensor`), MuJoCo's body for it
(:func:`~rl_hardware.virtual.world.build_world`'s ``person_at``) and the closing line's measure all
agree, and a viewer's Reset cannot move it.

The person is a capsule :data:`PERSON_RADIUS` wide and :data:`PERSON_HEIGHT` tall that nothing
touches: the robot drives through it, and neither the lidar nor the sonars see it (they hear the
navigation arena, not MuJoCo's geometry). Only the camera sees it. Its route is checked against the
room before the robot starts (:func:`route_problem`), and its camera's noise comes from a stream of
its own (:func:`person_stream`), so adding a person changes no other draw.

:class:`PersonWatch` measures, from the simulator's ground truth, how far the person stays from the
robot while the follow has a target, for the closing line and the tests; :func:`band` is the range
the follow is judged by.

Imports NumPy, the runtime's contract and :mod:`rl_navigation.sim`'s geometry.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.values import check_positive
from rl_navigation.sim.geometry import segment_hits

if TYPE_CHECKING:
    from rl_hardware.runtime.contract import Outputs, RobotStep, Sensors
    from rl_hardware.runtime.follow import FollowParams, TrackState
    from rl_navigation.sim.geometry import Arena

PERSON_RADIUS = 0.2  # metres: the capsule's radius, kept clear of the room's obstacles
PERSON_HEIGHT = 1.7  # metres
DEFAULT_SPEED = 0.25  # m/s: slower than the follow's top speed, so a robot can keep up
WALK_DELAY_NS = 2_000_000_000  # the person stands this long before walking: the follow finds it
BAND_MARGIN = 0.6  # metres beyond the trailing distance that still count as following


class WalkingPerson:
    """A person who stands at the first waypoint until ``start_ns``, walks the waypoints in order at
    ``speed``, and stands at the last.

    Args:
        waypoints: ``(K, 2)`` the route's points in the arena's frame, metres; one for a person who
            stands.
        speed: Walking speed, m/s.
        start_ns: When the walk starts on the clock.

    Raises:
        ValueError: No waypoint, a waypoint that is not two finite numbers, a speed that is not
            positive, or a negative start.
    """

    def __init__(
        self,
        waypoints: ArrayLike,
        speed: float = DEFAULT_SPEED,
        start_ns: int = WALK_DELAY_NS,
    ) -> None:
        points = np.asarray(waypoints, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 2:
            raise ValueError(
                f"A person needs one waypoint or more, each (x, y); got {points.shape}."
            )
        if not np.isfinite(points).all():
            raise ValueError("A person's waypoints must be finite.")
        check_positive("WalkingPerson", "speed", speed)
        if start_ns < 0:
            raise ValueError(f"WalkingPerson start_ns must not be negative, got {start_ns}.")
        self.waypoints = points
        self.speed = float(speed)
        self.start_ns = int(start_ns)
        lengths = np.hypot(*np.diff(points, axis=0).T)
        self._along = np.concatenate([[0.0], np.cumsum(lengths)])  # distance at each waypoint

    @property
    def end_ns(self) -> int:
        """When the person reaches the last waypoint."""
        return self.start_ns + round(self._along[-1] / self.speed * 1e9)

    def position(self, now_ns: int) -> NDArray[np.float64]:
        """``(2,)`` where the person is at ``now_ns``."""
        walked = max(0.0, (now_ns - self.start_ns) / 1e9 * self.speed)
        points, along = self.waypoints, self._along
        if walked >= along[-1]:
            return points[-1].copy()
        leg = int(np.searchsorted(along, walked, side="right")) - 1
        fraction = (walked - along[leg]) / (along[leg + 1] - along[leg])
        return points[leg] + fraction * (points[leg + 1] - points[leg])


def _point(xy: ArrayLike) -> str:
    x, y = (float(value) for value in np.asarray(xy))
    return f"({x:.2f}, {y:.2f})"


def route_problem(person: WalkingPerson, arena: Arena) -> str | None:
    """Why ``person`` cannot walk its route in ``arena`` (a waypoint outside the room or within
    :data:`PERSON_RADIUS` of an obstacle, or a leg that brushes one), naming the first such
    waypoint or leg (from 1); None when it can."""
    points = person.waypoints
    for k, point in enumerate(points, start=1):
        if segment_hits(arena, point, point, PERSON_RADIUS):
            return (
                f"the person's waypoint {k}, {_point(point)}, is outside the room or within "
                f"{PERSON_RADIUS} m of an obstacle"
            )
    for k, (start, end) in enumerate(zip(points[:-1], points[1:], strict=True), start=1):
        if segment_hits(arena, start, end, PERSON_RADIUS):
            return (
                f"the person's leg {k}, {_point(start)} to {_point(end)}, passes within "
                f"{PERSON_RADIUS} m of an obstacle"
            )
    return None


def person_stream(seed: int) -> np.random.SeedSequence:
    """The seed of the person's camera noise in room ``seed``: the room's fourth stream, beside the
    layout's, the exploring robot's (:func:`rl_hardware.virtual.cli.room`) and a saved map
    session's (:func:`~rl_hardware.virtual.localize.localize_stream`), which are left as they
    were (a :class:`~numpy.random.SeedSequence`'s children are keyed by index)."""
    return np.random.SeedSequence(seed).spawn(4)[3]


def band(params: FollowParams, speed: float) -> tuple[float, float]:
    """The range, in metres, the follow is judged by with a person walking at ``speed``: from
    ``min_distance`` to the trailing distance of its proportional law (``follow_distance + speed /
    k_v``) plus :data:`BAND_MARGIN`, which covers the extra lag in turns."""
    trailing = params.follow_distance + speed / params.k_v
    return params.min_distance, trailing + BAND_MARGIN


class _Following(Protocol):
    @property
    def state(self) -> TrackState | None: ...


class _Posed(Protocol):
    def true_pose(self) -> NDArray[np.float64]: ...


class PersonWatch:
    """A robot step that steps ``step`` and then, on each tick the follow has had a target since it
    was first found (``following.state`` neither None nor SEARCHING), keeps the true distance from
    the robot's base to ``person``, from the simulator.

    Args:
        step: The step it runs.
        robot: The robot (its true pose).
        person: The person.
        following: The follow step whose state says when to count.
    """

    def __init__(
        self, step: RobotStep, robot: _Posed, person: WalkingPerson, following: _Following
    ) -> None:
        self._step = step
        self._robot = robot
        self._person = person
        self._following = following
        self.ranges: list[float] = []

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after keeping the distance if the follow has a target."""
        from rl_hardware.runtime.follow import TrackState

        outputs = self._step.step(now_ns, sensors)
        state = self._following.state
        if state is not None and (self.ranges or state is not TrackState.SEARCHING):
            pose = self._robot.true_pose()
            gap = self._person.position(now_ns) - pose[:2]
            self.ranges.append(math.hypot(float(gap[0]), float(gap[1])))
        return outputs

    @property
    def count(self) -> int:
        """How many ticks were measured."""
        return len(self.ranges)

    def share(self, low: float, high: float) -> float:
        """The share of the measured ticks with the person within ``[low, high]`` metres; 0 with
        none."""
        if not self.ranges:
            return 0.0
        ranges = np.asarray(self.ranges)
        return float(np.mean((ranges >= low) & (ranges <= high)))

    def closing(self, params: FollowParams, speed: float) -> str:
        """The closing line: the share of ticks within :func:`band`, the mean and the closest."""
        if not self.ranges:
            return "follow: the person was never found"
        low, high = band(params, speed)
        return (
            f"follow: the person was within {low:.2f}-{high:.2f} m on "
            f"{100 * self.share(low, high):.0f} % of {self.count} ticks after it was found "
            f"(mean {np.mean(self.ranges):.2f} m, closest {min(self.ranges):.2f} m)"
        )
