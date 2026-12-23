"""Plan and drive on the SLAM front end's own pose and map, with nothing read from a simulator.

One :meth:`SlamNavigator.step` per control period takes what the robot's own hardware gives,
an encoder reading (the wheels' travel since the last step) and a lidar scan, and returns a
:class:`~rl_navigation.planning.follower.Command`:

1. **Predict** the SLAM pose with the encoders (not on the first step: the robot has not moved),
   then **update** it with the scan (:class:`~rl_navigation.slam.scan_matching.ScanMatchingSlam`
   matches it against its grid and maps it).
2. **Lost.** :class:`LostDetector` counts the updates in a row without an accepted match; after
   ``lost_after`` of them the loop halts for good and commands zero: driving on a pose the front
   end no longer corrects would drive on a wrong pose. There is no relocalisation here.
3. **Not ready.** Until a scan has been mapped the map is empty, and unknown cells are free to the
   planner, so the loop commands zero rather than plan across a map it has not seen.
4. **Plan and follow** with a :class:`~rl_navigation.planning.navigator.Navigator` on an
   :class:`~rl_navigation.planning.navigator.OccupancyMap` of the SLAM grid cropped to the arena
   (the grid is the arena grown by :data:`~rl_navigation.slam.frames.BOUNDS_MARGIN`, so a drifting
   pose stays inside it; the crop keeps the arena's edges as the planner's walls).
5. **Pose jumps.** The follower projects the robot onto its path within ``[progress, progress +
   lookahead + v_max dt]`` (0.20 m with the defaults), where ``progress`` is the projection of the
   pose it was last given: the estimate before this step. When the new estimate lies more than
   ``lookahead + v_max dt`` from that one, the robot may have left the window, and the follower's
   progress would lag behind it, so that it turned back; the loop replans from the new pose
   instead (:meth:`~rl_navigation.planning.navigator.Navigator.invalidate`). The distance is
   measured from the last estimate, not from this step's prediction, which is already up to
   ``v_max dt`` ahead of it: a correction of 0.16 m on top of a 0.05 m prediction leaves the
   window too. A heading correction moves no projection and replans nothing.

:meth:`SlamNavigator.step` is :meth:`~SlamNavigator.perceive` (steps 1 to 3) then
:meth:`~SlamNavigator.command` (steps 4 and 5), so that a caller can set the goal from this
step's map in between (:class:`~rl_navigation.autonomy.slam_explorer.SlamExplorer` does). Without
a goal the loop maps and commands zero.

The map frame is the frame of the start pose the loop is given, and the goal is in it.
:meth:`SlamNavigator.saved_map` copies the grid, with the arena box the planner crops it to, as a
:class:`~rl_navigation.mapping.saved_map.SavedMap` for a later session.

Imports NumPy, ``rl_navigation.sim`` (geometry, odometry, sensors), ``rl_navigation.mapping``,
``rl_navigation.planning`` and the ``slam`` core.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.mapping.saved_map import SavedMap
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import Navigator, NavigatorParams, OccupancyMap
from rl_navigation.sim.geometry import Arena, FloatArray
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_navigation.slam.frames import arena_bounds, arena_frame
from rl_navigation.slam.scan_matching import ScanMatchingSlam, ScanMatchSettings, ScanMatchUpdate

#: The start pose's covariance :meth:`SlamNavigator.build` gives the front end: 5 cm, 5 cm and
#: 0.05 rad of standard deviation, ``run_trial``'s start error, under which ``SLAM-4`` was judged.
START_COVARIANCE = np.diag(np.square([0.05, 0.05, 0.05]))

_STOP = Command(0.0, 0.0)


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1, got {value!r}.")
    return int(value)


@dataclass(frozen=True)
class SlamNavigatorParams:
    """The loop's own settings.

    Args:
        lost_after: Updates in a row without an accepted match after which the robot is lost and
            halts (>= 1). The default, 5, is half a second at 10 Hz; on tuning layouts 10000 to
            10049 no run had more than one rejection in a row, even at 0.1 m of range noise.
        goal_radius: The arrival rule, in metres (> 0), or None (the default) for none. Once the
            estimate is closer than this to the goal, the loop has :attr:`SlamNavigator.reached`
            it and commands zero until the navigator is retargeted, even to the same goal (a robot
            pushed off its goal goes back when the goal is sent again). None keeps the loop as
            the planning comparison judged it, which ends an episode on the simulator's own goal
            test; :class:`~rl_navigation.autonomy.slam_explorer.SlamExplorer` refuses one, since
            its frontier targets are not arrivals.

    Raises:
        ValueError: A ``lost_after`` that is not an integer of at least 1, or a ``goal_radius``
            that is not positive and finite.
    """

    lost_after: int = 5
    goal_radius: float | None = None

    def __post_init__(self) -> None:
        _check_count(self.lost_after, "SlamNavigatorParams lost_after")
        radius = self.goal_radius
        if radius is not None and not (math.isfinite(radius) and radius > 0.0):
            raise ValueError(
                f"SlamNavigatorParams goal_radius must be positive and finite or None, got {radius}."
            )


class LostDetector:
    """Whether a SLAM front end has lost the robot: ``after`` updates in a row without an
    accepted match.

    An update counts when its match was rejected (for any reason, ``off_bounds`` included) or
    when there was nothing to match because the scan had no usable reading. The first mapped scan
    (nothing to match yet, ``mapped``) neither counts nor resets the count. An accepted match
    resets it. Lost is latched: once lost, always lost.

    Args:
        after: Updates in a row that make the robot lost (>= 1).

    Raises:
        ValueError: An ``after`` that is not an integer of at least 1.
    """

    def __init__(self, after: int = SlamNavigatorParams.lost_after) -> None:
        self.after = _check_count(after, "LostDetector after")
        self._count = 0
        self._lost = False

    @property
    def count(self) -> int:
        """The updates in a row without an accepted match so far."""
        return self._count

    @property
    def lost(self) -> bool:
        return self._lost

    def observe(self, update: ScanMatchUpdate) -> bool:
        """Count one update; whether the robot is now lost."""
        if self._lost:
            return True
        if update.match is not None and update.match.accepted:
            self._count = 0
        elif update.match is not None or not update.mapped:
            self._count += 1
        self._lost = self._count >= self.after
        return self._lost


class Slam(Protocol):
    """What the loop needs of a SLAM front end (:class:`ScanMatchingSlam` is one)."""

    @property
    def pose(self) -> FloatArray: ...

    @property
    def covariance(self) -> FloatArray: ...

    @property
    def grid(self) -> OccupancyGrid: ...

    def predict(self, wheel_travel: ArrayLike) -> None: ...

    def update(self, readings: ArrayLike) -> ScanMatchUpdate: ...


class SlamNavigator:
    """The navigation loop on a SLAM front end's estimate (see the module docstring).

    Args:
        slam: The front end, at the start pose; this loop is its only caller.
        goal: ``(2,)`` the goal in the map frame, or None for none yet (the loop maps and
            commands zero until :meth:`Navigator.retarget` gives one).
        navigator_params: The navigator's settings.
        follower: The follower's settings (``lookahead + v_max dt``, the follower's projection
            window, is how far the estimate may move in one step without a replan).
        planning_box: ``(x_min, y_min, x_max, y_max)``, the part of the SLAM grid the planner sees
            (the arena), or None for the whole grid.
        params: The loop's settings; None uses the defaults.

    Raises:
        ValueError: A ``planning_box`` that is not whole cells of the SLAM grid.
    """

    def __init__(
        self,
        slam: Slam,
        goal: ArrayLike | None,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        *,
        planning_box: tuple[float, float, float, float] | None = None,
        params: SlamNavigatorParams | None = None,
    ) -> None:
        self.params = SlamNavigatorParams() if params is None else params
        self._slam = slam
        self._map = OccupancyMap(slam.grid, box=planning_box)
        self._navigator = Navigator(goal, navigator_params, follower)
        self._detector = LostDetector(self.params.lost_after)
        self._jump = follower.lookahead + follower.v_max * follower.dt
        self._first = True
        self._previous = slam.pose
        self._ready = False
        self._last: ScanMatchUpdate | None = None
        # The navigator's goal array the estimate arrived at, if any: kept by identity, since a
        # retarget makes a new array, so that even the same goal sent again clears the latch.
        self._reached: FloatArray | None = None

    @classmethod
    def build(
        cls,
        sensor: RangeSensor,
        odometry: WheelOdometry,
        start: ArrayLike,
        goal: ArrayLike | None,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        arena_size: tuple[float, float],
        *,
        start_covariance: ArrayLike = START_COVARIANCE,
        settings: ScanMatchSettings | None = None,
        params: SlamNavigatorParams | None = None,
        planning_box: tuple[float, float, float, float] | None = None,
    ) -> "SlamNavigator":
        """The loop on a :class:`ScanMatchingSlam` at ``start``, its grid and bounds on the arena
        of ``arena_size`` (``(width, height)`` in metres, from ``(0, 0)``) grown by
        :data:`~rl_navigation.slam.frames.BOUNDS_MARGIN`, the planner on the arena itself, or on
        ``planning_box`` (whole cells of the grid, inside it) when given.

        Raises:
            ValueError: A bad start, covariance, sensor or arena (see :class:`ScanMatchingSlam`),
                or an arena whose sides are not whole cells of ``settings.resolution`` (the
                planner's walls are the edges of its cells).
        """
        settings = ScanMatchSettings() if settings is None else settings
        width, height = arena_size
        arena = Arena(width, height)
        shape, origin = arena_frame(arena, settings.resolution)
        slam = ScanMatchingSlam(
            sensor,
            odometry,
            start,
            start_covariance,
            shape,
            origin,
            settings,
            bounds=arena_bounds(arena),
        )
        return cls(
            slam,
            goal,
            navigator_params,
            follower,
            planning_box=(0.0, 0.0, width, height) if planning_box is None else planning_box,
            params=params,
        )

    @property
    def slam(self) -> Slam:
        """The front end (read it; :meth:`step` is its only writer)."""
        return self._slam

    @property
    def pose(self) -> FloatArray:
        """``(3,)`` the estimate the loop steers from."""
        return self._slam.pose

    @property
    def covariance(self) -> FloatArray:
        """``(3, 3)`` its covariance."""
        return self._slam.covariance

    @property
    def ready(self) -> bool:
        """Whether a scan has been mapped, so that there is a map to plan on."""
        return self._ready

    @property
    def halted(self) -> bool:
        """Whether the robot is lost: the loop commands zero for good."""
        return self._detector.lost

    @property
    def reached(self) -> bool:
        """Whether the estimate has arrived within ``goal_radius`` of the navigator's current goal
        (always False without a ``goal_radius``): the loop commands zero until the navigator is
        retargeted, to another goal or the same one."""
        goal = self._navigator.goal
        return goal is not None and goal is self._reached

    @property
    def last_update(self) -> ScanMatchUpdate | None:
        """The front end's last update, or None before the first step."""
        return self._last

    @property
    def world_map(self) -> OccupancyMap:
        """The planner's view of the SLAM grid."""
        return self._map

    @property
    def navigator(self) -> Navigator:
        return self._navigator

    def saved_map(self, *, meta: Mapping[str, Any] | None = None) -> SavedMap:
        """A copy of the SLAM grid as it is now, in the box the planner crops it to (the arena),
        with ``meta``, for :meth:`SavedMap.save`. It says nothing of whether the map is good: a
        caller refuses a lost run's map itself."""
        return SavedMap.from_grid(self._slam.grid, self._map.box, meta=meta)

    def perceive(self, wheel_travel: ArrayLike, readings: ArrayLike) -> bool:
        """The first half of :meth:`step`: predict, update, the lost check and the map's refresh
        (steps 1 to 3 of the module docstring). Returns whether the loop may command: a scan has
        been mapped and the robot is not lost. A caller that sets the goal from this step's map
        (:meth:`Navigator.retarget`) does so between this and :meth:`command`.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`ScanMatchingSlam`).
        """
        if self._detector.lost:
            return False
        self._previous = self._slam.pose  # the estimate the navigator was last given
        if not self._first:
            self._slam.predict(wheel_travel)
        self._first = False
        update = self._slam.update(readings)
        self._last = update
        self._ready = self._ready or update.mapped
        if self._detector.observe(update) or not self._ready:
            return False
        self._map.refresh()
        return True

    def command(self) -> Command:
        """The second half of :meth:`step`: the jump check and the navigator's command on this
        step's estimate (steps 4 and 5); zero when the loop is lost or has mapped nothing, and,
        with a ``goal_radius``, once the estimate has arrived at the goal."""
        if self._detector.lost or not self._ready:
            return _STOP
        pose = self._slam.pose
        if self._arrived(pose):
            return _STOP
        if math.hypot(*(pose[:2] - self._previous[:2])) > self._jump:
            self._navigator.invalidate()
        return self._navigator.command(pose, self._map)

    def _arrived(self, pose: FloatArray) -> bool:
        """Whether the loop has reached its goal, latching the arrival at ``pose``."""
        radius, goal = self.params.goal_radius, self._navigator.goal
        if radius is None or goal is None:
            return False
        if not self.reached and math.hypot(*(pose[:2] - goal)) < radius:
            self._reached = goal
        return self.reached

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This control period's command from the encoders' ``(left, right)`` travel since the
        last step (ignored on the first step) and the lidar's scan: :meth:`perceive`, then
        :meth:`command` when it allows.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`ScanMatchingSlam`).
        """
        return self.command() if self.perceive(wheel_travel, readings) else _STOP
