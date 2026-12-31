"""Plan and drive on the SLAM front end's own pose and map, with nothing read from a simulator.

One :meth:`SlamNavigator.step` per control period takes what the robot's own hardware gives,
an encoder reading (the wheels' travel since the last step) and a lidar scan, and returns a
:class:`~rl_navigation.planning.follower.Command`:

1. **Predict** the SLAM pose with the encoders (not on the first step: the robot has not moved),
   then **update** it with the scan (:class:`~rl_navigation.slam.scan_matching.ScanMatchingSlam`
   matches it against its grid and maps it).
2. **Lost.** :class:`~rl_navigation.autonomy.lost.LostDetector` counts the updates in a row
   without an accepted match; after ``lost_after`` of them the loop halts and commands zero:
   driving on a pose the front end no longer corrects would drive on a wrong pose. There is no
   relocalisation here: only :meth:`~SlamNavigator.reanchor`, told where the robot stands (carried
   back to its start), finds it again, on the map so far.
3. **Not ready.** Until a scan has been mapped the map is empty, and unknown cells are free to the
   planner, so the loop commands zero rather than plan across a map it has not seen.
4. **Plan and follow** with a :class:`~rl_navigation.autonomy.driving.GoalDrive` on an
   :class:`~rl_navigation.planning.navigator.OccupancyMap` of the SLAM grid cropped to the arena
   (the grid is the arena grown by :data:`~rl_navigation.slam.frames.BOUNDS_MARGIN`, so a drifting
   pose stays inside it; the crop keeps the arena's edges as the planner's walls).
5. **Pose jumps and arrival.** The drive replans when the estimate moves farther in one step than
   the follower's projection window, measured from the estimate before this step (which
   :meth:`~SlamNavigator.perceive` hands to
   :meth:`~rl_navigation.autonomy.driving.GoalDrive.remember` before it predicts; after steps
   perceived while halted, the pose last commanded from, so that motion while halted adds up to a
   jump), and, with a ``goal_radius``, commands zero once arrived (see
   :mod:`rl_navigation.autonomy.driving`).

:meth:`SlamNavigator.step` is :meth:`~SlamNavigator.perceive` (steps 1 to 3) then
:meth:`~SlamNavigator.command` (steps 4 and 5), so that a caller can set the goal from this
step's map in between (:class:`~rl_navigation.autonomy.slam_explorer.SlamExplorer` does). Without
a goal the loop maps and commands zero.

The map frame is the frame of the start pose the loop is given, and the goal is in it.
:meth:`SlamNavigator.saved_map` copies the grid, with the arena box the planner crops it to, as a
:class:`~rl_navigation.mapping.saved_map.SavedMap` for a later session.

:meth:`SlamNavigator.go_to` sets a goal after checking the place on the SLAM grid
(:func:`~rl_navigation.autonomy.driving.place_problem_on`), and :attr:`SlamNavigator.status` says
where the loop stands (:mod:`rl_navigation.autonomy.driving`'s statuses, ``"starting"`` until a
scan is mapped). :class:`~rl_navigation.autonomy.lost.LostDetector` is importable from here too.

Imports NumPy, ``rl_navigation.sim`` (geometry, odometry, sensors), ``rl_navigation.mapping``,
``rl_navigation.planning``, the ``slam`` core, :mod:`rl_navigation.autonomy.driving` and
:mod:`rl_navigation.autonomy.lost`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from numpy.typing import ArrayLike

from rl_navigation.autonomy.driving import (
    START_COVARIANCE,
    STARTING,
    STOP,
    GoalDrive,
    check_goal_radius,
    place_problem_on,
)
from rl_navigation.autonomy.lost import LOST_AFTER, LostDetector, check_count
from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.mapping.saved_map import PlaceProblem, SavedMap
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import (
    Navigator,
    NavigatorParams,
    OccupancyMap,
    planning_resolution_for,
)
from rl_navigation.sim.geometry import GRID_TOLERANCE, Arena, FloatArray
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_navigation.slam.frames import arena_bounds, arena_frame
from rl_navigation.slam.scan_matching import ScanMatchingSlam, ScanMatchSettings, ScanMatchUpdate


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

    lost_after: int = LOST_AFTER
    goal_radius: float | None = None

    def __post_init__(self) -> None:
        check_count(self.lost_after, "SlamNavigatorParams lost_after")
        check_goal_radius(self.goal_radius, "SlamNavigatorParams goal_radius")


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

    def reanchor(self, pose: ArrayLike, covariance: ArrayLike) -> None: ...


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
        self._map = OccupancyMap(
            slam.grid,
            box=planning_box,
            planning_resolution=planning_resolution_for(slam.grid.resolution),
        )
        self._drive = GoalDrive(
            goal, navigator_params, follower, slam.pose, goal_radius=self.params.goal_radius
        )
        self._detector = LostDetector(self.params.lost_after)
        self._first = True
        self._held = False  # a halted perceive keeps the jump's reference through the next step
        self._ready = False
        self._last: ScanMatchUpdate | None = None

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
                or an arena whose sides are not whole cells of ``settings.resolution`` or of
                the planner's (:func:`~rl_navigation.planning.navigator.planning_resolution_for`;
                the planner's walls are the edges of its cells).
        """
        settings = ScanMatchSettings() if settings is None else settings
        width, height = arena_size
        planning = planning_resolution_for(settings.resolution)
        if planning != settings.resolution and not all(_whole(s, planning) for s in arena_size):
            raise ValueError(
                f"SlamNavigator.build needs an arena of whole planning cells of {planning:g} m "
                f"(the planner's walls are their edges), got {width} x {height} m."
            )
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
        """Whether the robot is lost: the loop commands zero until a :meth:`reanchor`."""
        return self._drive.halted

    @property
    def status(self) -> str:
        """``"lost"`` once halted, ``"starting"`` until a scan is mapped, then the drive's
        (:attr:`GoalDrive.status`)."""
        if self._drive.halted or self._ready:
            return self._drive.status
        return STARTING

    @property
    def reached(self) -> bool:
        """Whether the estimate has arrived within ``goal_radius`` of the navigator's current goal
        (always False without a ``goal_radius``): the loop commands zero until the navigator is
        retargeted, to another goal or the same one."""
        return self._drive.reached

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
        return self._drive.navigator

    def saved_map(
        self,
        *,
        places: Mapping[str, ArrayLike] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> SavedMap:
        """A copy of the SLAM grid as it is now, in the box the planner crops it to (the arena),
        with ``places`` (see :meth:`SavedMap.from_grid`) and ``meta``, for :meth:`SavedMap.save`.
        It says nothing of whether the map or a place is good: a caller refuses a lost run's map
        and checks its places itself."""
        return SavedMap.from_grid(self._slam.grid, self._map.box, places=places, meta=meta)

    def go_to(self, goal: ArrayLike, *, goal_radius: float | None = None) -> PlaceProblem | None:
        """Drive to ``goal`` ``(x, y)`` in the map frame, unless the SLAM grid as it is now
        refuses the place for the robot's footprint (the navigator's ``robot_radius``): then the
        goal is unchanged and the problem returned (see
        :func:`~rl_navigation.autonomy.driving.place_problem_on`). ``goal_radius`` is this goal's
        arrival radius, in place of the loop's ``params.goal_radius`` (:meth:`GoalDrive.go_to`), so
        a loop built for exploring, without one, can go to a place and stop there.

        Raises:
            ValueError: A ``goal_radius`` that is not positive and finite.
        """
        clearance = self._drive.navigator.params.robot_radius
        problem = place_problem_on(self._map, goal, clearance)
        return self._drive.go_to(goal, problem, goal_radius=goal_radius)

    def reanchor(self, pose: ArrayLike, *, covariance: ArrayLike = START_COVARIANCE) -> None:
        """The robot stands at ``pose`` ``(x, y, theta)`` in the map frame (carried back to its
        start): the front end's estimate is put there with ``covariance``, the map kept, and a lost
        loop finds the robot again, with a fresh lost count; the next command replans from there
        (:meth:`GoalDrive.reanchor`). The goal is kept.

        Raises:
            ValueError: A bad pose or covariance (see :class:`ScanMatchingSlam`); nothing changes.
        """
        self._slam.reanchor(pose, covariance)
        self._detector = LostDetector(self.params.lost_after)
        self._drive.reanchor()

    def perceive(
        self, wheel_travel: ArrayLike, readings: ArrayLike, *, halted: bool = False
    ) -> bool:
        """The first half of :meth:`step`: predict, update, the lost check and the map's refresh
        (steps 1 to 3 of the module docstring). Returns whether the loop may command: a scan has
        been mapped and the robot is not lost. A caller that sets the goal from this step's map
        (:meth:`Navigator.retarget`) does so between this and :meth:`command`.

        ``halted`` marks a step on which the drive is halted and no command follows (the robot
        runtime's halted ticks): the pose jump is then measured, through the next step's command,
        from the pose last commanded from, so that motion while halted, perceived in small steps,
        still adds up to a jump. Otherwise it is measured from the estimate before this step.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`ScanMatchingSlam`).
        """
        if self._drive.halted:
            return False
        if not (halted or self._held):
            self._drive.remember(self._slam.pose)  # the estimate the navigator was last given
        self._held = halted
        if not self._first:
            self._slam.predict(wheel_travel)
        self._first = False
        update = self._slam.update(readings)
        self._last = update
        self._ready = self._ready or update.mapped
        if self._detector.observe(update):
            self._drive.halt()
            return False
        if not self._ready:
            return False
        self._map.refresh()
        return True

    def command(self) -> Command:
        """The second half of :meth:`step`: the jump check and the navigator's command on this
        step's estimate (steps 4 and 5); zero when the loop is lost or has mapped nothing, and,
        with a ``goal_radius``, once the estimate has arrived at the goal."""
        if self._drive.halted or not self._ready:
            return STOP
        return self._drive.command(self._slam.pose, self._map)

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This control period's command from the encoders' ``(left, right)`` travel since the
        last step (ignored on the first step) and the lidar's scan: :meth:`perceive`, then
        :meth:`command` when it allows.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`ScanMatchingSlam`).
        """
        return self.command() if self.perceive(wheel_travel, readings) else STOP


def _whole(length: float, cell: float) -> bool:
    """Whether ``length`` is a whole number of cells of side ``cell``."""
    return abs(length / cell - round(length / cell)) * cell <= GRID_TOLERANCE
