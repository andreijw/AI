"""Localize on a saved map and drive on that estimate: the localize loop.

One :meth:`MapNavigator.step` per control period takes an encoder reading and a lidar scan and
returns a :class:`~rl_navigation.planning.follower.Command`, as
:meth:`~rl_navigation.autonomy.slam_navigator.SlamNavigator.step` does, but on a map made in an
earlier session (:class:`~rl_navigation.mapping.saved_map.SavedMap`), which it never changes:

1. **Remember, predict, update.** The estimate before the step goes to the drive
   (:meth:`~rl_navigation.autonomy.driving.GoalDrive.remember`); then
   :class:`~rl_navigation.estimation.mcl.MclLocalizer` predicts with the encoders (not on the
   first step) and weighs the scan on a :class:`~rl_navigation.mapping.likelihood_field.
   FrozenGridMap` of the saved map, with :data:`~rl_navigation.estimation.mcl.GRID_MAP_SETTINGS`.
2. **Check** (:class:`LocalizationCheck`). The *explained share* of the scan is the share of its
   usable beams whose likelihood-field residual at the *estimate* is under ``explained_distance``
   (:func:`explained_share`): computed from the estimate, the scan and the map only, never from the
   truth or the filter's particles.

   - **Settling.** The loop commands exactly zero until the share is at least ``settle_min`` for
     ``settle_after`` updates in a row; one that has not settled within ``settle_budget`` updates
     is lost. A known start is the defence against a wrong one: in another room the share stays
     low and the loop is lost without moving. Told a start 1 m off, the robot is lost at the budget,
     or, while it stands still, the filter's injection finds a pose the scan agrees with and the
     loop settles there. The maintainer's acceptance rule (2026-12-23) takes either, before any
     motion over 5 cm, when the settle is within 0.1 m of the truth. That is measured, not
     guaranteed: the check sees only the scan, so it cannot tell the true pose from a look-alike
     (a symmetric or repetitive room), and a settle on one would be trusted.
   - **Tracking.** After ``lost_after`` updates in a row with a share under ``track_min`` (a scan
     with no usable beam counts as one), the loop is lost (:class:`~rl_navigation.autonomy.lost.
     LostDetector`): a robot carried elsewhere, or a room changed past what beam skip absorbs.
   - **Jump.** While tracking, an estimate that moves more than the follower's window plus
     ``jump_margin`` in one update is lost: that is the filter's injection taking over somewhere
     else, a global relocalisation, which this loop does not trust.
   - Lost is latched: the loop halts the drive, commands zero for good and runs the filter no more.

3. **Drive** with a :class:`~rl_navigation.autonomy.driving.GoalDrive` (the arrival latch at
   ``goal_radius`` and the replan after a jump past the follower's window) on an
   :class:`~rl_navigation.planning.navigator.OccupancyMap` of the saved grid in its planning box,
   with ``unknown_blocked``: the map will not grow, so the planner never enters a cell no scan
   reached. When the planner finds no path the loop commands zero rather than the navigator's
   turn on the spot, which looks for a way the frozen map can never show.

:meth:`MapNavigator.go_to` sets a goal after the place check
(:func:`~rl_navigation.autonomy.driving.place_problem_on`, the footprint being the navigator's
``robot_radius``); :attr:`MapNavigator.status` is ``"settling"``, then the drive's, or ``"lost"``.

**Values.** ``settle_min`` 0.95 and ``track_min`` 0.85 at 0.10 m, ``settle_after`` 3,
``settle_budget`` 50, ``lost_after`` 5 and ``jump_margin`` 0.3 m are the dev team's, from the
saved-maps plan's out-of-sample probe on the virtual robot (rooms 10000 to 10019, 2026-12-22):
right rooms settled at the third update with shares of at least 0.969 in their first ten updates
and never under 0.868 while tracking; a wrong room reached 0.929, so ``settle_min`` sits above
``track_min``; a start 1 m off stayed at or under 0.507. On rooms 10000 to 10047 (2026-12-23) the
lowest tracking share from the true start was 0.864, 0.014 over ``track_min``; 46 of 47 starts 1 m
off were lost at the budget without moving, and room 10039's filter found the true pose at the
27th update and settled 0.068 m from it at the 30th, before the robot had moved.

Imports NumPy, ``rl_navigation.sim``'s types, the ``estimation`` and ``mapping`` cores,
``rl_navigation.planning`` and the drive and lost rule of ``autonomy``: no SLAM module.
"""

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.autonomy.driving import (
    LOST,
    NO_PATH,
    SETTLING,
    START_COVARIANCE,
    STOP,
    GoalDrive,
    check_goal_radius,
    place_problem_on,
)
from rl_navigation.autonomy.lost import LOST_AFTER, LostDetector, check_count
from rl_navigation.estimation.maps import ParticleMap, usable_readings
from rl_navigation.estimation.mcl import GRID_MAP_SETTINGS, MclLocalizer, MclSettings, MclUpdate
from rl_navigation.mapping.likelihood_field import FrozenGridMap, field_reach
from rl_navigation.mapping.saved_map import PlaceProblem, SavedMap
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import (
    Navigator,
    NavigatorParams,
    OccupancyMap,
    planning_resolution_for,
)
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor

#: The arrival radius of a go-to, in metres: the simulator's goal radius, which ``rl_ros``'s
#: navigate mode uses too (decided 2026-12-09).
ARRIVAL_RADIUS = 0.2
#: Why :func:`place_refusal` refuses a place the map allows: no plan reaches it from the start.
UNREACHABLE: Final = "unreachable"


def _check_share(value: float, name: str) -> None:
    if not (math.isfinite(value) and 0.0 < value <= 1.0):
        raise ValueError(f"MapNavigatorParams {name} must be in (0, 1], got {value}.")


@dataclass(frozen=True)
class MapNavigatorParams:
    """The localize loop's own settings (see the module docstring for how they were chosen).

    Args:
        settle_min: The explained share that counts towards settling, in ``(0, 1]``.
        track_min: The explained share under which a tracking update is poor, in ``(0, 1]``.
        explained_distance: A beam is explained when its residual at the estimate is under this,
            in metres (> 0).
        settle_after: Good shares in a row that settle the loop (>= 1).
        settle_budget: Updates within which the loop must settle, or it is lost (at least
            ``settle_after``).
        lost_after: Poor shares in a row that lose a tracking loop (>= 1).
        jump_margin: Metres (>= 0) added to the follower's window: an estimate that moves farther
            in one update while tracking is lost.
        goal_radius: The arrival rule in metres (> 0), or None for none.

    Raises:
        ValueError: A value out of its range, naming it.
    """

    settle_min: float = 0.95
    track_min: float = 0.85
    explained_distance: float = 0.10
    settle_after: int = 3
    settle_budget: int = 50
    lost_after: int = LOST_AFTER
    jump_margin: float = 0.3
    goal_radius: float | None = ARRIVAL_RADIUS

    def __post_init__(self) -> None:
        _check_share(self.settle_min, "settle_min")
        _check_share(self.track_min, "track_min")
        distance = self.explained_distance
        if not (math.isfinite(distance) and distance > 0.0):
            raise ValueError(
                f"MapNavigatorParams explained_distance must be positive and finite, got {distance}."
            )
        after = check_count(self.settle_after, "MapNavigatorParams settle_after")
        budget = check_count(self.settle_budget, "MapNavigatorParams settle_budget")
        if budget < after:
            raise ValueError(
                f"MapNavigatorParams settle_budget must be at least settle_after ({after}), "
                f"got {budget}."
            )
        check_count(self.lost_after, "MapNavigatorParams lost_after")
        if not (math.isfinite(self.jump_margin) and self.jump_margin >= 0.0):
            raise ValueError(
                f"MapNavigatorParams jump_margin must be finite and at least 0, "
                f"got {self.jump_margin}."
            )
        check_goal_radius(self.goal_radius, "MapNavigatorParams goal_radius")


def explained_share(
    range_map: ParticleMap, pose: ArrayLike, readings: ArrayLike, distance: float
) -> float | None:
    """The share of the scan's usable beams whose residual at ``pose`` on ``range_map`` is under
    ``distance`` metres, or None when no beam is usable."""
    z = np.asarray(readings, dtype=np.float64)
    beams = np.flatnonzero(usable_readings(z, range_map))
    if not len(beams):
        return None
    residuals = range_map.beam_residuals(np.asarray(pose, dtype=np.float64), z[beams], beams)[0]
    return float(np.mean(np.abs(residuals) < distance))


class LocalizationCheck:
    """Whether a localize loop may trust its estimate: settling, tracking, the jump latch and lost
    (see the module docstring).

    Args:
        params: The loop's settings.
        jump_limit: How far in metres the estimate may move in one tracking update.
    """

    def __init__(self, params: MapNavigatorParams, jump_limit: float) -> None:
        self.params = params
        self.jump_limit = float(jump_limit)
        self._tracking = LostDetector(params.lost_after)
        self._updates = 0
        self._run = 0
        self._settled = False
        self._lost = False

    @property
    def settled(self) -> bool:
        """Whether the estimate has been trusted: the loop may drive while it is not lost."""
        return self._settled

    @property
    def lost(self) -> bool:
        return self._lost

    def observe(self, share: float | None, moved: float) -> bool:
        """Judge one update by its explained share (None: no usable beam) and how far the estimate
        moved in it, in metres; whether the loop is now lost."""
        if self._lost:
            return True
        if not self._settled:
            self._updates += 1
            good = share is not None and share >= self.params.settle_min
            self._run = self._run + 1 if good else 0
            if self._run >= self.params.settle_after:
                self._settled = True
            elif self._updates >= self.params.settle_budget:
                self._lost = True
            return self._lost
        if moved > self.jump_limit:
            self._lost = True
            return True
        self._lost = self._tracking.record(share is not None and share >= self.params.track_min)
        return self._lost


class MapNavigator:
    """The navigation loop on MCL's estimate on a saved map (see the module docstring).

    Args:
        localizer: The filter, at the start pose, on a frozen map of the saved one; this loop is
            its only caller.
        world_map: The planner's view of the saved grid: its planning box, ``unknown_blocked``.
            Not checked here: a map without ``unknown_blocked`` lets the planner enter cells no
            scan reached; :meth:`build` makes the right one.
        navigator_params: The navigator's settings (its ``robot_radius`` is the footprint
            :meth:`go_to` keeps clear).
        follower: The follower's settings.
        params: The loop's settings; None uses the defaults.
    """

    def __init__(
        self,
        localizer: MclLocalizer,
        world_map: OccupancyMap,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        *,
        params: MapNavigatorParams | None = None,
    ) -> None:
        self.params = MapNavigatorParams() if params is None else params
        self._localizer = localizer
        self._map = world_map
        self._drive = GoalDrive(
            None,
            navigator_params,
            follower,
            np.array(localizer.pose),
            goal_radius=self.params.goal_radius,
        )
        self._check = LocalizationCheck(self.params, self._drive.window + self.params.jump_margin)
        self._first = True
        self._last: MclUpdate | None = None
        self._share: float | None = None

    @classmethod
    def build(
        cls,
        saved: SavedMap,
        sensor: RangeSensor,
        odometry: WheelOdometry,
        start: ArrayLike,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        *,
        rng: np.random.Generator,
        start_covariance: ArrayLike = START_COVARIANCE,
        settings: MclSettings = GRID_MAP_SETTINGS,
        params: MapNavigatorParams | None = None,
    ) -> "MapNavigator":
        """The loop on ``saved`` for a robot with ``sensor`` and ``odometry``, told it starts at
        ``start`` (the map's frame) within ``start_covariance``; ``rng`` is the filter's own.

        Raises:
            ValueError: A sensor with cones (the likelihood field casts single rays), or a start
                or covariance the filter refuses (see :class:`MclLocalizer`).
        """
        grid = saved.grid(sensor)
        frozen = FrozenGridMap.from_grid(
            grid, reach=field_reach(sensor.noise_std, settings.model_std)
        )
        localizer = MclLocalizer(
            frozen, odometry, start, start_covariance, rng=rng, settings=settings
        )
        return cls(
            localizer, planning_map(saved, sensor), navigator_params, follower, params=params
        )

    @property
    def localizer(self) -> MclLocalizer:
        """The filter (read it; :meth:`step` is its only writer)."""
        return self._localizer

    @property
    def pose(self) -> FloatArray:
        """``(3,)`` the estimate the loop steers from."""
        return self._localizer.pose

    @property
    def covariance(self) -> FloatArray:
        """``(3, 3)`` its covariance."""
        return self._localizer.covariance

    @property
    def settled(self) -> bool:
        """Whether the estimate has been trusted (see :class:`LocalizationCheck`)."""
        return self._check.settled

    @property
    def halted(self) -> bool:
        """Whether the robot is lost: the loop commands zero for good."""
        return self._drive.halted

    @property
    def reached(self) -> bool:
        """Whether the estimate has arrived within ``goal_radius`` of the goal (see
        :attr:`GoalDrive.reached`)."""
        return self._drive.reached

    @property
    def status(self) -> str:
        """``"lost"`` once halted, ``"settling"`` until settled, then the drive's."""
        if self._drive.halted:
            return LOST
        return self._drive.status if self._check.settled else SETTLING

    @property
    def last_update(self) -> MclUpdate | None:
        """The filter's last update, or None before the first step."""
        return self._last

    @property
    def last_share(self) -> float | None:
        """The last update's explained share, or None (before the first step, or no usable
        beam)."""
        return self._share

    @property
    def world_map(self) -> OccupancyMap:
        """The planner's view of the saved grid."""
        return self._map

    @property
    def navigator(self) -> Navigator:
        return self._drive.navigator

    def go_to(self, goal: ArrayLike) -> PlaceProblem | None:
        """Drive to ``goal`` ``(x, y)`` in the map's frame, unless the map refuses the place for
        the robot's footprint (the navigator's ``robot_radius``): then the goal is unchanged and
        the problem returned. A goal may be given while settling: the loop drives once settled."""
        clearance = self._drive.navigator.params.robot_radius
        return self._drive.go_to(goal, place_problem_on(self._map, goal, clearance))

    def perceive(self, wheel_travel: ArrayLike, readings: ArrayLike) -> bool:
        """The first half of :meth:`step`: remember, predict, update and the check (steps 1 and
        2 of the module docstring). Returns whether the loop may command: settled and not lost.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`MclLocalizer`).
        """
        if self._drive.halted:
            return False
        before = np.array(self._localizer.pose)
        self._drive.remember(before)  # the estimate the navigator was last given
        if not self._first:
            self._localizer.predict(wheel_travel)
        self._first = False
        self._last = self._localizer.update(readings)
        pose = self._localizer.pose
        self._share = explained_share(
            self._localizer.range_map, pose, readings, self.params.explained_distance
        )
        moved = math.hypot(*(pose[:2] - before[:2]))
        if self._check.observe(self._share, moved):
            self._drive.halt()
            return False
        return self._check.settled

    def command(self) -> Command:
        """The second half of :meth:`step`: the drive's command on this step's estimate (step 3);
        zero while settling, once lost, once arrived and when the planner finds no path."""
        if self._drive.halted or not self._check.settled:
            return STOP
        command = self._drive.command(self._localizer.pose, self._map)
        return STOP if self._drive.status == NO_PATH else command

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This control period's command from the encoders' ``(left, right)`` travel since the
        last step (ignored on the first step) and the lidar's scan: :meth:`perceive`, then
        :meth:`command` when it allows.

        Raises:
            ValueError: A bad encoder reading or scan (see :class:`MclLocalizer`).
        """
        return self.command() if self.perceive(wheel_travel, readings) else STOP


def planning_map(saved: SavedMap, sensor: RangeSensor) -> OccupancyMap:
    """What :meth:`MapNavigator.build`'s planner plans on: ``saved``'s grid for ``sensor`` in its
    planning box, with ``unknown_blocked``, on the planner's cells
    (:func:`~rl_navigation.planning.navigator.planning_resolution_for`)."""
    return OccupancyMap(
        saved.grid(sensor),
        box=saved.planning_box,
        unknown_blocked=True,
        planning_resolution=planning_resolution_for(saved.resolution),
    )


def place_refusal(
    saved: SavedMap,
    sensor: RangeSensor,
    start: ArrayLike,
    xy: ArrayLike,
    navigator_params: NavigatorParams,
    follower: FollowerParams,
    *,
    goal_radius: float = ARRIVAL_RADIUS,
) -> PlaceProblem | Literal["unreachable"] | None:
    """Why a :class:`MapNavigator` built on ``saved`` with these settings and told it starts at
    ``start`` ``(x, y, theta)`` would not go to ``xy``, or None: the problem :meth:`MapNavigator.go_to`
    would return, else :data:`UNREACHABLE` when its drive's first command from ``start`` finds no
    path (the same :class:`~rl_navigation.autonomy.driving.GoalDrive`, ladder and map). A place
    within ``goal_radius`` of the start is reached at once. For a place saved for a later session,
    checked before it is written."""
    world_map = planning_map(saved, sensor)
    pose = np.array(start, dtype=np.float64).reshape(3)
    drive = GoalDrive(None, navigator_params, follower, pose, goal_radius=goal_radius)
    problem = drive.go_to(xy, place_problem_on(world_map, xy, navigator_params.robot_radius))
    if problem is not None:
        return problem
    drive.command(pose, world_map)
    return UNREACHABLE if drive.status == NO_PATH else None
