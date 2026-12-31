"""The robot-side navigation loop: plan on a map, follow the plan, replan when it goes stale.

A :class:`Navigator` turns a pose and a map into one :class:`~rl_navigation.planning.follower.Command`
per control step. The map is a :class:`PlanningMap`: :class:`TrueMap` (the arena itself, an oracle),
:class:`OnlineMap` (a log-odds grid built from the robot's own scans) or :class:`OccupancyMap` (a
view, optionally cropped to the arena, of a grid another object writes, such as a SLAM front
end's). A plan is:

1. **Margin ladder.** The map inflated by ``robot_radius + resolution / 2 + m`` for ``m`` in
   ``(margin, margin / 2, 0)`` (:func:`~rl_navigation.planning.grid.base_inflation` plus ``m``),
   the first that holds a path; the last is where
   :func:`~rl_navigation.sim.layouts.generate_layout`'s guarantee of a path holds.
2. **Escape bubble.** When the robot's own cell is blocked, the cells within the inflation of its
   position that are blocked only by inflation (not in ``PlanningGrid.occupied``) are freed for
   this search (:func:`~rl_navigation.planning.grid.escape_bubble`), so a robot inside the band
   can leave it; a cell holding an obstacle never is.
3. **Substitute goal.** When the goal's cell is blocked, the nearest free cell whose centre lies
   within ``goal_tolerance`` (0.15 m, inside the environment's 0.2 m goal radius) is the target.
4. :func:`~rl_navigation.planning.grid.reachable` first (a flood fill, a few milliseconds), then
   :func:`~rl_navigation.planning.astar.astar` only where it passes, then
   :func:`~rl_navigation.planning.smoothing.shortcut`, then a new
   :class:`~rl_navigation.planning.follower.PurePursuit`.

**Squeezing.** A goal given with ``retarget(goal, squeeze=True)`` adds a last level to the ladder,
the robot's radius alone: without the half cell it passes gaps that the map draws a cell too narrow,
and anywhere on such a plan, the open floor before the gap included, the centre may come closer to
an obstacle than ``robot_radius + resolution / 2``. The wider levels are tried first. A plan at the
robot's radius begins a squeeze (:attr:`Navigator.squeezing`), which lasts until the robot's cell is
free at every level again; meanwhile a level at which it is not is left out. Between the walls its
escape bubble, larger than the robot, would free the cells beside the jambs and the plan would cut
their corners: 14 of 400 stress runs hit a wall that way (2026-12-13).

Replanning happens every ``replan_every`` steps, earlier when the map's ``version`` changed and
the rest of the path crosses a blocked cell, and on the next step after
:meth:`Navigator.invalidate`. When no level holds a path the status is ``"no_path"`` and the
robot turns on the spot to rescan: in one direction, chosen when ``"no_path"`` begins (towards
the goal's bearing then) and held, whole turns at a time, until a path is found, since turning
towards the goal's bearing at every step only dithers about it (its sign flips as the heading
passes it). The search is retried only when the map's version changes
or ``replan_every`` steps have passed. A retry looks at the smallest inflation first and stops there if it holds no
path, so a failing retry costs one grid and one flood fill: an online map changes at almost every
scan while the robot turns, and retrying the whole ladder each time cost up to 20 ms a step over
a replan period on the tuning layouts (2026-11-13).

Imports NumPy, ``rl_navigation.sim``, ``rl_navigation.mapping`` (the online map's grid) and the
rest of ``rl_navigation.planning`` only.
"""

import math
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.mapping.grid import OccupancyGrid, grid_window
from rl_navigation.planning.astar import astar
from rl_navigation.planning.follower import Command, FollowerParams, PurePursuit
from rl_navigation.planning.grid import (
    Cell,
    PlanningGrid,
    base_inflation,
    block_view,
    cell_distances,
    escape_bubble,
    from_arena,
    from_occupied,
    from_subcells,
    reachable,
    subcell_gaps,
    subcell_reach,
)
from rl_navigation.planning.smoothing import polyline_free, shortcut
from rl_navigation.sim.geometry import GRID_TOLERANCE, Arena, FloatArray
from rl_navigation.sim.kinematics import wrap_angle

FOLLOWING, NO_PATH = "following", "no_path"

#: The online map's farthest reading that marks a hit, in metres (:class:`OnlineMap`).
DEFAULT_MAP_RANGE = 1.0

#: The cell side, in metres, that the planner's margins and the explorer's frontier sizes were
#: tuned on: ``E-oracle``'s map is drawn at it, whatever SLAM's grid is, and a built map whose
#: cells divide it is planned on it (:func:`planning_resolution_for`).
PLANNING_RESOLUTION = 0.05


def planning_resolution_for(resolution: float) -> float:
    """The planner's cell side for a grid of ``resolution``: :data:`PLANNING_RESOLUTION` when it
    is a whole number of the grid's cells (within
    :data:`~rl_navigation.sim.geometry.GRID_TOLERANCE`), the grid's own otherwise.

    The fallback is silent on purpose: the margins and frontier sizes are tuned at 5 cm only, so
    a grid whose cells do not nest in 5 cm (4 cm, or 10 cm) is planned on its own cells, as
    every grid was before the planner had cells of its own."""
    k = round(PLANNING_RESOLUTION / resolution)
    if k >= 1 and abs(k * resolution - PLANNING_RESOLUTION) <= GRID_TOLERANCE:
        return PLANNING_RESOLUTION
    return float(resolution)


class PlanningMap(Protocol):
    """What the navigator plans on: a grid at any inflation, and a version that changes whenever
    the obstacles do."""

    @property
    def resolution(self) -> float: ...

    @property
    def version(self) -> int: ...

    def grid(self, inflation: float) -> PlanningGrid: ...


class TrueMap:
    """The arena as an oracle map: its exact inflated grid at origin ``(0, 0)``; the version never
    changes. Grids are kept per inflation.

    Args:
        arena: The arena.
        resolution: Cell side in metres.
    """

    def __init__(self, arena: Arena, resolution: float) -> None:
        self._arena = arena
        self._resolution = float(resolution)
        self._grids: dict[float, PlanningGrid] = {}

    @property
    def resolution(self) -> float:
        return self._resolution

    @property
    def version(self) -> int:
        return 0

    def grid(self, inflation: float) -> PlanningGrid:
        if inflation not in self._grids:
            self._grids[inflation] = from_arena(self._arena, self._resolution, inflation)
        return self._grids[inflation]


class OccupancyMap:
    """A map over a log-odds grid that another object writes, such as a SLAM front end: the
    grid's occupied cells (``l > 0``; unknown cells free) inflated by
    :func:`~rl_navigation.planning.grid.from_occupied`, within an optional window.

    The view reads the grid only in :meth:`refresh`, which bumps the version when the set of
    occupied cells in the window changed; the grids are kept per inflation until then.

    **The window.** ``from_occupied`` treats a grid's edges as the arena's walls. A grid larger
    than the arena (a SLAM grid grown by a margin, so that a drifting pose stays inside it) would
    leave the walls unknown, and so free, until scanned, and a path could leave the arena. ``box``
    crops the grid to the arena's own box, whose edges are then its walls, as for the
    :class:`OnlineMap` of an arena-sized grid.

    **Unknown cells.** Free by default, as exploring needs (a frontier lies next to them). With
    ``unknown_blocked`` the blocked cells are ``occupied | ~observed``: a frozen map's planner
    must not drive where no scan has been (a localize loop's, whose map will not grow).

    **Planning cells coarser than the grid's.** With ``planning_resolution`` ``k`` times the
    grid's (``k > 1``), the planner works on cells of ``k x k`` grid cells, the sizes its margins
    and frontier rules were tuned at, while the walls keep the grid's finer faces:
    :attr:`resolution` is the planning cell's; :meth:`window_state` is the
    :func:`~rl_navigation.planning.grid.block_view` of the window, read again at each
    :meth:`refresh`; :meth:`grid` is
    :func:`~rl_navigation.planning.grid.from_subcells` of the window's obstacle cells (the
    grid's, ``occupied | ~observed`` with ``unknown_blocked``), so a planning cell is blocked from
    the grid cells' squares, and its ``occupied`` cells are those holding an obstacle cell. The
    version moves when any grid cell's obstacle changes. With ``k = 1`` (None, or the grid's own
    resolution) everything is as described above, the grids by ``from_occupied``.

    Args:
        occupancy: The log-odds grid; this view never writes it.
        box: ``(x_min, y_min, x_max, y_max)`` in metres, whole cells of the grid and inside it, or
            None for the whole grid; whole planning cells too.
        unknown_blocked: Whether the cells no scan updated are obstacles too.
        planning_resolution: The planning cell's side in metres, a whole number ``k >= 1`` of
            the grid's cells (within :data:`~rl_navigation.sim.geometry.GRID_TOLERANCE`), or
            None for the grid's own.

    Raises:
        ValueError: A box that is empty, outside the grid or not on its cell lines, a planning
            resolution that is not a whole number of the grid's cells, or a window that is not
            whole planning cells.
    """

    def __init__(
        self,
        occupancy: OccupancyGrid,
        box: tuple[float, float, float, float] | None = None,
        *,
        unknown_blocked: bool = False,
        planning_resolution: float | None = None,
    ) -> None:
        self._occupancy = occupancy
        self._unknown_blocked = unknown_blocked
        self._window = grid_window(
            occupancy.shape, occupancy.origin, occupancy.resolution, box, owner="OccupancyMap box"
        )
        row0, col0, rows, cols = self._window
        self._k, self._resolution = _planning_cells(occupancy.resolution, planning_resolution)
        if rows % self._k or cols % self._k:
            raise ValueError(
                f"OccupancyMap box {box} must be whole planning cells of "
                f"{self._resolution:g} m: its {rows} x {cols} grid cells are not whole "
                f"{self._k} x {self._k} blocks."
            )
        x0, y0 = occupancy.origin
        res = occupancy.resolution
        self._origin = (x0 + col0 * res, y0 + row0 * res)
        if box is None:
            self._box = (x0, y0, x0 + cols * res, y0 + rows * res)
        else:  # as given: rebuilt from its cells, an edge can be a rounding error off
            self._box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        self._occupied = self._cropped()
        self._version = 0
        self._grids: dict[float, PlanningGrid] = {}
        self._view: tuple[FloatArray, NDArray[np.bool_]] | None = None
        self._gaps: tuple[int, FloatArray] | None = None  # (reach, subcell_gaps) of this version

    @property
    def occupancy(self) -> OccupancyGrid:
        """The log-odds grid."""
        return self._occupancy

    @property
    def origin(self) -> tuple[float, float]:
        """``(x0, y0)``, the window's lower-left corner in metres."""
        return self._origin

    @property
    def box(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)``, the window in metres: the box given, or the whole
        grid."""
        return self._box

    @property
    def resolution(self) -> float:
        """The planner's cell side in metres: the grid's, or ``planning_resolution``."""
        return self._resolution

    @property
    def version(self) -> int:
        return self._version

    def _cropped(self) -> NDArray[np.bool_]:
        rows, cols = self._slices()
        occupied: NDArray[np.bool_] = self._occupancy.occupied()[rows, cols]
        if self._unknown_blocked:
            occupied = occupied | ~self._occupancy.observed[rows, cols]
        return occupied

    def window_state(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        """``(log_odds, observed)`` as the planner and the frontiers read them: each
        ``(rows, cols)`` of the planner's cells (:attr:`resolution`) in the window. With the
        grid's own cells, :meth:`grid_window_state` (live read-only views); with coarser ones,
        their :func:`~rl_navigation.planning.grid.block_view`, read-only and read again at each
        :meth:`refresh`. Read them after :meth:`refresh`, so that they agree with the grids of
        this version."""
        if self._k == 1:
            return self.grid_window_state()
        if self._view is None:
            self._view = block_view(*self.grid_window_state(), self._k)
        return self._view

    def grid_window_state(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        """``(log_odds, observed)``: the grid's own log-odds and observed cells in the window,
        each ``(rows, cols)`` of the grid's cells: the map itself, as a scorer or a display reads
        it. They are live read-only views of the grid: they change on its next update, so copy
        them to keep a snapshot."""
        rows, cols = self._slices()
        return self._occupancy.log_odds[rows, cols], self._occupancy.observed[rows, cols]

    def _slices(self) -> tuple[slice, slice]:
        row0, col0, rows, cols = self._window
        return slice(row0, row0 + rows), slice(col0, col0 + cols)

    def refresh(self) -> bool:
        """Read the grid again; whether the occupied cells in the window changed (and so the
        version)."""
        self._view = None
        occupied = self._cropped()
        if np.array_equal(occupied, self._occupied):
            return False
        self._occupied = occupied
        self._version += 1
        self._grids = {}
        self._gaps = None
        return True

    def grid(self, inflation: float) -> PlanningGrid:
        if inflation not in self._grids:
            if self._k == 1:
                self._grids[inflation] = from_occupied(
                    self._occupied, self.resolution, inflation, self._origin
                )
            else:
                self._grids[inflation] = from_subcells(
                    self._occupied,
                    self._k,
                    self.resolution,
                    inflation,
                    self._origin,
                    gaps=self._subcell_gaps(inflation),
                )
        return self._grids[inflation]

    def _subcell_gaps(self, inflation: float) -> tuple[int, FloatArray]:
        """This version's ``(reach, subcell_gaps)``, computed once for every inflation up to the
        largest asked (the ladder asks for its largest first)."""
        reach = subcell_reach(self.resolution / self._k, inflation)
        if self._gaps is None or self._gaps[0] < reach:
            self._gaps = (reach, subcell_gaps(self._occupied, self._k, reach))
        return self._gaps


def _planning_cells(grid_resolution: float, planning_resolution: float | None) -> tuple[int, float]:
    """``(k, resolution)``: the grid cells per planning cell along each axis, and the planning
    cell's side (the grid's own for None).

    Raises:
        ValueError: A planning resolution that is not a whole number ``k >= 1`` of grid cells.
    """
    if planning_resolution is None:
        return 1, grid_resolution
    k = round(planning_resolution / grid_resolution) if math.isfinite(planning_resolution) else 0
    if k < 1 or abs(k * grid_resolution - planning_resolution) > GRID_TOLERANCE:
        raise ValueError(
            f"OccupancyMap planning_resolution {planning_resolution} must be a whole number, at "
            f"least 1, of the grid's {grid_resolution:g} m cells."
        )
    return k, float(planning_resolution)


class OnlineMap(OccupancyMap):
    """A map built from the robot's own scans: an :class:`OccupancyMap` of the whole grid that
    :meth:`update` writes.

    Only readings up to ``map_range`` mark hits (the grid's ``hit_range``): a sonar's 15-degree cone
    puts a far or oblique hit's whole arc at the nearest range, marking free space as occupied. A
    reading beyond ``map_range`` still clears its cone's rays up to it, which is what removes those
    false walls; before that fix such readings were dropped and nothing cleared them. It also clears
    the cell ``map_range`` falls in once its rays leave that cell a cell before the reading, so a
    false wall at the map's edge cannot stall the robot (:meth:`OccupancyGrid.update
    <rl_navigation.mapping.OccupancyGrid.update>`). The 1.0 m default against 1.5 m with the
    clearing, and what the clearing changed, are in CHANGELOG.md (2026-11-22). The version goes up
    when the set of occupied cells changes. It plans on its grid's own cells: it takes no
    ``planning_resolution``.

    Args:
        occupancy: The log-odds grid to build; this map updates it.
        map_range: Farthest reading that marks a hit, in metres (> 0); farther ones only clear.

    Raises:
        ValueError: A ``map_range`` that is not positive.
    """

    def __init__(self, occupancy: OccupancyGrid, map_range: float = DEFAULT_MAP_RANGE) -> None:
        if not (math.isfinite(map_range) and map_range > 0.0):
            raise ValueError(f"OnlineMap map_range must be positive, got {map_range}.")
        super().__init__(occupancy)
        self._map_range = float(map_range)

    @property
    def map_range(self) -> float:
        """The farthest reading that marks a hit, in metres; farther ones only clear."""
        return self._map_range

    def update(self, pose: ArrayLike, readings: ArrayLike) -> None:
        """Add one scan taken at ``pose``; readings beyond ``map_range`` clear but mark no hit."""
        self._occupancy.update(pose, readings, hit_range=self._map_range)
        self.refresh()


@dataclass(frozen=True)
class NavigatorParams:
    """The navigator's settings.

    Args:
        robot_radius: The robot's radius in metres (> 0).
        margin: Safety margin beyond the radius and half a cell, in metres (>= 0): at least the
            follower's worst cross-track error plus ``resolution (1 / sqrt(2) - 1 / 2)``, 0.0104 m
            at 5 cm. The default, 0.05 m, covers continuous actions (worst cross-track 0.033 to
            0.037 m on layouts 10000 to 10199, 2026-11-13); discrete actions need 0.06 m (0.041
            to 0.047 m).
        replan_every: Steps between plans, and between retries after ``"no_path"`` (>= 1).
        goal_tolerance: Farthest a substitute goal's centre may lie from the goal, in metres.

    Raises:
        ValueError: A value out of range.
    """

    robot_radius: float = 0.1
    margin: float = 0.05
    replan_every: int = 10
    goal_tolerance: float = 0.15

    def __post_init__(self) -> None:
        if not (math.isfinite(self.robot_radius) and self.robot_radius > 0.0):
            raise ValueError(
                f"NavigatorParams robot_radius must be positive, got {self.robot_radius}."
            )
        if not (math.isfinite(self.margin) and self.margin >= 0.0):
            raise ValueError(f"NavigatorParams margin must be at least 0, got {self.margin}.")
        if (
            isinstance(self.replan_every, bool)
            or not isinstance(self.replan_every, int)
            or self.replan_every < 1
        ):
            raise ValueError(
                f"NavigatorParams replan_every must be an integer >= 1, got {self.replan_every!r}."
            )
        if not (math.isfinite(self.goal_tolerance) and self.goal_tolerance >= 0.0):
            raise ValueError(
                f"NavigatorParams goal_tolerance must be at least 0, got {self.goal_tolerance}."
            )

    def inflations(self, resolution: float) -> tuple[float, float, float]:
        """The margin ladder's inflations, largest first."""
        base = base_inflation(self.robot_radius, resolution)
        return base + self.margin, base + self.margin / 2.0, base


@dataclass(frozen=True)
class PlannerSettings:
    """One action kind's tuned settings: the navigator's ``margin`` in metres and the follower's
    ``turn_in_place`` bearing in radians."""

    margin: float
    turn_in_place: float


#: The settings tuned on layouts 10000 to 10199 (2026-11-13, TESTING.md ``PLAN-1b``) and judged in
#: the planning comparison (``PLAN-2``), by action kind: continuous actions take the
#: ``NavigatorParams`` and ``FollowerParams`` defaults (0.05 m, 25 degrees), discrete ones 0.06 m
#: and 45 degrees through :func:`~rl_navigation.planning.follower.safe_discrete_action`.
TUNED_SETTINGS = {
    "continuous": PlannerSettings(0.05, math.radians(25.0)),
    "discrete": PlannerSettings(0.06, math.radians(45.0)),
}


def tuned_params(
    v_max: float,
    omega_max: float,
    dt: float,
    *,
    kind: Literal["continuous", "discrete"] = "continuous",
    robot_radius: float = NavigatorParams.robot_radius,
) -> tuple[NavigatorParams, FollowerParams]:
    """The navigator's and the follower's settings for a robot of ``v_max`` (m/s), ``omega_max``
    (rad/s), control period ``dt`` (s) and ``robot_radius`` (m), with the :data:`TUNED_SETTINGS` of
    the action ``kind`` (``"continuous"`` or ``"discrete"``): the one place they are put together.

    Raises:
        KeyError: An unknown ``kind``.
        ValueError: A value the settings refuse.
    """
    settings = TUNED_SETTINGS[kind]
    return (
        NavigatorParams(robot_radius=robot_radius, margin=settings.margin),
        FollowerParams(v_max, omega_max, dt, turn_in_place=settings.turn_in_place),
    )


class Navigator:
    """Plans to a goal on a :class:`PlanningMap` and follows the plan (see the module docstring).

    Args:
        goal: ``(2,)`` the goal position, or None for none yet (:meth:`retarget` sets one).
        params: The navigator's settings.
        follower: The follower's settings (the robot's ``v_max``, ``omega_max`` and ``dt``).
    """

    def __init__(
        self, goal: ArrayLike | None, params: NavigatorParams, follower: FollowerParams
    ) -> None:
        self.goal = _goal(goal)
        self.params = params
        self.follower_params = follower
        self._follower: PurePursuit | None = None
        self._since = 0
        self._status = NO_PATH
        self._planned_version: int | None = None
        self._inflation: float | None = None
        self.searches = 0  # A* searches run
        self.plans = 0  # plan attempts, failed ones included
        self.reduced_margin_plans = 0  # plans found below the full margin (the ladder stepped down)
        self._spin_direction = 0.0
        self._squeeze = False  # the goal allows it
        self._squeezing = False

    @property
    def status(self) -> str:
        """``"following"`` a plan, or ``"no_path"``."""
        return self._status

    @property
    def inflation(self) -> float | None:
        """The ladder's inflation the current plan was made at, or None without one."""
        return self._inflation

    @property
    def squeezing(self) -> bool:
        """Whether the last command was given in a squeeze: on a plan at the robot's radius alone,
        or still in the widest level's inflation band since one (see the module docstring)."""
        return self._squeezing

    @property
    def path(self) -> FloatArray | None:
        """The current plan's polyline, or None."""
        return None if self._follower is None else self._follower.path

    def invalidate(self) -> None:
        """Plan again on the next :meth:`command`, as if the replan period were up: for a pose
        estimate that jumped, so that the next plan starts where the robot now is. Nothing else
        changes: the plan after that is kept for a replan period as any other."""
        self._since = self.params.replan_every

    def retarget(self, goal: ArrayLike | None, *, squeeze: bool = False) -> None:
        """Drive to ``goal`` (``(2,)``) from the next :meth:`command`, or stop with None: the plan,
        the status and the spin direction are dropped, so the next command plans to the new goal
        at once and a "no_path" turn chooses its direction afresh. The counters are kept.
        ``squeeze`` allows plans to this goal at the robot's radius alone where no wider level
        holds one (see the module docstring)."""
        self.goal = _goal(goal)
        self._squeeze = squeeze
        self._follower, self._inflation, self._status = None, None, NO_PATH
        self._planned_version = None
        self._since = 0
        self._spin_direction = 0.0

    def prepare(self, world_map: PlanningMap) -> tuple[PlanningGrid, ...]:
        """Build the map's grid at every level of the ladder now, before the first step, so that
        a fixed map's set-up (about 20 ms a level for the true map at 5 cm) is not paid inside a
        control step. Returns the grids, largest inflation first."""
        return tuple(world_map.grid(i) for i in self.params.inflations(world_map.resolution))

    def safety_grid(self, world_map: PlanningMap) -> PlanningGrid:
        """The map at ``NavigatorParams.inflations``' smallest, for a discrete action's safety
        check; a squeeze does not lower it, so do not squeeze with discrete actions."""
        return world_map.grid(self.params.inflations(world_map.resolution)[-1])

    def command(self, pose: ArrayLike, world_map: PlanningMap) -> Command:
        """This step's command from the robot's pose ``(x, y, theta)``; zero without a goal."""
        goal = self.goal
        if goal is None:
            return Command(0.0, 0.0)
        state = np.asarray(pose, dtype=np.float64).reshape(3)
        if self._squeezing:
            widest = max(self.params.inflations(world_map.resolution))
            self._squeezing = _in_band(world_map.grid(widest), state)
        if self._needs_plan(state, world_map):
            self._plan(state, goal, world_map)
        self._squeezing |= self._inflation == self.params.robot_radius
        self._since += 1
        if self._follower is None:
            return self._rescan(state, goal)
        return self._follower.command(state)

    def _rescan(self, pose: FloatArray, goal: FloatArray) -> Command:
        """A turn on the spot in one direction, held until a path is found (see the module
        docstring)."""
        if self._spin_direction == 0.0:
            bearing = float(wrap_angle(math.atan2(*(goal - pose[:2])[::-1]) - pose[2]))
            self._spin_direction = 1.0 if bearing >= 0.0 else -1.0
        return Command(0.0, self._spin_direction * self.follower_params.omega_max)

    def _needs_plan(self, pose: FloatArray, world_map: PlanningMap) -> bool:
        changed = world_map.version != self._planned_version
        due = self._since >= self.params.replan_every
        if self._planned_version is None or due:
            return True
        if self._follower is None:  # after "no_path", retry on a new map only
            return changed
        if not changed or self._inflation is None:
            return False
        grid = world_map.grid(self._inflation)
        rest = self._follower.remaining()
        start = grid.cell_of(rest[0])
        if grid.blocked[start]:
            if len(rest) == 1:
                return True  # the path's last point, in the band: nothing left to follow
            # The robot's own place may lie in the band: check the first segment from where it
            # leaves the inflation around the robot.
            step = rest[1] - rest[0]
            length = float(np.hypot(*step))
            rest[0] = (
                rest[0] + step * min(self._inflation / length, 1.0) if length > 0.0 else rest[1]
            )
        return not polyline_free(grid, rest)

    def _plan(self, pose: FloatArray, goal: FloatArray, world_map: PlanningMap) -> None:
        retry = self._status == NO_PATH and self._planned_version is not None
        self._since = 0
        self._planned_version = world_map.version
        self.plans += 1
        ladder: tuple[float, ...] = self.params.inflations(world_map.resolution)
        widest = max(ladder)
        if self._squeezing:  # no wider level through its escape bubble
            ladder = tuple(i for i in ladder if not _in_band(world_map.grid(i), pose))
        if self._squeeze or not ladder:
            ladder += (self.params.robot_radius,)
        found: dict[float, FloatArray | None] = {}
        if retry:
            found[ladder[-1]] = self._search(pose, goal, world_map.grid(ladder[-1]), ladder[-1])
            if found[ladder[-1]] is None:
                return  # still no path: one grid and one flood fill, not the whole ladder
        for inflation in ladder:
            if inflation in found:
                points = found[inflation]
            else:
                points = self._search(pose, goal, world_map.grid(inflation), inflation)
            if points is not None:
                self._follower = PurePursuit(points, self.follower_params)
                self._inflation = inflation
                self._status = FOLLOWING
                self._spin_direction = 0.0
                self.reduced_margin_plans += inflation != widest
                return
        self._follower, self._inflation, self._status = None, None, NO_PATH

    def _search(
        self, pose: FloatArray, goal: FloatArray, grid: PlanningGrid, inflation: float
    ) -> FloatArray | None:
        """The smoothed path's points on one level of the ladder, or None."""
        try:
            start = grid.cell_of(pose[:2])
            goal_cell = grid.cell_of(goal)
        except ValueError:
            return None
        if grid.blocked[start]:
            grid = escape_bubble(grid, pose[:2], inflation)
        goal_point = goal
        if grid.blocked[goal_cell]:
            substitute = _substitute(grid, goal, self.params.goal_tolerance)
            if substitute is None:
                return None
            goal_cell = substitute
            goal_point = grid.centres([substitute])[0]
        if not reachable(grid, start, goal_cell):
            return None
        self.searches += 1
        path = astar(grid, start, goal_cell)
        if path is None:  # pragma: no cover - reachable and A* agree (tested)
            return None
        points = np.vstack([pose[:2], grid.centres(path.cells[1:-1]), goal_point])
        if len(points) == 2 and np.array_equal(points[0], points[1]):
            return None
        return shortcut(grid, points)


def _in_band(grid: PlanningGrid, pose: FloatArray) -> bool:
    """Whether the robot's cell is blocked, so that a plan needs the escape bubble."""
    cells, inside = grid.cells_of(pose[None, :2])
    return bool(inside[0] and grid.blocked[int(cells[0, 0]), int(cells[0, 1])])


def _goal(goal: ArrayLike | None) -> FloatArray | None:
    return None if goal is None else np.array(goal, dtype=np.float64).reshape(2)


def _substitute(grid: PlanningGrid, goal: FloatArray, tolerance: float) -> Cell | None:
    """The free cell nearest to ``goal`` whose centre lies within ``tolerance`` of it, or None."""
    distances = np.where(grid.blocked, np.inf, cell_distances(grid, goal))
    index = int(np.argmin(distances))
    if not distances.flat[index] <= tolerance:
        return None
    i, j = divmod(index, grid.shape[1])
    return i, j
