"""Frontier exploration: which frontier the robot drives to, and when it decides again.

A :class:`FrontierExplorer` sets a navigator's goal to a frontier
(:func:`~rl_navigation.planning.frontiers.find_frontiers`) once a step, before the navigator's
command, so that a new target is driven to on the step it is chosen. Each :meth:`~FrontierExplorer.step`:

1. **Cheap checks.** With a target, it runs only checks that cost no search: the target cell
   *closed* (no longer known free beside a never-observed cell); *arrived* (within
   ``arrival_radius``); the navigator's ``"no_path"`` steps in a row; the target's budget. An
   expired target (step 3, checked first), a closed one and every ``reselect_every``-th step
   call for an evaluation.
2. **Evaluation** (at most one a step): :func:`find_frontiers` with the blacklist excluded.
   A cluster *continues* the current target when it shares a cell with the target's cluster at
   the last evaluation or its target lies within ``match_radius = v_max * reselect_every * dt``
   (0.5 m: the farthest the robot, and so a frontier it pushes back, moves between evaluations).
   The best continuing cluster is kept unless another scores more than ``1 + hysteresis`` times
   as much; moving to a cluster that does not continue the current one is a *switch*. A new
   target cell is handed to the navigator (:meth:`~rl_navigation.planning.navigator.Navigator.retarget`).
3. **Blacklist.** The cells within ``blacklist_radius`` of a target are excluded for the episode
   when the target is still open ``settle_steps`` steps after arriving (a frontier that never
   closes), when its budget ``2 d / v_max + budget_slack`` (``d`` its distance when its cluster
   was chosen) runs out, or after ``"no_path"`` for a whole rescan turn,
   ``ceil(2 pi / (omega_max dt))`` steps. The budget and the ``"no_path"`` count belong to the
   cluster: a new target in the continuing cluster carries them on. The third cause is a *ghost*:
   a target against a surface reads reachable from afar, where rays grazing the surface leave its
   cells free, and drops out of the search up close, where they read occupied and the target falls
   in the inflation band; driving away, it reopens. An evaluation *vanishes* a target that is not
   expired when no frontier found continues it while its cell is still a frontier cell (a target
   explored away is no frontier cell any more). Vanishings count against the nearest place within
   ``match_radius`` of the target; the ``vanish_limit``-th at one place blacklists the disk around
   the target and its whole cluster as last chosen, as does every later one there (a remnant of
   the same ghost sliding along the surface).
4. **Stop.** No reachable frontier at ``stop_confirm`` evaluations in a row completes the
   exploration for good, unless the last resort (step 5) finds one in that same evaluation. An
   evaluation that cannot place the robot (a NaN pose, or one outside the map's window) runs no
   search and is not counted, and a diverged estimate is the lost check's to catch. One that finds
   nothing while the robot's cell lies in the inflation band and it has a target keeps the target
   and is not counted: the navigator's escape towards it moves the robot out first. Without a
   target, or with one just blacklisted, it counts (the target is dropped), since
   :func:`find_frontiers` already searched from the escape bubble.
5. **Last resort** (``last_resort_area``; None leaves it out). The robot's own map may close the
   only way on: on a 5 cm map it draws a wall a cell thick and the inflation adds half a cell, so
   a gap of 0.30 m is shut to a robot 0.2 m wide; SLAM's 2.5 cm map draws thinner walls, but the
   planner's 5 cm cells still shut some gaps. Before completing, once, and from then on for the
   episode:

   - The cells blacklisted for not closing after arrival (``settle_steps``) alone are free again:
     beams that find no echo clear nothing, so such a target may be an exit that could not close
     from there. The other causes' cells, and later bans of any cause, stay.
   - Where the search finds nothing, a second one at the robot's radius alone finds *tight*
     frontiers. A new one is driven to only when an unknown region beside it holds at least
     ``last_resort_area``, so that the robot does not squeeze through gaps to look at a corner;
     the one it is driving to is kept as that region shrinks.
   - Every target is given to the navigator with ``squeeze=True``, so that it may plan through
     those gaps where no wider way is left
     (:meth:`~rl_navigation.planning.navigator.Navigator.retarget`).
   - A tight target passed over because the first search found something has not vanished (step 3).

   ``stop_confirm`` empty evaluations then complete the exploration. On the whole drive to such a
   gap, not only between its walls, the robot's edge may pass an obstacle by about a centimetre
   (simulated, continuous actions): turn it off for a robot whose tracking error is not known to
   be smaller, and on an exact map, which has no such half cell to give.

Statuses: ``"starting"`` until the first mapped scan, ``"exploring"``, then ``"complete"``,
``"timeout"`` (after ``max_steps``) or ``"lost"`` (:meth:`~FrontierExplorer.halt`), each for good.

Imports NumPy and ``rl_navigation.sim`` and ``rl_navigation.planning`` only: no SLAM.
"""

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.planning.follower import FollowerParams
from rl_navigation.planning.frontiers import (
    Frontier,
    FrontierMap,
    FrontierParams,
    find_frontiers,
    is_frontier_cell,
    map_masks,
    opens_onto,
)
from rl_navigation.planning.grid import base_inflation, cell_distances
from rl_navigation.planning.navigator import NO_PATH
from rl_navigation.sim.geometry import GRID_TOLERANCE, FloatArray

STARTING, EXPLORING, COMPLETE, LOST, TIMEOUT = (
    "starting",
    "exploring",
    "complete",
    "lost",
    "timeout",
)
_FINAL = (COMPLETE, LOST, TIMEOUT)


def rescan_steps(follower: FollowerParams) -> int:
    """How many control steps a full turn takes at the follower's top turn rate: how long the
    explorer waits on a target with no path while it turns and scans before it bans the target, and
    how long a go-to leg on a growing map may find no path (``rl_hardware.runtime.explore``)."""
    return math.ceil(2.0 * math.pi / (follower.omega_max * follower.dt))


@dataclass(frozen=True)
class ExplorerParams:
    """The explorer's settings (starting values, to be tuned).

    Args:
        frontier: How frontiers are found and scored; its ``robot_radius`` is the navigator's.
        reselect_every: Steps between evaluations while a target stands (>= 1); 10 is a second
            at 10 Hz, the navigator's ``replan_every``.
        arrival_radius: How near the target counts as arrived, in metres (>= 0); 0.2 m is the
            environment's goal radius.
        settle_steps: Steps after arriving for the target to close before it is blacklisted
            (>= 1).
        hysteresis: How much better, as a fraction, another cluster must score than the
            continuing one to be switched to (>= 0).
        blacklist_radius: The radius of the cells blacklisted around a target, in metres (>= 0);
            0.3 m exceeds the follower's 0.15 m lookahead plus the navigator's 0.15 m goal
            tolerance.
        budget_slack: Seconds added to a target's ``2 d / v_max`` budget (>= 0).
        stop_confirm: Empty evaluations in a row that complete the exploration (>= 1).
        max_steps: Steps after which the exploration times out (>= 1); 3000 is 300 s at 10 Hz.
        vanish_limit: Vanishings at one place that blacklist it (>= 1); 2 tolerates one
            reopening (see the module docstring, step 3).
        last_resort_area: The unknown region, in square metres, that a gap passable only at the
            robot's radius must open onto to be tried before completing (>= 0), or None to
            complete without the last resort (see the module docstring, step 5). A compromise: the
            arenas left unexplored had 9.7 m2 or more behind the gap, but regions of 1.5 to 2.1 m2
            are mostly the inside of an obstacle and only sometimes worth the trip
            (CHANGELOG.md, 2026-12-13). Narrow pockets the map's thick walls close stay unseen
            under it: 0.75 and 1.0 m2 gained one layout in 100 on SLAM, and 0.5 m2 and below
            gained 4 to 7 but collided (CHANGELOG.md, 2026-12-25).

    Raises:
        ValueError: A value out of range.
    """

    frontier: FrontierParams = field(default_factory=FrontierParams)
    reselect_every: int = 10
    arrival_radius: float = 0.2
    settle_steps: int = 5
    hysteresis: float = 0.25
    blacklist_radius: float = 0.3
    budget_slack: float = 10.0
    stop_confirm: int = 3
    max_steps: int = 3000
    vanish_limit: int = 2
    last_resort_area: float | None = 1.5

    def __post_init__(self) -> None:
        for name in ("reselect_every", "settle_steps", "stop_confirm", "max_steps", "vanish_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
                raise ValueError(f"ExplorerParams {name} must be an integer >= 1, got {value!r}.")
        for name in ("arrival_radius", "hysteresis", "blacklist_radius", "budget_slack"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"ExplorerParams {name} must be at least 0, got {value}.")
        area = self.last_resort_area
        if area is not None and not (math.isfinite(area) and area >= 0.0):
            raise ValueError(
                f"ExplorerParams last_resort_area must be at least 0 or None, got {area}."
            )


class Steerable(Protocol):
    """What the explorer needs of a navigator (:class:`~rl_navigation.planning.navigator.Navigator`
    is one): its status after its last command, and a new goal, to which it may ``squeeze``."""

    @property
    def status(self) -> str: ...

    def retarget(self, goal: ArrayLike | None, *, squeeze: bool = False) -> None: ...


class FrontierExplorer:
    """Chooses the frontier a navigator drives to (see the module docstring).

    Args:
        params: The explorer's settings.
        follower: The robot's ``v_max``, ``omega_max`` and ``dt``, from which ``match_radius``
            and the rescan turn's steps follow.
    """

    def __init__(self, params: ExplorerParams, follower: FollowerParams) -> None:
        self.params = params
        self._match_radius = follower.v_max * params.reselect_every * follower.dt
        self._no_path_steps = rescan_steps(follower)
        self._v_max, self._dt = follower.v_max, follower.dt
        self._status = STARTING
        self._steps = 0
        self._target: Frontier | None = None
        self._cluster: NDArray[np.bool_] | None = None  # the target's cluster, as a mask
        self._tight = False  # the target was found at the robot's radius only
        self._last_resort = False
        self._blacklist: NDArray[np.bool_] | None = None
        self._lasting: NDArray[np.bool_] | None = None  # the blacklist but for the settle rule's
        self._chosen_at = 0
        self._budget = 0
        self._since = 0
        self._no_path = 0
        self._arrived: int | None = None
        self._expired = False
        self._empty = 0
        self._evaluations = 0
        self._switches = 0
        self._blacklisted = 0
        self._places: list[tuple[FloatArray, int]] = []  # (point, vanishings) per place

    @property
    def status(self) -> str:
        return self._status

    @property
    def target(self) -> FloatArray | None:
        """``(2,)`` the target's cell centre, or None."""
        return None if self._target is None else self._target.point.copy()

    @property
    def match_radius(self) -> float:
        """How near a cluster's target must lie to the current one to continue it, in metres:
        ``v_max * reselect_every * dt``."""
        return self._match_radius

    @property
    def no_path_steps(self) -> int:
        """Steps of ``"no_path"`` in a row that blacklist a target: a rescan turn,
        ``ceil(2 pi / (omega_max dt))``."""
        return self._no_path_steps

    @property
    def evaluations(self) -> int:
        """The evaluations run (searches for frontiers)."""
        return self._evaluations

    @property
    def switches(self) -> int:
        """Moves to a cluster that does not continue the current target's."""
        return self._switches

    @property
    def blacklisted(self) -> int:
        """The targets blacklisted so far."""
        return self._blacklisted

    @property
    def blacklist(self) -> NDArray[np.bool_] | None:
        """``(rows, cols)`` a read-only view of the window's blacklisted cells, or None before the
        first."""
        if self._blacklist is None:
            return None
        view = self._blacklist.view()
        view.flags.writeable = False
        return view

    @property
    def last_resort(self) -> bool:
        """Whether the last resort has begun (see the module docstring, step 5)."""
        return self._last_resort

    @property
    def steps(self) -> int:
        return self._steps

    def _budget_steps(self, distance: float) -> int:
        """The steps a target ``distance`` metres away is given: ``2 d / v_max + budget_slack``
        seconds."""
        seconds = 2.0 * distance / self._v_max + self.params.budget_slack
        return math.ceil(seconds / self._dt - GRID_TOLERANCE)

    def halt(self, navigator: Steerable) -> None:
        """Stop for good as ``"lost"`` (the robot no longer knows where it is)."""
        if self._status not in _FINAL:
            self._stop(LOST, navigator)

    def step(
        self, world_map: FrontierMap, pose: ArrayLike, navigator: Steerable, *, ready: bool = True
    ) -> bool:
        """Decide this step's target on ``world_map`` (refreshed) from ``pose`` and retarget
        ``navigator`` when it changes; ``ready`` is False until a scan has been mapped. Returns
        whether to drive (there is a target), else command zero."""
        if self._status in _FINAL:
            return False
        self._steps += 1
        if self._steps > self.params.max_steps:
            self._stop(TIMEOUT, navigator)
            return False
        if not ready:
            return False
        self._status = EXPLORING
        state = np.asarray(pose, dtype=np.float64).reshape(-1)
        if self._due(world_map, state, navigator):
            self._evaluate(world_map, state, navigator)
        return self._target is not None

    def _due(self, world_map: FrontierMap, pose: FloatArray, navigator: Steerable) -> bool:
        """The cheap checks of a step with a target: whether to evaluate now."""
        target = self._target
        if target is None:
            return True
        self._since += 1
        self._no_path = self._no_path + 1 if navigator.status == NO_PATH else 0
        if self._arrived is not None:
            self._arrived += 1
        elif math.hypot(*(pose[:2] - target.point)) <= self.params.arrival_radius:
            self._arrived = 0
        unreached = (
            self._no_path >= self._no_path_steps or self._steps - self._chosen_at >= self._budget
        )
        unsettled = self._arrived is not None and self._arrived >= self.params.settle_steps
        if unreached or unsettled:
            # Checked first: a target that keeps closing and reopening still runs out.
            self._ban(world_map, target.point, lasting=unreached)
            # The counts start again, for the next target even in this cluster.
            self._expired = True
            self._no_path, self._chosen_at, self._arrived = 0, self._steps, None
            return True
        if not is_frontier_cell(*world_map.window_state(), target.target):
            return True
        return self._since >= self.params.reselect_every

    def _ban(
        self,
        world_map: FrontierMap,
        point: FloatArray,
        cluster: NDArray[np.bool_] | None = None,
        *,
        lasting: bool = True,
    ) -> None:
        """Blacklist the disk around ``point`` and ``cluster``; the last resort forgives a ban
        that is not ``lasting``."""
        grid = world_map.grid(
            base_inflation(self.params.frontier.robot_radius, world_map.resolution)
        )
        near = cell_distances(grid, point) <= self.params.blacklist_radius + GRID_TOLERANCE
        if cluster is not None:
            near |= cluster
        self._blacklisted += 1
        self._blacklist = near if self._blacklist is None else self._blacklist | near
        if lasting:
            self._lasting = near if self._lasting is None else self._lasting | near

    def _evaluate(self, world_map: FrontierMap, pose: FloatArray, navigator: Steerable) -> None:
        frontier = self.params.frontier
        cspace = world_map.grid(base_inflation(frontier.robot_radius, world_map.resolution))
        cells, inside = cspace.cells_of(pose[None, :2])
        if not inside[0]:
            return  # nowhere on the map: keep the target, count nothing
        self._evaluations += 1
        self._since = 0
        found, tight = self._search(world_map, pose)
        if not found:
            escaping = self._target is not None and not self._expired  # a blacklisted one is not
            if self._tight:  # searched for from the robot's radius: that band, or none
                cspace = world_map.grid(frontier.robot_radius)
            if escaping and cspace.blocked[int(cells[0, 0]), int(cells[0, 1])]:
                return  # in the band: keep the target the navigator escapes towards, then decide
        if tight or not (found and self._tight):  # else the tight target was not searched for
            self._count_vanishing(world_map, found)
        if not found:
            self._empty += 1
            if self._target is not None:
                self._target = self._cluster = None
                navigator.retarget(None)
            if self._empty < self.params.stop_confirm:
                return
            if not self._last_resort and self.params.last_resort_area is not None:
                self._last_resort = True
                self._blacklist = self._lasting
                found, tight = self._search(world_map, pose)
            if not found:
                self._stop(COMPLETE, navigator)
                return
        self._empty = 0
        self._choose(found, navigator, cspace.shape)
        self._tight = tight

    def _search(self, world_map: FrontierMap, pose: FloatArray) -> tuple[list[Frontier], bool]:
        """The frontiers to choose from, and whether they are tight (see the module docstring,
        step 5)."""
        params, area = self.params.frontier, self.params.last_resort_area
        found = find_frontiers(world_map, pose, params, excluded=self._blacklist)
        if found or not self._last_resort or area is None:
            return found, False
        gaps = find_frontiers(
            world_map, pose, params, excluded=self._blacklist, inflation=params.robot_radius
        )
        _, unknown = map_masks(*world_map.window_state())
        min_cells = math.ceil(area / world_map.resolution**2 - GRID_TOLERANCE)
        current = self._target if self._tight else None
        tight = [
            f
            for f in gaps
            if (current is not None and self._continues(f, current))
            or opens_onto(unknown, f.cells, min_cells)
        ]
        return tight, bool(tight)

    def _count_vanishing(self, world_map: FrontierMap, found: list[Frontier]) -> None:
        """Count a vanishing of the current target (see the module docstring, step 3), and ban its
        place at the ``vanish_limit``-th."""
        target = self._target
        if target is None or self._expired or any(self._continues(f, target) for f in found):
            return
        if not is_frontier_cell(*world_map.window_state(), target.target):
            return  # explored away, not a ghost
        near = [
            (math.hypot(*(point - target.point)), k) for k, (point, _) in enumerate(self._places)
        ]
        distance, k = min(near, default=(math.inf, -1))
        if distance > self._match_radius + GRID_TOLERANCE:
            self._places.append((target.point, 0))
            k = len(self._places) - 1
        point, count = self._places[k]
        count += 1
        self._places[k] = (point, count)
        if count >= self.params.vanish_limit:  # and again at every later vanishing there
            self._ban(world_map, target.point, self._cluster)

    def _choose(self, found: list[Frontier], navigator: Steerable, shape: tuple[int, int]) -> None:
        current, choice = self._target, found[0]
        continued = False
        if current is not None:
            continuing = next((f for f in found if self._continues(f, current)), None)
            if continuing is not None and choice.score <= (1.0 + self.params.hysteresis) * (
                continuing.score
            ):
                choice, continued = continuing, True
            else:  # the best does not continue, or it would be the first continuing one
                self._switches += 1
        if current is None or choice.target != current.target:
            navigator.retarget(choice.point, squeeze=self._last_resort)
            self._arrived = None
        if not continued or self._expired:  # its own budget and "no_path" count
            self._expired = False
            self._chosen_at = self._steps
            self._budget = self._budget_steps(choice.distance)
            self._no_path = 0
        self._target = choice
        self._cluster = np.zeros(shape, dtype=bool)
        self._cluster[choice.cells[:, 0], choice.cells[:, 1]] = True

    def _continues(self, frontier: Frontier, current: Frontier) -> bool:
        if math.hypot(*(frontier.point - current.point)) <= self._match_radius + GRID_TOLERANCE:
            return True
        cluster = self._cluster
        return cluster is not None and bool(
            cluster[frontier.cells[:, 0], frontier.cells[:, 1]].any()
        )

    def _stop(self, status: str, navigator: Steerable) -> None:
        self._status = status
        self._target = self._cluster = None
        navigator.retarget(None)
