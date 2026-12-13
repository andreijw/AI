"""Frontiers: where the seen free space meets the unknown, and which of them the robot can reach.

:func:`find_frontiers` reads a map's window
(:meth:`~rl_navigation.planning.navigator.OccupancyMap.window_state` and its grids) and returns the
frontiers the robot can drive to, best first:

1. **Masks** (:func:`map_masks`): a cell is *known free* when observed with log-odds below 0 and
   *unknown* when never observed. An observed cell at exactly 0 (its evidence cancelled) is
   neither: never a frontier, never traversable.
2. **View gaps** (:func:`view_gap_pockets`). The 360-beam lidar's beams lie more than a 5 cm cell
   apart beyond 2.86 m, so single cells between beams stay unknown up to its 4 m range. Unknown
   pockets smaller than the robot's footprint (:meth:`FrontierParams.min_unknown_cells`, 13 cells
   for a 0.1 m robot at 5 cm) are taken as seen: they make no frontier and may be crossed. Found
   by a search from each unknown cell beside known free space that stops once it has seen that
   many cells, so it costs at most that many cells per border cell.
3. **Frontier cells** (:func:`frontier_mask`): known free with an edge neighbour in the unknown
   left after step 2. The window's edge is a wall, as for the planner, and makes none.
4. **Clusters** (:func:`frontier_clusters`): 8-connected, by a search over the frontier cells only.
   A cluster whose extent (:func:`cluster_extent`) is shorter than the robot's diameter is an
   opening the robot cannot pass, and is dropped.
5. **Reachability.** The planner's grid at its smallest inflation
   (:func:`~rl_navigation.planning.grid.base_inflation`, the radius and half a cell) is the robot's
   configuration space. A gap whose sides are mapped passes only when some cell centre in it lies
   more than ``r + res/2`` from both sides: at 5 cm, 7 free cells (0.35 m) for a 0.1 m robot; 6
   (0.30 m) do not pass, on this grid as on the navigator's. A
   cell may be crossed when it is free there and known free (or a view gap): unlike the planner,
   which treats unknown cells as free, a frontier counts only when the space up to it has been
   seen. When the robot's own cell lies in the inflation band, the cells near it that hold no
   obstacle are freed, by the navigator's own rule
   (:func:`~rl_navigation.planning.grid.escape_bubble`). One flood
   (:func:`~rl_navigation.sim.layouts.flood_distances`) gives every cell's ring distance.
6. **Target, gain and score.** A cluster's target is its reached cell nearest the cluster's
   centroid (ties to the first in row order). Its distance is the target's ring distance times the
   resolution, a 4-connected route up to sqrt(2) longer than a straight one; its gain is the
   unknown area within ``gain_radius`` of the target's cell; its score is
   ``gain * exp(-distance_weight * distance)`` (González-Baños and Latombe's utility). Frontiers
   are ordered by score, then distance, then the target's place in row order.

Imports NumPy, ``rl_navigation.sim`` and ``rl_navigation.planning.grid`` only.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.planning.grid import (
    Cell,
    PlanningGrid,
    base_inflation,
    escape_bubble,
    inflation_offsets,
)
from rl_navigation.sim.geometry import GRID_TOLERANCE, FloatArray
from rl_navigation.sim.layouts import flood_distances, grow

BoolGrid = NDArray[np.bool_]

_EDGE = ((-1, 0), (1, 0), (0, -1), (0, 1))
_AROUND = tuple((di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))


@dataclass(frozen=True)
class FrontierParams:
    """How frontiers are found and scored.

    Args:
        robot_radius: The robot's radius in metres (> 0): the inflation, the smallest pocket that
            is not a view gap and the shortest opening worth a visit follow from it.
        gain_radius: How far around a target the unknown area counts, in metres (> 0).
        distance_weight: ``lambda`` of the score ``gain * exp(-lambda * distance)``, per metre
            (>= 0, finite); 0 ignores the distance, a large value picks the nearest frontier.

    Raises:
        ValueError: A value out of range.
    """

    robot_radius: float = 0.1
    gain_radius: float = 1.0
    distance_weight: float = 0.5

    def __post_init__(self) -> None:
        for name in ("robot_radius", "gain_radius"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"FrontierParams {name} must be positive, got {value}.")
        if not (math.isfinite(self.distance_weight) and self.distance_weight >= 0.0):
            raise ValueError(
                f"FrontierParams distance_weight must be finite and at least 0, got "
                f"{self.distance_weight}."
            )

    @property
    def min_extent(self) -> float:
        """The shortest cluster worth a visit: the robot's diameter, in metres."""
        return 2.0 * self.robot_radius

    def min_unknown_cells(self, resolution: float) -> int:
        """The smallest unknown pocket that is not a view gap: the cells of the robot's footprint,
        ``ceil(pi r^2 / resolution^2)``."""
        return math.ceil(math.pi * self.robot_radius**2 / resolution**2 - GRID_TOLERANCE)


class Frontier(NamedTuple):
    """One reachable frontier cluster.

    Attributes:
        cells: ``(K, 2)`` its ``(row, col)`` cells, the first in row order first.
        target: The ``(row, col)`` to drive to.
        point: ``(2,)`` the target cell's centre in metres.
        distance: The ring distance to the target in metres.
        gain: The unknown area within ``gain_radius`` of the target, in square metres.
        extent: The diagonal of the cluster's box of cells, in metres.
        score: ``gain * exp(-distance_weight * distance)``.
    """

    cells: NDArray[np.intp]
    target: Cell
    point: FloatArray
    distance: float
    gain: float
    extent: float
    score: float


class FrontierMap(Protocol):
    """What :func:`find_frontiers` reads (:class:`~rl_navigation.planning.navigator.OccupancyMap`
    is one): the window's log-odds and observed cells, and its grids by inflation."""

    @property
    def resolution(self) -> float: ...

    def window_state(self) -> tuple[FloatArray, BoolGrid]: ...

    def grid(self, inflation: float) -> PlanningGrid: ...


def map_masks(log_odds: ArrayLike, observed: ArrayLike) -> tuple[BoolGrid, BoolGrid]:
    """``(known_free, unknown)``: observed cells with log-odds below 0, and cells never observed."""
    logs = np.asarray(log_odds, dtype=np.float64)
    seen = np.asarray(observed, dtype=bool)
    return (logs < 0.0) & seen, ~seen


def frontier_mask(known_free: BoolGrid, unknown: BoolGrid) -> BoolGrid:
    """Known free cells with an edge neighbour that is unknown; the grid's edge is no neighbour.
    The two masks are disjoint, as :func:`map_masks` makes them."""
    mask: BoolGrid = grow(unknown, known_free)
    return mask


def is_frontier_cell(log_odds: ArrayLike, observed: ArrayLike, cell: Cell) -> bool:
    """Whether one cell is a frontier cell by :func:`map_masks` and :func:`frontier_mask`'s rule,
    before view gaps are filtered: a check of a few cells, for a target between evaluations."""
    logs = np.asarray(log_odds)
    seen = np.asarray(observed, dtype=bool)
    i, j = cell
    if not (seen[i, j] and logs[i, j] < 0.0):
        return False
    rows, cols = seen.shape
    return any(
        not seen[i + di, j + dj] for di, dj in _EDGE if 0 <= i + di < rows and 0 <= j + dj < cols
    )


def view_gap_pockets(unknown: BoolGrid, known_free: BoolGrid, max_cells: int) -> BoolGrid:
    """The unknown cells of the 4-connected unknown pockets beside known free space that hold
    fewer than ``max_cells`` cells (see the module docstring, step 2)."""
    open_cells = unknown.tolist()
    settled = np.zeros_like(unknown)
    pockets = np.zeros_like(unknown)
    for i, j in zip(*np.nonzero(grow(known_free, unknown) & unknown), strict=True):
        if settled[i, j]:
            continue
        seen = _region(open_cells, (int(i), int(j)), max_cells)
        index = tuple(np.array(list(seen)).T)
        settled[index] = True
        pockets[index] = len(seen) < max_cells
    return pockets


def _region(open_cells: list[list[bool]], start: Cell, max_cells: int) -> set[Cell]:
    """The cells of ``start``'s 4-connected region of ``open_cells``, the search stopping once it
    has seen ``max_cells`` (it may hold a few more)."""
    rows, cols = len(open_cells), len(open_cells[0])
    seen = {start}
    queue = deque(seen)
    while queue and len(seen) < max_cells:
        a, b = queue.popleft()
        for da, db in _EDGE:
            k, m = a + da, b + db
            if 0 <= k < rows and 0 <= m < cols and open_cells[k][m] and (k, m) not in seen:
                seen.add((k, m))
                queue.append((k, m))
    return seen


def opens_onto(unknown: BoolGrid, cluster: NDArray[np.intp], min_cells: int) -> bool:
    """Whether a 4-connected region of ``unknown`` beside ``cluster`` (``(K, 2)`` cells) holds at
    least ``min_cells`` cells: how much there is to see behind a frontier, where its ``gain``
    counts only what lies within ``gain_radius``. The search stops at ``min_cells``."""
    open_cells = unknown.tolist()
    rows, cols = unknown.shape
    searched: set[Cell] = set()
    for i, j in cluster.tolist():
        for di, dj in _EDGE:
            cell = (i + di, j + dj)
            if not (0 <= cell[0] < rows and 0 <= cell[1] < cols and open_cells[cell[0]][cell[1]]):
                continue
            if cell in searched:
                continue
            region = _region(open_cells, cell, min_cells)
            if len(region) >= min_cells:
                return True
            searched |= region
    return False


def frontier_clusters(mask: BoolGrid) -> list[NDArray[np.intp]]:
    """The 8-connected components of ``mask``, each ``(K, 2)`` cells with its first cell in row
    order first, in the order of those first cells."""
    rows, cols = mask.shape
    remaining = mask.tolist()
    clusters = []
    for i, j in zip(*np.nonzero(mask), strict=True):
        if not remaining[i][j]:
            continue
        remaining[i][j] = False
        cells = [(int(i), int(j))]
        queue = deque(cells)
        while queue:
            a, b = queue.popleft()
            for da, db in _AROUND:
                k, m = a + da, b + db
                if 0 <= k < rows and 0 <= m < cols and remaining[k][m]:
                    remaining[k][m] = False
                    cells.append((k, m))
                    queue.append((k, m))
        clusters.append(np.array(cells, dtype=np.intp))
    return clusters


def cluster_extent(cells: NDArray[np.intp], resolution: float) -> float:
    """The diagonal of the box of whole cells holding ``cells``, in metres."""
    rows, cols = cells.max(axis=0) - cells.min(axis=0) + 1
    return resolution * math.hypot(rows, cols)


def find_frontiers(
    world_map: FrontierMap,
    position: ArrayLike,
    params: FrontierParams,
    *,
    excluded: BoolGrid | None = None,
    inflation: float | None = None,
) -> list[Frontier]:
    """The frontiers the robot at ``position`` can reach, best first (see the module docstring).

    Args:
        world_map: The map; read now, so refresh it first.
        position: ``(x, y)`` (or a pose) of the robot, in the map's frame.
        params: How frontiers are found and scored.
        excluded: ``(rows, cols)`` cells of the window that may not be a target (a blacklist), or
            None.
        inflation: The configuration space's inflation in metres, or None for the planner's
            smallest (step 5). The robot's radius alone lets it through gaps the half cell closes,
            for a navigator that may follow it there
            (:meth:`~rl_navigation.planning.navigator.Navigator.retarget`'s ``squeeze``).

    Returns:
        The frontiers; empty when the robot lies outside the window (or its position is NaN) or
        none is reachable.

    Raises:
        ValueError: An ``excluded`` mask that is not of the window's shape.
    """
    resolution = world_map.resolution
    known_free, unknown = map_masks(*world_map.window_state())
    if excluded is not None and np.shape(excluded) != known_free.shape:
        raise ValueError(
            f"find_frontiers excluded must be of the window's shape {known_free.shape}, got "
            f"{np.shape(excluded)}."
        )
    pockets = view_gap_pockets(unknown, known_free, params.min_unknown_cells(resolution))
    unexplored = unknown & ~pockets
    mask = frontier_mask(known_free, unexplored)
    if not mask.any():
        return []
    if inflation is None:
        inflation = base_inflation(params.robot_radius, resolution)
    cspace = world_map.grid(inflation)
    xy = np.asarray(position, dtype=np.float64).reshape(-1)[:2]
    cells, inside = cspace.cells_of(xy[None])
    if not inside[0]:
        return []
    start = (int(cells[0, 0]), int(cells[0, 1]))
    if cspace.blocked[start]:
        cspace = escape_bubble(cspace, xy, inflation)
    distances = flood_distances(~cspace.blocked & (known_free | pockets), start)
    eligible = distances >= 0
    if excluded is not None:
        eligible &= ~np.asarray(excluded, dtype=bool)
    offsets = inflation_offsets(resolution, params.gain_radius)
    frontiers = []
    for cluster in frontier_clusters(mask):
        extent = cluster_extent(cluster, resolution)
        reached = cluster[eligible[cluster[:, 0], cluster[:, 1]]]
        if extent < params.min_extent - GRID_TOLERANCE or len(reached) == 0:
            continue
        reached = reached[np.lexsort((reached[:, 1], reached[:, 0]))]
        gaps = np.hypot(*(reached - cluster.mean(axis=0)).T)
        best = reached[int(np.argmin(gaps))]
        target = (int(best[0]), int(best[1]))
        distance = float(distances[target]) * resolution
        gain = _unknown_area(unexplored, target, offsets, resolution)
        frontiers.append(
            Frontier(
                cells=cluster,
                target=target,
                point=cspace.centres([target])[0],
                distance=distance,
                gain=gain,
                extent=extent,
                score=gain * math.exp(-params.distance_weight * distance),
            )
        )
    cols = mask.shape[1]
    frontiers.sort(key=lambda f: (-f.score, f.distance, f.target[0] * cols + f.target[1]))
    return frontiers


def _unknown_area(
    unknown: BoolGrid, target: Cell, offsets: NDArray[np.intp], resolution: float
) -> float:
    """The area of the ``unknown`` cells at ``offsets`` from ``target`` inside the grid."""
    rows, cols = unknown.shape
    i, j = target[0] + offsets[:, 0], target[1] + offsets[:, 1]
    inside = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
    return float(unknown[i[inside], j[inside]].sum()) * resolution**2
