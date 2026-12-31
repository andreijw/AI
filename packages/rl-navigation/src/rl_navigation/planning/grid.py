"""The robot's configuration space as a grid: which cells its centre may occupy.

A cell is *blocked* when the robot's centre there would come within the inflation ``I`` of an
obstacle; the planner uses ``I = robot_radius + resolution / 2 + margin``, where the half cell is
:func:`~rl_navigation.sim.layouts.path_exists`'s conservative allowance and the margin is the safety
the follower needs. Three sources give the same type:

- the true map, :func:`from_arena`: :func:`~rl_navigation.sim.geometry.occupancy_grid` inflated by
  ``I``, exact for the arena's circles, boxes and walls;
- a built map, :func:`from_occupied`: a boolean grid of occupied cells (an
  :class:`~rl_navigation.mapping.OccupancyGrid`'s ``occupied()``), dilated so that a cell is blocked
  when its centre lies within ``I`` of some occupied cell's *square* (not its centre, which would
  under-inflate along diagonals), and within ``I`` of the grid's edge (the walls);
- a built map finer than the planner's cells, :func:`from_subcells`: the same rule on cells of
  ``k x k`` of its cells, measured to its own cells' squares (:func:`subcell_gaps`), so a wall's
  face is placed to the finer cell; :func:`block_view` gives its log-odds and observed cells on
  the planner's cells.

The frame is ``occupancy_grid``'s: cell ``[i, j]`` spans ``x0 + [j, j + 1) resolution`` and
``y0 + [i, i + 1) resolution``, rows along y. Imports NumPy and ``rl_navigation.sim`` only.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.sim.geometry import GRID_TOLERANCE, Arena, FloatArray, occupancy_grid
from rl_navigation.sim.layouts import connected

Cell = tuple[int, int]


@dataclass(frozen=True, eq=False)
class PlanningGrid:
    """A grid of cells the robot's centre may not enter.

    Args:
        blocked: ``(rows, cols)`` booleans, True where the centre may not go; copied, read-only.
        resolution: Cell side in metres (> 0).
        origin: ``(x0, y0)``, the grid's lower-left corner in metres.
        occupied: ``(rows, cols)`` booleans, the obstacles themselves before inflation (every one
            blocked), or None when unknown; copied, read-only. It tells a cell blocked only by
            the inflation, which a robot inside the band may cross to leave it, from an obstacle.

    Raises:
        ValueError: A ``blocked`` that is not a non-empty 2D array, a resolution that is not
            positive and finite, an origin that is not two finite numbers, or an ``occupied`` of
            another shape or with a cell that is not blocked.
    """

    blocked: NDArray[np.bool_]
    resolution: float
    origin: tuple[float, float] = (0.0, 0.0)
    occupied: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        blocked = np.array(self.blocked, dtype=bool)
        if blocked.ndim != 2 or blocked.size == 0:
            raise ValueError(
                f"PlanningGrid blocked must be a non-empty 2D array, got shape {blocked.shape}."
            )
        if not (math.isfinite(self.resolution) and self.resolution > 0.0):
            raise ValueError(f"PlanningGrid resolution must be positive, got {self.resolution}.")
        if len(self.origin) != 2 or not all(math.isfinite(v) for v in self.origin):
            raise ValueError(f"PlanningGrid origin must be two finite numbers, got {self.origin}.")
        blocked.setflags(write=False)
        object.__setattr__(self, "blocked", blocked)
        if self.occupied is not None:
            occupied = np.array(self.occupied, dtype=bool)
            if occupied.shape != blocked.shape or (occupied & ~blocked).any():
                raise ValueError(
                    f"PlanningGrid occupied must be of shape {blocked.shape} with every occupied "
                    f"cell blocked, got shape {occupied.shape}."
                )
            occupied.setflags(write=False)
            object.__setattr__(self, "occupied", occupied)
        object.__setattr__(self, "resolution", float(self.resolution))
        object.__setattr__(self, "origin", (float(self.origin[0]), float(self.origin[1])))

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)``."""
        rows, cols = self.blocked.shape
        return rows, cols

    def cell_of(self, point: ArrayLike) -> Cell:
        """The ``(row, col)`` holding a point; the grid's far edges belong to its last cells.

        Raises:
            ValueError: The point is not finite or lies outside the grid.
        """
        xy = np.asarray(point, dtype=np.float64).reshape(-1)[:2]
        cells, inside = self.cells_of(xy[None])
        if not inside[0]:
            raise ValueError(
                f"PlanningGrid point ({xy[0]}, {xy[1]}) is outside the grid or not finite."
            )
        return int(cells[0, 0]), int(cells[0, 1])

    def cells_of(self, points: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        """:meth:`cell_of` for ``(K, 2)`` points at once, without raising.

        Returns:
            ``(cells, inside)``: ``(K, 2)`` the ``(row, col)`` of each point, clipped into the
            grid, and ``(K,)`` whether the point lies in the grid (False for NaN).
        """
        xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rows, cols = self.shape
        j = (xy[:, 0] - self.origin[0]) / self.resolution
        i = (xy[:, 1] - self.origin[1]) / self.resolution
        inside = (j >= 0.0) & (j <= cols) & (i >= 0.0) & (i <= rows)  # NaN fails every test
        cells = np.column_stack(
            [
                np.clip(np.nan_to_num(i), 0, rows - 1).astype(np.intp),
                np.clip(np.nan_to_num(j), 0, cols - 1).astype(np.intp),
            ]
        )
        return cells, inside

    def centres(self, cells: ArrayLike) -> FloatArray:
        """``(K, 2)`` the ``(x, y)`` centres of ``(K, 2)`` ``(row, col)`` cells."""
        index = np.asarray(cells, dtype=np.float64).reshape(-1, 2)
        centres: FloatArray = np.column_stack(
            [
                self.origin[0] + (index[:, 1] + 0.5) * self.resolution,
                self.origin[1] + (index[:, 0] + 0.5) * self.resolution,
            ]
        )
        return centres


def _checked_cell(grid: PlanningGrid, cell: ArrayLike, name: str) -> Cell:
    """``cell`` as a ``(row, col)`` of Python ints inside ``grid``.

    Raises:
        ValueError: Not two integers (a float such as 2.7, or a bool, is refused rather than
            truncated), or a cell outside the grid; ``name`` says which argument it was.
    """
    values = tuple(cell) if isinstance(cell, tuple | list | np.ndarray) else (cell,)
    if len(values) != 2 or not all(
        isinstance(v, int | np.integer) and not isinstance(v, bool | np.bool_) for v in values
    ):
        raise ValueError(f"{name} cell must be two integers (row, col), got {cell!r}.")
    i, j = int(values[0]), int(values[1])
    rows, cols = grid.shape
    if not (0 <= i < rows and 0 <= j < cols):
        raise ValueError(f"{name} cell ({i}, {j}) is outside the {rows} x {cols} grid.")
    return i, j


def _check_inflation(inflation: float) -> float:
    if not (math.isfinite(inflation) and inflation >= 0.0):
        raise ValueError(f"inflation must be finite and at least 0, got {inflation}.")
    return float(inflation)


def from_arena(arena: Arena, resolution: float, inflation: float) -> PlanningGrid:
    """The true map's configuration space: cells whose centre lies within ``inflation`` of an
    obstacle or a wall, at origin ``(0, 0)`` (:func:`~rl_navigation.sim.geometry.occupancy_grid`).

    Raises:
        ValueError: A negative or non-finite inflation.
    """
    inflate = _check_inflation(inflation)
    return PlanningGrid(
        occupancy_grid(arena, resolution, inflate=inflate),
        resolution,
        occupied=occupancy_grid(arena, resolution),
    )


def inflation_offsets(resolution: float, inflation: float) -> NDArray[np.intp]:
    """``(K, 2)`` the ``(di, dj)`` offsets whose cell centre lies within ``inflation`` of the
    square of the cell at ``(0, 0)``: ``resolution * hypot(max(|di| - 1/2, 0), max(|dj| - 1/2, 0))
    <= inflation`` (with :data:`~rl_navigation.sim.geometry.GRID_TOLERANCE`).

    Raises:
        ValueError: A negative or non-finite inflation, or a resolution that is not positive.
    """
    inflate = _check_inflation(inflation)
    if not (math.isfinite(resolution) and resolution > 0.0):
        raise ValueError(f"inflation_offsets needs a positive resolution, got {resolution}.")
    reach = int(math.ceil(inflate / resolution + 0.5))
    span = np.arange(-reach, reach + 1)
    di, dj = np.meshgrid(span, span, indexing="ij")
    gap = np.hypot(np.maximum(np.abs(di) - 0.5, 0.0), np.maximum(np.abs(dj) - 0.5, 0.0))
    inside = gap * resolution <= inflate + GRID_TOLERANCE
    offsets: NDArray[np.intp] = np.column_stack([di[inside], dj[inside]]).astype(np.intp)
    return offsets


def from_occupied(
    occupied: ArrayLike,
    resolution: float,
    inflation: float,
    origin: tuple[float, float] = (0.0, 0.0),
) -> PlanningGrid:
    """A built map's configuration space: ``occupied`` dilated by ``inflation``, plus the walls.

    A cell is blocked when its centre lies within ``inflation`` of an occupied cell's square
    (:func:`inflation_offsets`) or of the grid's edge, which stands for the arena's walls, as in
    :func:`~rl_navigation.sim.geometry.occupancy_grid`. Unknown cells are whatever ``occupied``
    says of them: an ``OccupancyGrid``'s ``occupied()`` leaves them free. The result's
    ``occupied`` is the mask itself.

    The walls lie at the grid's edges, ``rows * resolution`` and ``cols * resolution`` from the
    origin. ``occupancy_grid`` puts them at the arena's own size, which is the same only when the
    arena's sides are whole numbers of cells (a 5.02 m arena at 5 cm has 101 cells, whose far
    edge is at 5.05 m): build the grid from such an arena with :func:`from_arena`.

    Args:
        occupied: ``(rows, cols)`` booleans, True for an occupied cell.
        resolution: Cell side in metres.
        inflation: The inflation ``I`` in metres.
        origin: ``(x0, y0)``, the grid's lower-left corner.

    Raises:
        ValueError: A negative or non-finite inflation, or a bad grid (see :class:`PlanningGrid`).
    """
    mask = np.array(occupied, dtype=bool)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError(f"from_occupied needs a non-empty 2D mask, got shape {mask.shape}.")
    offsets = inflation_offsets(resolution, inflation)
    rows, cols = mask.shape
    reach = int(np.abs(offsets).max())
    padded = np.pad(mask, reach)
    blocked = np.zeros_like(mask)
    for di, dj in offsets:  # cell (i, j) is blocked by an occupied cell at (i + di, j + dj)
        blocked |= padded[reach + di : reach + di + rows, reach + dj : reach + dj + cols]
    walls = _walls(mask.shape, resolution, inflation)
    return PlanningGrid(blocked | walls, resolution, origin, occupied=mask)


def _walls(shape: tuple[int, ...], resolution: float, inflation: float) -> NDArray[np.bool_]:
    """The cells whose centre lies within ``inflation`` of the grid's edge (the arena's walls)."""
    rows, cols = shape
    i, j = np.arange(rows), np.arange(cols)
    to_edge_y = resolution * np.minimum(i + 0.5, rows - i - 0.5)
    to_edge_x = resolution * np.minimum(j + 0.5, cols - j - 0.5)
    walls: NDArray[np.bool_] = np.minimum.outer(to_edge_y, to_edge_x) <= inflation + GRID_TOLERANCE
    return walls


def _blocks(shape: tuple[int, ...], k: int, owner: str) -> tuple[int, int]:
    """``(rows, cols)`` of the ``k x k`` blocks a grid of ``shape`` splits into.

    Raises:
        ValueError: A ``k`` below 1, or a grid that is not whole blocks, named as ``owner``.
    """
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
        raise ValueError(f"{owner} needs a whole number of cells per block, at least 1; got {k!r}.")
    if len(shape) != 2 or shape[0] % k or shape[1] % k or 0 in shape:
        raise ValueError(
            f"{owner} needs a non-empty grid of whole {k} x {k} blocks, got shape {tuple(shape)}."
        )
    return shape[0] // k, shape[1] // k


def block_any(mask: ArrayLike, k: int) -> NDArray[np.bool_]:
    """``(rows / k, cols / k)``: whether any cell of each ``k x k`` block of ``mask`` is set.

    Raises:
        ValueError: A ``mask`` that is not whole blocks, or a ``k`` below 1.
    """
    cells = np.asarray(mask, dtype=bool)
    rows, cols = _blocks(cells.shape, k, "block_any")
    blocks: NDArray[np.bool_] = cells.reshape(rows, k, cols, k).any(axis=(1, 3))
    return blocks


def block_view(
    log_odds: ArrayLike, observed: ArrayLike, k: int
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """``(log_odds, observed)`` of a grid ``k`` times finer, as the planner's cells see it: a
    ``k x k`` block is observed when any of its cells is, and its log-odds are the largest of its
    observed cells' (occupied when any observed cell is, free only when every observed one is),
    0 where none is observed. Both are new read-only arrays.

    Raises:
        ValueError: A grid that is not whole blocks, or a ``k`` below 1.
    """
    logs = np.asarray(log_odds, dtype=np.float64)
    seen = np.asarray(observed, dtype=bool)
    rows, cols = _blocks(logs.shape, k, "block_view")
    any_seen = seen.reshape(rows, k, cols, k).any(axis=(1, 3))
    largest = np.where(seen, logs, -np.inf).reshape(rows, k, cols, k).max(axis=(1, 3))
    view = np.where(any_seen, largest, 0.0)
    view.setflags(write=False)
    any_seen.setflags(write=False)
    return view, any_seen


def subcell_reach(child: float, inflation: float) -> int:
    """How many cells of side ``child`` :func:`subcell_gaps` must search on each side for
    :func:`from_subcells` at ``inflation``."""
    return int(math.ceil((_check_inflation(inflation) + GRID_TOLERANCE) / child)) + 1


def subcell_gaps(obstacles: ArrayLike, k: int, reach: int) -> FloatArray:
    """``(rows / k, cols / k)``: the squared gap, in cells of ``obstacles``, from the centre of
    each ``k x k`` block to the nearest set cell's square at most ``reach`` cells away along each
    axis (``inf`` where there is none).

    The squared gap to a square is the sum of the two axes' squared gaps, so the minimum is
    taken along the rows, then along the columns: ``2 (2 reach + 1)`` vectorised passes, as
    :func:`~rl_navigation.mapping.fields.distance_field` does.

    Raises:
        ValueError: A grid that is not whole blocks, a ``k`` below 1 or a negative ``reach``.
    """
    cells = np.asarray(obstacles, dtype=bool)
    rows, cols = _blocks(cells.shape, k, "subcell_gaps")
    if reach < 0:
        raise ValueError(f"subcell_gaps needs a reach of at least 0, got {reach}.")
    # A block's centre is ``k / 2`` cells from its first: the cell ``half`` on (its corner when
    # k is even, its middle when odd), so a cell ``d`` from that one is ``max(d - u, u - d - 1,
    # 0)`` cells from the centre along that axis.
    half, u = k // 2, (k % 2) / 2.0
    offsets = np.arange(-reach, reach + 1)
    squared = np.maximum(np.maximum(offsets - u, u - offsets - 1.0), 0.0) ** 2
    padded = np.pad(cells, ((0, 0), (reach, reach)))
    across = np.full((rows * k, cols), np.inf)
    for d, gap2 in zip(offsets, squared, strict=True):
        first = reach + half + int(d)
        hit = padded[:, first : first + k * cols : k]
        np.minimum(across, np.where(hit, gap2, np.inf), out=across)
    padded_across = np.pad(across, ((reach, reach), (0, 0)), constant_values=np.inf)
    gaps = np.full((rows, cols), np.inf)
    for d, gap2 in zip(offsets, squared, strict=True):
        first = reach + half + int(d)
        np.minimum(gaps, padded_across[first : first + k * rows : k] + gap2, out=gaps)
    return gaps


def from_subcells(
    obstacles: ArrayLike,
    k: int,
    resolution: float,
    inflation: float,
    origin: tuple[float, float] = (0.0, 0.0),
    *,
    gaps: tuple[int, FloatArray] | None = None,
) -> PlanningGrid:
    """A built map's configuration space on cells ``k`` times its own: ``obstacles``, a grid of
    cells of side ``resolution / k``, planned on in cells of side ``resolution``.

    A planning cell is blocked when its centre lies within ``inflation`` of an obstacle cell's
    square, of the grid's edge (the arena's walls, as in :func:`from_occupied`), or when it holds
    an obstacle cell; the result's ``occupied`` is the cells that hold one (:func:`block_any`).
    The squares are the finer cells', so a wall's face is placed to ``resolution / k``, not to
    ``resolution``. ``k = 1`` blocks what :func:`from_occupied` blocks.

    Args:
        obstacles: ``(rows k, cols k)`` booleans, True for an obstacle cell.
        k: The finer cells per planning cell along each axis (>= 1).
        resolution: The planning cell's side in metres.
        inflation: The inflation ``I`` in metres.
        origin: ``(x0, y0)``, the grid's lower-left corner.
        gaps: ``(reach, subcell_gaps(obstacles, k, reach))``, to share one transform between
            inflations; its reach must be at least :func:`subcell_reach` for ``inflation`` (a
            shorter one would miss obstacles and under-inflate). None computes it.

    Raises:
        ValueError: A negative or non-finite inflation, a grid that is not whole blocks, ``gaps``
            of another shape or of too short a reach, or a bad grid (see :class:`PlanningGrid`).
    """
    cells = np.asarray(obstacles, dtype=bool)
    inflate = _check_inflation(inflation)
    rows, cols = _blocks(cells.shape, k, "from_subcells")
    child = resolution / k
    needed = subcell_reach(child, inflate)
    if gaps is None:
        squared = subcell_gaps(cells, k, needed)
    else:
        reach, squared = gaps
        if reach < needed:
            raise ValueError(
                f"from_subcells gaps at reach {reach} cannot inflate by {inflate} m: it needs a "
                f"reach of at least {needed}."
            )
        if squared.shape != (rows, cols):
            raise ValueError(
                f"from_subcells gaps must be of shape {(rows, cols)}, got {squared.shape}."
            )
    occupied = block_any(cells, k)
    near = child * np.sqrt(squared) <= inflate + GRID_TOLERANCE
    blocked = near | occupied | _walls((rows, cols), resolution, inflate)
    return PlanningGrid(blocked, resolution, origin, occupied=occupied)


def reachable(grid: PlanningGrid, start: Cell, goal: Cell) -> bool:
    """Whether A* can find a path from ``start`` to ``goal``, without searching.

    The start cell counts as free (the robot stands on it and may leave it). A diagonal move is
    allowed only between two free orthogonal neighbours, so it is two 4-connected moves and
    4-connected reachability is the planner's: :func:`~rl_navigation.sim.layouts.connected`'s
    vectorised flood fill, far cheaper than a search that expands every free cell to fail.

    Raises:
        ValueError: A cell that is not two integers or lies outside the grid.
    """
    start, goal = _checked_cell(grid, start, "start"), _checked_cell(grid, goal, "goal")
    free = ~grid.blocked
    free[start] = True
    return connected(free, start, goal)


def base_inflation(robot_radius: float, resolution: float) -> float:
    """The smallest inflation the planner uses, ``robot_radius + resolution / 2``: the radius and
    :func:`~rl_navigation.sim.layouts.path_exists`'s half-cell allowance, no margin."""
    return robot_radius + resolution / 2.0


def cell_distances(grid: PlanningGrid, point: FloatArray) -> NDArray[np.float64]:
    """``(rows, cols)`` distance from each cell centre to ``point``."""
    rows, cols = grid.shape
    x = grid.origin[0] + (np.arange(cols) + 0.5) * grid.resolution
    y = grid.origin[1] + (np.arange(rows) + 0.5) * grid.resolution
    distances: NDArray[np.float64] = np.hypot(x[None, :] - point[0], y[:, None] - point[1])
    return distances


def escape_bubble(grid: PlanningGrid, position: FloatArray, inflation: float) -> PlanningGrid:
    """``grid`` with the cells within ``inflation`` of ``position`` that hold no obstacle freed,
    so that a robot inside the inflation band may leave it. A grid that does not know its
    obstacles (``occupied`` None) is returned unchanged."""
    if grid.occupied is None:
        return grid
    bubble = (cell_distances(grid, position) <= inflation) & ~grid.occupied
    return PlanningGrid(grid.blocked & ~bubble, grid.resolution, grid.origin, grid.occupied)
