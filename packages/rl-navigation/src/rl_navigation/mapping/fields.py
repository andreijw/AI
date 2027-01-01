"""The distance field of an occupancy grid: how far each cell is from the nearest occupied one.

This is the map behind Thrun's likelihood field (*Probabilistic Robotics*, 2005, section 6.4) and
the scan matcher (:mod:`rl_navigation.slam.scan_matching`). A cell's value is the distance from its
centre to the centre of the nearest occupied cell, clamped at ``max_distance``: centre to centre,
because a reading marks the cell its end point falls in, so the cell centre is all the map knows
of where the surface lies (up to half a cell off, the same way along a whole surface). The
planner's inflation (:mod:`rl_navigation.planning.grid`) asks a different question, the distance
to an occupied cell's square, and keeps its own code.

:class:`DistanceField` samples the field between cell centres by bilinear interpolation, with its
gradient, so a point's distance is continuous and a Gauss-Newton step can follow it. The frame is
the grid's: cell ``[i, j]`` has its centre at ``origin + ((j + 0.5) res, (i + 0.5) res)``.
:meth:`DistanceField.updated` follows a changing mask by recomputing only the cells near a change,
bit for bit the same field.

Imports NumPy and ``rl_navigation.sim`` only, so it runs on the robot.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from rl_navigation.sim.geometry import FloatArray

# DistanceField.updated rebuilds the whole field above this many changed cells. SLAM-5's front end
# (the 2.5 cm matching grid, 280 x 280 cells, reach 8; seeds 1 to 3, 1,792 updates of the field,
# 2027-01-01) changed a median of 9 cells, p90 18, p99 56 and at most 201, and the patch was the
# faster at every count measured (0.6 to 0.7 ms against 1.5 to 1.6 at the median, 1.2 against
# 1.5 above 100 cells), so the bound sits above them all: more is a map that changed wholesale, and the count
# is the cheap check before the tiles are counted.
PATCH_MAX_FLIPS = 256
# ... or when its tiles would cover more than this share of the grid: on that grid, random
# changes cost the patch 0.63 to 0.70 of a rebuild at a share of 0.23 and 0.99 to 1.19 at 0.41 (two
# runs under different load), so the limit sits below the break-even (SLAM-5's median share is
# 0.085, its changes lying along the walls it sees).
PATCH_MAX_SHARE = 0.3


def distance_field(occupied: ArrayLike, resolution: float, max_distance: float) -> FloatArray:
    """``(rows, cols)`` distance from each cell's centre to the nearest occupied cell's centre,
    clamped at ``max_distance``.

    Separable, as Euclidean distance transforms are (Felzenszwalb and Huttenlocher, 2012), but
    over a window: first, along each row, the squared column offset ``dj^2`` to the nearest occupied
    cell within ``R = ceil(max_distance / resolution)`` cells; then, down each column, the least
    ``di^2 + dj^2`` over row offsets within ``R``. The window holds every cell nearer than
    ``max_distance``, so the result is exact; ``4 R + 2`` vectorised passes.

    Args:
        occupied: ``(rows, cols)`` booleans.
        resolution: Cell side in metres (> 0).
        max_distance: The clamp in metres (> 0); a cell with no occupied cell nearer reads it.

    Raises:
        ValueError: A mask that is not 2-D, or a resolution or clamp that is not positive.
    """
    mask = np.asarray(occupied, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"distance_field needs a 2-D occupied mask, got shape {mask.shape}.")
    if not (math.isfinite(resolution) and resolution > 0.0):
        raise ValueError(f"distance_field needs a positive resolution, got {resolution}.")
    if not (math.isfinite(max_distance) and max_distance > 0.0):
        raise ValueError(f"distance_field needs a positive max_distance, got {max_distance}.")
    reach = _reach(resolution, max_distance)
    return _windowed_field(
        np.pad(mask, ((0, 0), (reach, reach))), reach, 0, resolution, max_distance
    )


def _reach(resolution: float, max_distance: float) -> int:
    """How many cells, along each axis, a cell's value reads: ``ceil(max_distance / resolution)``."""
    return math.ceil(max_distance / resolution)


def _windowed_field(
    window: NDArray[np.bool_], reach: int, rows_beyond: int, resolution: float, max_distance: float
) -> FloatArray:
    """:func:`distance_field`'s passes over the last two axes of ``window``: the field of the
    cells ``window[..., rows_beyond : h - rows_beyond, reach : w - reach]``.

    ``window`` holds the occupied mask around those cells: ``reach`` columns on each side, and
    ``rows_beyond`` rows (``0`` or ``reach``) above and below. A column beyond the grid holds
    False, and the rows of the reach that ``window`` does not hold are beyond it, so the column
    pass reads ``inf`` there: the padding :func:`distance_field` gives a whole grid.
    """
    h, w = window.shape[-2:]
    rows, cols = h - 2 * rows_beyond, w - 2 * reach
    columns = np.full((*window.shape[:-1], cols), np.inf)  # dj^2 to the nearest in the row
    for dj in range(-reach, reach + 1):
        hit = window[..., reach + dj : reach + dj + cols]
        np.minimum(columns, np.where(hit, float(dj * dj), np.inf), out=columns)
    padding = [(0, 0)] * (columns.ndim - 2) + [(reach - rows_beyond,) * 2, (0, 0)]
    down = np.pad(columns, padding, constant_values=np.inf) if rows_beyond < reach else columns
    squared = np.full((*window.shape[:-2], rows, cols), np.inf)  # di^2 + dj^2, in cells
    for di in range(-reach, reach + 1):
        np.minimum(squared, di * di + down[..., reach + di : reach + di + rows, :], out=squared)
    field: FloatArray = np.minimum(resolution * np.sqrt(squared), max_distance)
    return field


def _tiles_within(
    rows: NDArray[np.intp],
    cols: NDArray[np.intp],
    reach: int,
    tile: int,
    shape: tuple[int, int],
) -> NDArray[np.bool_]:
    """Which ``tile x tile`` tiles of a grid of ``shape`` hold a cell within ``reach`` cells, along
    each axis, of a cell ``(rows[k], cols[k])``; ``tile`` is at least ``2 reach``, so the ``2 reach
    + 1`` cells a cell reaches along an axis lie in at most two tiles."""
    top = np.maximum(rows - reach, 0) // tile
    bottom = np.minimum(rows + reach, shape[0] - 1) // tile
    left = np.maximum(cols - reach, 0) // tile
    right = np.minimum(cols + reach, shape[1] - 1) // tile
    tiles = np.zeros((-(-shape[0] // tile), -(-shape[1] // tile)), dtype=bool)
    tiles[top, left] = tiles[top, right] = tiles[bottom, left] = tiles[bottom, right] = True
    return tiles


class FieldSample(NamedTuple):
    """The field at ``K`` points.

    Attributes:
        values: ``(K,)`` interpolated distances in metres; ``max_distance`` outside.
        gradients: ``(K, 2)`` their gradient in metres per metre (``x``, ``y``); zero outside.
        inside: ``(K,)`` whether the four cell centres around the point lie in the grid.
    """

    values: FloatArray
    gradients: FloatArray
    inside: NDArray[np.bool_]


class _Corners(NamedTuple):
    """The bilinear stencil of ``K`` points: fractions, the four centres' values, and whether all
    four lie in the grid."""

    fx: FloatArray
    fy: FloatArray
    d00: FloatArray
    d01: FloatArray
    d10: FloatArray
    d11: FloatArray
    inside: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class DistanceField:
    """A :func:`distance_field` on a grid's frame, sampled bilinearly between cell centres.

    Attributes:
        values: ``(rows, cols)`` read-only distances, clamped at ``max_distance``.
        resolution: Cell side in metres.
        max_distance: The clamp in metres.
        origin: ``(x0, y0)``, the grid's lower-left corner in metres.
    """

    values: FloatArray
    resolution: float
    max_distance: float
    origin: tuple[float, float]

    @classmethod
    def from_occupied(
        cls,
        occupied: ArrayLike,
        resolution: float,
        max_distance: float,
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> "DistanceField":
        """The field of an occupied mask on the frame of a grid at ``origin``."""
        values = distance_field(occupied, resolution, max_distance)
        values.setflags(write=False)
        return cls(values, float(resolution), float(max_distance), (origin[0], origin[1]))

    def updated(self, before: ArrayLike, after: ArrayLike) -> "DistanceField":
        """The field of the occupied mask ``after``, given that this is the field of ``before``:
        :meth:`from_occupied` of ``after`` on the same frame, bit for bit.

        A cell's value depends only on the occupied cells within ``R = ceil(max_distance /
        resolution)`` cells of it along each axis (:func:`distance_field`'s window), so only the
        cells within ``R`` of a cell that differs between the two masks can change. Those are
        recomputed with :func:`distance_field`'s passes, in tiles of ``2R x 2R`` cells, each read
        from ``after`` ``R`` cells beyond it on every side (False beyond the grid only); the
        others are copied. More than :data:`PATCH_MAX_FLIPS` changed cells, or tiles covering
        more than :data:`PATCH_MAX_SHARE` of the grid, rebuild the whole field instead.

        ``before`` must be the mask this field was made from, however many changes lie between
        it and ``after``. The result is a new field and this one is never written; with no change
        it is this field.

        Raises:
            ValueError: A mask of another shape than the field.
        """
        old = np.asarray(before, dtype=bool)
        new = np.asarray(after, dtype=bool)
        rows, cols = self.values.shape
        if old.shape != (rows, cols) or new.shape != (rows, cols):
            raise ValueError(
                f"DistanceField.updated needs masks of the field's shape {(rows, cols)}, got "
                f"{old.shape} and {new.shape}."
            )
        flipped_rows, flipped_cols = np.nonzero(old != new)
        flips = len(flipped_rows)
        if flips == 0:
            return self
        reach = _reach(self.resolution, self.max_distance)
        tile = max(2 * reach, 1)
        tiles = (
            _tiles_within(flipped_rows, flipped_cols, reach, tile, (rows, cols))
            if flips <= PATCH_MAX_FLIPS
            else None
        )
        if tiles is None or tiles.sum() * tile * tile > PATCH_MAX_SHARE * rows * cols:
            return DistanceField.from_occupied(new, self.resolution, self.max_distance, self.origin)
        beyond = (
            (reach, reach + tiles.shape[0] * tile - rows),
            (reach, reach + tiles.shape[1] * tile - cols),
        )
        windows = sliding_window_view(np.pad(new, beyond), (tile + 2 * reach,) * 2)[::tile, ::tile]
        at_rows, at_cols = np.nonzero(tiles)
        patches = _windowed_field(
            windows[at_rows, at_cols], reach, reach, self.resolution, self.max_distance
        )
        values = self.values.copy()
        corners = zip((at_rows * tile).tolist(), (at_cols * tile).tolist(), strict=True)
        for patch, (i, j) in zip(patches, corners, strict=True):
            block = values[i : i + tile, j : j + tile]
            block[...] = patch[: block.shape[0], : block.shape[1]]
        values.setflags(write=False)
        return DistanceField(values, self.resolution, self.max_distance, self.origin)

    def _corners(self, points: ArrayLike) -> _Corners:
        """The four cell centres around each of ``(K, 2)`` points, their values and fractions."""
        at = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rows, cols = self.values.shape
        lattice = (at - np.asarray(self.origin)) / self.resolution - 0.5
        corner = np.floor(lattice)
        fx, fy = (lattice - corner).T
        j0, i0 = corner.astype(np.intp).T
        inside = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < rows) & (j0 + 1 < cols)
        i0, j0 = np.clip(i0, 0, rows - 2), np.clip(j0, 0, cols - 2)
        d00, d01 = self.values[i0, j0], self.values[i0, j0 + 1]
        d10, d11 = self.values[i0 + 1, j0], self.values[i0 + 1, j0 + 1]
        return _Corners(fx, fy, d00, d01, d10, d11, inside)

    @staticmethod
    def _blend(c: _Corners) -> FloatArray:
        blended: FloatArray = (1.0 - c.fy) * ((1.0 - c.fx) * c.d00 + c.fx * c.d01) + c.fy * (
            (1.0 - c.fx) * c.d10 + c.fx * c.d11
        )
        return blended

    def values_at(self, points: ArrayLike) -> FloatArray:
        """``(K,)``: :meth:`sample`'s values alone, bit for bit, without the gradient (the
        likelihood field reads only the distance)."""
        c = self._corners(points)
        values: FloatArray = np.where(c.inside, self._blend(c), self.max_distance)
        return values

    def sample(self, points: ArrayLike) -> FieldSample:
        """The field and its gradient at ``(K, 2)`` points.

        With ``g = (p - origin) / resolution - 1/2`` on the lattice of cell centres, ``(i0, j0)``
        its floor and ``(fy, fx)`` its fractions, the value is the bilinear blend of the four
        centres around it and the gradient is its derivative:
        ``dD/dx = ((1 - fy)(D01 - D00) + fy (D11 - D10)) / resolution`` and
        ``dD/dy = ((1 - fx)(D10 - D00) + fx (D11 - D01)) / resolution``.
        """
        c = self._corners(points)
        fx, fy, d00, d01, d10, d11 = c.fx, c.fy, c.d00, c.d01, c.d10, c.d11
        gx = ((1.0 - fy) * (d01 - d00) + fy * (d11 - d10)) / self.resolution
        gy = ((1.0 - fx) * (d10 - d00) + fx * (d11 - d01)) / self.resolution
        return FieldSample(
            np.where(c.inside, self._blend(c), self.max_distance),
            np.where(c.inside[:, None], np.column_stack([gx, gy]), 0.0),
            c.inside,
        )
