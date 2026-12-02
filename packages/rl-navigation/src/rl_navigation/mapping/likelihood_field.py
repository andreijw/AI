"""A frozen occupancy grid as a particle filter's map: Thrun's likelihood field.

The measurement follows ``likelihood_field_range_finder_model`` of Thrun, Burgard and Fox,
*Probabilistic Robotics* (2005), section 6.4, Table 6.3: a beam's residual is the distance from its
end point to the nearest occupied cell (the grid's :class:`~rl_navigation.mapping.fields.
DistanceField`, bilinear, clamped at ``reach``), and the filter weighs it with its own Gaussian
and uniform mixture. No ray is cast. :class:`FrozenGridMap` satisfies
``rl_navigation.estimation.maps.ParticleMap`` structurally, without importing ``estimation``.

- **Residual.** For a pose ``(x, y, theta)`` and a used beam with end point ``s`` in the robot's
  frame (:func:`~rl_navigation.mapping.beams.beam_endpoints`), ``p = R(theta) s + (x, y)`` and the
  residual is ``min(D(p), reach)``, at least 0. The field is centre to centre, so a surface on a
  cell border is not read a cell off (the 3b probes' bias). One caveat is the grid's, not the
  field's: a reading that ends exactly on a border marks the cell past it, so a map of a wall on
  a border from noiseless scans sits half a cell off; a centimetre of range noise splits the
  readings over both cells and removes it.
- **Unknown space.** The field is the distance to occupied cells only. An end point far from every
  one, in free or in unknown space, reads ``reach`` and counts as unexplained, never better than a
  hit; one just past a mapped wall, in the unknown cells behind it, reads that wall's distance.
  Off the grid it reads ``reach``. Known limit of the model: it ignores what a beam crosses, so a
  beam may "see through" a mapped wall.
- **Free space.** :meth:`FrozenGridMap.free` is strict, for drawing particles (a start, an
  injection): an observed free cell whose field less ``res sqrt 2`` exceeds the margin, so a robot
  certainly fits. :meth:`FrozenGridMap.passable` is lenient, for moving them: anywhere on the grid
  but an occupied cell, unless the field plus ``res sqrt 2`` is within the margin (a collision is
  certain); unknown cells are passable. With the strict rule for motion, particles stalled where
  the robot passed close to a surface or through a pocket the map never saw (frozen-map plan
  probes, 2026-12-01: the true pose refused on 1.8 to 5.7 % of steps, position error doubled), a
  deviation from the roadmap item's free-space rule the maintainer approved.
- **Bounds.** The box of the observed cells, so injection does not draw in the unknown pad around
  a map.

Imports NumPy, ``rl_navigation.sim`` and the mapping core only, so it runs on the robot.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.mapping.beams import beam_endpoints, require_single_rays
from rl_navigation.mapping.fields import DistanceField
from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.sensors import RangeSensor

# The field is computed to REACH_SIGMAS standard deviations of the beam likelihood: at 4 sigma the
# Gaussian term is e^-8 of its peak, below the uniform term for any z_rand the filter allows.
REACH_SIGMAS = 4.0

# The field itself is computed to at least FREE_EXTENT metres, so that free and passable can tell a
# robot of radius up to FREE_EXTENT - res sqrt 2 (0.93 m at 5 cm cells) where it fits, whatever the
# likelihood's reach: a field cut at a short reach would leave nothing free.
FREE_EXTENT = 1.0


def field_reach(noise_std: float, model_std: float) -> float:
    """How far a likelihood field must reach for a filter with these noises:
    ``REACH_SIGMAS * hypot(noise_std, model_std)`` metres."""
    return REACH_SIGMAS * math.hypot(noise_std, model_std)


@dataclass(frozen=True, eq=False)
class FrozenGridMap:
    """A snapshot of an :class:`OccupancyGrid` that a particle filter localizes on.

    Build it with :meth:`from_grid`. The arrays are read-only copies, so later scans into the grid
    do not change it.

    Attributes:
        sensor: The grid's sensor (a lidar), whose scans the filter weighs.
        field: The distance field of the occupied cells, to ``max(reach, FREE_EXTENT)``.
        reach: The residual's clamp in metres.
        occupied: ``(rows, cols)`` cells more likely occupied than not.
        observed: ``(rows, cols)`` cells some scan updated.
        bounds: ``(x_min, y_min, x_max, y_max)``, the box of the observed cells.
    """

    sensor: RangeSensor
    field: DistanceField
    reach: float
    occupied: NDArray[np.bool_]
    observed: NDArray[np.bool_]
    bounds: tuple[float, float, float, float]

    @classmethod
    def from_grid(cls, grid: OccupancyGrid, *, reach: float) -> "FrozenGridMap":
        """Freeze ``grid``, with its field computed to ``reach`` metres (:func:`field_reach`).

        Raises:
            ValueError: A sensor with cones, a reach that is not positive, or a grid with no
                observed cell.
        """
        sensor = grid.sensor
        require_single_rays(sensor)
        if not (math.isfinite(reach) and reach > 0.0):
            raise ValueError(f"FrozenGridMap needs a positive reach, got {reach}.")
        observed = np.array(grid.observed, dtype=bool)
        if not observed.any():
            raise ValueError("FrozenGridMap needs a grid with at least one observed cell.")
        occupied = grid.occupied()
        rows, cols = np.nonzero(observed)
        res = grid.resolution
        x0, y0 = grid.origin
        bounds = (
            x0 + float(cols.min()) * res,
            y0 + float(rows.min()) * res,
            x0 + float(cols.max() + 1) * res,
            y0 + float(rows.max() + 1) * res,
        )
        for array in (occupied, observed):
            array.setflags(write=False)
        extent = max(reach, FREE_EXTENT)
        field = DistanceField.from_occupied(occupied, res, extent, grid.origin)
        return cls(sensor, field, float(reach), occupied, observed, bounds)

    @property
    def min_range(self) -> float:
        return self.sensor.min_range

    @property
    def max_range(self) -> float:
        return self.sensor.max_range

    @property
    def noise_std(self) -> float:
        return self.sensor.noise_std

    @property
    def num_readings(self) -> int:
        return self.sensor.num_readings

    def _cells(
        self, points: FloatArray
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.bool_]]:
        """Each point's cell ``(rows, cols)``, clipped into the grid, and whether it lies in it."""
        res = self.field.resolution
        cols = np.floor((points[:, 0] - self.field.origin[0]) / res).astype(np.intp)
        rows = np.floor((points[:, 1] - self.field.origin[1]) / res).astype(np.intp)
        n_rows, n_cols = self.occupied.shape
        inside = (rows >= 0) & (cols >= 0) & (rows < n_rows) & (cols < n_cols)
        return np.clip(rows, 0, n_rows - 1), np.clip(cols, 0, n_cols - 1), inside

    def _clearances(
        self, at: FloatArray, rows: NDArray[np.intp], cols: NDArray[np.intp]
    ) -> FloatArray:
        """The field at each point, bilinear where its four cell centres lie in the grid, and the
        value at its own cell's centre in the grid's outer half-cell, where the bilinear stencil
        leaves the lattice (and :meth:`DistanceField.values_at` reads the clamp, as if far from
        every obstacle). Both are within ``res / sqrt 2`` of the distance to the nearest occupied
        centre, which the ``res sqrt 2`` slack of :meth:`free` and :meth:`passable` covers."""
        sample = self.field.sample(at)
        clearances: FloatArray = np.where(
            sample.inside, sample.values, self.field.values[rows, cols]
        )
        return clearances

    def free(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """``(P,)``: in an observed, unoccupied cell, with the field less ``res sqrt 2`` above
        ``margin``: a robot of that radius certainly fits."""
        at = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rows, cols, inside = self._cells(at)
        slack = self.field.resolution * math.sqrt(2.0)
        known_free = self.observed[rows, cols] & ~self.occupied[rows, cols]
        clear = self._clearances(at, rows, cols) - slack > margin
        free: NDArray[np.bool_] = inside & known_free & clear
        return free

    def passable(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """``(P,)``: on the grid, not in an occupied cell, and not certainly within ``margin``
        of one (the field plus ``res sqrt 2`` above it). Unknown cells are passable."""
        at = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rows, cols, inside = self._cells(at)
        slack = self.field.resolution * math.sqrt(2.0)
        passable: NDArray[np.bool_] = (
            inside
            & ~self.occupied[rows, cols]
            & (self._clearances(at, rows, cols) + slack > margin)
        )
        return passable

    def beam_residuals(self, poses: ArrayLike, readings: ArrayLike, beams: ArrayLike) -> FloatArray:
        """``(P, M)``: the field at each beam's end point from each pose, in metres (see the
        module docstring); ``reach`` where unexplained."""
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        local = beam_endpoints(self.sensor, readings, beams)  # (M, 2)
        cos, sin = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])  # (P, 1)
        x = poses[:, 0:1] + cos * local[:, 0] - sin * local[:, 1]
        y = poses[:, 1:2] + sin * local[:, 0] + cos * local[:, 1]
        values = self.field.values_at(np.column_stack([x.ravel(), y.ravel()]))
        residuals: FloatArray = np.minimum(values, self.reach).reshape(x.shape)
        return residuals
