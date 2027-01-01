"""A log-odds occupancy grid built from range scans taken at known poses.

The update is ``occupancy_grid_mapping`` of Thrun, Burgard and Fox, *Probabilistic Robotics*
(2005), Table 9.1, with a fixed prior of 0.5 (log-odds 0): each cell adds the inverse sensor
model's evidence and is clamped, as OctoMap does (Hornung et al., *Autonomous Robots* 34(3), 2013):

    l_i <- clip(l_i + ism_i, l_min, l_max)

The inverse sensor model, per scan (:func:`rl_navigation.mapping.beams.endpoint_visits`): a cell
holding some usable ray's end point gets ``l_occ``; otherwise a cell some usable ray crosses wholly
before its end point gets ``l_free``; every other cell is unchanged. Each cell is updated at most
once per scan, and occupied wins over free, as in OctoMap. Each of a cone's rays is traced from its
mount with the mount's single reading. A reading without a range (a dropout, "nothing within
range", a reading clipped at ``min_range``, NaN; :func:`rl_navigation.sim.sensors.usable_readings`)
changes nothing: a dropout reads ``max_range`` too, so free space is never carved from one.

An optional ``hit_range`` (``OccupancyGrid.update``) splits the reach of hits from that of misses,
as ROS ``costmap_2d``'s obstacle and raytrace ranges do: a usable reading beyond it marks no hit,
and its rays are free in the cells they leave by ``hit_range``, and in the cell ``hit_range`` falls
in when they leave it a cell (one resolution) before the reading. Without it every usable reading
is a hit. The online planner's map (:class:`rl_navigation.planning.OnlineMap`) uses it: a sonar
cone's far reading still clears the false walls its near readings wrote, up to the map's edge.

Imports NumPy and ``rl_navigation.sim`` only, so it runs on the robot.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.mapping.beams import endpoint_visits, sensor_rays, traverse_cells
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.sensors import RangeSensor, usable_readings

# A scan of at least _BUCKETED_RAYS usable rays is traced in _LENGTH_BUCKETS buckets of similar
# length (OccupancyGrid.update). On SLAM-5's 360-ray scans of the 2.5 cm grid, 3 buckets traced
# 1.47 times as fast as one call (2027-01-01; a prototype on the 5 cm map gave 3 buckets 1.62,
# 2 buckets 1.48 and 4 buckets 1.43). The crossover lies between 64 and 96 rays: below it the
# extra calls cost more than the padding they save (25 to 64 rays: 1.6 to 2.3 times slower on a
# 5 cm grid, 1.1 to 1.7 on a 2.5 cm one), so such a scan, a sonar's or the 64-beam lidar's, stays
# one call. 128 leaves a margin above the crossover; no sensor here lies between 64 and 360 rays.
_LENGTH_BUCKETS = 3
_BUCKETED_RAYS = 128


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


@dataclass(frozen=True)
class LogOddsModel:
    """How much one scan moves a cell, in log-odds ``ln(p / (1 - p))``.

    Args:
        l_occ: Evidence of a hit (> 0).
        l_free: Evidence of a miss (< 0).
        l_min: Lower clamp (< 0).
        l_max: Upper clamp (> 0).

    Raises:
        ValueError: A value of the wrong sign, or one that is not finite.
    """

    l_occ: float
    l_free: float
    l_min: float
    l_max: float

    def __post_init__(self) -> None:
        values = (self.l_occ, self.l_free, self.l_min, self.l_max)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"LogOddsModel needs finite values, got {values}.")
        for name, ok in (
            ("l_occ", self.l_occ > 0.0),
            ("l_free", self.l_free < 0.0),
            ("l_min", self.l_min < 0.0),
            ("l_max", self.l_max > 0.0),
        ):
            if not ok:
                raise ValueError(
                    f"LogOddsModel needs l_occ > 0, l_free < 0, l_min < 0 < l_max; {name} is "
                    f"{getattr(self, name)}."
                )

    @classmethod
    def from_probabilities(
        cls, p_hit: float, p_miss: float, p_min: float = 0.12, p_max: float = 0.97
    ) -> "LogOddsModel":
        """The model whose hit, miss and clamps are these occupancy probabilities.

        Args:
            p_hit: Occupancy probability of a cell a reading ends in, in (0.5, 1).
            p_miss: Occupancy probability of a cell a ray crosses, in (0, 0.5).
            p_min: Lower clamp, in (0, 0.5); OctoMap's 0.12 by default.
            p_max: Upper clamp, in (0.5, 1); OctoMap's 0.97 by default.

        Raises:
            ValueError: A probability outside its range.
        """
        for name, p, low, high in (
            ("p_hit", p_hit, 0.5, 1.0),
            ("p_miss", p_miss, 0.0, 0.5),
            ("p_min", p_min, 0.0, 0.5),
            ("p_max", p_max, 0.5, 1.0),
        ):
            if not low < p < high:
                raise ValueError(f"LogOddsModel {name} must be in ({low}, {high}), got {p}.")
        return cls(_logit(p_hit), _logit(p_miss), _logit(p_min), _logit(p_max))


# The lidar's single rays: OctoMap's hit and clamps, with a weaker miss (0.45 for its 0.4), because
# grazing beams on the way to farther surfaces otherwise free the cells a surface crosses
# (visible-surface recall 0.78 at 0.4 and 0.93 at 0.45 on tuning seeds 1 to 10, precision 1.00).
# One hit makes a cell occupied, 5 clamp it, and 18 misses free it again.
LIDAR_LOG_ODDS = LogOddsModel.from_probabilities(0.7, 0.45)
# The HC-SR04's 5 rays per cone share one reading, the nearest over the cone, so only about a third
# of their end points lie on a surface (31.9 to 38.7 % on seeds 1 to 5): a weaker hit (precision
# 0.84 and recall 0.82 on seeds 1 to 10; the maintainer's choice, 2026-11-09).
HC_SR04_LOG_ODDS = LogOddsModel.from_probabilities(0.6, 0.45)


def grid_window(
    shape: tuple[int, int],
    origin: tuple[float, float],
    resolution: float,
    box: tuple[float, float, float, float] | None,
    *,
    owner: str = "box",
) -> tuple[int, int, int, int]:
    """``(row0, col0, rows, cols)``: the cells of a grid of ``shape`` at ``origin`` and
    ``resolution`` that ``box``, ``(x_min, y_min, x_max, y_max)`` in metres, covers; the whole grid
    for None. The planner's walls are a window's edges, so they must lie on the grid's cell lines.

    Raises:
        ValueError: A box that is empty, outside the grid or not on its cell lines, named as
            ``owner``.
    """
    rows, cols = shape
    if box is None:
        return 0, 0, rows, cols
    x_min, y_min, x_max, y_max = (float(v) for v in box)
    x0, y0 = origin
    refusal = ValueError(
        f"{owner} {box} must be whole, non-empty cells of the {rows} x {cols} grid at origin "
        f"{origin} and {resolution:g} m"
    )
    with np.errstate(over="ignore"):  # a box far outside the grid, or a subnormal resolution
        edges = np.array([y_min - y0, x_min - x0, y_max - y0, x_max - x0]) / resolution
    if not np.isfinite(edges).all():
        raise refusal
    cells = np.round(edges)
    first_row, first_col, end_row, end_col = (int(c) for c in cells)
    if (
        not np.allclose(edges, cells, rtol=0.0, atol=1e-6)
        or not 0 <= first_row < end_row <= rows
        or not 0 <= first_col < end_col <= cols
    ):
        raise refusal
    return first_row, first_col, end_row - first_row, end_col - first_col


class OccupancyGrid:
    """A log-odds occupancy grid of one robot's range sensor.

    Cell ``[i, j]`` spans ``x0 + [j, j + 1) resolution`` and ``y0 + [i, i + 1) resolution``, as in
    :func:`rl_navigation.sim.geometry.occupancy_grid`, so a grid at origin ``(0, 0)`` of that
    function's shape compares cell by cell with the true map.

    Args:
        sensor: The sensor whose scans :meth:`update` takes; its mounts and cones are the rays.
        shape: ``(rows, cols)``, both positive.
        resolution: Cell side in metres (> 0).
        model: The evidence per scan and the clamps.
        origin: ``(x0, y0)``, the grid's lower-left corner in metres.
        log_odds: An initial map of ``shape`` (a saved one), copied and clamped; its non-zero
            cells count as observed unless ``observed`` is given. None starts every cell unknown,
            at 0.
        observed: The initial map's observed cells, ``(rows, cols)`` bool and copied: a saved map's
            own mask, which also holds the cells seen and left at exactly 0. It must include
            every non-zero cell. None observes the non-zero cells.

    Raises:
        ValueError: A bad shape, resolution, origin, initial map or observed mask, or a mask
            without an initial map.
    """

    def __init__(
        self,
        sensor: RangeSensor,
        shape: tuple[int, int],
        resolution: float,
        model: LogOddsModel,
        origin: tuple[float, float] = (0.0, 0.0),
        log_odds: ArrayLike | None = None,
        observed: ArrayLike | None = None,
    ) -> None:
        if len(shape) != 2 or not all(int(n) == n and n > 0 for n in shape):
            raise ValueError(f"OccupancyGrid shape must be two positive integers, got {shape}.")
        if not (math.isfinite(resolution) and resolution > 0.0):
            raise ValueError(f"OccupancyGrid resolution must be positive, got {resolution}.")
        if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
            raise ValueError(f"OccupancyGrid origin must be two finite numbers, got {origin}.")
        self._sensor = sensor
        self._shape = (int(shape[0]), int(shape[1]))
        self._resolution = float(resolution)
        self._origin = (float(origin[0]), float(origin[1]))
        self._model = model
        if log_odds is None:
            self._log_odds = np.zeros(self._shape)
        else:
            start = np.array(log_odds, dtype=np.float64)
            if start.shape != self._shape or not np.isfinite(start).all():
                raise ValueError(
                    f"OccupancyGrid log_odds must be finite of shape {self._shape}, got "
                    f"{start.shape}."
                )
            self._log_odds = np.clip(start, model.l_min, model.l_max)
        self._observed = self._log_odds != 0.0
        if observed is not None:
            if log_odds is None:
                raise ValueError(
                    "OccupancyGrid observed needs the initial map, log_odds, it marks."
                )
            mask = np.array(observed)
            if mask.dtype != np.bool_:
                raise ValueError(f"OccupancyGrid observed must be a bool array, got {mask.dtype}.")
            if mask.shape != self._shape:
                raise ValueError(
                    f"OccupancyGrid observed must be of shape {self._shape}, got {mask.shape}."
                )
            if (self._observed & ~mask).any():
                raise ValueError("OccupancyGrid observed must include every non-zero cell.")
            self._observed = mask

    @property
    def sensor(self) -> RangeSensor:
        """The sensor whose scans the grid takes."""
        return self._sensor

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)``."""
        return self._shape

    @property
    def resolution(self) -> float:
        """Cell side in metres."""
        return self._resolution

    @property
    def origin(self) -> tuple[float, float]:
        """``(x0, y0)``, the lower-left corner in metres."""
        return self._origin

    @property
    def model(self) -> LogOddsModel:
        """The evidence per scan and the clamps."""
        return self._model

    @property
    def log_odds(self) -> FloatArray:
        """``(rows, cols)`` read-only view of each cell's log-odds of being occupied."""
        view = self._log_odds.view()
        view.setflags(write=False)
        return view

    @property
    def observed(self) -> NDArray[np.bool_]:
        """``(rows, cols)`` read-only view: whether a scan has ever updated the cell."""
        view = self._observed.view()
        view.setflags(write=False)
        return view

    def probabilities(self) -> FloatArray:
        """``(rows, cols)`` occupancy probabilities, ``1 - 1 / (1 + exp(l))``."""
        probabilities: FloatArray = 1.0 - 1.0 / (1.0 + np.exp(self._log_odds))
        return probabilities

    def occupied(self) -> NDArray[np.bool_]:
        """``(rows, cols)``: cells more likely occupied than not (``l > 0``)."""
        occupied: NDArray[np.bool_] = self._log_odds > 0.0
        return occupied

    def free(self) -> NDArray[np.bool_]:
        """``(rows, cols)``: cells more likely free than not (``l < 0``)."""
        free: NDArray[np.bool_] = self._log_odds < 0.0
        return free

    def update(
        self, pose: ArrayLike, readings: ArrayLike, *, hit_range: float | None = None
    ) -> None:
        """Add one scan taken at a known pose.

        Args:
            pose: ``(3,)`` the robot's pose ``(x, y, theta)`` when the scan was read.
            readings: ``(N,)`` the scan, in the sensor's mount order (NaN allowed: unusable).
            hit_range: Farthest reading that marks a hit, in metres; a usable reading beyond it
                marks no hit and its rays are free where they end by ``hit_range``. The cell
                ``hit_range`` falls in (the one a reading there would mark, so the cell behind a
                border) is free too when the ray leaves it at least one resolution before the
                reading: a margin preferred on tuning over none, so a surface in that cell is not
                cleared by its own noisy reading. Cells beyond it are left alone. None, as
                ``max_range`` or ``inf``, makes every usable reading a hit.

        Raises:
            ValueError: A pose that is not three finite numbers, a scan of the wrong length, or a
                ``hit_range`` that is not above the sensor's ``min_range``.
        """
        if hit_range is not None and not hit_range > self._sensor.min_range:
            raise ValueError(
                f"OccupancyGrid.update hit_range must be above min_range "
                f"{self._sensor.min_range}, got {hit_range}."
            )
        poses = np.asarray(pose, dtype=np.float64)
        if poses.shape != (3,) or not np.isfinite(poses).all():
            raise ValueError(f"OccupancyGrid.update needs a finite (3,) pose, got {poses}.")
        scan = np.asarray(readings, dtype=np.float64)
        if scan.shape != (self._sensor.num_readings,):
            raise ValueError(
                f"OccupancyGrid.update needs readings of shape ({self._sensor.num_readings},), "
                f"one per mount, got {scan.shape}."
            )
        z = np.repeat(scan, self._sensor.rays_per_cone)  # (N K,), one per ray
        usable = usable_readings(z, self._sensor)
        if not usable.any():
            return
        origins, angles = sensor_rays(self._sensor, poses[None])
        reading = z[usable]
        # A reading beyond hit_range is followed as if it ended there, then its end is no hit.
        far = np.zeros(len(reading), dtype=bool)
        z = reading
        if hit_range is not None:
            far = reading > hit_range
            z = np.minimum(reading, hit_range)
        # Follow each ray a cell past its reading, so a hit on a border reaches the cell behind,
        # and a far ray a cell more, so the visit hit_range falls in is traced to its end.
        lengths = z + self._resolution * (1.0 + far)
        origins, angles = origins[usable], angles[usable]
        occupied = np.zeros(self._shape, dtype=bool)
        free = np.zeros(self._shape, dtype=bool)
        # The traversal pads each ray to the longest of its call, so a long scan's rays of similar
        # length are traced together; the two masks are unions over rays, so this changes nothing.
        buckets: list[NDArray[np.intp] | slice] = [slice(None)]
        if len(lengths) >= _BUCKETED_RAYS:
            buckets = list(np.array_split(np.argsort(lengths, kind="stable"), _LENGTH_BUCKETS))
        for bucket in buckets:
            visits = traverse_cells(
                origins[bucket],
                angles[bucket],
                lengths[bucket],
                self._resolution,
                self._shape,
                self._origin,
            )
            occupied_visits, free_visits = endpoint_visits(visits, z[bucket])
            # A far ray's edge visit (where hit_range falls) is free once it is left a cell short.
            edge = occupied_visits & far[bucket, None]
            free_visits |= edge & (visits.t_out <= reading[bucket, None] - self._resolution)
            occupied_visits[far[bucket]] = False
            occupied[visits.rows[occupied_visits], visits.cols[occupied_visits]] = True
            free[visits.rows[free_visits], visits.cols[free_visits]] = True
        # Occupied wins over free across all rays, so only once every bucket is in.
        free &= ~occupied
        self._log_odds += self._model.l_occ * occupied + self._model.l_free * free
        np.clip(self._log_odds, self._model.l_min, self._model.l_max, out=self._log_odds)
        self._observed |= occupied | free
