"""Between the library's arrays and the shapes of the ROS messages (:mod:`rl_ros.messages`).

- **Scans.** :func:`sensor_from_scan` is the :class:`~rl_navigation.sim.sensors.RangeSensor` a
  scan's geometry describes (single rays from the laser's origin, mounts wrapped to ``[-pi, pi)``
  as :func:`~rl_navigation.sim.sensors.lidar` wraps its own), :func:`readings_from_scan` its
  readings, and :func:`scan_from_readings` the way back, for a simulated robot.
- **Odometry.** :func:`wheel_travel_from_odometry` turns the move between two odometry poses into
  the ``(left, right)`` wheel travel the SLAM front end predicts with, and
  :class:`OdomIntegrator` integrates travel into a pose; one inverts the other.
- **Frames.** :func:`compose` and :func:`invert` on SE(2) poses ``(x, y, yaw)``, for
  ``map -> odom``; :func:`interpolate_pose`; :func:`yaw_to_quaternion`, :func:`quaternion_to_yaw`
  and :func:`pose_covariance_6x6` for the messages' 3D fields.
- **Maps.** :func:`grid_cells`, an occupancy grid as ``nav_msgs/OccupancyGrid`` data.
- **Settings.** :func:`nanoseconds` turns a setting in seconds into the stamps' unit, and
  :func:`check_positive` is the rule every duration and length setting follows.

Imports NumPy and ``rl_navigation``'s simulator and mapping core.
"""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.kinematics import unicycle_step, wrap_angle
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_ros.messages import GridCells, Scan

#: How far a mount may lie from ``angle_min + i angle_increment`` for :func:`scan_from_readings`.
_EVEN_TOLERANCE = 1e-9
#: Nanoseconds in a second: stamps and the cores' clocks are integer nanoseconds.
NS_PER_SECOND = 1_000_000_000


def nanoseconds(seconds: float) -> int:
    """A duration in seconds as whole nanoseconds, the unit of every stamp."""
    return round(seconds * NS_PER_SECOND)


def check_positive(owner: str, name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and above zero."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{owner} {name} must be positive and finite, got {value}.")


def sensor_from_scan(scan: Scan) -> RangeSensor:
    """The range sensor a scan's geometry describes: beam ``i`` a single ray from the laser's
    origin at ``angle_min + i angle_increment``, wrapped to ``[-pi, pi)``, with its range limits.

    Raises:
        ValueError: Limits :class:`RangeSensor` refuses.
    """
    count = len(scan.ranges)
    mounts = wrap_angle(scan.angle_min + np.arange(count) * scan.angle_increment)
    # angle_min + i angle_increment rounds just below pi for the beam at the back (beam 180 of
    # 360 from 0 is 3.14159265358976): that is the beam lidar() wraps to -pi.
    mounts[mounts > math.pi - _EVEN_TOLERANCE] -= 2.0 * math.pi
    return RangeSensor(mount_angles=mounts, min_range=scan.range_min, max_range=scan.range_max)


def readings_from_scan(scan: Scan) -> tuple[FloatArray, int]:
    """The scan's readings for the library, and how many read ``-inf``.

    A reading outside ``[range_min, range_max]``, or not finite, becomes NaN, which the library
    reads as unusable (``usable_readings``). REP 117 gives ``-inf`` for an object closer than
    ``range_min``: unusable too, but worth knowing, so those are counted.
    """
    z = np.array(scan.ranges, dtype=np.float64)
    too_close = int(np.count_nonzero(z == -np.inf))
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(z) & (z >= scan.range_min) & (z <= scan.range_max)
    z[~valid] = np.nan
    return z, too_close


def scan_from_readings(readings: ArrayLike, sensor: RangeSensor, stamp_ns: int) -> Scan:
    """A scan of ``sensor``'s ``readings``, for a robot simulated with the library's lidar.

    Raises:
        ValueError: A sensor whose mounts are not evenly spaced from the first (a scan cannot
            describe it), or readings of the wrong length.
    """
    z = np.array(readings, dtype=np.float64).reshape(-1)
    mounts = sensor.mount_angles
    if z.shape != mounts.shape:
        raise ValueError(f"scan_from_readings needs {len(mounts)} readings, got {z.shape}.")
    angle_min = float(mounts[0])
    increment = float(wrap_angle(mounts[1] - mounts[0])) if len(mounts) > 1 else 0.0
    rebuilt = wrap_angle(angle_min + np.arange(len(mounts)) * increment)
    if np.abs(wrap_angle(rebuilt - mounts)).max() > _EVEN_TOLERANCE:
        raise ValueError("scan_from_readings needs a sensor whose mounts are evenly spaced.")
    return Scan(stamp_ns, angle_min, increment, sensor.min_range, sensor.max_range, z)


def wheel_travel_from_odometry(
    previous: ArrayLike, current: ArrayLike, wheel_base: float
) -> FloatArray:
    """The ``(left, right)`` wheel travel that moves ``previous`` to ``current`` on one arc.

    The turn is ``dtheta = wrap(yaw1 - yaw0)``; the arc length is the move projected on the mid
    heading ``yaw0 + dtheta / 2``, over ``sinc(dtheta / 2)`` (the chord of a unicycle arc), so it
    keeps its sign when the robot reverses. Then ``travel = ds -/+ dtheta wheel_base / 2``, which
    :class:`OdomIntegrator` (the simulator's odometry model) integrates back exactly. A sideways
    component no arc makes is projected away; a move made of several arcs (odometry between two
    scans of a busy step) is read as one, which is what the SLAM front end predicts anyway.
    """
    start = np.asarray(previous, dtype=np.float64)
    end = np.asarray(current, dtype=np.float64)
    turn = float(wrap_angle(end[2] - start[2]))
    mid = start[2] + turn / 2.0
    along = (end[0] - start[0]) * math.cos(mid) + (end[1] - start[1]) * math.sin(mid)
    ds = along / float(np.sinc(turn / (2.0 * math.pi)))
    half = turn * wheel_base / 2.0
    return np.array([ds - half, ds + half])


class OdomIntegrator:
    """An odometry pose integrated from wheel travel, as a base's driver does: each ``(left,
    right)`` travel moves the pose along the unicycle arc of
    :meth:`~rl_navigation.sim.odometry.WheelOdometry.increments`.

    Args:
        wheel_base: The wheels' distance in metres (> 0).
        pose: ``(3,)`` the start pose; the odometry frame's origin by default.
    """

    def __init__(self, wheel_base: float, pose: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        self._odometry = WheelOdometry(wheel_base=wheel_base)
        self._pose = np.array(pose, dtype=np.float64).reshape(3)

    @property
    def pose(self) -> FloatArray:
        """A copy of the pose."""
        return self._pose.copy()

    def advance(self, wheel_travel: ArrayLike) -> FloatArray:
        """Move by one ``(left, right)`` travel; returns the new pose."""
        ds, turn = self._odometry.increments(wheel_travel)
        self._pose = unicycle_step(self._pose, ds, turn, 1.0)
        return self.pose


def interpolate_pose(start: ArrayLike, end: ArrayLike, fraction: float) -> FloatArray:
    """The pose ``fraction`` of the way from ``start`` to ``end``: linear in ``x`` and ``y``, and
    along the shorter way round in yaw, wrapped."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    xy = a[:2] + fraction * (b[:2] - a[:2])
    yaw = wrap_angle(a[2] + fraction * wrap_angle(b[2] - a[2]))
    return np.array([xy[0], xy[1], float(yaw)])


def compose(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """``a * b``: the pose ``b`` (given in ``a``'s frame) in the frame ``a`` is given in."""
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    c, s = math.cos(first[2]), math.sin(first[2])
    return np.array(
        [
            first[0] + c * second[0] - s * second[1],
            first[1] + s * second[0] + c * second[1],
            float(wrap_angle(first[2] + second[2])),
        ]
    )


def invert(a: ArrayLike) -> FloatArray:
    """The inverse pose: ``compose(a, invert(a))`` is the identity."""
    pose = np.asarray(a, dtype=np.float64)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array(
        [-c * pose[0] - s * pose[1], s * pose[0] - c * pose[1], float(wrap_angle(-pose[2]))]
    )


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """``(x, y, z, w)`` of a turn of ``yaw`` radians about z."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """The yaw of a quaternion (its turn about z), in ``[-pi, pi]``."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pose_covariance_6x6(covariance: ArrayLike) -> FloatArray:
    """A ``(3, 3)`` ``(x, y, yaw)`` covariance as the row-major 36 values of a 6D pose's
    ``(x, y, z, roll, pitch, yaw)`` covariance; the rows and columns the robot does not estimate
    are zero."""
    small = np.asarray(covariance, dtype=np.float64).reshape(3, 3)
    full = np.zeros((6, 6))
    index = [0, 1, 5]
    full[np.ix_(index, index)] = small
    return full.reshape(36)


def grid_cells(grid: OccupancyGrid) -> GridCells:
    """The grid as ``nav_msgs/OccupancyGrid`` data: -1 where no scan has reached, else the
    occupancy probability in percent, rounded; row-major from the origin, as the grid's own
    ``[row, col]`` (row along y) is."""
    percent = np.rint(grid.probabilities() * 100.0)
    cells: NDArray[np.int8] = np.where(grid.observed, percent, -1.0).astype(np.int8).reshape(-1)
    rows, cols = grid.shape
    return GridCells(cols, rows, grid.resolution, grid.origin, cells)
