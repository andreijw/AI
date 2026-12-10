"""Between ROS messages and :mod:`rl_ros.messages`, field by field.

The one place where a value's type changes on the way: a ``sensor_msgs/LaserScan`` carries float32
(ranges, angles and limits), so :func:`scan_msg` rounds the simulator's float64 scan to it and
:func:`scan_from_msg` reads it back as float64; the cores compute in float64 only.
"""

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import (
    Pose,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    Twist,
)
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from numpy.typing import ArrayLike
from sensor_msgs.msg import LaserScan

from rl_navigation.planning import Command
from rl_ros.convert import (
    NS_PER_SECOND,
    pose_covariance_6x6,
    quaternion_to_yaw,
    yaw_to_quaternion,
)
from rl_ros.messages import Goal, GridCells, Odom, Scan
from rl_ros.navigator_core import MAP_FRAME


def stamp_ns(stamp: Time) -> int:
    """A message stamp in nanoseconds."""
    return int(stamp.sec) * NS_PER_SECOND + int(stamp.nanosec)


def to_stamp(ns: int) -> Time:
    """A stamp of ``ns`` nanoseconds."""
    seconds, nanoseconds = divmod(int(ns), NS_PER_SECOND)
    return Time(sec=seconds, nanosec=nanoseconds)


def scan_from_msg(msg: LaserScan) -> Scan:
    """A laser scan, in float64."""
    return Scan(
        stamp_ns(msg.header.stamp),
        float(msg.angle_min),
        float(msg.angle_increment),
        float(msg.range_min),
        float(msg.range_max),
        np.asarray(msg.ranges, dtype=np.float64),
    )


def scan_msg(scan: Scan, frame_id: str) -> LaserScan:
    """A scan as a laser scan in ``frame_id``, rounded to the message's float32."""
    msg = LaserScan()
    msg.header.stamp = to_stamp(scan.stamp_ns)
    msg.header.frame_id = frame_id
    msg.angle_min = float(scan.angle_min)
    msg.angle_increment = float(scan.angle_increment)
    msg.angle_max = float(scan.angle_min + (len(scan.ranges) - 1) * scan.angle_increment)
    msg.range_min = float(scan.range_min)
    msg.range_max = float(scan.range_max)
    msg.ranges = np.asarray(scan.ranges, dtype=np.float32)
    return msg


def _pose(pose: ArrayLike) -> Pose:
    x, y, yaw = (float(v) for v in np.asarray(pose, dtype=np.float64).reshape(3))
    msg = Pose()
    msg.position.x, msg.position.y = x, y
    q = msg.orientation
    q.x, q.y, q.z, q.w = yaw_to_quaternion(yaw)
    return msg


def _xy_yaw(pose: Pose) -> np.ndarray:
    q = pose.orientation
    return np.array([pose.position.x, pose.position.y, quaternion_to_yaw(q.x, q.y, q.z, q.w)])


def odom_from_msg(msg: Odometry) -> Odom:
    """The odometry's ``(x, y, yaw)`` pose."""
    return Odom(stamp_ns(msg.header.stamp), _xy_yaw(msg.pose.pose))


def odom_msg(odom: Odom, frame_id: str, child_frame_id: str) -> Odometry:
    """An odometry pose of ``child_frame_id`` in ``frame_id`` (no twist, no covariance)."""
    msg = Odometry()
    msg.header.stamp = to_stamp(odom.stamp_ns)
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    msg.pose.pose = _pose(odom.pose)
    return msg


def goal_from_msg(msg: PoseStamped) -> Goal:
    """A goal's frame and position."""
    return Goal(msg.header.frame_id, float(msg.pose.position.x), float(msg.pose.position.y))


def pose_stamped_msg(pose: ArrayLike, frame_id: str, ns: int) -> PoseStamped:
    """An ``(x, y, yaw)`` pose in ``frame_id``."""
    msg = PoseStamped()
    msg.header.stamp = to_stamp(ns)
    msg.header.frame_id = frame_id
    msg.pose = _pose(pose)
    return msg


def transform_msg(pose: ArrayLike, frame_id: str, child_frame_id: str, ns: int) -> TransformStamped:
    """The transform from ``frame_id`` to ``child_frame_id``: the child's ``(x, y, yaw)`` pose in
    the parent."""
    msg = TransformStamped()
    msg.header.stamp = to_stamp(ns)
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    position = _pose(pose)
    msg.transform.translation.x = position.position.x
    msg.transform.translation.y = position.position.y
    msg.transform.rotation = position.orientation
    return msg


def pose_with_covariance_msg(
    pose: ArrayLike, covariance: ArrayLike, ns: int
) -> PoseWithCovarianceStamped:
    """The SLAM pose in the map frame, with its ``(3, 3)`` covariance."""
    msg = PoseWithCovarianceStamped()
    msg.header.stamp = to_stamp(ns)
    msg.header.frame_id = MAP_FRAME
    msg.pose.pose = _pose(pose)
    msg.pose.covariance = pose_covariance_6x6(covariance)
    return msg


def grid_msg(cells: GridCells, ns: int) -> OccupancyGrid:
    """The occupancy grid in the map frame."""
    msg = OccupancyGrid()
    msg.header.stamp = to_stamp(ns)
    msg.header.frame_id = MAP_FRAME
    msg.info.map_load_time = msg.header.stamp
    msg.info.resolution = float(cells.resolution)
    msg.info.width, msg.info.height = int(cells.width), int(cells.height)
    msg.info.origin.position.x, msg.info.origin.position.y = (float(v) for v in cells.origin)
    msg.info.origin.orientation.w = 1.0
    msg.data = np.asarray(cells.cells, dtype=np.int8)
    return msg


def path_msg(path: ArrayLike, ns: int) -> Path:
    """A ``(K, 2)`` path in the map frame."""
    msg = Path()
    msg.header.stamp = to_stamp(ns)
    msg.header.frame_id = MAP_FRAME
    points = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    msg.poses = [pose_stamped_msg((x, y, 0.0), MAP_FRAME, ns) for x, y in points]
    return msg


def twist_msg(command: Command) -> Twist:
    """A velocity command: ``linear.x`` and ``angular.z``."""
    msg = Twist()
    msg.linear.x = float(command.v)
    msg.angular.z = float(command.omega)
    return msg
