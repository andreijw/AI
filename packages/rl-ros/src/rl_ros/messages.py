"""Frozen dataclasses shaped like the ROS messages the nodes exchange, in float64.

They hold what the logic in :mod:`rl_ros.convert` and :mod:`rl_ros.navigator_core` reads from a
message or writes into one, and nothing else, so that logic runs and is tested without ROS. A node
copies a message's fields into one of these on receipt and back into a message on publishing; the
casts to the messages' float32 fields happen there and only there.

Stamps are integer nanoseconds (``builtin_interfaces/Time``'s ``sec * 10**9 + nanosec``).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rl_navigation.sim.geometry import FloatArray


@dataclass(frozen=True)
class Scan:
    """A ``sensor_msgs/LaserScan``: beam ``i`` points at ``angle_min + i angle_increment`` radians,
    counter-clockwise from the laser's x axis (REP 103), and reads ``ranges[i]`` metres.

    Args:
        stamp_ns: When the scan was taken.
        angle_min: The first beam's angle in radians.
        angle_increment: The angle between two beams in radians.
        range_min: Nearest range the laser measures, in metres.
        range_max: Farthest range the laser measures, in metres.
        ranges: ``(N,)`` the readings; ``inf``, ``-inf`` and NaN as REP 117 defines them.
    """

    stamp_ns: int
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: FloatArray


@dataclass(frozen=True)
class Odom:
    """The pose of a ``nav_msgs/Odometry``: where the base believes it is in its ``odom`` frame.

    Args:
        stamp_ns: When the pose was measured.
        pose: ``(3,)`` ``(x, y, yaw)`` in metres and radians.
    """

    stamp_ns: int
    pose: FloatArray


@dataclass(frozen=True)
class Goal:
    """The position of a ``geometry_msgs/PoseStamped`` goal (its orientation is not used).

    Args:
        frame_id: The frame the goal is given in.
        x: Its x in metres.
        y: Its y in metres.
    """

    frame_id: str
    x: float
    y: float


@dataclass(frozen=True)
class GridCells:
    """A ``nav_msgs/OccupancyGrid``'s info and data: ``cells[row * width + col]`` is the cell
    ``row`` cells up and ``col`` cells right of ``origin``, -1 unknown, else 0 to 100 (percent).

    Args:
        width: Cells in a row.
        height: Rows.
        resolution: Cell side in metres.
        origin: ``(x, y)`` of the grid's lower-left corner in metres.
        cells: ``(height * width,)`` int8 occupancy.
    """

    width: int
    height: int
    resolution: float
    origin: tuple[float, float]
    cells: NDArray[np.int8]
