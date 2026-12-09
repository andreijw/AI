"""A 2D simulator for a disc robot with range sensors, in NumPy and the standard library only.

It imports neither Gymnasium nor ``rl_core``: the Gymnasium environment is a layer over it, and
the robot's own code (state estimation, mapping, planning) can use it without either.
"""

from rl_navigation.sim.echoes import Echo, EchoKind, echoes, ping
from rl_navigation.sim.geometry import Arena, cast_rays, clearance, occupancy_grid, segment_hits
from rl_navigation.sim.kinematics import rotation, unicycle_step, wrap_angle
from rl_navigation.sim.layouts import (
    Layout,
    LayoutParams,
    connected,
    flood_distances,
    generate_layout,
    path_exists,
)
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import (
    ROBOT_LIDAR_BEAMS,
    RangeLimits,
    RangeSensor,
    hc_sr04,
    hc_sr04_physical,
    lidar,
    usable_readings,
)
from rl_navigation.sim.ultrasound import (
    HC_SR04_MODEL,
    TransducerModel,
    absorption_db_per_m,
    piston_directivity,
    speed_of_sound,
)
from rl_navigation.sim.world import Motion, World

__all__ = [
    "HC_SR04_MODEL",
    "ROBOT_LIDAR_BEAMS",
    "Arena",
    "Echo",
    "EchoKind",
    "Layout",
    "LayoutParams",
    "Motion",
    "RangeLimits",
    "RangeSensor",
    "TransducerModel",
    "WheelOdometry",
    "World",
    "absorption_db_per_m",
    "cast_rays",
    "clearance",
    "connected",
    "echoes",
    "flood_distances",
    "generate_layout",
    "hc_sr04",
    "hc_sr04_physical",
    "lidar",
    "occupancy_grid",
    "path_exists",
    "ping",
    "piston_directivity",
    "rotation",
    "segment_hits",
    "speed_of_sound",
    "unicycle_step",
    "usable_readings",
    "wrap_angle",
]
