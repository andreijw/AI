"""rl_ros.convert: the library's arrays to and from the shapes of the ROS messages, with no ROS.

Runs with ``--noconftest`` (no tests/helpers.py import), as the Packages job's NumPy-floor leg runs it.
"""

import math

import numpy as np
import pytest

from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.sim import WheelOdometry, lidar, wrap_angle
from rl_ros.convert import (
    OdomIntegrator,
    compose,
    grid_cells,
    interpolate_pose,
    invert,
    pose_covariance_6x6,
    quaternion_to_yaw,
    readings_from_scan,
    scan_from_readings,
    sensor_from_scan,
    wheel_travel_from_odometry,
    yaw_to_quaternion,
)
from rl_ros.messages import Scan

WHEEL_BASE = 0.2


def _scan(ranges, angle_min=0.0, increment=None, range_min=0.05, range_max=4.0):
    ranges = np.asarray(ranges, dtype=np.float64)
    increment = 2.0 * math.pi / len(ranges) if increment is None else increment
    return Scan(7, angle_min, increment, range_min, range_max, ranges)


# ---------------------------------------------------------------------------
# A scan's sensor model and readings
# ---------------------------------------------------------------------------


def test_a_full_circle_scan_has_the_robot_lidars_mounts():
    """lidar() wraps its mounts to [-pi, pi): beam 180 of 360 is -pi, not +pi."""
    sensor = sensor_from_scan(_scan(np.ones(360)))
    np.testing.assert_allclose(sensor.mount_angles, lidar(num_beams=360).mount_angles, atol=1e-12)
    assert sensor.mount_angles[180] == pytest.approx(-math.pi)
    assert (sensor.min_range, sensor.max_range) == (0.05, 4.0)
    assert sensor.mount_radius == 0.0 and sensor.cone_width == 0.0


def test_a_scan_from_minus_pi_keeps_its_beam_order():
    """A driver that starts at -pi (common for lidars) is beam 0 at -pi, counter-clockwise."""
    scan = _scan(np.ones(4), angle_min=-math.pi, increment=math.pi / 2.0)
    np.testing.assert_allclose(
        sensor_from_scan(scan).mount_angles, [-math.pi, -math.pi / 2.0, 0.0, math.pi / 2.0]
    )


def test_a_scan_round_trips_through_the_lidars_readings():
    sensor = lidar(num_beams=360)
    readings = np.linspace(0.1, 3.9, 360)
    scan = scan_from_readings(readings, sensor, stamp_ns=42)
    assert scan.stamp_ns == 42 and (scan.range_min, scan.range_max) == (0.05, 4.0)
    np.testing.assert_allclose(sensor_from_scan(scan).mount_angles, sensor.mount_angles, atol=1e-12)
    np.testing.assert_array_equal(readings_from_scan(scan)[0], readings)


def test_a_sensor_whose_mounts_are_not_evenly_spaced_has_no_scan():
    sensor = lidar(num_beams=3, field_of_view=1.0)
    uneven = type(sensor)(mount_angles=np.array([0.0, 0.1, 0.3]), max_range=4.0)
    with pytest.raises(ValueError, match="evenly"):
        scan_from_readings(np.ones(3), uneven, stamp_ns=0)


def test_readings_without_a_range_become_nan_and_too_close_ones_are_counted():
    """REP 117: -inf is closer than range_min, +inf no return, NaN an invalid reading. The library
    reads NaN as unusable; only -inf (an obstacle too close to measure) is counted."""
    raw = [1.0, math.nan, math.inf, -math.inf, 0.01, 4.5, 4.0, 0.05, -math.inf]
    readings, too_close = readings_from_scan(_scan(raw))
    np.testing.assert_array_equal(
        readings, [1.0, math.nan, math.nan, math.nan, math.nan, math.nan, 4.0, 0.05, math.nan]
    )
    assert too_close == 2


def test_the_scan_is_not_changed_by_converting_it():
    raw = np.array([1.0, math.inf])
    scan = _scan(raw)
    readings_from_scan(scan)[0][0] = 9.0
    np.testing.assert_array_equal(scan.ranges, [1.0, math.inf])


# ---------------------------------------------------------------------------
# Odometry: wheel travel from two poses, and back
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "travel",
    [
        [0.05, 0.05],  # straight
        [0.04, 0.06],  # turning left
        [-0.05, -0.05],  # reversing: a negative arc length
        [-0.03, -0.01],  # reversing while turning
        [-0.01, 0.01],  # on the spot
        [-1.3e-4, 2.1e-4],  # standing still, encoder noise only
        [0.0, 0.0],
    ],
    ids=["straight", "turning", "reversing", "reversing-turning", "on-the-spot", "noise", "zero"],
)
@pytest.mark.parametrize("heading", [0.0, 2.5, -math.pi + 1e-3, math.pi - 1e-3])
def test_wheel_travel_from_two_odometry_poses_inverts_the_integrator(travel, heading):
    integrator = OdomIntegrator(WHEEL_BASE, [1.0, -2.0, heading])
    before = integrator.pose
    after = integrator.advance(travel)
    recovered = wheel_travel_from_odometry(before, after, WHEEL_BASE)
    np.testing.assert_allclose(recovered, travel, atol=1e-12)


def test_the_integrator_follows_the_unicycle_arc_of_the_simulators_odometry():
    """(left, right) = (0.04, 0.06) is 0.05 m along an arc turning 0.1 rad (wheel base 0.2 m)."""
    integrator = OdomIntegrator(WHEEL_BASE)
    pose = integrator.advance([0.04, 0.06])
    ds, dtheta = WheelOdometry(WHEEL_BASE).increments([0.04, 0.06])
    assert (ds, dtheta) == pytest.approx((0.05, 0.1))
    chord = 0.05 * math.sin(0.05) / 0.05
    np.testing.assert_allclose(pose, [chord * math.cos(0.05), chord * math.sin(0.05), 0.1])
    np.testing.assert_array_equal(integrator.pose, pose)


def test_the_integrator_wraps_its_heading():
    integrator = OdomIntegrator(WHEEL_BASE, [0.0, 0.0, math.pi - 0.01])
    assert integrator.advance([-0.002, 0.002])[2] == pytest.approx(-math.pi + 0.01)


def test_a_sideways_offset_no_arc_makes_is_projected_away():
    """Two poses differ by a sideways step the wheels cannot make: the travel keeps only the
    component along the mid heading (documented in the function)."""
    travel = wheel_travel_from_odometry([0.0, 0.0, 0.0], [0.1, 0.03, 0.0], WHEEL_BASE)
    np.testing.assert_allclose(travel, [0.1, 0.1])


def test_the_travel_does_not_depend_on_the_odometry_frame():
    """The odometry frame starts where the base boots, not at the map's origin."""
    integrator = OdomIntegrator(WHEEL_BASE)
    frame = np.array([2.0, 1.0, 1.2])
    before = integrator.pose
    after = integrator.advance([0.03, 0.05])
    moved = wheel_travel_from_odometry(compose(frame, before), compose(frame, after), WHEEL_BASE)
    np.testing.assert_allclose(moved, [0.03, 0.05], atol=1e-12)


def test_a_pose_between_two_odometry_poses_is_interpolated_with_a_wrapped_heading():
    halfway = interpolate_pose([0.0, 0.0, math.pi - 0.1], [1.0, 2.0, -math.pi + 0.1], 0.5)
    np.testing.assert_allclose(halfway[:2], [0.5, 1.0])
    assert abs(halfway[2]) == pytest.approx(math.pi)
    quarter = interpolate_pose([0.0, 0.0, 0.0], [1.0, 2.0, 0.4], 0.25)
    np.testing.assert_allclose(quarter, [0.25, 0.5, 0.1])


# ---------------------------------------------------------------------------
# SE(2), quaternions and covariances
# ---------------------------------------------------------------------------


def test_map_to_odom_composed_with_odom_to_base_is_the_slam_pose():
    slam_pose = np.array([3.0, 1.5, 2.0])
    odom_pose = np.array([-0.4, 0.7, -2.9])
    map_to_odom = compose(slam_pose, invert(odom_pose))
    np.testing.assert_allclose(compose(map_to_odom, odom_pose), slam_pose, atol=1e-12)


def test_composing_rotates_the_second_translation_by_the_first_heading():
    np.testing.assert_allclose(
        compose([1.0, 0.0, math.pi / 2.0], [1.0, 0.0, 0.0]), [1.0, 1.0, math.pi / 2.0], atol=1e-12
    )
    np.testing.assert_allclose(compose([1.0, 2.0, 0.3], invert([1.0, 2.0, 0.3])), 0.0, atol=1e-12)


@pytest.mark.parametrize("yaw", [0.0, 0.5, -2.0, math.pi - 1e-9, -math.pi])
def test_a_yaw_round_trips_through_its_quaternion(yaw):
    x, y, z, w = yaw_to_quaternion(yaw)
    assert (x, y) == (0.0, 0.0) and z * z + w * w == pytest.approx(1.0)
    assert float(wrap_angle(quaternion_to_yaw(x, y, z, w) - yaw)) == pytest.approx(0.0, abs=1e-9)


def test_a_quaternion_about_z_is_half_the_yaw():
    np.testing.assert_allclose(yaw_to_quaternion(math.pi / 2.0), [0.0, 0.0, 0.5**0.5, 0.5**0.5])


def test_the_pose_covariance_puts_x_y_and_yaw_on_rows_0_1_and_5():
    covariance = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    full = pose_covariance_6x6(covariance).reshape(6, 6)
    np.testing.assert_array_equal(full[np.ix_([0, 1, 5], [0, 1, 5])], covariance)
    assert full.sum() == covariance.sum()
    assert pose_covariance_6x6(covariance).shape == (36,)


# ---------------------------------------------------------------------------
# The occupancy grid's cells
# ---------------------------------------------------------------------------


def test_grid_cells_are_row_major_from_the_origin_unknown_minus_one_else_percent():
    """nav_msgs/OccupancyGrid: data[row * width + col], row 0 at the origin's y, -1 unknown."""
    sensor = lidar(num_beams=4)
    initial = np.zeros((2, 3))
    initial[0, 2] = 2.0  # p = 1 - 1 / (1 + e^2) = 0.8808 -> 88
    initial[1, 0] = -1.0  # p = 0.2689 -> 27
    grid = OccupancyGrid(sensor, (2, 3), 0.05, LIDAR_LOG_ODDS, origin=(-1.0, 0.5), log_odds=initial)
    cells = grid_cells(grid)
    assert (cells.width, cells.height, cells.resolution, cells.origin) == (3, 2, 0.05, (-1.0, 0.5))
    assert cells.cells.dtype == np.int8
    np.testing.assert_array_equal(cells.cells, [-1, -1, 88, 27, -1, -1])
