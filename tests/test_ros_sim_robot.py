"""rl_ros.sim_robot: the navigation simulator run as a robot that takes velocity commands and
publishes a scan and odometry each period, with no ROS.

Runs with ``--noconftest`` (no tests/helpers.py import), as the Packages job's NumPy-floor leg runs it.
"""

import math

import numpy as np
import pytest

from rl_navigation.sim import Arena, WheelOdometry, lidar
from rl_navigation.sim.world import MAX_TURN_PER_STEP
from rl_ros.convert import OdomIntegrator, readings_from_scan, sensor_from_scan
from rl_ros.sim_robot import SimRobot, SimRobotParams

MS = 1_000_000
ARENA = Arena(5.0, 5.0)
START = (1.0, 2.5, 0.0)
EXACT = WheelOdometry(noise_per_metre=0.0)


def _robot(params=None, seed=3, start=START, arena=ARENA, odometry=EXACT, sensor=None):
    rngs = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    return SimRobot(
        arena,
        start,
        lidar(num_beams=36, noise_std=0.0) if sensor is None else sensor,
        SimRobotParams() if params is None else params,
        *rngs,
        odometry=odometry,
    )


def test_the_first_tick_reads_a_scan_at_the_start_and_odometry_at_its_origin():
    robot = _robot()
    tick = robot.tick(now_ns=0)
    assert tick.scan.stamp_ns == tick.odom.stamp_ns == 0
    np.testing.assert_array_equal(tick.odom.pose, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(tick.true_pose, START)
    readings, _ = readings_from_scan(tick.scan)
    assert readings[0] == pytest.approx(4.0), "beam 0 looks along +x at the wall 4 m away"
    assert sensor_from_scan(tick.scan).num_readings == 36


def test_a_command_drives_one_period_and_the_odometry_follows_the_wheels():
    robot = _robot()
    robot.tick(now_ns=0)
    robot.on_cmd_vel(0.4, 1.0, now_ns=10 * MS)
    tick = robot.tick(now_ns=100 * MS)
    expected = OdomIntegrator(0.2).advance(EXACT.wheel_travel(0.4, 1.0, 0.1))
    np.testing.assert_allclose(tick.odom.pose, expected, atol=1e-12)
    np.testing.assert_allclose(tick.true_pose[:2] - START[:2], expected[:2], atol=1e-12)


def test_a_command_beyond_the_limits_is_clamped():
    robot = _robot(SimRobotParams(v_max=0.5, omega_max=2.0))
    robot.tick(now_ns=0)
    robot.on_cmd_vel(3.0, -9.0, now_ns=0)
    tick = robot.tick(now_ns=100 * MS)
    expected = OdomIntegrator(0.2).advance(EXACT.wheel_travel(0.5, -2.0, 0.1))
    np.testing.assert_allclose(tick.odom.pose, expected, atol=1e-12)


def test_a_stale_command_stops_the_robot_at_cmd_timeout():
    robot = _robot(SimRobotParams(cmd_timeout=0.5))
    robot.tick(now_ns=0)
    robot.on_cmd_vel(0.3, 0.0, now_ns=0)
    poses = [robot.tick(now_ns=t * MS).true_pose for t in (100, 200, 300, 400, 499, 500, 600)]
    moves = [float(np.hypot(*(b[:2] - a[:2]))) for a, b in zip(poses, poses[1:], strict=False)]
    assert moves[:4] == pytest.approx([0.03] * 4), "the command stands until the timeout"
    assert moves[4:] == [0.0, 0.0], "then the robot stops"


@pytest.mark.parametrize("command", [(math.nan, 0.0), (0.3, math.inf), (-math.inf, math.nan)])
def test_a_command_that_is_not_finite_stops_the_robot_and_is_counted(command):
    """NaN passes np.clip: it would latch a collision and make the odometry NaN for good."""
    robot = _robot()
    robot.tick(now_ns=0)
    robot.on_cmd_vel(0.3, 0.0, now_ns=0)
    before = robot.tick(now_ns=100 * MS)
    robot.on_cmd_vel(*command, now_ns=100 * MS)
    after = robot.tick(now_ns=200 * MS)
    np.testing.assert_array_equal(after.true_pose, before.true_pose)
    np.testing.assert_array_equal(after.odom.pose, before.odom.pose)
    assert not robot.collided and robot.dropped["command_not_finite"] == 1


def test_without_a_command_the_robot_stays_put():
    robot = _robot()
    poses = [robot.tick(now_ns=t * MS).true_pose for t in (0, 100, 200)]
    np.testing.assert_array_equal(poses[0], poses[2])


def test_a_collision_leaves_the_robot_where_it_was_and_is_latched():
    robot = _robot(start=(4.88, 2.5, 0.0))  # 0.12 m from the wall: one 0.05 m step hits it
    robot.tick(now_ns=0)
    robot.on_cmd_vel(0.5, 0.0, now_ns=0)
    tick = robot.tick(now_ns=100 * MS)
    assert tick.collided and robot.collided
    np.testing.assert_array_equal(tick.true_pose, [4.88, 2.5, 0.0])
    robot.on_cmd_vel(-0.5, 0.0, now_ns=100 * MS)
    tick = robot.tick(now_ns=200 * MS)
    assert not tick.collided and robot.collided, "latched"


def test_the_same_seeds_give_the_same_stream():
    def run(seed):
        robot = _robot(seed=seed, odometry=WheelOdometry(), sensor=lidar(num_beams=36))
        robot.tick(now_ns=0)
        robot.on_cmd_vel(0.3, 0.5, now_ns=0)
        tick = robot.tick(now_ns=100 * MS)
        return tick.scan.ranges, tick.odom.pose

    for a, b in zip(run(5), run(5), strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(run(5)[0], run(6)[0])


def test_a_turn_rate_the_simulators_collision_check_cannot_follow_is_refused():
    """World.step refuses more than MAX_TURN_PER_STEP (0.5 rad) in one step."""
    assert MAX_TURN_PER_STEP == 4.0 * 0.125
    SimRobotParams(omega_max=4.0, period=0.125)
    with pytest.raises(ValueError, match="MAX_TURN_PER_STEP"):
        SimRobotParams(omega_max=4.0, period=0.13)


@pytest.mark.parametrize("field", ["v_max", "omega_max", "period", "cmd_timeout", "wheel_base"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_the_params_refuse_values_that_are_not_positive(field, value):
    with pytest.raises(ValueError, match=field):
        SimRobotParams(**{field: value})


def test_the_robot_refuses_odometry_of_another_wheel_base():
    with pytest.raises(ValueError, match="wheel_base"):
        _robot(SimRobotParams(wheel_base=0.3))
