"""rl_ros.nodes under ROS 2: the message conversions, and the navigator and sim bridge nodes over
real topics, each test on its own context and SingleThreadedExecutor.

Skipped where rclpy is not installed (the .venv and CI): it comes from apt with ROS 2 Jazzy.
Runs with ``--noconftest`` (no tests/helpers.py import, which needs Gymnasium), as TESTING.md
``ROS-1`` runs it. The domain is ``ROS_DOMAIN_ID``, or 77 when unset.
"""

import dataclasses
import importlib.util
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path as FilePath
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry, Path  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from rl_navigation.planning import Command  # noqa: E402
from rl_navigation.sim import Arena, lidar  # noqa: E402
from rl_ros.convert import scan_from_readings, yaw_to_quaternion  # noqa: E402
from rl_ros.messages import Goal, GridCells, Odom  # noqa: E402
from rl_ros.navigator_core import NavigatorCoreParams  # noqa: E402
from rl_ros.nodes import conversions  # noqa: E402
from rl_ros.nodes.navigator import NODE_PARAMETERS, NavigatorNode  # noqa: E402
from rl_ros.nodes.sim_bridge import DEFAULT_LAYOUT, SimBridgeNode  # noqa: E402
from rl_ros.sim_robot import SimRobot, SimRobotParams, seeded_layout  # noqa: E402

BRINGUP = FilePath(__file__).resolve().parents[1] / "ros2" / "rl_ros_bringup"
CONFIG = BRINGUP / "config"
DOMAIN = int(os.environ.get("ROS_DOMAIN_ID", "77"))
NS = 1_000_000_000
ARENA = Arena(5.0, 5.0)
START = (1.0, 2.5, 0.0)
LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)


@pytest.fixture
def ros():
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    executor = SingleThreadedExecutor(context=context)
    nodes = []

    def add(node):
        executor.add_node(node)
        nodes.append(node)
        return node

    yield SimpleNamespace(context=context, executor=executor, add=add)
    for node in nodes:
        executor.remove_node(node)
        node.destroy_node()
    executor.shutdown()
    rclpy.shutdown(context=context)


def _spin_until(executor, done, timeout=3.0):
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.01)
    return done()


def _spin_for(executor, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.01)


def _navigator(ros, **params):
    """A navigator node on ARENA from START. The harness stamps with the wall clock but moves
    the robot a full period per step, so the odometry-jump margin is widened."""
    values = {
        "mode": "explore",
        "start_pose": list(START),
        "arena_size": [ARENA.width, ARENA.height],
        "jump_margin": 1.0,
        **params,
    }
    overrides = [Parameter(name, value=value) for name, value in values.items()]
    return ros.add(NavigatorNode(context=ros.context, parameter_overrides=overrides))


class Harness:
    """The robot side of the navigator's topics: a SimRobot published as /odom and /scan, its
    commands taken from /cmd_vel; also records /navigator/status and /tf."""

    def __init__(self, ros):
        self.ros = ros
        self.node = ros.add(Node("harness", context=ros.context))
        self.scan_pub = self.node.create_publisher(LaserScan, "scan", 10)
        self.odom_pub = self.node.create_publisher(Odometry, "odom", 10)
        self.goal_pub = self.node.create_publisher(PoseStamped, "goal_pose", 1)
        self.twists, self.statuses, self.map_to_odom = [], [], []
        self.node.create_subscription(Twist, "cmd_vel", self._on_twist, 10)
        self.node.create_subscription(String, "navigator/status", self._on_status, LATCHED)
        self.node.create_subscription(TFMessage, "tf", self._on_tf, 100)
        rngs = np.random.default_rng(1), np.random.default_rng(2)
        self.robot = SimRobot(ARENA, START, lidar(num_beams=90), SimRobotParams(), *rngs)

    def _on_twist(self, msg):
        self.twists.append((time.monotonic(), Command(msg.linear.x, msg.angular.z)))

    def _on_status(self, msg):
        self.statuses.append(msg.data)

    def _on_tf(self, msg):
        for transform in msg.transforms:
            if (transform.header.frame_id, transform.child_frame_id) == ("map", "odom"):
                stamp = conversions.stamp_ns(transform.header.stamp)
                self.map_to_odom.append((stamp, self.now()))

    def now(self):
        return self.node.get_clock().now().nanoseconds

    def step(self):
        """One robot period: publish its odometry and scan, wait for a twist and drive it."""
        now = self.now()
        tick = self.robot.tick(now)
        self.true_pose = tick.true_pose
        self.odom_pub.publish(conversions.odom_msg(tick.odom, "odom", "base_link"))
        self.scan_sent = time.monotonic()
        self.scan_pub.publish(conversions.scan_msg(tick.scan, "laser"))
        count = len(self.twists)
        assert _spin_until(self.ros.executor, lambda: len(self.twists) > count)
        command = self.twists[-1][1]
        self.robot.on_cmd_vel(command.v, command.omega, now)
        return command

    def drive_until_moving(self, steps=60):
        return any(self.step() != Command(0.0, 0.0) for _ in range(steps))

    def zero_after(self, since):
        """Seconds from ``since`` (monotonic) to the first zero twist received after it, or None."""
        late = [t for t, command in self.twists if t >= since and command == Command(0.0, 0.0)]
        return late[0] - since if late else None


NAVIGATOR_ARGS = {
    "mode": "explore",
    "start_pose": "[1.0, 2.5, 0.0]",
    "arena_size": "[5.0, 5.0]",
    "jump_margin": "1.0",
}


def _navigator_process(code="from rl_ros.nodes.navigator import main", **params):
    """The navigator's ``main`` in its own process, started as a background job of a script is
    (SIGINT ignored); ``code`` may patch it first."""
    arguments = [f"{name}:={value}" for name, value in {**NAVIGATOR_ARGS, **params}.items()]
    return subprocess.Popen(
        [sys.executable, "-c", f"import sys\n{code}\nmain(sys.argv[1:])", "--ros-args"]
        + [a for argument in arguments for a in ("-p", argument)],
        env={**os.environ, "ROS_DOMAIN_ID": str(DOMAIN)},
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait(ros, process, timeout=5.0):
    """Spin until ``process`` exits; its return code."""
    _spin_until(ros.executor, lambda: process.poll() is not None, timeout)
    if process.poll() is None:
        process.kill()
    return process.wait()


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------


def test_a_stamp_round_trips_through_its_seconds_and_nanoseconds():
    stamp = conversions.to_stamp(3 * NS + 250)
    assert (stamp.sec, stamp.nanosec) == (3, 250)
    assert conversions.stamp_ns(Time(sec=7, nanosec=999_999_999)) == 7 * NS + 999_999_999


def test_a_laser_scan_message_becomes_a_scan_in_float64():
    msg = LaserScan()
    msg.header.stamp = Time(sec=2, nanosec=5)
    msg.angle_min, msg.angle_increment = -math.pi, math.pi / 2.0
    msg.angle_max = msg.angle_min + 3 * msg.angle_increment
    msg.range_min, msg.range_max = 0.1, 4.0
    msg.ranges = [1.5, math.inf, -math.inf, math.nan]
    scan = conversions.scan_from_msg(msg)
    assert scan.stamp_ns == 2 * NS + 5
    assert (scan.angle_min, scan.angle_increment) == pytest.approx((-math.pi, math.pi / 2.0))
    assert (scan.range_min, scan.range_max) == pytest.approx((0.1, 4.0))
    assert scan.ranges.dtype == np.float64
    np.testing.assert_array_equal(scan.ranges, [1.5, math.inf, -math.inf, math.nan])


def test_a_scan_becomes_a_laser_scan_in_float32_whose_last_angle_is_angle_max():
    sensor = lidar(num_beams=8)
    readings = np.linspace(0.5, 3.0, 8) + 1e-9  # not exactly a float32
    scan = scan_from_readings(readings, sensor, 4 * NS + 1)
    msg = conversions.scan_msg(scan, "laser")
    assert (
        msg.header.frame_id == "laser" and conversions.stamp_ns(msg.header.stamp) == scan.stamp_ns
    )
    assert msg.angle_max == pytest.approx(scan.angle_min + 7 * scan.angle_increment, abs=1e-6)
    np.testing.assert_array_equal(
        np.asarray(msg.ranges), readings.astype(np.float32), "the ranges travel as float32"
    )
    back = conversions.scan_from_msg(msg)
    np.testing.assert_allclose(back.ranges, readings, atol=1e-6)


def test_odometry_and_goal_messages_carry_the_pose():
    odom = Odom(5 * NS, np.array([1.0, -2.0, 2.5]))
    msg = conversions.odom_msg(odom, "odom", "base_link")
    assert (msg.header.frame_id, msg.child_frame_id) == ("odom", "base_link")
    back = conversions.odom_from_msg(msg)
    assert back.stamp_ns == odom.stamp_ns
    np.testing.assert_allclose(back.pose, odom.pose, atol=1e-12)
    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.pose.position.x, goal.pose.position.y = 3.0, 1.5
    assert conversions.goal_from_msg(goal) == Goal("map", 3.0, 1.5)


def test_a_transform_and_a_pose_with_covariance_carry_x_y_and_yaw():
    pose = np.array([0.5, 1.5, -1.0])
    transform = conversions.transform_msg(pose, "map", "odom", 9 * NS)
    assert (transform.header.frame_id, transform.child_frame_id) == ("map", "odom")
    rotation = transform.transform.rotation
    assert (rotation.x, rotation.y, rotation.z, rotation.w) == pytest.approx(
        yaw_to_quaternion(-1.0)
    )
    assert (transform.transform.translation.x, transform.transform.translation.y) == (0.5, 1.5)
    covariance = np.diag([0.01, 0.02, 0.03])
    msg = conversions.pose_with_covariance_msg(pose, covariance, 9 * NS)
    assert msg.header.frame_id == "map"
    assert (
        msg.pose.covariance[0],
        msg.pose.covariance[7],
        msg.pose.covariance[35],
    ) == pytest.approx((0.01, 0.02, 0.03))


def test_grid_cells_become_an_occupancy_grid_in_the_map_frame():
    cells = GridCells(3, 2, 0.05, (-1.0, -0.5), np.array([-1, 0, 100, 50, -1, 7], dtype=np.int8))
    msg = conversions.grid_msg(cells, 3 * NS)
    assert msg.header.frame_id == "map"
    assert (msg.info.width, msg.info.height) == (3, 2)
    assert msg.info.resolution == pytest.approx(0.05)
    assert (msg.info.origin.position.x, msg.info.origin.position.y) == (-1.0, -0.5)
    assert list(msg.data) == [-1, 0, 100, 50, -1, 7]


def test_a_path_and_a_command_become_their_messages():
    msg = conversions.path_msg(np.array([[0.0, 0.0], [1.0, 2.0]]), 3 * NS)
    assert msg.header.frame_id == "map"
    assert [(p.pose.position.x, p.pose.position.y) for p in msg.poses] == [(0.0, 0.0), (1.0, 2.0)]
    twist = conversions.twist_msg(Command(0.3, -1.2))
    assert (twist.linear.x, twist.angular.z) == (0.3, -1.2)


def test_the_parameter_files_hold_the_nodes_defaults():
    """config/*.yaml show every parameter with its default; they must not drift from the code."""
    yaml = pytest.importorskip("yaml")
    navigator = yaml.safe_load((CONFIG / "navigator.yaml").read_text(encoding="utf-8"))
    defaults = {
        field.name: field.default
        for field in dataclasses.fields(NavigatorCoreParams)
        if field.default is not dataclasses.MISSING
    }
    assert navigator == {"navigator": {"ros__parameters": {**defaults, **NODE_PARAMETERS}}}
    bridge = yaml.safe_load((CONFIG / "sim_bridge.yaml").read_text(encoding="utf-8"))
    expected = {"layout_seed": DEFAULT_LAYOUT, **dataclasses.asdict(SimRobotParams())}
    assert bridge == {"sim_bridge": {"ros__parameters": expected}}


# ---------------------------------------------------------------------------
# The navigator node
# ---------------------------------------------------------------------------


def test_the_navigators_parameters_reach_its_core(ros):
    node = _navigator(
        ros,
        mode="navigate",
        wheel_base=0.25,
        v_max=0.4,
        omega_max=1.5,
        control_period=0.2,
        scan_timeout=0.6,
        odom_buffer=2.0,
        jump_margin=0.1,
        goal_radius=0.3,
    )
    assert node.core.params == NavigatorCoreParams(
        start_pose=START,
        arena_size=(5.0, 5.0),
        mode="navigate",
        wheel_base=0.25,
        v_max=0.4,
        omega_max=1.5,
        control_period=0.2,
        scan_timeout=0.6,
        odom_buffer=2.0,
        jump_margin=0.1,
        goal_radius=0.3,
    )


def test_integer_parameters_are_taken_as_floats(ros):
    """-p start_pose:=[1,2,0] and -p v_max:=1 give integers; the nodes take them."""
    node = _navigator(ros, start_pose=[1, 2, 0], arena_size=[5, 5], v_max=1, scan_timeout=1)
    params = node.core.params
    assert (params.start_pose, params.arena_size) == ((1.0, 2.0, 0.0), (5.0, 5.0))
    assert (params.v_max, params.scan_timeout) == (1.0, 1.0)
    assert all(isinstance(v, float) for v in (*params.start_pose, params.v_max))
    bridge = _bridge(ros, v_max=1, cmd_timeout=1)
    assert (bridge.robot.params.v_max, bridge.robot.params.cmd_timeout) == (1.0, 1.0)


@pytest.mark.parametrize("missing", ["start_pose", "arena_size"])
def test_a_missing_start_pose_or_arena_size_is_named(ros, missing):
    values = {"start_pose": list(START), "arena_size": [5.0, 5.0]}
    del values[missing]
    overrides = [Parameter(name, value=value) for name, value in values.items()]
    with pytest.raises(ValueError, match=f"parameter {missing} is required"):
        NavigatorNode(context=ros.context, parameter_overrides=overrides)


def test_a_missing_parameter_ends_main_with_one_line_and_status_2():
    process = subprocess.run(
        [sys.executable, "-c", "from rl_ros.nodes.navigator import main; main([])"],
        env={**os.environ, "ROS_DOMAIN_ID": str(DOMAIN)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 2
    lines = process.stderr.strip().splitlines()
    assert len(lines) == 1 and "start_pose" in lines[0] and "Traceback" not in process.stderr


def test_map_to_odom_follows_the_ros_clock_back_when_it_jumps_back(ros):
    """A bag played with --loop starts its clock again: map -> odom is stamped from it again."""
    _navigator(ros, use_sim_time=True)
    harness = Harness(ros)
    clock = harness.node.create_publisher(Clock, "/clock", 10)

    def tell(seconds):
        clock.publish(Clock(clock=conversions.to_stamp(round(seconds * NS))))

    assert _spin_until(ros.executor, lambda: clock.get_subscription_count() > 0)
    tell(100.0)
    _spin_for(ros.executor, 0.1)
    assert harness.drive_until_moving()
    _spin_for(ros.executor, 0.25)
    assert harness.map_to_odom and harness.map_to_odom[-1][0] > 100 * NS
    harness.map_to_odom.clear()
    tell(50.0)
    _spin_for(ros.executor, 0.35)
    stamps = [stamp for stamp, _ in harness.map_to_odom]
    assert stamps and all(50 * NS < stamp <= 50.1 * NS + 1 for stamp in stamps), stamps


def test_a_scan_and_its_odometry_give_a_twist_and_the_robot_explores(ros):
    _navigator(ros)
    harness = Harness(ros)
    assert isinstance(harness.step(), Command), "a scan and its odometry give a twist"
    assert harness.drive_until_moving(), "the explorer drives off"
    assert _spin_until(ros.executor, lambda: harness.statuses[-1:] == ["exploring"])


def test_no_scan_for_scan_timeout_gives_a_zero_twist_then_and_status_stale(ros):
    """The zero comes scan_timeout after the last scan was received, not at the next tick of the
    control_period timer: with a 5 s period, a tick-driven watchdog would be up to 5 s late."""
    _navigator(ros, scan_timeout=0.3, control_period=5.0)
    harness = Harness(ros)
    assert harness.drive_until_moving()
    assert _spin_until(ros.executor, lambda: harness.zero_after(harness.scan_sent), 6.0)
    waited = harness.zero_after(harness.scan_sent)
    assert 0.3 <= waited < 0.35, f"zero {waited:.3f} s after the last scan was sent (0.305 s here)"
    assert _spin_until(ros.executor, lambda: harness.statuses[-1:] == ["stale"])


def test_the_watchdog_runs_on_a_steady_clock_when_the_ros_clock_stops(ros):
    """On sim time (a bag played with --clock) the ROS clock stops when the bag does: stop still
    wins. No /clock is published here, so the node's ROS time never moves."""
    _navigator(ros, use_sim_time=True, scan_timeout=0.3)
    harness = Harness(ros)
    assert harness.drive_until_moving()
    assert _spin_until(ros.executor, lambda: harness.zero_after(harness.scan_sent), 2.0)
    first = harness.zero_after(harness.scan_sent)
    assert 0.3 <= first < 0.35
    assert _spin_until(ros.executor, lambda: harness.statuses[-1:] == ["stale"])
    _spin_for(ros.executor, 0.35)
    zeros = [
        t for t, c in harness.twists if t > harness.scan_sent + first and c == Command(0.0, 0.0)
    ]
    assert len(zeros) >= 3, "the control_period timer repeats the zero while stale"


@pytest.mark.parametrize("signals", [(signal.SIGINT, signal.SIGINT), (signal.SIGTERM,)])
def test_on_sigint_or_sigterm_the_navigator_sends_a_zero_twist_at_once_and_exits_cleanly(
    ros, signals
):
    """Interrupted while driving; ros2 launch forwards a second SIGINT to a node that had one.
    The zero must be the shutdown's, well before the watchdog's (0.3 s after the last scan)."""
    harness = Harness(ros)
    process = _navigator_process()
    try:
        assert _spin_until(
            ros.executor,
            lambda: harness.scan_pub.get_subscription_count() and harness.statuses,
            10.0,
        ), "the navigator came up"
        assert harness.drive_until_moving()
        signalled = time.monotonic()
        for signum in signals:
            process.send_signal(signum)
            time.sleep(0.01)
        assert _wait(ros, process) == 0, f"a clean exit: {process.stderr.read()}"
    finally:
        if process.poll() is None:
            process.kill()
    _spin_for(ros.executor, 0.1)
    zero = harness.zero_after(signalled)
    assert zero is not None and zero < 0.2, f"the zero came after {zero} s"


def test_an_exception_in_a_callback_sends_a_zero_twist_and_exits_with_an_error(ros):
    harness = Harness(ros)
    code = """from rl_ros import navigator_core
original = navigator_core.NavigatorCore._try_step
moved = []
def _try_step(self, now):
    if moved:
        raise ValueError("boom in a callback")  # not taken for a parameter error
    output = original(self, now)
    if output is not None and output.command != (0.0, 0.0):
        moved.append(True)
    return output
navigator_core.NavigatorCore._try_step = _try_step
from rl_ros.nodes.navigator import main"""
    process = _navigator_process(code)
    try:
        assert _spin_until(
            ros.executor,
            lambda: harness.scan_pub.get_subscription_count() and harness.statuses,
            10.0,
        )
        assert harness.drive_until_moving()
        sent = time.monotonic()
        harness.step()  # this scan raises
        assert _wait(ros, process) != 0
    finally:
        if process.poll() is None:
            process.kill()
    assert "boom in a callback" in process.stderr.read()
    zero = harness.zero_after(sent)
    assert zero is not None and zero < 0.2, "stop wins on the way out"


def test_the_scan_subscription_keeps_only_the_latest_scan_from_any_publisher(ros):
    node = _navigator(ros)
    (scan,) = [s for s in node.subscriptions if s.topic_name == "/scan"]
    assert scan.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT, "a reliable one too"
    assert (scan.qos_profile.history, scan.qos_profile.depth) == (HistoryPolicy.KEEP_LAST, 1)


def test_the_map_is_published_at_most_every_map_period(ros):
    _navigator(ros, map_period=0.5)
    harness = Harness(ros)
    stamps = []
    harness.node.create_subscription(
        OccupancyGrid, "map", lambda m: stamps.append(conversions.stamp_ns(m.header.stamp)), 10
    )
    for _ in range(40):
        harness.step()
        _spin_for(ros.executor, 0.02)
    _spin_for(ros.executor, 0.1)
    gaps = [(b - a) / NS for a, b in zip(stamps, stamps[1:], strict=False)]
    assert len(stamps) >= 2 and min(gaps) >= 0.5 - 0.005, f"{gaps}"


def test_a_late_subscriber_receives_the_map(ros):
    _navigator(ros)
    harness = Harness(ros)
    assert harness.drive_until_moving()
    late = ros.add(Node("late", context=ros.context))
    maps = []
    late.create_subscription(OccupancyGrid, "map", maps.append, LATCHED)
    assert _spin_until(ros.executor, lambda: maps)
    grid = maps[-1]
    assert grid.header.frame_id == "map" and len(grid.data) == grid.info.width * grid.info.height
    assert -1 in grid.data and any(0 <= value <= 100 for value in grid.data)


def test_the_slam_pose_and_the_plan_are_published_in_the_map_frame(ros):
    _navigator(ros)
    harness = Harness(ros)
    listener = ros.add(Node("listener", context=ros.context))
    poses, plans = [], []
    listener.create_subscription(PoseWithCovarianceStamped, "slam/pose", poses.append, 10)
    listener.create_subscription(Path, "plan", plans.append, 10)
    assert harness.drive_until_moving()
    assert _spin_until(ros.executor, lambda: poses and plans)
    assert poses[-1].header.frame_id == plans[-1].header.frame_id == "map"
    position = poses[-1].pose.pose.position
    assert math.hypot(position.x - harness.true_pose[0], position.y - harness.true_pose[1]) < 0.2


def test_map_to_odom_is_republished_from_the_timer_with_the_transform_tolerance(ros):
    _navigator(ros, transform_tolerance=0.1)
    harness = Harness(ros)
    assert harness.drive_until_moving()
    after = harness.now()
    _spin_for(ros.executor, 0.35)  # no scan: only the timer publishes
    later = [(stamp, got) for stamp, got in harness.map_to_odom if got > after + 0.1 * NS]
    assert len(later) >= 2, "republished between scans"
    stamps = [stamp for stamp, _ in later]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)
    ahead = [(stamp - got) / NS for stamp, got in later]
    assert all(0.0 < a <= 0.1 for a in ahead), f"stamped now + transform_tolerance: {ahead}"


def test_a_goal_in_odom_is_rejected_and_one_in_map_is_followed(ros):
    _navigator(ros, mode="navigate")
    harness = Harness(ros)
    goal = PoseStamped()
    goal.header.frame_id = "odom"
    goal.pose.position.x, goal.pose.position.y = 4.0, 2.5
    harness.goal_pub.publish(goal)
    for _ in range(5):
        harness.step()
    assert _spin_until(ros.executor, lambda: harness.statuses[-1:] == ["idle"])
    goal.header.frame_id = "map"
    harness.goal_pub.publish(goal)
    _spin_for(ros.executor, 0.05)
    assert harness.drive_until_moving()
    assert _spin_until(ros.executor, lambda: harness.statuses[-1:] == ["following"])


# ---------------------------------------------------------------------------
# The sim bridge node
# ---------------------------------------------------------------------------


def _bridge(ros, **params):
    values = {"layout_seed": 12000, **params}
    overrides = [Parameter(name, value=value) for name, value in values.items()]
    return ros.add(SimBridgeNode(context=ros.context, parameter_overrides=overrides))


class Listener:
    """Records what the bridge publishes."""

    def __init__(self, ros):
        self.node = ros.add(Node("listener", context=ros.context))
        self.scans, self.odoms, self.true_poses, self.transforms = [], [], [], []
        self.node.create_subscription(LaserScan, "scan", self.scans.append, 10)
        self.node.create_subscription(Odometry, "odom", self.odoms.append, 10)
        self.node.create_subscription(PoseStamped, "sim/true_pose", self.true_poses.append, 10)
        self.node.create_subscription(TFMessage, "tf", self._on_tf, 100)
        self.cmd_pub = self.node.create_publisher(Twist, "cmd_vel", 1)

    def _on_tf(self, msg):
        self.transforms += [(t.header.frame_id, t.child_frame_id) for t in msg.transforms]


def test_the_bridges_parameters_reach_its_robot(ros):
    node = _bridge(ros, period=0.05, cmd_timeout=0.4, v_max=0.3, omega_max=1.0, wheel_base=0.25)
    assert node.robot.params == SimRobotParams(
        v_max=0.3, omega_max=1.0, period=0.05, cmd_timeout=0.4, wheel_base=0.25
    )


def test_the_bridge_publishes_a_scan_odometry_tf_and_the_true_pose_each_period(ros):
    _bridge(ros)
    listener = Listener(ros)
    _spin_for(ros.executor, 0.55)
    stamps = [conversions.stamp_ns(scan.header.stamp) for scan in listener.scans]
    gaps = [(b - a) / NS for a, b in zip(stamps, stamps[1:], strict=False)]
    assert len(stamps) >= 3 and all(0.08 <= gap <= 0.15 for gap in gaps), f"every 0.1 s: {gaps}"
    scan, odom = listener.scans[-1], listener.odoms[-1]
    assert scan.header.frame_id == "laser" and len(scan.ranges) == 360
    assert scan.header.stamp == odom.header.stamp, "scan and odometry of one tick"
    assert (odom.header.frame_id, odom.child_frame_id) == ("odom", "base_link")
    assert ("odom", "base_link") in listener.transforms
    _, start = seeded_layout(12000)
    true_pose = listener.true_poses[-1]
    assert true_pose.header.frame_id == "map"
    assert (true_pose.pose.position.x, true_pose.pose.position.y) == pytest.approx(start[:2])


def test_the_bridge_drives_a_twist_until_cmd_timeout(ros):
    _bridge(ros, cmd_timeout=0.5)
    listener = Listener(ros)
    _spin_for(ros.executor, 0.15)
    twist = Twist()
    twist.linear.x = 0.2
    listener.cmd_pub.publish(twist)
    _spin_for(ros.executor, 1.0)
    xs = [conversions.odom_from_msg(msg).pose[0] for msg in listener.odoms]
    assert xs[-1] > 0.05, "the twist drove the robot"
    assert xs[-1] == xs[-2] == xs[-3], "and it stopped at cmd_timeout"
    assert xs[-1] <= 0.2 * (0.5 + 0.1) + 1e-6


# ---------------------------------------------------------------------------
# sim.launch.py
# ---------------------------------------------------------------------------


def _launch_file():
    spec = importlib.util.spec_from_file_location(
        "sim_launch", BRINGUP / "launch" / "sim.launch.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_launch_gives_the_navigator_the_layouts_start_and_size_and_sim_time_only():
    launch = _launch_file()
    arena, start = seeded_layout(12001)
    parameters = launch.node_parameters(12001, "navigate", use_sim_time=True)
    assert parameters["navigator"] == {
        "mode": "navigate",
        "start_pose": list(start),
        "arena_size": [arena.width, arena.height],
        "use_sim_time": True,
    }
    assert parameters["sim_bridge"] == {"layout_seed": 12001}, "the bridge is the clock"
    assert parameters["base_link_to_laser"] == parameters["rviz2"] == {"use_sim_time": True}


def test_the_launch_builds_its_four_nodes_with_those_parameters(monkeypatch):
    launch = _launch_file()
    ament = pytest.importorskip("ament_index_python.packages")
    try:
        ament.get_package_share_directory("rl_ros_bringup")
    except ament.PackageNotFoundError:
        pytest.skip("rl_ros_bringup is not built (TESTING.md ROS-1)")
    from launch import LaunchContext

    asked = []
    real = launch.node_parameters
    monkeypatch.setattr(
        launch, "node_parameters", lambda *a, **k: asked.append((a, k)) or real(*a, **k)
    )
    context = LaunchContext()
    configurations = {"mode": "explore", "layout_seed": "12002", "use_sim_time": "True"}
    context.launch_configurations.update({**configurations, "rviz": "false", "bridge": "true"})
    nodes = launch.nodes(context)
    assert asked == [((12002, "explore"), {"use_sim_time": True})]
    assert [(n.node_package, n.node_executable) for n in nodes] == [
        ("rl_ros_bringup", "navigator"),
        ("rl_ros_bringup", "sim_bridge"),
        ("tf2_ros", "static_transform_publisher"),
        ("rviz2", "rviz2"),
    ]
