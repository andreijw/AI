"""The navigator node: :class:`~rl_ros.navigator_core.NavigatorCore` on ROS 2 topics.

Every rule (pairing odometry with the scan, the watchdog, goals, lost) is the core's; this shell
only copies messages in and out, on one ``SingleThreadedExecutor`` (its callbacks never
overlap). A message's receipt time, the watchdog's timer and the map's rate come from a steady
clock, so stop wins even when the ROS clock stops (``use_sim_time`` with a bag that has ended);
what is published is stamped with ROS time.

=====================  ======================================  ==========================
Topic                  Type                                    QoS
=====================  ======================================  ==========================
``scan`` (in)          ``sensor_msgs/LaserScan``               best effort, depth 1
``odom`` (in)          ``nav_msgs/Odometry``                   reliable, depth 10
``goal_pose`` (in)     ``geometry_msgs/PoseStamped`` in map    reliable, depth 1
``cmd_vel``            ``geometry_msgs/Twist``                 reliable, depth 1
``map``                ``nav_msgs/OccupancyGrid``              reliable, transient local
``slam/pose``          ``geometry_msgs/PoseWithCovarianceStamped``  reliable, depth 10
``plan``               ``nav_msgs/Path``                       reliable, depth 1
``navigator/status``   ``std_msgs/String``                     reliable, transient local
TF                     ``map -> odom``                         tf2
=====================  ======================================  ==========================

- **The scan's queue is depth 1, best effort** (it accepts a reliable publisher too): a scan that
  arrives while a step runs replaces the waiting one, and the wheel travel spans what was dropped.
- **``cmd_vel``** carries each stepped scan's command, and the watchdog's zero: a one-shot timer
  fires at the last stepped scan's receipt plus ``scan_timeout``, then the ``control_period``
  timer repeats the zero until a scan steps again.
- **``map -> odom``** is stamped ``now + transform_tolerance`` and republished from the timer, so
  ``odom -> base_link`` (at the odometry's rate) can be looked up in ``map`` between scans.
- **``map``** is the SLAM grid, on change and at most every ``map_period`` seconds.
- **``navigator/status``** on change: ``starting``, ``idle``, ``following``, ``no_path``,
  ``reached`` (navigate), ``exploring``, ``complete``, ``timeout`` (explore), ``stale`` or
  ``lost``.

Parameters: :class:`~rl_ros.navigator_core.NavigatorCoreParams`'s fields (``start_pose`` and
``arena_size`` have no default), ``transform_tolerance`` (0.1 s) and ``map_period`` (1.0 s).
"""

import statistics
import time
from typing import Any

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from rl_ros.convert import grid_cells, nanoseconds
from rl_ros.navigator_core import STOP, NavigatorCore, NavigatorCoreParams, StepOutput
from rl_ros.nodes import conversions
from rl_ros.nodes.parameters import declare, declare_fields
from rl_ros.nodes.spin import run

#: ``scan``'s subscription: the latest scan only. ``qos_profile_sensor_data`` keeps 5.
SCAN_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)
#: ``map`` and ``navigator/status``: a late subscriber (RViz) gets the last one.
LATCHED_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
#: The node's own parameters, beside the core's.
NODE_PARAMETERS = {"transform_tolerance": 0.1, "map_period": 1.0}
#: The watchdog's shortest wait, so that a deadline already passed still fires (1 ms).
MIN_WAIT_NS = 1_000_000
#: Stepped scans between two step-time reports in the log.
STEP_REPORT = 100


class NavigatorNode(Node):
    """The navigator (see the module docstring); ``kwargs`` go to ``rclpy.node.Node``."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("navigator", **kwargs)
        self.core = NavigatorCore(NavigatorCoreParams(**declare_fields(self, NavigatorCoreParams)))
        node_params = {name: declare(self, name, value) for name, value in NODE_PARAMETERS.items()}
        self._tolerance_ns = nanoseconds(node_params["transform_tolerance"])
        self._map_period_ns = nanoseconds(node_params["map_period"])

        self._cmd_vel = self.create_publisher(Twist, "cmd_vel", 1)
        self._map = self.create_publisher(OccupancyGrid, "map", LATCHED_QOS)
        self._pose = self.create_publisher(PoseWithCovarianceStamped, "slam/pose", 10)
        self._plan = self.create_publisher(Path, "plan", 1)
        self._status = self.create_publisher(String, "navigator/status", LATCHED_QOS)
        self._tf = TransformBroadcaster(self)
        self.create_subscription(LaserScan, "scan", self._on_scan, SCAN_QOS)
        self.create_subscription(Odometry, "odom", self._on_odometry, 10)
        self.create_subscription(PoseStamped, "goal_pose", self._on_goal, 1)
        # Receipt times, the watchdog and the map's rate run on a steady clock, so that stop wins
        # even when the ROS clock stops (use_sim_time with a bag that has ended); stamps are ROS
        # time.
        self._steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(self.core.params.control_period, self._on_timer, clock=self._steady)
        # The watchdog's zero, at the last stepped scan's receipt plus scan_timeout exactly.
        self._watchdog = self.create_timer(
            self.core.params.scan_timeout, self._on_watchdog, clock=self._steady, autostart=False
        )

        self._map_to_odom: np.ndarray | None = None
        self._tf_stamp = -1
        self._ros_now = -1  # the last ROS time read, to see it jump back (a bag's --loop)
        self._published_status: str | None = None
        self._published_path: np.ndarray | None = None
        self._map_version: int | None = None  # the SLAM map's version at the last step
        self._map_sent: int | None = None  # the version last published
        self._map_sent_ns: int | None = None
        self._step_times: list[float] = []
        self._publish_status()

    def _now(self) -> int:
        """Receipt time: steady, for the core's watchdog and waits."""
        return int(self._steady.now().nanoseconds)

    def _stamp(self) -> int:
        """ROS time, for what is published. When it jumps back, ``map -> odom`` starts again."""
        stamp = int(self.get_clock().now().nanoseconds)
        if stamp < self._ros_now:
            self._tf_stamp = -1
        self._ros_now = stamp
        return stamp

    def _on_scan(self, msg: LaserScan) -> None:
        now = self._now()
        started = time.perf_counter()
        output = self.core.on_scan(conversions.scan_from_msg(msg), now)
        if output is not None:
            self._step_times.append(time.perf_counter() - started)
            self._publish(output)

    def _on_odometry(self, msg: Odometry) -> None:
        now = self._now()
        output = self.core.on_odometry(conversions.odom_from_msg(msg), now)
        if output is not None:
            self._publish(output)

    def _on_goal(self, msg: PoseStamped) -> None:
        goal = conversions.goal_from_msg(msg)
        refused = self.core.on_goal(goal)
        if refused is None:
            self.get_logger().info(f"goal ({goal.x:.2f}, {goal.y:.2f})")
        else:
            self.get_logger().warning(refused)

    def _on_timer(self) -> None:
        now = self._now()
        command = self.core.on_tick(now)
        if command is not None:
            self._cmd_vel.publish(conversions.twist_msg(command))
        self._publish_map_to_odom()
        self._publish_map()
        warning = self.core.period_warning()
        if warning is not None:
            self.get_logger().warning(warning, throttle_duration_sec=10.0)

    def _on_watchdog(self) -> None:
        self._watchdog.cancel()
        command = self.core.on_tick(self._now())
        if command is None:  # woke early: wait for the rest
            self._arm_watchdog()
            return
        self._cmd_vel.publish(conversions.twist_msg(command))
        self._publish_status()

    def _arm_watchdog(self) -> None:
        deadline = self.core.watchdog_deadline()
        if deadline is None:
            return
        self._watchdog.timer_period_ns = max(deadline - self._now(), MIN_WAIT_NS)
        self._watchdog.reset()

    def _publish(self, output: StepOutput) -> None:
        self._cmd_vel.publish(conversions.twist_msg(output.command))
        self._arm_watchdog()
        self._pose.publish(
            conversions.pose_with_covariance_msg(output.pose, output.covariance, output.stamp_ns)
        )
        path = np.zeros((0, 2)) if output.path is None else output.path
        if self._published_path is None or not np.array_equal(path, self._published_path):
            self._plan.publish(conversions.path_msg(path, output.stamp_ns))
            self._published_path = path
        self._map_to_odom = output.map_to_odom
        self._map_version = output.map_version
        self._publish_map_to_odom()
        self._publish_map()
        self._publish_status()
        self._report_step_times()

    def _publish_status(self) -> None:
        status = self.core.status
        if status != self._published_status:
            self._status.publish(String(data=status))
            self._published_status = status
            self.get_logger().info(f"status {status}")

    def _publish_map_to_odom(self) -> None:
        stamp = self._stamp() + self._tolerance_ns
        if self._map_to_odom is None or stamp <= self._tf_stamp:
            return
        self._tf.sendTransform(conversions.transform_msg(self._map_to_odom, "map", "odom", stamp))
        self._tf_stamp = stamp

    def _publish_map(self) -> None:
        # The rate is measured when published (a step's receipt time is up to its run earlier).
        now = self._now()
        grid = self.core.grid
        if grid is None or self._map_version is None or self._map_version == self._map_sent:
            return
        if self._map_sent_ns is not None and now - self._map_sent_ns < self._map_period_ns:
            return
        self._map.publish(conversions.grid_msg(grid_cells(grid), self._stamp()))
        self._map_sent, self._map_sent_ns = self._map_version, now

    def _report_step_times(self) -> None:
        if len(self._step_times) < STEP_REPORT:
            return
        times = self._step_times
        self.get_logger().info(
            f"step time over {len(times)} scans: median {statistics.median(times) * 1e3:.1f} ms, "
            f"max {max(times) * 1e3:.1f} ms; dropped so far {dict(self.core.dropped) or 'none'}"
        )
        self._step_times = []

    def stop(self) -> None:
        """Publish a zero command (on shutdown: stop wins)."""
        self._cmd_vel.publish(conversions.twist_msg(STOP))


def main(args: list[str] | None = None) -> None:
    """``ros2 run rl_ros_bringup navigator``: a zero command on the way out (stop wins)."""
    run(NavigatorNode, args, on_stop=NavigatorNode.stop)
