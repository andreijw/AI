"""The sim bridge node: :class:`~rl_ros.sim_robot.SimRobot` as a robot on ROS 2 topics.

Every ``period`` the timer ticks the robot (:func:`~rl_ros.sim_robot.seeded_robot` on the
exploration comparison's layout ``layout_seed``), stamped with the node's clock, and publishes:

- ``scan`` (``sensor_msgs/LaserScan`` in ``laser``, float32; reliable, depth 1: every
  subscriber accepts it, a best-effort one such as the navigator's too),
- ``odom`` (``nav_msgs/Odometry``, ``odom -> base_link``; reliable, depth 10) and the same
  transform on TF,
- ``sim/true_pose`` (``geometry_msgs/PoseStamped`` in ``map``: the world frame is the map frame,
  since the navigator is given the exact start), for display and checks only.

``cmd_vel`` (``geometry_msgs/Twist``, depth 1) is the robot's command, clamped, and zero once
``cmd_timeout`` has passed since the last one. The robot runs in real time on the node's clock;
there is no ``/clock``.

Parameters: ``layout_seed`` (12000) and :class:`~rl_ros.sim_robot.SimRobotParams`'s fields.
"""

from typing import Any

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from rl_ros.navigator_core import MAP_FRAME
from rl_ros.nodes import conversions
from rl_ros.nodes.parameters import declare, declare_fields
from rl_ros.nodes.spin import run
from rl_ros.sim_robot import SimRobotParams, seeded_robot

#: The layout when none is given: the first of the exploration comparison's tuning set.
DEFAULT_LAYOUT = 12000


class SimBridgeNode(Node):
    """The sim bridge (see the module docstring); ``kwargs`` go to ``rclpy.node.Node``."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("sim_bridge", **kwargs)
        seed = declare(self, "layout_seed", DEFAULT_LAYOUT)
        self.robot = seeded_robot(seed, SimRobotParams(**declare_fields(self, SimRobotParams)))
        self._scan = self.create_publisher(LaserScan, "scan", 1)
        self._odom = self.create_publisher(Odometry, "odom", 10)
        self._true_pose = self.create_publisher(PoseStamped, "sim/true_pose", 10)
        self._tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 1)
        self.create_timer(self.robot.params.period, self._on_timer)
        self._collided = False
        self.get_logger().info(f"layout {seed}")

    def _now(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.robot.on_cmd_vel(float(msg.linear.x), float(msg.angular.z), self._now())

    def _on_timer(self) -> None:
        now = self._now()
        tick = self.robot.tick(now)
        self._odom.publish(conversions.odom_msg(tick.odom, "odom", "base_link"))
        self._tf.sendTransform(conversions.transform_msg(tick.odom.pose, "odom", "base_link", now))
        self._scan.publish(conversions.scan_msg(tick.scan, "laser"))
        self._true_pose.publish(conversions.pose_stamped_msg(tick.true_pose, MAP_FRAME, now))
        if tick.collided and not self._collided:
            self.get_logger().warning("the robot collided")
        self._collided = self.robot.collided


def main(args: list[str] | None = None) -> None:
    """``ros2 run rl_ros_bringup sim_bridge``."""
    run(SimBridgeNode, args)
