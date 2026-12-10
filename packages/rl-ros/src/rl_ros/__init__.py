"""The ROS 2 side of the navigation library, with its logic in plain Python.

- :mod:`~rl_ros.messages`: frozen dataclasses shaped like the ROS messages the nodes exchange
  (a laser scan, an odometry pose, a goal, an occupancy grid), in float64.
- :mod:`~rl_ros.convert`: between those and the library's arrays: a scan's sensor model and
  readings, wheel travel from two odometry poses and back (:class:`~rl_ros.convert.OdomIntegrator`),
  a grid's cells, quaternions, covariances and the ``map -> odom`` transform.
- :mod:`~rl_ros.navigator_core`: :class:`~rl_ros.navigator_core.NavigatorCore`, the navigator
  node's logic over :mod:`rl_navigation.autonomy`, which never reads a clock.
- :mod:`~rl_ros.sim_robot`: :class:`~rl_ros.sim_robot.SimRobot`, the simulator as a robot, and
  the exploration comparison's layouts for it (:func:`~rl_ros.sim_robot.seeded_robot`).

None of them imports rclpy or a message package (they come from apt, not pip), so they run and are
tested wherever NumPy and ``rl-navigation`` are installed. :mod:`rl_ros.nodes` holds the ROS 2
nodes over them, the only modules that import ROS. Importing ``rl_ros`` imports nothing.
"""

__version__ = "0.1.0"
