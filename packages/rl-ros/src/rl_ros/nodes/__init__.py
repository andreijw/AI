"""The ROS 2 nodes: thin ``rclpy`` shells over :mod:`rl_ros`'s cores.

The only modules of the repository that import ROS (``rclpy``, the message packages and
``tf2_ros``, all from apt, never from pip): ``scripts/release.py``'s ``smoke`` skips them, and
their tests (tests/test_ros_nodes.py) run where ROS 2 Jazzy is installed.
"""
