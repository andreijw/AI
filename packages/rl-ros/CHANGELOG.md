# Changelog

What changed in `rl-ros`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [0.1.0]

### Added

- The first release: the logic of the ROS 2 navigation nodes in plain Python, with no rclpy import (the nodes come
  in a later release). `rl_ros.messages` (`Scan`, `Odom`, `Goal`, `GridCells`: float64 dataclasses shaped like the
  ROS messages, stamps in integer nanoseconds); `rl_ros.convert` (scans to and from a `RangeSensor` and readings,
  odometry to `(left, right)` wheel travel and back with `OdomIntegrator`, SE(2) `compose`, `invert` and
  `interpolate_pose`, quaternions, the pose covariance, occupancy grids as `nav_msgs/OccupancyGrid` cells);
  `rl_ros.navigator_core.NavigatorCore` (runs `SlamNavigator` with a goal or `SlamExplorer` on scans and odometry;
  pairs each scan with the odometry pose at its stamp; a watchdog from the receipt of the last scan it stepped;
  statuses `starting`, `idle`, `following`, `no_path`, `reached`, `exploring`, `stale`, `lost`, `complete` and
  `timeout`; an odometry jump is lost, latched);
  `rl_ros.sim_robot.SimRobot` (the navigation simulator as a robot behind the `Robot` protocol: velocity commands
  in, a scan and odometry out each period, commands clamped and stopped after `cmd_timeout`). Requires NumPy and
  `rl-navigation` 0.3.
