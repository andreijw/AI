# Changelog

What changed in `rl-ros`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [Unreleased]

### Fixed

- A restarted base is caught as an odometry jump after a long gap too. The time in the jump allowance (`v_max` times
  the time since the last odometry, plus `jump_margin`) is capped at `scan_timeout + control_period`, the longest the
  navigator keeps a command in force without odometry: 0.25 m after any gap with the defaults. Before, a 6.2 s outage
  allowed 3.2 m, and a simulated bridge restarted 2.2 m from where it stopped got four turn commands before `lost`
  (TESTING.md `ROS-3`). After a long gap `jump_margin` must also cover the base's stopping distance.

### Changed

- With `rl-navigation`'s SLAM map now 2.5 cm by default, the navigator publishes a `/map` of four times the cells
  for the same area (280 by 280 cells, 78.5 KB a message, for the simulated layout 12000). `map_period` (1.0 s) still
  holds its republish rate to at most once a second: 0.96 to 0.98 Hz while exploring on the Jetson (TESTING.md `ROS-2`).

## [0.1.0] - 2026-12-14

### Added

- The first release: the logic of the ROS 2 navigation nodes in plain Python, with no rclpy import outside
  `rl_ros.nodes` (below). `rl_ros.messages` (`Scan`, `Odom`, `Goal`, `GridCells`: float64 dataclasses shaped like the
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
- `NavigatorCoreParams.last_resort` (a parameter of the `navigator` node, default false): whether the explore mode may
  squeeze through gaps its map draws too narrow before it reports `complete`
  (`rl_navigation.planning.ExplorerParams.last_resort_area`).
- `rl_ros.nodes`: the ROS 2 Jazzy nodes, `navigator` (`NavigatorCore` on `/scan` and `/odom`, `/goal_pose` in;
  `/cmd_vel`, `/map`, `/slam/pose`, `/plan`, `/navigator/status` and TF `map -> odom` out) and `sim_bridge`
  (`SimRobot` on a seeded layout: `/cmd_vel` in, `/scan`, `/odom`, TF `odom -> base_link` and `/sim/true_pose` out),
  with the message conversions in `rl_ros.nodes.conversions`. They need `rclpy` from ROS 2's apt packages, never from
  pip, so a plain install does not import them. Receipt times and the watchdog run on a steady clock, so an ended bag
  replay still stops the robot; a one-shot timer publishes the zero exactly `scan_timeout` after the last stepped scan
  (`NavigatorCore.watchdog_deadline()`); Ctrl-C and SIGTERM publish a zero command before the node exits. Parameters
  are converted by their default's type (`rl_ros.nodes.parameters`), so `v_max:=1` is a float, and a missing
  `start_pose` or `arena_size` exits with status 2 and one line naming it. `rl_ros.sim_robot`: `seeded_layout` and
  `seeded_robot`, the exploration comparison's layouts and streams.
- The ament package `ros2/rl_ros_bringup` (in the repository, not in this distribution): `sim.launch.py`, the nodes'
  parameter files and an RViz configuration.
