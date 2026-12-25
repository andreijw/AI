# Robot Navigation

The navigation half of the project: a NumPy robot simulator with Gymnasium environments to train agents in, and a
state-estimation, mapping, SLAM and planning library meant to run on a robot's own board, such as a Jetson. Phase 8 of
[roadmap.md](roadmap.md) holds what is still open (the state-estimation and planning follow-ups, the real robot); the
planner's judged comparison with the trained policies, its rows on the robot's lidar and its rows on SLAM's own pose
and map are [benchmarks/planning_results.md](benchmarks/planning_results.md), and the frontier explorer's judged run
is [benchmarks/exploration_results.md](benchmarks/exploration_results.md). How to train and benchmark the navigation
agents is in [usage.md](usage.md); their numbers are in [results.md](results.md).

The explanations, the measurements and the history of each step moved to the navigation track of the teaching pages,
[docs/learn/navigation/](learn/navigation/sim-and-sensors.md). This page keeps what a developer of `rl_navigation` or a
robot's installer needs: the install, the module map and the environment's standalone use.

## The track

| Step | Page | Module | Imports |
| :--- | :--- | :--- | :--- |
| The simulator, sensors (with a physical sonar model, which the opt-in `hc_sr04_physical()` reads) and encoders | [sim-and-sensors](learn/navigation/sim-and-sensors.md) | `rl_navigation.sim` | NumPy |
| The Gymnasium environments and their agents | [the challenge page](learn/challenges/navigation.md) | `rl_navigation.gym_env`, `rl_navigation.environments` | Gymnasium; the second also `rl_core` |
| State estimation: EKF and Monte Carlo localization | [estimation](learn/navigation/estimation.md) | `rl_navigation.estimation` | NumPy, `sim`, `stats` |
| Occupancy-grid mapping, and maps saved for a later session | [mapping](learn/navigation/mapping.md) | `rl_navigation.mapping` | NumPy, `sim` |
| Landmark EKF-SLAM and lidar scan matching | [slam](learn/navigation/slam.md) | `rl_navigation.slam` | NumPy, `sim`, `stats`, the `estimation` and `mapping` cores |
| A*, pure pursuit, the navigator, the reachable frontiers and the frontier explorer | [planning](learn/navigation/planning.md), [exploration](learn/navigation/exploration.md) | `rl_navigation.planning` | NumPy, `sim`, `mapping` |
| The robot's loops on its own estimate: navigating and exploring on SLAM's pose and map, and localizing with MCL on a map saved in an earlier session (`MapNavigator`) | [planning](learn/navigation/planning.md), [estimation](learn/navigation/estimation.md#on-a-map-the-robot-built) | `rl_navigation.autonomy` | NumPy, `sim`, the `estimation`, `mapping`, `planning` and `slam` cores |
| A GPIO interface, a fake chip, a `RangeFinder` interface with a scripted fake, and a simulated HC-SR04 at its pins, a driver for it and a calibration of its log, and a motor interface, a fake board and a differential drive with a watchdog, its settings file and a calibration of its wheels' spins, for testing before wiring; an SPI interface with a fake and a spidev backend, and the Pi-Plates MOTORplate's backend with the plate simulated at its pins, and with simulated wheels for rehearsing the wheels' calibration ([docs/usage.md](usage.md#the-pi-plates-motorplate)); a virtual robot in MuJoCo that runs them ([docs/usage.md](usage.md#the-virtual-robot)), explores on its lidar, saves the map with named places and goes to one in a later session ([docs/usage.md](usage.md#saving-a-map-and-going-to-a-named-place)); a runtime that runs one step function on the virtual robot and the robot ([docs/usage.md](usage.md#the-robot-runtime-one-step-on-the-virtual-robot-and-the-robot)), with a command arbiter that puts several sources on one drive ([docs/usage.md](usage.md#the-command-arbiter-several-sources-one-drive)); a speaker interface with a fake, for the runtime's sounds ([docs/usage.md](usage.md#playing-a-sound)) | [sim-and-sensors](learn/navigation/sim-and-sensors.md) (the sensors), [motors](learn/navigation/motors.md), and the robot section from [the virtual robot](learn/robot/virtual-robot.md) to [following](learn/robot/following.md) | `rl_hardware` | the standard library for the interfaces and fakes; the device also NumPy; the device, driver, calibration and drive `sim`, the calibrations' line fit also `stats`; the MOTORplate's tool the `gpio` extra; the virtual robot also MuJoCo (the `virtual` extra) |
| The ROS 2 nodes' logic without ROS: message-shaped data and its conversions to the library's arrays, the navigator over `rl_navigation.autonomy` with odometry paired to each scan by its stamp and a watchdog, and the simulator as a robot; and the rclpy nodes over them ([Running the ROS 2 nodes](#running-the-ros-2-nodes)) | [export-to-robot](learn/navigation/export-to-robot.md) (what is not done yet) | `rl_ros` (the distribution `rl-ros`) | NumPy, `sim`, `mapping`, `planning`, `autonomy`; rclpy, from apt, in `rl_ros.nodes` only |
| Policy export to C, ONNX and JSON weights | [export-to-robot](learn/navigation/export-to-robot.md) | `rl_core.export` | the `onnx` extra for ONNX |

The desk tools are not imported by the libraries: `rl_navigation.estimation.comparison`,
`rl_navigation.estimation.runs`, `rl_navigation.mapping.evaluation`, `rl_navigation.slam.evaluation`,
`rl_navigation.slam.feature_evaluation`, `rl_navigation.slam.scan_evaluation`, `rl_navigation.localization_video`,
`rl_hardware.calibration`, `rl_hardware.drive_calibration` and `rl_navigation.planning_comparison` (which imports
the Gymnasium layer but never `rl_core`).

## Installing on the robot

All of this is the `rl-navigation` distribution (`packages/rl-navigation/`). On its own it needs NumPy only: the
simulator, `estimation`, `mapping`, `slam` and `planning` import nothing else. Its extras add the rest: `gym`
(Gymnasium, for `rl_navigation.gym_env`), `challenge` (`rl-core`, for the navigation challenge on the framework) and
`video` (imageio-ffmpeg and matplotlib, for `rl_navigation.localization_video` and the MP4 writer
`rl_navigation.video`). Ubuntu 24.04's system Python is externally managed (PEP 668), so a ROS 2
node uses a virtual environment created with `--system-site-packages`, which keeps `rclpy` and the apt NumPy visible,
and installs `rl-navigation` from its release tag into it (the newest release's tag; `@develop` for unreleased
work):

```bash
python3 -m venv --system-site-packages ~/robot-venv
~/robot-venv/bin/pip install \
    "rl-navigation @ git+https://github.com/andreijw/AI@rl-navigation-v0.3.2#subdirectory=packages/rl-navigation"
```

ROS 2 Jazzy runs Python 3.12, which the distribution requires, and its apt NumPy is 1.26, the oldest it allows:
the `Packages` CI job runs the robot-side tests from the rl-navigation wheel alone, without rl-core or Gymnasium, on
NumPy 1.26.

The ROS 2 side is the `rl-ros` distribution (`packages/rl-ros/`), which requires `rl-navigation` and goes into the
same virtual environment: `rclpy` and the message packages come from ROS 2's apt packages, never from pip, which is
why the environment keeps the system site packages. Its cores are plain Python, and the same CI job runs their
tests from its wheel on NumPy 1.26; its nodes (`rl_ros.nodes`) import ROS and are tested under ROS 2 (below).
Install both from their release tags (`@develop` for unreleased work):

```bash
~/robot-venv/bin/pip install \
    "rl-navigation @ git+https://github.com/andreijw/AI@rl-navigation-v0.3.2#subdirectory=packages/rl-navigation" \
    "rl-ros @ git+https://github.com/andreijw/AI@rl-ros-v0.1.0#subdirectory=packages/rl-ros"
```

## Running the ROS 2 nodes

The nodes run on ROS 2 **Jazzy** (Ubuntu 24.04, Python 3.12), installed from its apt packages: `ros-jazzy-ros-base`
(rclpy, the message packages, tf2 and the launch system), `ros-dev-tools` (colcon) and `ros-jazzy-rviz2` for viewing.
Two nodes and a thin ament package:

- **`navigator`** (`rl_ros.nodes.navigator`): the SLAM navigator, which explores or drives to goals. It takes `/scan`
  (`sensor_msgs/LaserScan`; best effort, depth 1: the latest scan only), `/odom` (`nav_msgs/Odometry`) and
  `/goal_pose` (`geometry_msgs/PoseStamped` in `map`, RViz's "2D Goal Pose"). It publishes `/cmd_vel`
  (`geometry_msgs/Twist`), `/map` (`nav_msgs/OccupancyGrid`, transient local), `/slam/pose`, `/plan`,
  `/navigator/status` (`std_msgs/String`, transient local) and the transform `map -> odom`.
- **`sim_bridge`** (`rl_ros.nodes.sim_bridge`): the simulator as the robot, on the exploration comparison's layout
  `layout_seed`. It takes `/cmd_vel` and publishes `/scan`, `/odom`, `odom -> base_link` and `/sim/true_pose`.
- **`ros2/rl_ros_bringup`**: the console scripts, `launch/sim.launch.py`, the parameter files `config/navigator.yaml`
  and `config/sim_bridge.yaml` (each parameter with its default and unit) and `config/sim.rviz`.

Build the ament package with the robot environment's Python, so that the console scripts start it, not the system
Python, which does not see the environment (TESTING.md `ROS-1`):

```bash
mkdir -p ~/ros_ws/src && ln -s "$PWD/ros2/rl_ros_bringup" ~/ros_ws/src/
source /opt/ros/jazzy/setup.bash
(cd ~/ros_ws && ~/robot-venv/bin/python -m colcon build --symlink-install)
source ~/ros_ws/install/setup.bash
```

`ros2 launch` reads the launch file in its own process, and `sim.launch.py` imports `rl_ros` for the layout's start
and size, so start it with the same Python:

```bash
~/robot-venv/bin/python "$(command -v ros2)" launch rl_ros_bringup sim.launch.py mode:=explore layout_seed:=12000
```

Its arguments: `mode` (`navigate` or `explore`), `layout_seed`, `rviz:=true`, and `bridge:=false use_sim_time:=true`
to replay a bag instead of the simulator. Record the bag from a run on the same `layout_seed`, since the navigator's
`start_pose` and `arena_size` still come from it, and record `/scan` and `/odom` only: a recorded `/tf` replays the
old run's `map -> odom` beside the navigator's own.

```bash
ros2 bag record -o ~/bags/run --topics /scan /odom   # during a run on layout_seed:=12000; Ctrl-C to stop
~/robot-venv/bin/python "$(command -v ros2)" launch rl_ros_bringup sim.launch.py bridge:=false use_sim_time:=true layout_seed:=12000
ros2 bag play --clock 100 ~/bags/run        # in a second shell
``` Watch it with `ros2 topic echo
/navigator/status`: `starting`, then `exploring` and `complete`, or in navigate mode `idle`, `following` and
`reached`; `no_path` when no path reaches the goal, `timeout` when exploring takes too long. Two statuses stop the
robot:

- **`stale`**: no scan has been stepped for `scan_timeout` (0.3 s). `/cmd_vel` is zero from the moment `scan_timeout`
  has passed since the last stepped scan was received (a one-shot timer), and every `control_period` after, until
  scans return. The watchdog runs on a steady clock, so it fires even when the ROS clock stops (a bag that has
  ended).
- **`lost`**: SLAM lost its pose, or the odometry jumped (a restarted base). Zero for good; restart the navigator.

On Ctrl-C or SIGTERM, and when a callback raises, the navigator sends a zero command before it exits. A missing or
unreadable parameter ends it at once with one line naming it and status 2; numbers may be written as integers
(`-p v_max:=1`, `-p start_pose:=[1,2,0]`). The navigator's log reports, every 100 scans, its step time and the scans
it dropped; it warns when the scans do not arrive every `control_period`.

On a real robot, start the navigator alone, with the base's driver publishing `/odom` and taking `/cmd_vel` as
`geometry_msgs/Twist` (Jazzy's `diff_drive_controller` may take `TwistStamped`: a relay node is needed then):

```bash
ros2 run rl_ros_bringup navigator --ros-args \
  --params-file "$(ros2 pkg prefix rl_ros_bringup)/share/rl_ros_bringup/config/navigator.yaml" \
  -p start_pose:=[x,y,yaw] -p arena_size:=[w,h]
```

With `-p mode:=explore` the robot stops exploring at gaps its map draws too narrow. `-p last_resort:=true` lets it
squeeze through them before it reports `complete`. On the whole drive to such a gap its edge may then pass about a
centimetre from an obstacle in simulation: leave it off until you have measured how closely your robot follows a path
([exploration](learn/navigation/exploration.md#the-last-resort)).

**The base's driver must stop its motors by itself when `/cmd_vel` stops for about 0.5 s**, as `rl_hardware`'s
`DifferentialDrive` watchdog does (`watchdog_ns` about 0.5 s, its process alive): a navigator that is killed with
SIGKILL, by the kernel's out-of-memory killer, or that hangs, sends no zero, and only the driver can stop the robot
then (TESTING.md `ROS-3`, the navigator killed with `kill -9`).

The ROS tests (`tests/test_ros_nodes.py`) skip where `rclpy` is missing (the `.venv` and CI). Under Jazzy they need
the ROS pytest plugins kept out, since `launch_testing`'s take collection over:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/robot-venv/bin/python -m pytest -q --noconftest -o addopts="" tests/test_ros_*.py
```

## Using the environment on its own

The environment does not need the training framework. `rl_navigation.gym_env` imports only Gymnasium and the NumPy
simulator `rl_navigation.sim`, never `rl_core`, so another project can use it directly:

```python
import gymnasium as gym

import rl_navigation.gym_env  # registers Navigation-v0 and NavigationContinuous-v0

env = gym.make("NavigationContinuous-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`info` holds `is_success`, `collision` and `goal_distance`. The framework's noise and domain randomization live in
`rl_navigation.environments`, which does import `rl_core`.
