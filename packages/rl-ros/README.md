# rl-ros

The ROS 2 side of the `rl-navigation` library, with everything that can be plain Python kept free of ROS so it is
tested without it: conversions between the library's arrays and the shapes of the ROS messages
(`rl_ros.messages`, `rl_ros.convert`), the navigator's logic over `rl_navigation.autonomy` (`rl_ros.navigator_core`:
odometry paired with each scan by its stamp, the goal, the explore and navigate modes, and a watchdog that stops the
robot when scans stop) and the simulator run as a robot (`rl_ros.sim_robot`). The rclpy nodes over them
(`rl_ros.nodes`: the navigator and the sim bridge) need ROS 2 Jazzy from apt; the repository's
`docs/navigation.md` ("Running the ROS 2 nodes") builds and launches them. Part of
[andreijw/AI](https://github.com/andreijw/AI).

It requires `rl-navigation`, which is not on PyPI: install both release wheels in one command, so pip never looks for
it on an index (the repository's `docs/releasing.md`).

```bash
R=https://github.com/andreijw/AI/releases/download
pip install $R/rl-navigation-v0.3.0/rl_navigation-0.3.0-py3-none-any.whl \
            $R/rl-ros-v0.1.0/rl_ros-0.1.0-py3-none-any.whl
```

On a robot with ROS 2 Jazzy, install them into a virtual environment created with `--system-site-packages`, which
keeps `rclpy` and the apt NumPy (1.26) visible (the repository's `docs/navigation.md`, Installing on the robot).
Changes: [CHANGELOG.md](CHANGELOG.md).
