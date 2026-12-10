"""The navigator on the simulated robot: the sim bridge on one of the exploration comparison's
layouts, the navigator given that layout's start and size, ``base_link -> laser`` (identity), and
RViz on request.

    ros2 launch rl_ros_bringup sim.launch.py mode:=explore layout_seed:=12000 rviz:=true

Arguments: ``mode`` (``navigate`` or ``explore``), ``layout_seed`` (12000), ``rviz`` (false),
``bridge`` (true; false to replay a bag instead) and ``use_sim_time`` (false; true with
``ros2 bag play --clock``).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from rl_ros.sim_robot import seeded_layout

ARGUMENTS = {
    "mode": ("explore", "navigate (goals on /goal_pose) or explore"),
    "layout_seed": ("12000", "the exploration comparison's layout"),
    "rviz": ("false", "start RViz with config/sim.rviz"),
    "bridge": ("true", "start the sim bridge (false to replay a bag)"),
    "use_sim_time": ("false", "the navigator follows /clock (a bag played with --clock)"),
}


def node_parameters(layout_seed: int, mode: str, use_sim_time: bool) -> dict[str, dict]:
    """Each node's parameters beside its YAML file, by node name: the navigator is given the
    layout's start and size; the sim bridge is the clock, so it never takes ``use_sim_time``."""
    arena, start = seeded_layout(layout_seed)
    sim_time = {"use_sim_time": use_sim_time}
    return {
        "navigator": {
            "mode": mode,
            "start_pose": list(start),
            "arena_size": [arena.width, arena.height],
            **sim_time,
        },
        "sim_bridge": {"layout_seed": layout_seed},
        "base_link_to_laser": sim_time,
        "rviz2": sim_time,
    }


def nodes(context: LaunchContext) -> list[Node]:
    """The four nodes for the launch arguments in ``context``."""

    def argument(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    parameters = node_parameters(
        int(argument("layout_seed")),
        argument("mode"),
        use_sim_time=argument("use_sim_time").lower() == "true",
    )
    config = Path(get_package_share_directory("rl_ros_bringup")) / "config"
    navigator = Node(
        package="rl_ros_bringup",
        executable="navigator",
        name="navigator",
        output="screen",
        parameters=[str(config / "navigator.yaml"), parameters["navigator"]],
    )
    bridge = Node(
        package="rl_ros_bringup",
        executable="sim_bridge",
        name="sim_bridge",
        output="screen",
        parameters=[str(config / "sim_bridge.yaml"), parameters["sim_bridge"]],
        condition=IfCondition(LaunchConfiguration("bridge")),
    )
    laser = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_link_to_laser",
        arguments=["--frame-id", "base_link", "--child-frame-id", "laser"],
        parameters=[parameters["base_link_to_laser"]],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", str(config / "sim.rviz")],
        parameters=[parameters["rviz2"]],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )
    return [navigator, bridge, laser, rviz]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=default, description=description)
                for name, (default, description) in ARGUMENTS.items()
            ),
            OpaqueFunction(function=nodes),
        ]
    )
