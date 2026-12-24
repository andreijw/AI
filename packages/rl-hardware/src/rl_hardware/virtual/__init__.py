"""A virtual robot in MuJoCo: a two-wheeled base whose motor board, LEDs and HC-SR04 sonars are emulated
behind the interfaces the drivers use on the robot, in a navigation arena, on a virtual clock.

Needs the ``virtual`` extra (``pip install -e "./packages/rl-hardware[virtual]"``): MuJoCo is imported
inside the functions that use it, so importing this package does not need it. Run
``python -m rl_hardware.virtual`` to drive it from the keyboard in MuJoCo's viewer, and add
``--voice FILE`` to speak a voice script to it (:mod:`rl_hardware.virtual.voice`).
"""

from rl_hardware.virtual.robot import (
    DEFAULT_PARAMS,
    LEFT_CHANNEL,
    RIGHT_CHANNEL,
    VirtualRobot,
    believed_wheels,
)
from rl_hardware.virtual.world import (
    LED_DIM,
    RobotGeometry,
    RobotModelError,
    build_world,
    robot_geometry,
)
from rl_hardware.wheel_model import MotorModel, WheelTruth

__all__ = [
    "DEFAULT_PARAMS",
    "LED_DIM",
    "LEFT_CHANNEL",
    "RIGHT_CHANNEL",
    "MotorModel",
    "RobotGeometry",
    "RobotModelError",
    "VirtualRobot",
    "WheelTruth",
    "believed_wheels",
    "build_world",
    "robot_geometry",
]
