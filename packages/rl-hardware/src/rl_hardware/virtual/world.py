"""The MuJoCo world of the virtual robot: a robot model and a navigation :class:`Arena` around it.

The world's frame is the arena's: its origin is the arena's corner ``(0, 0)``, ``x`` along the width,
``y`` along the height, ``z`` up from the floor. Obstacles become geoms on the world body, named
``circle_<i>``, ``box_<i>``, ``wall_<i>`` and ``boundary_<side>``. MuJoCo is imported inside the
functions, so importing this module needs no virtual extra.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from rl_navigation.sim.geometry import Arena

if TYPE_CHECKING:
    import mujoco

ROBOT_XML = "robot.xml"
OBSTACLE_HEIGHT = 0.3  # metres: above the robot and its sonars
WALL_THICKNESS = 0.02  # a free wall, as a thin box
BOUNDARY_THICKNESS = 0.05
FLOOR_FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling: rubber on a hard floor
OBSTACLE_RGBA = (0.55, 0.5, 0.45, 1.0)
FLOOR_RGBA = (0.9, 0.9, 0.88, 1.0)

# The named elements every robot model needs, by kind.
REQUIRED = {
    "body": ("base", "left_wheel", "right_wheel"),
    "joint": ("left_wheel", "right_wheel"),
    "geom": ("left_wheel", "right_wheel"),
    "actuator": ("left_motor", "right_motor"),
}
SONAR_PREFIX = "sonar_"
LED_PREFIX = "led_"


class RobotGeometry(NamedTuple):
    """What the drive needs to know of the robot's build, as the model has it.

    Attributes:
        wheel_base: Distance between the wheels' centres in metres.
        wheel_radius: The left wheel's radius in metres.
    """

    wheel_base: float
    wheel_radius: float


def _spec_names(spec: mujoco.MjSpec, kind: str) -> set[str]:
    elements = {
        "body": spec.bodies,
        "joint": spec.joints,
        "geom": spec.geoms,
        "actuator": spec.actuators,
    }[kind]
    return {element.name for element in elements}


def _check_names(spec: mujoco.MjSpec) -> None:
    for kind, names in REQUIRED.items():
        present = _spec_names(spec, kind)
        for name in names:
            if name not in present:
                raise ValueError(f'The robot model has no {kind} named "{name}".')


def timestep_ns(model: mujoco.MjModel) -> int:
    """The model's timestep in whole nanoseconds.

    Raises:
        ValueError: The timestep is not a positive whole number of nanoseconds.
    """
    exact = model.opt.timestep * 1e9
    whole = round(exact)
    if whole <= 0 or abs(exact - whole) > 1e-3:
        raise ValueError(
            f"The model's timestep, {model.opt.timestep} s, must be a whole number of nanoseconds."
        )
    return whole


def _add_box(
    world: mujoco.MjsBody,
    name: str,
    centre: tuple[float, float],
    half: tuple[float, float],
    yaw: float,
) -> None:
    import mujoco

    world.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[centre[0], centre[1], OBSTACLE_HEIGHT / 2],
        size=[half[0], half[1], OBSTACLE_HEIGHT / 2],
        quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
        rgba=list(OBSTACLE_RGBA),
    )


def _add_arena(spec: mujoco.MjSpec, arena: Arena) -> None:
    import mujoco

    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[arena.width / 2, arena.height / 2, 0.0],
        size=[arena.width / 2 + 1.0, arena.height / 2 + 1.0, 0.1],
        friction=list(FLOOR_FRICTION),
        rgba=list(FLOOR_RGBA),
    )
    t = BOUNDARY_THICKNESS / 2
    width, height = arena.width, arena.height
    sides = {
        "west": ((-t, height / 2), (t, height / 2 + 2 * t)),
        "east": ((width + t, height / 2), (t, height / 2 + 2 * t)),
        "south": ((width / 2, -t), (width / 2 + 2 * t, t)),
        "north": ((width / 2, height + t), (width / 2 + 2 * t, t)),
    }
    for side, (centre, half) in sides.items():
        _add_box(world, f"boundary_{side}", centre, half, 0.0)
    for i, (centre, radius) in enumerate(
        zip(arena.circle_centers, arena.circle_radii, strict=True)
    ):
        world.add_geom(
            name=f"circle_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[float(centre[0]), float(centre[1]), OBSTACLE_HEIGHT / 2],
            size=[float(radius), OBSTACLE_HEIGHT / 2, 0.0],
            rgba=list(OBSTACLE_RGBA),
        )
    for i, (x_min, y_min, x_max, y_max) in enumerate(arena.boxes):
        centre = (float(x_min + x_max) / 2, float(y_min + y_max) / 2)
        _add_box(
            world, f"box_{i}", centre, (float(x_max - x_min) / 2, float(y_max - y_min) / 2), 0.0
        )
    for i, (a, b) in enumerate(arena.walls):
        delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        centre = (float(a[0] + b[0]) / 2, float(a[1] + b[1]) / 2)
        half = (float(np.hypot(*delta)) / 2, WALL_THICKNESS / 2)
        _add_box(world, f"wall_{i}", centre, half, math.atan2(delta[1], delta[0]))


def build_world(arena: Arena, robot_xml: str | Path | None = None) -> mujoco.MjModel:
    """Compile a robot model with ``arena`` built around it.

    Args:
        arena: The room: its boundary, circles, boxes and free walls become geoms. The sonars hear
            this arena, not MuJoCo's geometry, so anything only in a robot model is invisible to them.
        robot_xml: An MJCF file with the named elements of the packaged ``robot.xml`` (see its
            header); None for the packaged two-wheeled base.

    Raises:
        ValueError: The robot model lacks a named element (naming it), its base has no free joint,
            or its timestep is not a whole number of nanoseconds.
    """
    import mujoco

    if robot_xml is None:
        text = (
            resources.files("rl_hardware.virtual").joinpath(ROBOT_XML).read_text(encoding="utf-8")
        )
        spec = mujoco.MjSpec.from_string(text)
    else:
        spec = mujoco.MjSpec.from_file(str(robot_xml))
    _check_names(spec)
    _add_arena(spec, arena)
    model = spec.compile()
    base = model.body("base")
    if base.jntnum[0] != 1 or model.jnt_type[base.jntadr[0]] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('The body "base" must have one joint, a free joint.')
    timestep_ns(model)
    return model


def robot_geometry(model: mujoco.MjModel) -> RobotGeometry:
    """The wheel base (between the wheel bodies' centres) and the left wheel's radius, as built."""
    import mujoco

    left = model.body("left_wheel")
    right = model.body("right_wheel")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    if left.parentid[0] != base or right.parentid[0] != base:
        raise ValueError('The wheels must be children of the body "base".')
    wheel_base = float(np.linalg.norm(left.pos - right.pos))
    return RobotGeometry(wheel_base, float(model.geom("left_wheel").size[0]))
