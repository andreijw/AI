"""The MuJoCo world of the virtual robot: a robot model and a navigation :class:`Arena` around it.

The world's frame is the arena's: its origin is the arena's corner ``(0, 0)``, ``x`` along the width,
``y`` along the height, ``z`` up from the floor. Obstacles become geoms on the world body, named
``circle_<i>``, ``box_<i>``, ``wall_<i>`` and ``boundary_<side>``, beside the ``floor``. With
``--follow`` the simulated person is a mocap body ``person`` holding a capsule geom ``person`` that
collides with nothing (:mod:`rl_hardware.virtual.person`). MuJoCo is
imported inside the functions, so importing this module needs no virtual extra.

**The robot model contract.** :func:`build_world` takes the packaged ``robot.xml`` or any MJCF file
of yours that follows these rules, and refuses one that does not, naming every problem it finds at
each stage (first the names, then the compiled model) in one :class:`RobotModelError`.

Required:

- a body ``base`` with one free joint: the robot's root, its x axis forward, y to the left, z up;
- hinge joints ``left_wheel`` and ``right_wheel``, each the only joint of a body of the same name
  that is fixed to ``base``, directly or through bodies without joints;
- in each wheel body, a geom of the same name, a cylinder or a sphere centred on the joint's axis
  (within 1 mm), whose radius is the wheel's (a mesh can sit beside it as a visual geom,
  ``contype="0" conaffinity="0"``);
- velocity actuators ``left_motor`` and ``right_motor`` on those joints, with any non-zero gear:
  which way is forward is read from each joint's axis and gear, so the model need not arrange it.
  A wheel motor's ``ctrlrange``, if it has one, is in the actuator's units, the gear times the
  wheel's rad/s: leave it unlimited, or wide enough for the motors' top speed;
- one axle: both joints' axes within 5 degrees of the base's y axis, the wheels' centres within 1 mm
  of each other along x and z, the left wheel on the base's left (+y), and the two radii within 1 %
  of each other;
- a timestep that is a whole number of nanoseconds.

Recommended: ``armature`` on both wheel joints, the inertia of the motor and gears seen at the wheel
(``0.0005`` kg m^2 in the packaged model, half of its ``timestep * kv * gear^2``; a larger product
needs more). With far less, in each step the floor's push moves the robot while the wheel hardly
responds, and the wheels slip on the floor when the drive ramps or reverses.

Optional, any number of each:

- sites ``sonar_<name>``: an HC-SR04 each, pointing along the site's x axis. The sonars are 2D: they
  hear the navigation arena in the plane, from the site's planar position and heading, never MuJoCo's
  geometry; their height and tilt are not modelled. Their trigger and echo lines are offsets 2k and
  2k + 1 of the fake chip, in the model's order;
- geoms ``led_<name>``: an LED each, on the chip's next offsets after the sonars, in the model's
  order. Lit, it shows the geom's rgba (its material's colour when the geom has a material and no
  rgba of its own); dark, that colour's red, green and blue times 0.2 (``LED_DIM``).

No geom of the model may be named ``floor`` or ``person``, or start with ``boundary_``, ``circle_``,
``box_``, ``wall_`` or ``person_``: those are the arena's and the simulated person's. No body may be
named ``person`` or start with ``person_``, the simulated person's body.
Anything else (more bodies, joints, actuators, cameras, lights) is simulated but not driven; robot
code can drive another actuator through ``VirtualRobot.data.ctrl``. The model holds the robot only:
the arena adds the floor. Mesh and texture files are found as MuJoCo finds them, relative to the
model file (``meshdir``, ``assetdir``); a model inside a Python package is given as a real path
(``importlib.resources.as_file``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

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

WHEELS = ("left_wheel", "right_wheel")  # (left, right): a joint, a body and a geom each
MOTORS = ("left_motor", "right_motor")
# The named elements every robot model needs, by kind.
REQUIRED = {
    "body": ("base", *WHEELS),
    "joint": WHEELS,
    "geom": WHEELS,
    "actuator": MOTORS,
}
SONAR_PREFIX = "sonar_"
LED_PREFIX = "led_"
RESERVED_NAMES = ("floor", "person")  # the arena's geoms and the simulated person's
RESERVED_PREFIXES = ("boundary_", "circle_", "box_", "wall_", "person_")
PERSON_NAMES = ("person",)  # the person's body: the only body the arena adds
PERSON_PREFIXES = ("person_",)
PERSON_RGBA = (0.25, 0.45, 0.85, 1.0)
AXLE_OFFSET_TOLERANCE = 0.001  # metres between the wheels' centres along x and z
AXLE_ANGLE_TOLERANCE = math.radians(5.0)  # between a wheel's axis and the base's y axis
RADIUS_TOLERANCE = 0.01  # relative difference of the wheels' radii
LED_DIM = 0.2  # a dark LED's colour is its lit colour times this (alpha kept)
MUJOCO_DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)  # a geom's rgba when the model gives none


class RobotModelError(ValueError):
    """A robot model that cannot be loaded or breaks the contract (the module's docstring)."""


class RobotGeometry(NamedTuple):
    """What the drive needs to know of the robot's build, as the model has it.

    A wheel's control is ``ctrl = wheel_scale * v / wheel_radius`` for a forward rim speed ``v`` in
    m/s, where ``wheel_scale = gear * sign(axis . y)`` (the actuator's gear, the joint's axis in the
    base's frame): a positive ``v`` turns the wheel forward whatever way the model's joint and gear
    point. This is the model's own convention, independent of ``DriveParams.left_inverted`` and
    ``right_inverted``, which describe how a real motor is wired to its board.

    Attributes:
        wheel_base: Distance between the wheels' centres along the axle, in metres.
        wheel_radius: The left wheel's radius in metres (the right one's is within 1 %).
        wheel_scale: ``(left, right)``: each wheel's ``gear * sign(axis . y)``.
        footprint_radius: How far the robot reaches from the base's origin in the plane, in metres:
            the farthest of its wheels' and colliding geoms' bounding spheres (generous for a mesh).
    """

    wheel_base: float
    wheel_radius: float
    wheel_scale: tuple[float, float]
    footprint_radius: float


def wheel_scale(gear: float, axis: ArrayLike) -> float:
    """A wheel's control scale: ``gear`` signed by which way its joint's ``axis`` (in the base's frame)
    points along y, so that a positive control turns the wheel forward."""
    return float(gear * np.sign(np.asarray(axis, dtype=float)[1]))


def axle_problems(
    left: ArrayLike, right: ArrayLike, left_axis: ArrayLike, right_axis: ArrayLike
) -> list[str]:
    """What is wrong with the axle, one sentence each; empty when nothing is.

    Args:
        left: The left wheel's centre in the base's frame, ``(3,)`` metres.
        right: The right wheel's centre.
        left_axis: The left wheel joint's axis in the base's frame, ``(3,)``.
        right_axis: The right wheel joint's axis.
    """
    problems = []
    for name, axis in zip(WHEELS, (left_axis, right_axis), strict=True):
        direction = np.asarray(axis, dtype=float)
        if abs(direction[1]) < math.cos(AXLE_ANGLE_TOLERANCE) * np.linalg.norm(direction):
            problems.append(
                f'The wheel "{name}" turns about {np.round(direction, 3).tolist()} in the base\'s '
                f"frame, more than {math.degrees(AXLE_ANGLE_TOLERANCE):g} degrees from its y axis."
            )
    offset = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if offset[1] <= 0.0:
        problems.append(
            f'The wheel "{WHEELS[0]}" must be on the base\'s left (+y) and "{WHEELS[1]}" on its right.'
        )
    if max(abs(offset[0]), abs(offset[2])) > AXLE_OFFSET_TOLERANCE:
        problems.append(
            f"The wheels are not on one axle: their centres are {abs(offset[0]):.4f} m apart along x "
            f"and {abs(offset[2]):.4f} m along z (at most {AXLE_OFFSET_TOLERANCE:g} m)."
        )
    return problems


def radius_problem(left: float, right: float) -> str | None:
    """The sentence naming both radii when the wheels' radii differ by more than the tolerance."""
    if abs(left - right) <= RADIUS_TOLERANCE * max(left, right):
        return None
    return (
        f"The wheels' radii differ: {left:g} m and {right:g} m "
        f"(by more than {RADIUS_TOLERANCE * 100:g} %)."
    )


def led_colours(
    rgba: ArrayLike, material_rgba: ArrayLike | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """An LED geom's ``(lit, dark)`` colours: its rgba, or its material's when it has a material and
    MuJoCo's default rgba (as MuJoCo draws it); dark keeps alpha and dims the rest by ``LED_DIM``."""
    lit = np.asarray(rgba, dtype=float)
    if material_rgba is not None and np.array_equal(lit, MUJOCO_DEFAULT_RGBA):
        lit = np.asarray(material_rgba, dtype=float)
    return lit.copy(), np.append(lit[:3] * LED_DIM, lit[3])


def planar_pose(xpos: ArrayLike, xmat: ArrayLike) -> tuple[NDArray[np.float64], float]:
    """A frame's ``(origin, heading)`` in the plane: its ``(2,)`` position and the direction of its
    x axis in radians, from MuJoCo's ``xpos`` and row-major ``xmat``."""
    rotation = np.asarray(xmat, dtype=float).ravel()
    return np.asarray(xpos, dtype=float)[:2].copy(), math.atan2(rotation[3], rotation[0])


def footprint_radius(centres: ArrayLike, bounds: ArrayLike) -> float:
    """The radius of the smallest circle about the origin holding every part in the plane: each
    part's ``(2,)`` planar centre in ``centres`` ``(N, 2)``, its bounding radius in ``bounds`` ``(N,)``."""
    distance = np.linalg.norm(np.asarray(centres, dtype=float), axis=1)
    return float((distance + np.asarray(bounds, dtype=float)).max())


def distance_to_axis(point: ArrayLike, anchor: ArrayLike, axis: ArrayLike) -> float:
    """How far ``point`` is from the line through ``anchor`` along ``axis`` (any length, either way)."""
    direction = np.asarray(axis, dtype=float)
    direction = direction / np.linalg.norm(direction)
    offset = np.asarray(point, dtype=float) - np.asarray(anchor, dtype=float)
    return float(np.linalg.norm(offset - (offset @ direction) * direction))


def _missing(names_of: Callable[[str], set[str]]) -> list[str]:
    """The required names missing from a spec or a model, given its names of each kind."""
    return [
        f'The robot model has no {kind} named "{name}".'
        for kind, names in REQUIRED.items()
        for name in names
        if name not in names_of(kind)
    ]


def _spec_names(spec: mujoco.MjSpec, kind: str) -> set[str]:
    elements = {
        "body": spec.bodies,
        "joint": spec.joints,
        "geom": spec.geoms,
        "actuator": spec.actuators,
    }[kind]
    return {element.name for element in elements}


def _model_names(model: mujoco.MjModel, kind: str) -> set[str]:
    element, count = {
        "body": (model.body, model.nbody),
        "joint": (model.joint, model.njnt),
        "geom": (model.geom, model.ngeom),
        "actuator": (model.actuator, model.nu),
    }[kind]
    return {element(i).name for i in range(count)}


def _spec_problems(spec: mujoco.MjSpec) -> list[str]:
    """The required names (a missing joint fails MuJoCo's compile), then geoms named like the arena's
    or its person's, and bodies named like the person's (the only body the arena adds), which would
    clash with them when those are added."""
    problems = _missing(partial(_spec_names, spec))
    reserved = ", ".join(f'"{name}"' for name in RESERVED_NAMES)
    prefixes = ", ".join(f'"{prefix}"' for prefix in RESERVED_PREFIXES)
    rules = {"geom": (RESERVED_NAMES, RESERVED_PREFIXES), "body": (PERSON_NAMES, PERSON_PREFIXES)}
    for kind, (names, starts) in rules.items():
        for name in sorted(_spec_names(spec, kind)):
            if name in names or name.startswith(starts):
                problems.append(
                    f'The robot model has a {kind} named "{name}", an arena\'s name: rename it '
                    f"(the arena and its person use {reserved} and names starting {prefixes})."
                )
    return problems


def _raise(problems: list[str]) -> None:
    if problems:
        raise RobotModelError("\n".join(problems))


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


def _add_person(spec: mujoco.MjSpec, at: ArrayLike) -> None:
    import mujoco

    from rl_hardware.virtual.person import PERSON_HEIGHT, PERSON_RADIUS

    x, y = (float(value) for value in np.asarray(at, dtype=float))
    body = spec.worldbody.add_body(name="person", mocap=True, pos=[x, y, PERSON_HEIGHT / 2])
    body.add_geom(
        name="person",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[PERSON_RADIUS, PERSON_HEIGHT / 2 - PERSON_RADIUS, 0.0],
        contype=0,
        conaffinity=0,
        rgba=list(PERSON_RGBA),
    )


def build_world(
    arena: Arena, robot_xml: str | Path | None = None, *, person_at: ArrayLike | None = None
) -> mujoco.MjModel:
    """Compile a robot model with ``arena`` built around it.

    Args:
        arena: The room: its boundary, circles, boxes and free walls become geoms. The sonars hear
            this arena, not MuJoCo's geometry, so anything only in a robot model is invisible to them.
        robot_xml: An MJCF file that follows the contract (the module's docstring); None for the
            packaged two-wheeled base.
        person_at: ``(x, y)`` where the simulated person stands, as a mocap body ``person`` with a
            capsule geom ``person`` (``contype`` and ``conaffinity`` 0: it touches nothing, so the
            physics are as without it); None for no person.

    Raises:
        RobotModelError: The file does not load or compile (naming it), or the model breaks the
            contract (naming every problem of the stage that found them).
    """
    import mujoco

    try:
        if robot_xml is None:
            text = (
                resources.files("rl_hardware.virtual")
                .joinpath(ROBOT_XML)
                .read_text(encoding="utf-8")
            )
            spec = mujoco.MjSpec.from_string(text)
        else:
            spec = mujoco.MjSpec.from_file(str(robot_xml))
        _raise(_spec_problems(spec))
        _add_arena(spec, arena)
        if person_at is not None:
            _add_person(spec, person_at)
        model = spec.compile()
    except RobotModelError:
        raise
    except ValueError as error:
        source = ROBOT_XML if robot_xml is None else robot_xml
        raise RobotModelError(f"The robot model {source} did not load: {error}") from error
    robot_geometry(model)
    return model


def _is_round(model: mujoco.MjModel, geom: int) -> bool:
    """Whether a geom is a cylinder or a sphere, whose ``size[0]`` is its radius."""
    import mujoco

    round_shapes = {int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_SPHERE)}
    return int(model.geom_type[geom]) in round_shapes


def _model_problems(model: mujoco.MjModel) -> list[str]:
    """The structure: the free base, the wheels' joints, bodies and geoms, the motors, the timestep."""
    import mujoco

    problems = []
    base = model.body("base")
    if base.jntnum[0] != 1 or model.jnt_type[base.jntadr[0]] != mujoco.mjtJoint.mjJNT_FREE:
        problems.append('The body "base" must have one joint, a free joint.')
    for wheel, motor in zip(WHEELS, MOTORS, strict=True):
        joint = model.joint(wheel)
        if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_HINGE:
            problems.append(f'The wheel joint "{wheel}" must be a hinge.')
        body = model.body(wheel)
        if body.jntnum[0] != 1 or joint.bodyid[0] != body.id:
            problems.append(f'The wheel body "{wheel}" must have one joint, the hinge "{wheel}".')
        if model.body_weldid[body.parentid[0]] != base.id:
            problems.append(
                f'The wheel "{wheel}" must be fixed to the body "base", directly or through bodies '
                "without joints."
            )
        geom = model.geom(wheel)
        if geom.bodyid[0] != body.id or not _is_round(model, geom.id):
            problems.append(
                f'The wheel geom "{wheel}" must be a cylinder or a sphere in the body "{wheel}": its '
                "radius is the wheel's (a mesh can sit beside it as a visual geom)."
            )
        actuator = model.actuator(motor)
        if (
            model.actuator_trntype[actuator.id] != mujoco.mjtTrn.mjTRN_JOINT
            or model.actuator_trnid[actuator.id][0] != joint.id
        ):
            problems.append(f'The actuator "{motor}" must drive the joint "{wheel}".')
        gain = model.actuator_gainprm[actuator.id][0]
        bias = model.actuator_biasprm[actuator.id][:3]
        if gain <= 0.0 or not np.array_equal(bias, [0.0, 0.0, -gain]):
            problems.append(f'The actuator "{motor}" must be a velocity actuator.')
        if model.actuator_gear[actuator.id][0] == 0.0:
            problems.append(f'The actuator "{motor}" must have a non-zero gear.')
    try:
        timestep_ns(model)
    except ValueError as error:
        problems.append(str(error))
    return problems


def robot_geometry(model: mujoco.MjModel) -> RobotGeometry:
    """The wheel base, radius, control scales and footprint of a compiled robot model, at its
    authored pose.

    Raises:
        RobotModelError: The model breaks the contract (every problem named).
    """
    import mujoco

    _raise(_missing(partial(_model_names, model)))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base = model.body("base").id
    to_base = data.xmat[base].reshape(3, 3).T

    def in_base(world_point: NDArray[np.float64]) -> NDArray[np.float64]:
        return to_base @ (world_point - data.xpos[base])

    centres = [in_base(data.geom_xpos[model.geom(w).id]) for w in WHEELS]
    anchors = [in_base(data.xanchor[model.joint(w).id]) for w in WHEELS]
    axes = [to_base @ data.xaxis[model.joint(w).id] for w in WHEELS]
    radii = [float(model.geom_size[model.geom(w).id][0]) for w in WHEELS]
    problems = _model_problems(model) + axle_problems(centres[0], centres[1], axes[0], axes[1])
    for wheel, centre, anchor, axis in zip(WHEELS, centres, anchors, axes, strict=True):
        off = distance_to_axis(centre, anchor, axis)
        if off > AXLE_OFFSET_TOLERANCE:
            problems.append(
                f'The wheel geom "{wheel}" is off its axis: its centre is {off:.4f} m from the '
                f'joint "{wheel}"\'s axis (at most {AXLE_OFFSET_TOLERANCE:g} m).'
            )
    if all(_is_round(model, model.geom(w).id) for w in WHEELS):
        problems += [problem for problem in [radius_problem(*radii)] if problem is not None]
    _raise(problems)
    left, right = (
        wheel_scale(model.actuator_gear[model.actuator(m).id][0], axis)
        for m, axis in zip(MOTORS, axes, strict=True)
    )
    wheel_geoms = {model.geom(w).id for w in WHEELS}
    colliding = [
        geom
        for geom in range(model.ngeom)
        if model.body_rootid[model.geom_bodyid[geom]] == base
        and (model.geom_contype[geom] or model.geom_conaffinity[geom] or geom in wheel_geoms)
    ]
    footprint = footprint_radius(
        [in_base(data.geom_xpos[geom])[:2] for geom in colliding], model.geom_rbound[colliding]
    )
    return RobotGeometry(float(centres[0][1] - centres[1][1]), radii[0], (left, right), footprint)
