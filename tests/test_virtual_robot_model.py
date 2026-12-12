"""rl_hardware.virtual with a robot model from elsewhere: the contract in rl_hardware.virtual.world's
docstring, the maths behind its checks (NumPy only, so CI runs it), and a second model
(tests/data/virtual_robot/) built every other way the contract allows, with each refusal.
"""

import math
import shutil
import warnings

import numpy as np
import pytest

from rl_hardware.led import Led
from rl_hardware.virtual import RobotModelError, build_world, robot_geometry, world
from rl_hardware.virtual.world import (
    AXLE_ANGLE_TOLERANCE,
    AXLE_OFFSET_TOLERANCE,
    LED_DIM,
    RADIUS_TOLERANCE,
    RESERVED_NAMES,
    RESERVED_PREFIXES,
    axle_problems,
    distance_to_axis,
    led_colours,
    planar_pose,
    radius_problem,
    wheel_scale,
)
from tests.helpers import needs_mujoco
from tests.virtual_helpers import (
    MODELS,
    ROOM,
    TEST_MODEL,
    led_colour,
    model_robot,
    mujoco,
    robot,
)

LEFT = np.array([0.0, 0.15, 0.05])
RIGHT = np.array([0.0, -0.15, 0.05])
Y = np.array([0.0, 1.0, 0.0])


# --- The maths of the checks (no MuJoCo) ------------------------------------------------------------


@pytest.mark.parametrize(
    ("gear", "axis", "expected"),
    [
        (1.0, Y, 1.0),
        (2.0, Y, 2.0),
        (-1.0, -Y, 1.0),
        (1.0, -Y, -1.0),
        (-0.5, Y, -0.5),
    ],
)
def test_a_wheels_scale_is_its_gear_signed_by_which_way_its_axis_points(gear, axis, expected):
    assert wheel_scale(gear, axis) == expected, (
        "a positive control must turn the wheel forward: gear times the sign of the axis along y"
    )


def test_a_good_axle_has_no_problems():
    assert axle_problems(LEFT, RIGHT, Y, -Y) == []


def test_an_axle_just_inside_every_tolerance_has_no_problems():
    near = AXLE_OFFSET_TOLERANCE * 0.9
    tilt = AXLE_ANGLE_TOLERANCE * 0.9
    axis = np.array([math.sin(tilt), math.cos(tilt), 0.0])
    assert axle_problems(LEFT + [near, 0.0, near], RIGHT, axis, Y) == []


@pytest.mark.parametrize(
    ("left", "right", "left_axis", "right_axis", "match"),
    [
        (RIGHT, LEFT, Y, Y, '"left_wheel" must be on the base\'s left'),
        (LEFT + [0.002, 0.0, 0.0], RIGHT, Y, Y, "not on one axle"),
        (LEFT + [0.0, 0.0, 0.002], RIGHT, Y, Y, "not on one axle"),
        (LEFT, RIGHT, np.array([math.sin(0.2), math.cos(0.2), 0.0]), Y, '"left_wheel" turns about'),
        (LEFT, RIGHT, Y, np.array([1.0, 0.0, 0.0]), '"right_wheel" turns about'),
    ],
)
def test_a_bad_axle_is_named(left, right, left_axis, right_axis, match):
    problems = axle_problems(left, right, left_axis, right_axis)
    assert len(problems) == 1, f"one problem expected, got {problems}"
    assert match in problems[0]


@pytest.mark.parametrize(
    ("point", "expected"),
    [((0.0, 0.3, 0.0), 0.0), ((0.0, 0.3, 0.002), 0.002), ((0.003, -1.0, 0.004), 0.005)],
)
def test_a_points_distance_to_an_axis_ignores_the_offset_along_it(point, expected):
    anchor, axis = np.array([0.0, 0.1, 0.0]), np.array([0.0, -2.0, 0.0])  # any length, either way
    assert distance_to_axis(np.array(point), anchor, axis) == pytest.approx(expected)


@pytest.mark.parametrize(("left", "right"), [(0.05, 0.05), (0.05, 0.0502)])
def test_wheels_of_one_radius_within_the_tolerance_pass(left, right):
    assert radius_problem(left, right) is None


def test_wheels_of_different_radii_are_named_with_both_radii():
    problem = radius_problem(0.05, 0.051 + 0.05 * RADIUS_TOLERANCE)
    assert problem is not None and "0.05 m" in problem and "0.0515 m" in problem


def test_an_leds_lit_colour_is_its_rgba_and_dark_dims_it_keeping_alpha():
    lit, dark = led_colours(np.array([0.1, 1.0, 0.2, 0.8]), None)
    np.testing.assert_allclose(lit, [0.1, 1.0, 0.2, 0.8])
    np.testing.assert_allclose(dark, [0.1 * LED_DIM, LED_DIM, 0.2 * LED_DIM, 0.8])


def test_an_led_coloured_only_by_its_material_lights_in_the_materials_colour():
    lit, dark = led_colours(np.array([0.5, 0.5, 0.5, 1.0]), np.array([1.0, 0.6, 0.0, 1.0]))
    np.testing.assert_allclose(lit, [1.0, 0.6, 0.0, 1.0])
    np.testing.assert_allclose(dark, [LED_DIM, 0.6 * LED_DIM, 0.0, 1.0])


def test_an_leds_own_rgba_wins_over_its_material():
    lit, _ = led_colours(np.array([0.0, 0.4, 1.0, 1.0]), np.array([1.0, 0.6, 0.0, 1.0]))
    np.testing.assert_allclose(lit, [0.0, 0.4, 1.0, 1.0])


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@pytest.mark.parametrize("tilt", [0.0, 0.3])
def test_a_planar_pose_is_the_position_and_the_heading_of_the_x_axis(tilt):
    xmat = (rotation_z(0.7) @ rotation_y(tilt)).ravel()
    origin, heading = planar_pose(np.array([1.0, 2.0, 0.3]), xmat)
    np.testing.assert_allclose(origin, [1.0, 2.0])
    assert heading == pytest.approx(0.7), "a tilted sonar still points where its x axis does"


def test_the_contract_states_every_tolerance_and_reserved_name():
    doc = world.__doc__
    stated = [
        f"{AXLE_OFFSET_TOLERANCE * 1000:g} mm",
        f"{math.degrees(AXLE_ANGLE_TOLERANCE):g} degrees",
        f"{RADIUS_TOLERANCE * 100:g} %",
        f"{LED_DIM:g}",
        *(f"``{name}``" for name in RESERVED_NAMES),
        *(f"``{prefix}``" for prefix in RESERVED_PREFIXES),
    ]
    missing = [text for text in stated if text not in doc]
    assert not missing, f"the docstring of rl_hardware.virtual.world must state {missing}"


# --- The second model ------------------------------------------------------------------------------


def copy_model(tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(TEST_MODEL.parent, folder)
    return folder / TEST_MODEL.name


def mutated(tmp_path, *edits):
    """A copy of the test model (meshes included) with each ``(old, new)`` edit made once."""
    path = copy_model(tmp_path)
    text = path.read_text(encoding="utf-8")
    for old, new in edits:
        assert text.count(old) == 1, f"the edit's anchor {old!r} must be in the test model once"
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    return path


@needs_mujoco
def test_the_second_model_wires_its_one_sonar_and_two_leds_in_model_order():
    with model_robot(MODELS["second"]) as bot:
        assert bot.sonar_pins == {"front": (0, 1)}
        assert bot.led_pins == {"power": 2, "warning": 3}


@needs_mujoco
def test_the_second_models_geometry_is_read_through_its_nested_bodies():
    geometry = robot_geometry(build_world(ROOM, TEST_MODEL))
    assert geometry.wheel_base == pytest.approx(0.30)
    assert geometry.wheel_radius == pytest.approx(0.05)
    assert geometry.wheel_scale == pytest.approx((2.0, -1.0)), (
        "both axes point to -y: the left motor's gear of -2 gives +2, the right one's gear of 1 gives -1"
    )


@needs_mujoco
def test_its_mesh_is_found_beside_the_model_from_any_working_directory(tmp_path, monkeypatch):
    path = copy_model(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert build_world(ROOM, path).nmesh == 1


@needs_mujoco
def test_a_missing_mesh_file_is_refused_naming_the_model_and_the_mesh(tmp_path):
    path = copy_model(tmp_path)
    (path.parent / "meshes" / "shell.obj").unlink()
    with pytest.raises(RobotModelError) as caught:
        build_world(ROOM, path)
    assert str(path) in str(caught.value) and "shell.obj" in str(caught.value)


@needs_mujoco
def test_a_file_that_is_not_mjcf_is_refused_naming_it(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text("<mujoco><worldbody><nonsense/></worldbody></mujoco>", encoding="utf-8")
    with pytest.raises(RobotModelError, match="robot.xml"):
        build_world(ROOM, path)


@needs_mujoco
def test_an_led_coloured_by_its_material_dims_and_lights_in_that_colour():
    amber = np.array([1.0, 0.6, 0.0, 1.0])
    with model_robot(MODELS["second"]) as bot:
        np.testing.assert_allclose(led_colour(bot, "warning"), [LED_DIM, 0.6 * LED_DIM, 0.0, 1.0])
        led = Led.on_chip(bot.chip, bot.led_pins["warning"], bot.clock)
        led.on()
        np.testing.assert_allclose(led_colour(bot, "warning"), amber)


@pytest.mark.parametrize(("robot_xml", "wheel_base"), [(None, 0.2), (TEST_MODEL, 0.3)])
@needs_mujoco
def test_without_drive_params_the_drive_takes_the_models_wheel_base(robot_xml, wheel_base):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bot = robot(robot_xml=robot_xml, params=None)
    with bot:
        assert bot.params.odometry.wheel_base == pytest.approx(wheel_base)


# --- Refusals ----------------------------------------------------------------------------------------


@needs_mujoco
def test_every_missing_name_is_named_in_one_error(tmp_path):
    path = mutated(
        tmp_path,
        ('<velocity name="left_motor"', '<velocity name="other_motor"'),
        ('<geom name="right_wheel"', '<geom name="other_wheel"'),
    )
    with pytest.raises(RobotModelError) as caught:
        build_world(ROOM, path)
    assert '"left_motor"' in str(caught.value) and '"right_wheel"' in str(caught.value)


@needs_mujoco
def test_every_problem_of_the_model_stage_is_named_in_one_error(tmp_path):
    path = mutated(
        tmp_path,
        ('<joint name="left_wheel" type="hinge"', '<joint name="left_wheel" type="slide"'),
        (
            '<velocity name="right_motor" joint="right_wheel" gear="1" kv="0.5"',
            '<position name="right_motor" joint="right_wheel" gear="1" kp="0.5"',
        ),
    )
    with pytest.raises(RobotModelError) as caught:
        build_world(ROOM, path)
    assert '"left_wheel" must be a hinge' in str(caught.value)
    assert '"right_motor" must be a velocity actuator' in str(caught.value)


@needs_mujoco
def test_robot_geometry_names_a_missing_part_of_a_model_compiled_elsewhere(tmp_path):
    path = mutated(tmp_path, ('<velocity name="left_motor"', '<velocity name="other_motor"'))
    model = mujoco().MjSpec.from_file(str(path)).compile()
    with pytest.raises(RobotModelError, match='no actuator named "left_motor"'):
        robot_geometry(model)


REFUSALS = {
    "a mesh wheel": (
        [
            (
                '<geom name="left_wheel" type="cylinder" size="0.05 0.012"',
                '<geom name="left_wheel" type="mesh" mesh="shell"',
            )
        ],
        '"left_wheel" must be a cylinder or a sphere',
    ),
    "a motor on the other wheel": (
        [
            (
                '<velocity name="left_motor" joint="left_wheel"',
                '<velocity name="left_motor" joint="right_wheel"',
            )
        ],
        '"left_motor" must drive the joint "left_wheel"',
    ),
    "a wheel on a sprung mount": (
        [
            (
                '<body name="axle_mount">',
                '<body name="axle_mount"><joint type="slide" axis="0 0 1"/>',
            )
        ],
        '"left_wheel" must be fixed to the body "base"',
    ),
    "an axle along x": (
        [
            (
                '<body name="left_wheel" pos="0 0.15 0" euler="-1.5707963267948966 0 0">',
                '<body name="left_wheel" pos="0 0.15 0" euler="0 1.5707963267948966 0">',
            )
        ],
        '"left_wheel" turns about',
    ),
    "swapped wheels": (
        [
            ('<body name="left_wheel" pos="0 0.15 0"', '<body name="left_wheel" pos="0 -0.15 0"'),
            ('<body name="right_wheel" pos="0 -0.15 0"', '<body name="right_wheel" pos="0 0.15 0"'),
        ],
        "must be on the base's left",
    ),
    "wheels on two axles": (
        [('<body name="left_wheel" pos="0 0.15 0"', '<body name="left_wheel" pos="0.05 0.15 0"')],
        "not on one axle",
    ),
    "wheels of two radii": (
        [
            (
                '<geom name="right_wheel" type="cylinder" size="0.05',
                '<geom name="right_wheel" type="cylinder" size="0.06',
            )
        ],
        "0.06 m",
    ),
    "a geom named floor": ([('<geom name="chassis"', '<geom name="floor"')], '"floor"'),
    "a geom named like an obstacle": ([('<geom name="caster"', '<geom name="box_7"')], '"box_7"'),
    "a motor of gear 0": (
        [('joint="right_wheel" gear="1"', 'joint="right_wheel" gear="0"')],
        '"right_motor" must have a non-zero gear',
    ),
    "a wheel body with two joints": (
        [
            (
                '<joint name="left_wheel" type="hinge"',
                '<joint name="left_tilt" type="hinge" axis="1 0 0"/>\n'
                '          <joint name="left_wheel" type="hinge"',
            )
        ],
        '"left_wheel" must have one joint',
    ),
    "a wheel geom off its axis": (
        [
            (
                '<geom name="left_wheel" type="cylinder"',
                '<geom name="left_wheel" pos="0 0.01 0" type="cylinder"',
            )
        ],
        'geom "left_wheel" is off its axis',
    ),
}


@needs_mujoco
@pytest.mark.parametrize(("edits", "match"), REFUSALS.values(), ids=REFUSALS.keys())
def test_a_model_breaking_the_contract_is_refused_naming_the_part(tmp_path, edits, match):
    path = mutated(tmp_path, *edits)
    with pytest.raises(RobotModelError) as caught:
        build_world(ROOM, path)
    assert match in str(caught.value), f"expected {match!r} in: {caught.value}"
