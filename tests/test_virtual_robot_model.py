"""rl_hardware.virtual with a robot model from elsewhere: the contract in rl_hardware.virtual.world's
docstring, the maths behind its checks (NumPy only, so CI runs it), a second model
(tests/data/virtual_robot/) built every other way the contract allows, with each refusal, and the
command line's ``--check-model`` and ``--robot-xml``.
"""

import math
import shutil
import warnings

import numpy as np
import pytest

from rl_hardware.led import Led
from rl_hardware.virtual import RobotModelError, build_world, cli, robot_geometry, world
from rl_hardware.virtual.world import (
    AXLE_ANGLE_TOLERANCE,
    AXLE_OFFSET_TOLERANCE,
    LED_DIM,
    RADIUS_TOLERANCE,
    RESERVED_NAMES,
    RESERVED_PREFIXES,
    axle_problems,
    distance_to_axis,
    footprint_radius,
    led_colours,
    planar_pose,
    radius_problem,
    wheel_scale,
)
from rl_navigation.sim.geometry import clearance
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from tests.helpers import needs_mujoco, needs_video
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
WHEEL_REACH = 0.15 + math.hypot(0.05, 0.012)  # the test model's wheels: 0.15 m out, 0.05 x 0.012 m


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


def test_the_footprint_is_the_farthest_reach_of_any_part_in_the_plane():
    centres = np.array([[0.1, 0.0], [0.0, -0.2], [-0.05, 0.05]])
    assert footprint_radius(centres, np.array([0.05, 0.01, 0.2])) == pytest.approx(
        math.hypot(0.05, 0.05) + 0.2
    )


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


def broken_model(tmp_path):
    """The test model without its ``left_motor`` and ``right_wheel`` geom: refused by the names."""
    return mutated(
        tmp_path,
        ('<velocity name="left_motor"', '<velocity name="other_motor"'),
        ('<geom name="right_wheel"', '<geom name="other_wheel"'),
    )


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
    assert geometry.footprint_radius == pytest.approx(WHEEL_REACH), (
        "the wheels reach farthest (0.15 m out, a cylinder's bounding sphere each); the mesh shell "
        "and the LEDs collide with nothing and do not count"
    )


FOOTPRINTS = {
    "a visual geom far out does not count": (
        [
            (
                '<geom class="ornament" name="led_power" type="sphere" size="0.01" pos="0 0.05 0.1"',
                '<geom class="ornament" name="led_power" type="sphere" size="0.01" pos="0 0.5 0.1"',
            )
        ],
        WHEEL_REACH,
    ),
    "a colliding geom far out does": (
        [
            (
                '<geom name="caster" type="sphere" size="0.02" pos="0.12 0 -0.03"',
                '<geom name="caster" type="sphere" size="0.02" pos="0.4 0 -0.03"',
            )
        ],
        0.42,
    ),
    "a base authored away from the origin reaches as far": (
        [('<body name="base" pos="0 0 0.05">', '<body name="base" pos="1 2 0.05">')],
        WHEEL_REACH,
    ),
    "wheels that collide with nothing still do": (
        [
            (
                f'<geom name="{wheel}" type="cylinder"',
                f'<geom name="{wheel}" contype="0" conaffinity="0" type="cylinder"',
            )
            for wheel in ("left_wheel", "right_wheel")
        ],
        WHEEL_REACH,
    ),
}


@needs_mujoco
@pytest.mark.parametrize(("edits", "expected"), FOOTPRINTS.values(), ids=FOOTPRINTS.keys())
def test_the_footprint_counts_the_wheels_and_what_collides(tmp_path, edits, expected):
    path = mutated(tmp_path, *edits)
    assert robot_geometry(build_world(ROOM, path)).footprint_radius == pytest.approx(expected)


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
    path = broken_model(tmp_path)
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
    "a geom named person": ([('<geom name="caster"', '<geom name="person"')], '"person"'),
    "a body named person": (
        [('<body name="axle_mount">', '<body name="person">')],
        'a body named "person"',
    ),
    "a body named like the person's": (
        [('<body name="axle_mount">', '<body name="person_seat">')],
        'a body named "person_seat"',
    ),
    "a geom named like the person's": (
        [('<geom name="caster"', '<geom name="person_hat"')],
        '"person_hat"',
    ),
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


@needs_mujoco
@pytest.mark.parametrize("name", ["floor", "box_7", "wall_mount"])
def test_a_body_may_take_an_arena_geoms_name_since_the_arena_adds_no_such_body(tmp_path, name):
    path = mutated(tmp_path, ('<body name="axle_mount">', f'<body name="{name}">'))
    build_world(ROOM, path)  # the arena adds only the person's body, so these clash with nothing


# --- The command line -------------------------------------------------------------------------------


@needs_mujoco
def test_check_model_prints_the_geometry_the_sonars_and_the_leds(capsys):
    assert cli.main(["--check-model", "--robot-xml", str(TEST_MODEL)]) == 0
    out = capsys.readouterr().out
    for text in (
        "wheel radius 0.0500 m",
        "wheel base 0.3000 m",
        "wheel scale left +2, right -1",
        f"footprint radius {WHEEL_REACH:.4f} m",
        "front: trigger 0, echo 1, at (0.150, 0.000) m facing 0.0 degrees",
        "power: pin 2",
        "warning: pin 3",
    ):
        assert text in out, f"expected {text!r} in:\n{out}"


@needs_mujoco
def test_check_model_prints_a_mount_just_off_zero_as_zero(capsys, tmp_path):
    path = mutated(
        tmp_path,
        (
            '<site name="sonar_front" pos="0.15 0 0.03"',
            '<site name="sonar_front" pos="0.15 -0.0001 0.03"',
        ),
    )
    assert cli.main(["--check-model", "--robot-xml", str(path)]) == 0
    assert "at (0.150, 0.000) m" in capsys.readouterr().out


@needs_mujoco
@pytest.mark.parametrize("bare", [("left_wheel",), ("right_wheel",), ("left_wheel", "right_wheel")])
def test_check_model_notes_the_wheel_joints_without_armature_and_still_accepts_them(
    capsys, tmp_path, bare
):
    joint = '<joint name="{}" type="hinge" axis="0 0 -1" damping="0.0001"'
    path = mutated(
        tmp_path,
        *((joint.format(wheel) + ' armature="0.0005"', joint.format(wheel)) for wheel in bare),
    )
    assert cli.main(["--check-model", "--robot-xml", str(path)]) == 0
    out = capsys.readouterr().out
    (note,) = [line for line in out.splitlines() if line.startswith("note:")]
    assert [wheel for wheel in ("left_wheel", "right_wheel") if wheel in note] == list(bare)
    assert "armature" in note
    assert "the model follows the contract." in out


@needs_mujoco
@pytest.mark.parametrize("arguments", [[], ["--robot-xml", str(TEST_MODEL)]])
def test_check_model_has_no_note_for_wheel_joints_with_armature(capsys, arguments):
    assert cli.main(["--check-model", *arguments]) == 0
    assert "note:" not in capsys.readouterr().out


@needs_mujoco
def test_check_model_without_a_model_checks_the_packaged_one(capsys):
    assert cli.main(["--check-model"]) == 0
    out = capsys.readouterr().out
    assert "wheel base 0.2000 m" in out
    assert "left: trigger 2, echo 3, at (0.071, 0.071) m facing 45.0 degrees" in out


REFUSED_RUNS = [
    pytest.param(["--check-model"], id="check"),
    pytest.param(["--headless", "--seconds", "1"], id="run"),
    pytest.param(
        ["--record", "{tmp}/refused.mp4", "--seconds", "1"], id="record", marks=needs_video
    ),
]


def refused(capsys, tmp_path, argv, path):
    """Run the command line on the model at ``path``: it must be refused, with no traceback, no
    sonar line and no recording; returns what it printed to stderr."""
    argv = [arg.replace("{tmp}", str(tmp_path)) for arg in argv]
    assert cli.main([*argv, "--robot-xml", str(path)]) == cli.MODEL_REFUSED_EXIT
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "front" not in captured.out
    assert not (tmp_path / "refused.mp4").exists(), "a refused model records nothing"
    return captured.err


def test_a_refused_model_has_its_own_exit_status_not_argparses():
    assert cli.MODEL_REFUSED_EXIT == 3, "2 is argparse's usage error (and no display's)"


@needs_mujoco
@pytest.mark.parametrize("argv", REFUSED_RUNS)
def test_a_refused_model_names_every_problem_without_a_traceback(capsys, tmp_path, argv):
    err = refused(capsys, tmp_path, argv, broken_model(tmp_path))
    assert '"left_motor"' in err and '"right_wheel"' in err


@needs_mujoco
@pytest.mark.parametrize("argv", REFUSED_RUNS)
@pytest.mark.parametrize("caster_x", [1.2, 3.0], ids=["no room drawn", "room impossible"])
def test_a_footprint_too_big_for_the_room_is_refused_naming_it(capsys, tmp_path, argv, caster_x):
    path = mutated(
        tmp_path,
        (
            '<geom name="caster" type="sphere" size="0.02" pos="0.12 0 -0.03"',
            f'<geom name="caster" type="sphere" size="0.02" pos="{caster_x} 0 -0.03"',
        ),
    )
    err = refused(capsys, tmp_path, argv, path)
    assert f"footprint, {caster_x + 0.02:.2f} m, does not fit the 5 x 5 m room" in err
    assert "units" in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--headless"],
        ["--seconds", "1"],
        ["--keys", "drive.keys"],
        ["--demo"],
        ["--record", "out.mp4"],
        ["--seed", "2"],
        ["--drive-config", "robot.toml"],
    ],
)
def test_check_model_runs_nothing_so_run_flags_are_refused(capsys, monkeypatch, extra):
    monkeypatch.setattr(cli, "VirtualRobot", None)  # nothing may run
    with pytest.raises(SystemExit):
        cli.main(["--check-model", *extra])
    assert "--check-model runs nothing" in capsys.readouterr().err


@needs_mujoco
def test_a_model_drives_headless_from_the_command_line(capsys):
    assert cli.main(["--robot-xml", str(TEST_MODEL), "--headless", "--seconds", "0.5"]) == 0
    assert "front" in capsys.readouterr().out


@needs_mujoco
def test_the_room_keeps_a_bigger_robots_footprint_clear_at_the_start():
    footprint = robot_geometry(build_world(ROOM, TEST_MODEL)).footprint_radius
    gap = footprint + LayoutParams().margin
    for seed in range(20):
        layout, _ = cli.room(seed, TEST_MODEL)
        assert clearance(layout.arena, layout.start[:2])[0] >= gap, f"seed {seed}"


@needs_mujoco
def test_the_packaged_robots_room_is_the_one_drawn_by_default():
    layout_seed, _ = np.random.SeedSequence(3).spawn(2)
    expected = generate_layout(np.random.default_rng(layout_seed))
    layout, _ = cli.room(3, None)
    np.testing.assert_array_equal(layout.start, expected.start, err_msg="the demo's room moved")
    np.testing.assert_array_equal(layout.arena.circle_centers, expected.arena.circle_centers)


@needs_video
def test_a_model_records_offscreen(mujoco_gl, capsys, tmp_path):
    path = tmp_path / "model.mp4"
    argv = ["--record", str(path), "--seconds", "1", "--fps", "5", "--size", "160x120"]
    assert cli.main([*argv, "--robot-xml", str(TEST_MODEL)]) == 0
    assert f"wrote 5 frames to {path}" in capsys.readouterr().out
