"""rl_hardware.virtual: the virtual robot in MuJoCo, headless and on virtual time.

Everything runs on one VirtualClock in one thread: physics, the drive's ticks and the drivers' own
waits. The motion tests check properties (forward goes forward, a left turn is counter-clockwise, the
body follows the drive's own speeds within the actuator's lag), not tuned trajectories.
"""

import dataclasses
import importlib.util
import itertools
import math
import os

import numpy as np
import pytest

from rl_hardware.drive import DifferentialDrive, speed_to_duty
from rl_hardware.drive_config import parse_drive_config
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.led import Led, Pattern
from rl_hardware.range_finder import Status
from rl_hardware.virtual import (
    LED_DIM,
    MotorModel,
    WheelTruth,
    believed_wheels,
    build_world,
    cli,
    launch,
    recording,
    robot_geometry,
)
from rl_hardware.virtual.sensors import VirtualEncoders
from rl_hardware.virtual.world import timestep_ns
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.kinematics import unicycle_step
from rl_navigation.sim.odometry import WheelOdometry
from tests.helpers import documented_drive_settings, needs_mujoco, needs_video
from tests.virtual_helpers import (
    MODELS,
    MS,
    PERIOD_NS,
    ROBOT_XML,
    ROOM,
    START,
    drive_for,
    hardware,
    led_colour,
    model_robot,
    mujoco,
    params,
    posted,
    robot,
    sonar,
    wrapped,
)

# How far a wheel may slip on the floor in 0.1 s, in metres: 2.5 percent of what it rolls at 0.4 m/s.
SLIP_LIMIT = 0.001

# --- The motor plant (no MuJoCo) -------------------------------------------------------------------


def test_the_motor_plant_inverts_the_drives_duty_mapping():
    drive_params = params(dead_zone=0.1)
    motor = MotorModel(max_wheel_speed=0.5, dead_zone=0.1)
    for speed in (-0.5, -0.31, -0.01, 0.0, 0.02, 0.25, 0.5):
        assert motor.speed(speed_to_duty(speed, drive_params)) == pytest.approx(speed, abs=1e-12)


@pytest.mark.parametrize("v", [0.31, -0.31, 0.04, -0.04])
@pytest.mark.parametrize("inverted", list(itertools.product((False, True), repeat=2)))
def test_the_believed_wheels_undo_the_drives_duties(v, inverted):
    settings = params(
        max_accel=1000.0,  # one tick reaches the command
        left_inverted=inverted[0],
        right_inverted=inverted[1],
        dead_zone=0.3,
        right_dead_zone=0.12,
        left_gain=0.8,
        right_gain=1.1,
    )
    assert believed_speeds(settings, v) == pytest.approx((v, v))


def test_a_gain_above_1_saturates_at_full_duty():
    # The right wheel needs a gain of 1.25 to keep up: at full duty it makes 0.5 / 1.25 = 0.4 m/s.
    assert believed_speeds(params(max_accel=1000.0, right_gain=1.25), 0.5) == pytest.approx(
        (0.5, 0.4)
    )


def believed_speeds(settings, v):
    """The wheel speeds the settings' own wheels give for the duties the drive writes for ``v``."""
    clock = VirtualClock()
    with FakeMotorBoard(clock) as board:
        drive = DifferentialDrive.on_board(board, 0, 1, clock, settings)
        drive.command(v, 0.0)
        clock.sleep_ns(settings.period_ns)
        drive.tick()
        duties = board.duty(0), board.duty(1)
        drive.close()
    return tuple(
        wheel.speed(duty, turning=False)[0]
        for wheel, duty in zip(believed_wheels(settings), duties, strict=True)
    )


def test_the_motor_plant_is_still_inside_its_dead_zone_and_saturates_at_full_duty():
    motor = MotorModel(max_wheel_speed=0.4, dead_zone=0.2)
    assert motor.speed(0.0) == 0.0
    assert motor.speed(0.2) == 0.0
    assert motor.speed(-0.19) == 0.0
    assert motor.speed(1.0) == pytest.approx(0.4)
    assert motor.speed(-1.0) == pytest.approx(-0.4)
    assert motor.speed(0.6) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_wheel_speed": 0.0},
        {"max_wheel_speed": math.inf},
        {"dead_zone": 1.0},
        {"dead_zone": -0.1},
    ],
)
def test_the_motor_plant_refuses_impossible_values(kwargs):
    values = {"max_wheel_speed": 0.5, "dead_zone": 0.0} | kwargs
    with pytest.raises(ValueError):
        MotorModel(**values)


# --- The world ---------------------------------------------------------------------------------------


@needs_mujoco
def test_the_world_has_one_geom_per_obstacle_in_the_arenas_frame():
    arena = Arena(
        3.0,
        2.0,
        circle_centers=np.array([[1.0, 1.0]]),
        circle_radii=np.array([0.2]),
        boxes=np.array([[2.0, 0.2, 2.4, 0.6]]),
        walls=np.array([[[0.5, 1.5], [1.5, 1.5]], [[2.6, 0.5], [2.6, 1.5]]]),
    )
    model = build_world(arena)
    mj = mujoco()

    def geom(name):
        index = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
        assert index >= 0, f"no geom {name}"
        return (
            model.geom_type[index],
            model.geom_pos[index],
            model.geom_size[index],
            model.geom_quat[index],
        )

    kind, pos, size, _ = geom("circle_0")
    assert kind == mj.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(pos[:2], [1.0, 1.0])
    assert size[0] == pytest.approx(0.2)
    kind, pos, size, _ = geom("box_0")
    assert kind == mj.mjtGeom.mjGEOM_BOX
    np.testing.assert_allclose(pos[:2], [2.2, 0.4])
    np.testing.assert_allclose(size[:2], [0.2, 0.2])
    kind, pos, size, quat = geom("wall_0")
    assert kind == mj.mjtGeom.mjGEOM_BOX
    np.testing.assert_allclose(pos[:2], [1.0, 1.5])
    assert size[0] == pytest.approx(0.5), "a free wall is a thin box along its segment"
    np.testing.assert_allclose(quat, [1.0, 0.0, 0.0, 0.0], atol=1e-9)
    _, pos, _, quat = geom("wall_1")
    np.testing.assert_allclose(pos[:2], [2.6, 1.0])
    half_turn = math.sqrt(0.5)
    np.testing.assert_allclose(quat, [half_turn, 0.0, 0.0, half_turn], atol=1e-9)
    # The four boundary walls' inner faces are the arena's edges.
    faces = []
    for name in ("boundary_west", "boundary_east", "boundary_south", "boundary_north"):
        _, pos, size, _ = geom(name)
        faces.append((pos[0] + size[0], pos[0] - size[0], pos[1] + size[1], pos[1] - size[1]))
    assert faces[0][0] == pytest.approx(0.0)
    assert faces[1][1] == pytest.approx(3.0)
    assert faces[2][2] == pytest.approx(0.0)
    assert faces[3][3] == pytest.approx(2.0)


@needs_mujoco
def test_the_world_reads_the_robots_wheel_geometry():
    geometry = robot_geometry(build_world(ROOM))
    assert geometry.wheel_base == pytest.approx(0.2)
    assert geometry.wheel_radius == pytest.approx(0.035)


@needs_mujoco
@pytest.mark.parametrize(
    ("tag", "name"),
    [
        ("body", "base"),
        ("body", "left_wheel"),
        ("body", "right_wheel"),
        ("joint", "left_wheel"),
        ("joint", "right_wheel"),
        ("geom", "left_wheel"),
        ("geom", "right_wheel"),
        ("velocity", "left_motor"),
        ("velocity", "right_motor"),
    ],
)
def test_a_robot_model_missing_a_named_element_is_refused_naming_it(tmp_path, tag, name):
    original = ROBOT_XML.read_text(encoding="utf-8")
    text = original.replace(f'<{tag} name="{name}"', f'<{tag} name="renamed"')
    assert text != original
    path = tmp_path / "robot.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=f'"{name}"'):
        build_world(ROOM, robot_xml=path)


@needs_mujoco
def test_a_robot_model_whose_base_is_not_free_is_refused(tmp_path):
    text = ROBOT_XML.read_text(encoding="utf-8").replace('<freejoint name="base"/>', "")
    path = tmp_path / "robot.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="free joint"):
        build_world(ROOM, robot_xml=path)


@needs_mujoco
def test_a_timestep_that_is_not_whole_nanoseconds_is_refused(tmp_path):
    text = ROBOT_XML.read_text(encoding="utf-8").replace(
        'timestep="0.002"', 'timestep="0.0020000005"'
    )
    path = tmp_path / "robot.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="nanoseconds"):
        build_world(ROOM, robot_xml=path)


@needs_mujoco
def test_the_robot_starts_at_its_pose_in_the_arenas_frame():
    with robot(start=(1.0, 0.5, math.pi / 2)) as bot:
        np.testing.assert_allclose(bot.true_pose(), [1.0, 0.5, math.pi / 2], atol=1e-9)
        origin, axis = bot.sonar_pose("front")
        np.testing.assert_allclose(origin, [1.0, 0.6], atol=1e-9)
        assert axis == pytest.approx(math.pi / 2)


# --- The viewer's Reset (mj_resetData) -------------------------------------------------------------

EXACT_ENCODERS = WheelOdometry(wheel_base=0.2, noise_per_metre=0.0)


@needs_mujoco
def test_a_reset_puts_each_robot_back_at_its_own_start():
    starts = [(1.0, 1.5, 0.0), (2.0, 0.5, math.pi / 2)]
    with robot(start=starts[0]) as first, robot(start=starts[1]) as second:
        for bot, start in zip((first, second), starts, strict=True):
            drive_for(bot, 0.3, 0.5, 1000 * MS)
            mujoco().mj_resetData(bot.model, bot.data)
            np.testing.assert_allclose(
                bot.true_pose(),
                start,
                atol=1e-9,
                err_msg="The viewer's Reset should put the robot back at its start, not at (0, 0).",
            )


@needs_mujoco
def test_a_reset_is_told_once_at_the_next_physics_step():
    """The viewer's Reset is applied inside ``sync``, on the clock's thread, outside the robot's
    physics step: the robot notices it at its next step (the time went back) and tells ``on_reset``,
    which the command line posts."""
    with robot() as bot:
        told = []
        bot.on_reset = lambda: told.append(bot.clock.now_ns())
        drive_for(bot, 0.3, 0.0, 500 * MS)
        assert told == [], "no reset, nothing told"
        mujoco().mj_resetData(bot.model, bot.data)
        reset_at = bot.clock.now_ns()
        bot.advance(100 * MS)
        assert len(told) == 1 and reset_at < told[0] <= reset_at + 2 * timestep_ns(bot.model)


@needs_mujoco
def test_reset_to_start_does_what_the_viewers_reset_does():
    with robot() as bot:
        told = []
        bot.on_reset = lambda: told.append(bot.clock.now_ns())
        drive_for(bot, 0.3, 0.5, 500 * MS)
        before = bot.wheel_angles()
        bot.reset_to_start()
        np.testing.assert_allclose(bot.true_pose(), START, atol=1e-9)
        np.testing.assert_array_equal(bot.wheel_angles(), before)
        bot.advance(10 * MS)
        assert len(told) == 1


@needs_mujoco
def test_the_wheel_angles_do_not_jump_across_a_reset():
    with robot() as bot:
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        before = bot.wheel_angles()
        assert np.all(before > 1.0), "The wheels should have rolled before the reset."
        mujoco().mj_resetData(bot.model, bot.data)
        np.testing.assert_array_equal(
            bot.wheel_angles(),
            before,
            err_msg="A reset moves the robot, not its wheels' count: read straight after it.",
        )


@needs_mujoco
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_noise_free_encoders_never_count_a_reset_as_travel(model):
    with model_robot(model) as bot:
        encoders = VirtualEncoders(
            bot, dataclasses.replace(EXACT_ENCODERS, wheel_base=model.wheel_base)
        )
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        encoders.read()
        mujoco().mj_resetData(bot.model, bot.data)
        np.testing.assert_array_equal(encoders.read(), [0.0, 0.0])
        drive_for(bot, 0.3, 0.0, 200 * MS)
        travel = encoders.read()
    assert np.all(travel >= 0.0), f"Driving forward, no wheel may read backward travel: {travel}."


@needs_mujoco
def test_a_robot_still_commanded_drives_on_from_its_start_after_a_reset():
    with robot() as bot:
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        mujoco().mj_resetData(bot.model, bot.data)
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        pose = bot.true_pose()
    # 0.3 m in 1 s, less what the drive's ramp and the wheels' lag cost from standing (1.6 cm)
    assert pose[0] - START[0] == pytest.approx(0.3, abs=0.05), (
        f"After a reset the robot should drive on from its start at 0.3 m/s, got {pose}."
    )
    assert pose[1] == pytest.approx(START[1], abs=0.01), f"It should drive on straight, got {pose}."


@needs_mujoco
def test_the_viewers_reset_inside_sync_returns_the_robot_to_its_start():
    class ResettingViewer:
        """MuJoCo's passive viewer applies Simulation -> Reset inside ``sync()``."""

        def __init__(self, bot, at_frame):
            self.bot, self.at_frame, self.frames = bot, at_frame, 0

        def sync(self):
            self.frames += 1
            if self.frames == self.at_frame:
                mujoco().mj_resetData(self.bot.model, self.bot.data)

    with robot() as bot:
        encoders = VirtualEncoders(bot, EXACT_ENCODERS)
        viewer = ResettingViewer(bot, at_frame=60)  # one second in, at 60 frames a second
        bot.every(
            launch.FRAME_NS, launch.paced(viewer, bot, monotonic=lambda: 0.0, sleep=lambda _: None)
        )
        drive_for(bot, 0.3, 0.0, 900 * MS)
        encoders.read()  # the count so far, so the next read spans the reset
        drive_for(bot, 0.3, 0.0, 100 * MS + launch.FRAME_NS // 2)
        assert bot.true_pose()[0] == pytest.approx(START[0], abs=0.01), "The reset should have run."
        readings = [encoders.read()]
        for _ in range(5):
            drive_for(bot, 0.3, 0.0, 100 * MS)
            readings.append(encoders.read())
        pose = bot.true_pose()
    assert np.all(np.array(readings) >= 0.0), f"No reading may count the reset: {readings}."
    assert pose[0] > START[0] + 0.05, f"The robot should drive on from its start, got {pose}."


@needs_mujoco
def test_drive_params_that_differ_from_the_model_are_reported_not_refused():
    with pytest.warns(UserWarning, match="wheel base"):
        bot = robot(params=params(odometry=WheelOdometry(wheel_base=0.25)))
    bot.close()


# --- Time ---------------------------------------------------------------------------------------------


@needs_mujoco
def test_physics_runs_on_the_clock_in_whole_steps():
    with robot() as bot:
        bot.advance(123 * MS)
        assert bot.clock.now_ns() == 123 * MS
        assert bot.physics_time_ns == 122 * MS, "61 steps of 2 ms are due by 123 ms"
        assert bot.data.time == pytest.approx(0.122)


@needs_mujoco
def test_a_repeating_action_runs_on_its_period_until_close():
    bot = robot()
    times = []
    bot.every(30 * MS, lambda: times.append(bot.clock.now_ns()))
    bot.advance(100 * MS)
    assert times == [30 * MS, 60 * MS, 90 * MS]
    bot.close()
    bot.clock.sleep_ns(100 * MS)
    assert times == [30 * MS, 60 * MS, 90 * MS], "closing stops every repeating action"


@needs_mujoco
def test_an_error_in_a_scheduled_action_closes_the_robot_and_surfaces():
    bot = robot()

    def boom():
        raise RuntimeError("boom")

    bot.every(10 * MS, boom)
    with pytest.raises(RuntimeError, match="boom"):
        bot.advance(50 * MS)
    assert bot.closed
    assert bot.board.held == frozenset(), "closing gave the motor channels back"


@needs_mujoco
def test_a_closed_robot_refuses_to_advance():
    bot = robot()
    bot.close()
    bot.close()  # twice is a no-op
    with pytest.raises(RuntimeError, match="closed"):
        bot.advance(MS)


# --- Motion ---------------------------------------------------------------------------------------------


@needs_mujoco
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_forward_goes_forward_straight_at_the_commanded_speed(model):
    with model_robot(model) as bot:
        drive_for(bot, 0.3, 0.0, 400 * MS)  # past the ramp
        before = bot.true_pose()
        drive_for(bot, 0.3, 0.0, 500 * MS)
        x, y, theta = bot.true_pose()
    assert x - before[0] == pytest.approx(0.15, rel=0.03), "0.3 m/s for 0.5 s"
    assert abs(y - START[1]) < 1e-3, "both wheels at one speed"
    assert abs(theta) < 1e-3, "both wheels at one speed"


@needs_mujoco
def test_backward_goes_backward():
    with robot() as bot:
        drive_for(bot, -0.3, 0.0, 500 * MS)
        assert bot.true_pose()[0] < START[0] - 0.05


@needs_mujoco
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_a_left_turn_is_counter_clockwise_on_the_spot(model):
    with model_robot(model) as bot:
        drive_for(bot, 0.0, 1.0, 1000 * MS)
        x, y, theta = bot.true_pose()
    assert 0.8 < theta < 1.0
    assert math.hypot(x - START[0], y - START[1]) < 0.01


def integrate_drive(bot, v, omega, duration_ns):
    """Drive and integrate the drive's own ramped wheel speeds through the unicycle model."""
    wheel_base = bot.params.odometry.wheel_base
    pose = bot.true_pose()
    end = bot.clock.now_ns() + duration_ns
    while bot.clock.now_ns() < end:
        bot.drive.command(v, omega)
        left, right = bot.drive.speeds
        pose = unicycle_step(pose, (left + right) / 2, (right - left) / wheel_base, PERIOD_NS / 1e9)
        bot.advance(PERIOD_NS)
    return pose


def actuator_lag_s(bot):
    """How long a wheel trails the drive's ramp, on average, when each drive tick's step in speed asks
    for more than the motor's torque and the wheel makes it up before the next tick (``max_accel``
    from 0.4 to 2.8 m/s^2 on the packaged model).

    It gains speed at the full torque until the error is ``torque / gain``, then closes the rest with
    the velocity loop's ``tau = inertia / gain``; the inertia is half the robot at the rim, the wheel
    and its armature. The area between the two speeds, over the step, is the lag."""
    mj = mujoco()
    model = bot.model
    base = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
    wheel = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_wheel")
    motor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, "left_motor")
    radius = bot.geometry.wheel_radius
    armature = model.dof_armature[model.joint("left_wheel").dofadr[0]]
    inertia = model.body_subtreemass[base] / 2 * radius**2 + model.body_inertia[wheel][2] + armature
    step = bot.params.max_accel * bot.params.period_ns / 1e9 / radius
    torque = model.actuator_forcerange[motor][1]
    gain = model.actuator_gainprm[motor][0]
    assert step * gain > torque, "the lag below is a saturated motor's"
    return inertia * step / (2 * torque) + inertia * torque / (2 * gain**2 * step)


@needs_mujoco
def test_a_straight_run_follows_the_drives_own_ramped_speeds_within_the_actuator_lag():
    with robot() as bot:
        expected = integrate_drive(bot, 0.4, 0.0, 1000 * MS)
        actual = bot.true_pose()
        lag = actuator_lag_s(bot)
    # Starting from rest the body trails the commanded speed by about v times that lag.
    assert np.hypot(*(actual[:2] - expected[:2])) <= 0.4 * lag + 1e-3


@needs_mujoco
def test_a_turn_follows_the_drives_heading_within_the_scrub_of_its_wheels():
    with robot() as bot:
        expected = integrate_drive(bot, 0.2, 0.8, 1000 * MS)
        actual = bot.true_pose()
    # A turning wheel scrubs: the measured model loses about 3 percent of the heading.
    turned = expected[2] - START[2]
    assert abs(wrapped(actual[2] - expected[2])) <= 0.05 * abs(turned)


@needs_mujoco
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_wheels_roll_forward_positive_without_slipping_at_a_steady_speed(model):
    with model_robot(model) as bot:
        drive_for(bot, 0.3, 0.0, 300 * MS)  # past the ramp
        start_angles, start_x = bot.wheel_angles(), bot.true_pose()[0]
        drive_for(bot, 0.3, 0.0, 700 * MS)
        rolled = (bot.wheel_angles() - start_angles) * bot.geometry.wheel_radius
        travelled = bot.true_pose()[0] - start_x
    np.testing.assert_allclose(rolled, [travelled, travelled], rtol=0.005)


def wheel_slip(bot, v, omega, duration_ns, every_ns=100 * MS):
    """Drive and return how far each ``(left, right)`` wheel rolled beyond the ground that passed
    under it, in metres, one row every ``every_ns``."""
    wheel_base, radius = bot.geometry.wheel_base, bot.geometry.wheel_radius
    slips = []
    for _ in range(duration_ns // every_ns):
        angles, pose = bot.wheel_angles(), bot.true_pose()
        drive_for(bot, v, omega, every_ns)
        x, y, theta = bot.true_pose() - pose
        turn = wrapped(theta)
        heading = pose[2] + turn / 2
        forward = x * math.cos(heading) + y * math.sin(heading)
        ground = np.array([forward - turn * wheel_base / 2, forward + turn * wheel_base / 2])
        slips.append((bot.wheel_angles() - angles) * radius - ground)
    return np.array(slips)


@needs_mujoco
@pytest.mark.parametrize("max_accel", [0.25, 1.0])
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_wheels_hold_the_ground_while_the_drive_ramps_and_reverses(model, max_accel):
    """Rubber on a hard floor holds at these accelerations: its grip is about 1 g."""
    odometry = WheelOdometry(wheel_base=model.wheel_base)
    with model_robot(model, params=params(max_accel=max_accel, odometry=odometry)) as bot:
        bot.advance(200 * MS)  # it settles on its wheels
        slips = np.concatenate(
            [
                wheel_slip(bot, v, omega, duration_ms * MS)
                for v, omega, duration_ms in (
                    (0.4, 0.0, 1000),  # a ramp up
                    (0.0, 2.0, 1000),  # straight into a turn on the spot
                    (0.0, -2.0, 1500),  # the turn reversed
                    (-0.3, 0.0, 1000),  # into reverse
                )
            ]
        )
    assert np.abs(slips).max() <= SLIP_LIMIT, (
        f"a wheel slipped {1e3 * np.abs(slips).max():.1f} mm in 0.1 s"
    )


@needs_mujoco
def test_halt_stops_the_robot_within_the_lag():
    with robot() as bot:
        drive_for(bot, 0.3, 0.0, 500 * MS)
        bot.drive.halt()
        bot.advance(100 * MS)
        stopped = bot.true_pose()
        bot.drive.command(0.3, 0.0)  # ignored while halted
        bot.advance(300 * MS)
        np.testing.assert_allclose(bot.true_pose(), stopped, atol=1e-3)


@needs_mujoco
def test_the_watchdog_stops_a_robot_that_is_no_longer_commanded():
    with robot() as bot:
        bot.drive.command(0.3, 0.0)
        bot.advance(700 * MS)  # the watchdog fires at 500 ms
        stopped = bot.true_pose()
        assert stopped[0] > START[0] + 0.05, "it drove until the watchdog fired"
        bot.advance(500 * MS)
        np.testing.assert_allclose(bot.true_pose(), stopped, atol=1e-3)


@needs_mujoco
def test_a_slower_motor_than_the_drive_believes_drives_slower():
    slow_motor = MotorModel(max_wheel_speed=0.25)
    with robot(wheels=(WheelTruth(slow_motor, slow_motor),) * 2) as bot:
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        slow = bot.true_pose()[0] - START[0]
    with robot() as bot:
        drive_for(bot, 0.3, 0.0, 1000 * MS)
        normal = bot.true_pose()[0] - START[0]
    assert slow == pytest.approx(normal / 2, rel=0.05)


@needs_mujoco
@pytest.mark.parametrize("inverted", list(itertools.product((False, True), repeat=2)))
def test_a_robot_wired_as_its_settings_say_drives_the_way_it_is_told(inverted):
    left, right = inverted
    settings = params(
        left_inverted=left,
        right_inverted=right,
        left_dead_zone=0.1,
        right_dead_zone=0.25,
        right_gain=0.9,
    )
    with robot(params=settings) as bot:
        drive_for(bot, 0.2, 0.0, 1000 * MS)
        np.testing.assert_allclose(
            bot.wheel_rim_speeds(), [0.2, 0.2], rtol=0.01, err_msg="both wheels at the command"
        )
        assert abs(wrapped(bot.true_pose()[2])) < 0.01, "it drives straight"
        signs = [math.copysign(1, duty) for duty in (bot.board.duty(0), bot.board.duty(1))]
        assert signs == [-1 if side else 1 for side in inverted], (
            "the board gets the robot's duties"
        )
        drive_for(bot, 0.0, 1.0, 1000 * MS)
        rims = bot.wheel_rim_speeds()
        assert rims[0] < 0 < rims[1], "a left turn is counter-clockwise"


@needs_mujoco
def test_a_wheel_wired_against_the_settings_turns_backward():
    settings = params()
    left, right = believed_wheels(settings)
    with robot(params=settings, wheels=(left, dataclasses.replace(right, inverted=True))) as bot:
        drive_for(bot, 0.2, 0.0, 800 * MS)
        rims = bot.wheel_rim_speeds()
    assert rims[0] > 0.1 and rims[1] < -0.1, "only the miswired right wheel runs backward"


def test_a_wheel_with_a_breakaway_is_refused():
    motor = MotorModel(max_wheel_speed=0.5)
    sticky = WheelTruth(motor, motor, breakaway_margin=0.05)
    for wheels in ((sticky, WheelTruth(motor, motor)), (WheelTruth(motor, motor), sticky)):
        with pytest.raises(ValueError, match="breakaway_margin"):
            robot(wheels=wheels)


# --- Sonars -------------------------------------------------------------------------------------------


@needs_mujoco
@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_a_sonar_reads_the_distance_to_the_wall_it_faces(model):
    with model_robot(model) as bot:
        reading = sonar(bot, "front").measure()
    assert reading.status is Status.OK
    assert reading.range_m == pytest.approx(3.0 - (START[0] + model.front_sonar_x), abs=0.02)


@needs_mujoco
def test_a_sonar_with_nothing_in_range_reports_no_echo():
    with robot(arena=Arena(12.0, 12.0), start=(6.0, 6.0, 0.0)) as bot:
        assert sonar(bot, "front").measure().status is Status.NO_ECHO


@needs_mujoco
def test_a_sonar_hears_from_where_the_robot_is_when_it_pings():
    with robot() as bot:
        front = sonar(bot, "front")
        ranges = []
        for _ in range(5):
            bot.drive.command(0.4, 0.0)
            ranges.append(front.measure().range_m)
            bot.advance(100 * MS)
    assert all(later < earlier for earlier, later in itertools.pairwise(ranges))


@needs_mujoco
def test_the_drive_keeps_ticking_while_a_sonar_measures():
    with robot() as bot:
        bot.drive.command(0.3, 0.0)
        bot.advance(200 * MS)  # at full speed after the ramp
        before, started = bot.true_pose()[0], bot.clock.now_ns()
        sonar(bot, "front").measure()
        elapsed_s = (bot.clock.now_ns() - started) / 1e9
        assert elapsed_s > 0.005, "the ping's round trip took virtual time"
        moved = bot.true_pose()[0] - before
        assert moved == pytest.approx(0.3 * elapsed_s, rel=0.2), (
            "the world advanced during the ping"
        )


@needs_mujoco
def test_the_watchdog_stops_the_wheels_during_a_long_measurement():
    with robot() as bot:
        bot.drive.command(0.3, 0.0)
        sonar(bot, "front", median_of=15).measure()  # 15 pings of 60 ms, past the 500 ms watchdog
        assert bot.drive.speeds == (0.0, 0.0)
        stopped = bot.true_pose()
        bot.advance(200 * MS)
        np.testing.assert_allclose(bot.true_pose(), stopped, atol=1e-3)


# --- LEDs -----------------------------------------------------------------------------------------------


LIT = np.array([0.1, 1.0, 0.2, 1.0])
DARK = np.array([0.1 * LED_DIM, 1.0 * LED_DIM, 0.2 * LED_DIM, 1.0])


@needs_mujoco
def test_an_led_geom_follows_its_line():
    with robot() as bot:
        np.testing.assert_allclose(led_colour(bot, "status"), DARK)
        led = Led.on_chip(bot.chip, bot.led_pins["status"], bot.clock)
        led.on()
        np.testing.assert_allclose(led_colour(bot, "status"), LIT)
        led.off()
        np.testing.assert_allclose(led_colour(bot, "status"), DARK)


@needs_mujoco
def test_a_played_pattern_blinks_the_geom_in_virtual_time():
    with robot() as bot:
        offset = bot.led_pins["status"]
        led = Led.on_chip(bot.chip, offset, bot.clock)
        seen = []
        bot.chip.listen(
            offset, lambda value, time_ns: seen.append((time_ns, led_colour(bot, "status")[1]))
        )
        led.play(Pattern.blink(5.0, repeat=2))
        assert bot.clock.now_ns() == 400 * MS
        assert bot.physics_time_ns == 400 * MS, "the world advanced with the pattern"
    assert [time_ns for time_ns, _ in seen] == [0, 100 * MS, 200 * MS, 300 * MS, 400 * MS]
    assert [green for _, green in seen] == pytest.approx([1.0, LED_DIM, 1.0, LED_DIM, LED_DIM])


# --- The command line -------------------------------------------------------------------------------


@needs_mujoco
def test_the_headless_command_line_runs_and_prints_the_sonars(capsys):
    assert cli.main(["--headless", "--seconds", "0.5", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "front" in out


@pytest.fixture
def drive_config(tmp_path):
    path = tmp_path / "robot.toml"
    path.write_text(documented_drive_settings(), encoding="utf-8")
    return path


def without_a_display(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.fixture
def ran(monkeypatch):
    """The robots the command line ran, as ``run_arbitrated`` got them; nothing is driven."""
    robots = []
    monkeypatch.setattr(
        cli, "run_arbitrated", lambda sim, *args, **kwargs: robots.append(sim.robot)
    )
    return robots


@needs_mujoco
def test_the_drive_config_reaches_the_virtual_drive(drive_config, ran):
    assert cli.main(["--headless", "--seconds", "1", "--drive-config", str(drive_config)]) == 0
    assert ran[0].params == parse_drive_config(documented_drive_settings()).params


@needs_video
@needs_mujoco
def test_the_drive_config_reaches_a_recorded_drive(mujoco_gl, drive_config, ran, tmp_path):
    argv = ["--record", str(tmp_path / "out.mp4"), "--seconds", "1", "--size", "160x120"]
    assert cli.main([*argv, "--drive-config", str(drive_config)]) == 0
    assert ran[0].params == parse_drive_config(documented_drive_settings()).params


@needs_mujoco
def test_a_drive_config_with_another_wheel_base_is_reported_and_driven(drive_config, ran):
    text = drive_config.read_text(encoding="utf-8")
    drive_config.write_text(text.replace("wheel_base = 0.2 ", "wheel_base = 0.25 "), "utf-8")
    with pytest.warns(UserWarning, match=r"0\.25 m, differs from the model's, 0\.2 m"):
        assert cli.main(["--headless", "--seconds", "1", "--drive-config", str(drive_config)]) == 0
    assert ran[0].params.odometry.wheel_base == 0.25


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[drive]\n", "max_wheel_speed is missing"),
        ("[drive\n", "not TOML"),
        (None, "No such file"),
    ],
)
@pytest.mark.parametrize("mode", [["--headless", "--seconds", "1"], ["--seconds", "1"]])
def test_a_bad_drive_config_is_refused_before_anything_runs(
    monkeypatch, capsys, tmp_path, content, message, mode
):
    monkeypatch.setattr(cli.SimHardware, "build", None)  # nothing may run
    without_a_display(monkeypatch)  # the file is named, not the display
    path = tmp_path / "bad.toml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*mode, "--drive-config", str(path)])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "--drive-config: " in err and "bad.toml" in err and message in err


def speeds_while(bot, samples):
    """Collect the drive's left wheel speed into ``samples`` every 20 ms, with the time."""
    bot.every(20 * MS, lambda: samples.append((bot.clock.now_ns() / 1e9, bot.drive.speeds[0])))


def at(samples, seconds):
    return min(samples, key=lambda sample: abs(sample[0] - seconds))[1]


@needs_mujoco
def test_keys_in_the_inbox_drive_the_robot():
    with hardware() as sim:
        cli.run_arbitrated(sim, 1.0, inbox=posted("forward", "forward", "forward", "forward"))
        assert sim.robot.true_pose()[0] > START[0] + 0.1


@needs_mujoco
def test_the_keys_stop_at_the_drives_own_top_speed():
    # 10 presses up reach the 0.2 m/s limit and 2 down leave 0.1; past the limit they would leave
    # 0.4, which the drive clips to 0.2. The run ends halted, so the speed is read while it runs.
    with hardware(drive=params(max_wheel_speed=0.2)) as sim:
        inbox = posted(*["forward"] * 10)
        sim.robot.clock.schedule(300 * MS, lambda: [inbox.post(cli.KEYS["back"]) for _ in "ab"])
        samples = []
        speeds_while(sim.robot, samples)
        cli.run_arbitrated(sim, 1.0, inbox=inbox)
    assert at(samples, 0.25) == pytest.approx(0.2), "the limit"
    assert at(samples, 0.8) == pytest.approx(0.1), "two steps down from the limit"


@needs_mujoco
def test_turn_keys_turn_the_robot_counter_clockwise_for_left():
    with hardware() as sim:
        cli.run_arbitrated(sim, 1.0, inbox=posted("left", "left", "left"))
        assert sim.robot.true_pose()[2] > 0.3


@needs_mujoco
def test_the_halt_key_stops_the_robot_until_resumed():
    # One run: the run ends halted, so a second run would start halted. Enter on the first tick
    # with the arrows; Home and the arrows again at 0.5 s.
    with hardware() as sim:
        bot = sim.robot
        inbox = posted("forward", "forward", "forward", "halt")
        later = [cli.KEYS[name] for name in ("resume", "forward", "forward")]
        bot.clock.schedule(500 * MS, lambda: [inbox.post(key) for key in later])
        halted = []
        bot.every(450 * MS, lambda: halted.append((bot.true_pose(), bot.drive.halted)))
        cli.run_arbitrated(sim, 1.0, inbox=inbox)
        pose, was_halted = halted[0]
        np.testing.assert_allclose(pose, START, atol=1e-3)
        assert was_halted
        assert bot.true_pose()[0] > START[0] + 0.02


@needs_mujoco
def test_the_blink_key_plays_the_led():
    with hardware() as sim:
        bot = sim.robot
        offset = bot.led_pins["status"]
        cli.run_arbitrated(sim, 0.5, inbox=posted("blink"))
        lit = [write.value for write in bot.chip.writes if write.offset == offset]
        assert lit.count(True) >= 2


def test_the_keys_avoid_the_viewers_own_shortcuts():
    # MuJoCo's viewer binds space, backspace, tab, page up/down, digits, most letters and, when paused,
    # the left and right arrows; the drive keys are the arrows and the navigation block's keys.
    assert set(cli.KEYS.values()).isdisjoint(
        {32, 259, 258, 266, 267, *range(48, 58), *range(65, 91)}
    )


@needs_mujoco
def test_the_viewer_is_synced_every_frame_and_paced_to_the_wall_clock():
    wall = [0.0]
    slept = []

    class Viewer:
        syncs = 0

        def sync(self):
            Viewer.syncs += 1

    def sleep(seconds):
        slept.append(seconds)
        wall[0] += seconds

    with robot() as bot:
        bot.every(
            launch.FRAME_NS, launch.paced(Viewer(), bot, monotonic=lambda: wall[0], sleep=sleep)
        )
        bot.advance(3 * launch.FRAME_NS)
        assert Viewer.syncs == 3
        assert wall[0] == pytest.approx(3 * launch.FRAME_NS / 1e9), "the wall clock caught up"
        wall[0] += 1.0  # a slow frame: the wall clock is ahead
        bot.advance(launch.FRAME_NS)
        assert len(slept) == 3, "no sleep while the wall clock is ahead"


def test_headless_needs_a_duration():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless"])
    assert exit_info.value.code == 2


@needs_mujoco
def test_time_cannot_run_backward_nor_repeat_without_a_period():
    with robot() as bot:
        with pytest.raises(ValueError, match="negative"):
            bot.advance(-1)
        with pytest.raises(ValueError, match="positive"):
            bot.every(0, lambda: None)
        assert not bot.closed, "a refused call leaves the robot running"


@needs_mujoco
def test_the_same_seed_gives_the_same_sonar_readings():
    def readings(seed):
        with robot(seed=seed) as bot:
            measured = [sonar(bot, name).measure() for name in sorted(bot.sonar_pins)]
            return [(reading.range_m, reading.status, reading.timestamp_ns) for reading in measured]

    assert readings(7) == readings(7)


@needs_mujoco
@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_stop_during_the_run_surfaces_as_itself_with_the_robot_closed(stop):
    # Ctrl-C, or SIGTERM through exit_on_signals: advance() closes the robot (its lines with it),
    # and the run's own drivers must not then fail to close on those lines.
    def interrupt():
        raise stop

    with hardware() as sim:
        bot = sim.robot
        bot.every(300 * MS, interrupt)
        with pytest.raises(stop):
            cli.run_arbitrated(
                sim, 1.0, inbox=posted("forward")
            )  # lands in advance(), between ticks
        assert bot.closed


@needs_mujoco
def test_the_viewer_camera_follows_the_robot():
    mj = mujoco()
    with robot() as bot:
        camera = mj.MjvCamera()
        recording.follow(camera, bot.model)
        assert camera.type == mj.mjtCamera.mjCAMERA_TRACKING
        assert camera.trackbodyid == bot.model.body("base").id
        assert 0.5 <= camera.distance <= 3.0, "close enough to see the robot and the LED"
        assert camera.elevation < 0, "looking down at it"


def test_the_viewer_session_waits_for_the_viewers_thread_before_returning():
    # MuJoCo's passive viewer renders on its own thread and close() only asks it to stop; leaving
    # before it has stopped lets interpreter exit (glfw.terminate) race it: a hang or a segfault.
    import threading
    import time

    stop = threading.Event()
    finished = threading.Event()

    class Handle:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            stop.set()  # asks, does not wait

    def open_viewer():
        def render():
            stop.wait()
            time.sleep(0.2)  # the render loop's last frame and teardown
            finished.set()

        threading.Thread(target=render, daemon=True).start()
        return Handle()

    with launch.viewer_session(open_viewer) as handle:
        assert isinstance(handle, Handle)
    assert finished.is_set(), "the session returned while the viewer was still tearing down"


@needs_mujoco
def test_ctrl_c_ends_the_command_line_quietly_with_the_motors_stopped(monkeypatch, capsys):
    stopped = []

    def interrupted(sim, *args, **kwargs):
        bot = sim.robot
        bot.drive.command(0.3, 0.0)
        bot.advance(100 * MS)
        stopped.append(bot)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_arbitrated", interrupted)
    assert cli.main(["--headless", "--seconds", "1"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err
    assert stopped[0].closed and stopped[0].board.held == frozenset(), "the motors were released"


@needs_mujoco
def test_without_a_display_the_viewer_says_what_to_do(monkeypatch, capsys):
    without_a_display(monkeypatch)
    assert cli.main(["--seed", "1"]) == 2
    err = capsys.readouterr().err
    assert "no display" in err and "--headless" in err and "Xvfb" in err


def test_the_virtual_robot_job_has_mujoco_and_rendering():
    """CI's Virtual Robot job (RL_CI_VIRTUAL) installs MuJoCo and OSMesa: its tests must not all skip there."""
    if os.environ.get("RL_CI_VIRTUAL") != "1":
        pytest.skip("only asserted in CI's Virtual Robot job")
    assert importlib.util.find_spec("mujoco") is not None, "the virtual extra is not installed"
    import mujoco

    context = mujoco.GLContext(16, 16)
    context.make_current()
    context.free()
