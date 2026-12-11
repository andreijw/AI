"""rl_ros's cores in a closed loop: SimRobot as the robot and NavigatorCore as the navigator,
exchanging only scans, odometry and commands, as the two nodes will over ROS.

The first test holds them to the exploration comparison's own robot (``E-slam``: SlamExplorer
driven by ``run_episode``'s loop, on layout 12000 of its tuning set, with its streams): the
commands agree at every step of the episode and both complete on the same step, so the
conversions, the odometry round trip and the clocking add nothing to the loop. The others play an
episode out in float32 (as the messages carry it) and in navigate mode.

Runs with ``--noconftest`` (no tests/helpers.py import), as the Packages job's NumPy-floor leg runs it.
"""

import math

import numpy as np
import pytest

from rl_navigation.autonomy import SlamExplorer
from rl_navigation.exploration_comparison.arenas import layout_case
from rl_navigation.exploration_comparison.records import DT
from rl_navigation.exploration_comparison.rows import FOLLOWER, NAVIGATOR, OMEGA_MAX, V_MAX
from rl_navigation.planning import Command
from rl_navigation.sim import (
    ROBOT_LIDAR_BEAMS,
    LayoutParams,
    World,
    generate_layout,
    lidar,
    streams,
)
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.streams import episode_rngs
from rl_ros.messages import Goal, Scan
from rl_ros.navigator_core import NavigatorCore, NavigatorCoreParams
from rl_ros.sim_robot import SimRobot, SimRobotParams, seeded_layout, seeded_robot

STOP = Command(0.0, 0.0)
PERIOD_NS = round(DT * 1e9)
#: The tuning layout of the parity test (EXPL-1's set, 12000 to 12199). Probed 2026-12-09 on the
#: Jetson: the reference completes it in 157 steps and the cores in the same 157, their commands
#: at most 9.7e-13 apart (2.3 s for the cores).
LAYOUT = 12000
#: How far apart the commands may be: the odometry round trip and the scan's rebuilt mounts
#: differ from the reference's arrays by rounding only.
PARITY_ATOL = 1e-9
#: The small layout of test_slam_explorer.py's test 17: seed 8 explores in 172 steps (2.1 s).
SMALL = LayoutParams(width=3.0, height=3.0, num_obstacles=3, min_start_goal_distance=1.0)
SMALL_SEED = 8


def _streams(seed):
    return episode_rngs(seed)


ROBOT = SimRobotParams(v_max=V_MAX, omega_max=OMEGA_MAX, period=DT)


def _core(start, size, mode="explore"):
    return NavigatorCore(
        NavigatorCoreParams(
            start_pose=tuple(start),
            arena_size=size,
            mode=mode,
            v_max=V_MAX,
            omega_max=OMEGA_MAX,
            control_period=DT,
        )
    )


def _cores(arena, start, size, seed, mode="explore"):
    world_rng, encoder_rng = _streams(seed)
    sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS)
    robot = SimRobot(arena, start, sensor, ROBOT, world_rng, encoder_rng)
    return robot, _core(start, size, mode)


def _float32(scan):
    """The scan as a sensor_msgs/LaserScan carries it: angles, limits and ranges in float32."""
    f = np.float32
    return Scan(
        scan.stamp_ns,
        float(f(scan.angle_min)),
        float(f(scan.angle_increment)),
        float(f(scan.range_min)),
        float(f(scan.range_max)),
        scan.ranges.astype(np.float32).astype(np.float64),
    )


def _play(robot, core, steps, *, as_float32=False):
    """Tick the robot, hand its odometry and scan to the core, and its command back, ``steps``
    times or until the core stops for good. Returns the commands, the statuses and the poses."""
    commands, statuses = [], []
    for k in range(steps):
        now = k * PERIOD_NS
        tick = robot.tick(now)
        assert not tick.collided, f"the robot collided at step {k}"
        core.on_odometry(tick.odom, now)
        output = core.on_scan(_float32(tick.scan) if as_float32 else tick.scan, now)
        assert output is not None, f"step {k}: the scan and its odometry share a stamp"
        commands.append(output.command)
        statuses.append(output.status)
        robot.on_cmd_vel(output.command.v, output.command.omega, now)
        if output.status in ("complete", "timeout", "lost", "reached"):
            break
    return commands, statuses, tick.true_pose


def test_the_cores_give_the_exploration_comparisons_commands_on_its_layout():
    case = layout_case(LAYOUT)
    assert case.dropout_prob == 0.0, "seeded_robot's lidar drops nothing"
    size = (case.arena.width, case.arena.height)
    world_rng, encoder_rng = _streams(LAYOUT)
    sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS, dropout_prob=case.dropout_prob)
    world = World(case.arena, sensor, case.start, case.start[:2], dt=DT)
    odometry = WheelOdometry()
    explorer = SlamExplorer.build(sensor, odometry, world.pose, NAVIGATOR, FOLLOWER, size)
    reference, travel = [], np.zeros(2)
    while True:
        readings, _ = world.read_sensors(world_rng)
        command = explorer.step(travel, readings)
        reference.append(command)
        if explorer.status not in ("starting", "exploring"):
            break
        motion = world.step(command.v, command.omega, world_rng)
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
    assert explorer.status == "complete"
    # The bridge's robot: seeded_robot draws the layout and the streams as the comparison does.
    robot, core = seeded_robot(LAYOUT, ROBOT), _core(case.start, size)
    commands, statuses, _ = _play(robot, core, len(reference) + 50)
    assert statuses[-1] == "complete" and len(commands) == len(reference)
    np.testing.assert_allclose(np.array(commands), np.array(reference), rtol=0.0, atol=PARITY_ATOL)


def test_the_streams_keep_the_values_every_judged_result_was_drawn_with():
    assert (streams.LAYOUT_STREAM, streams.WORLD_STREAM, streams.ENCODER_STREAM) == (
        0x1A70,
        0x3071D,
        0xE7C0,
    )


@pytest.mark.parametrize("seed", [LAYOUT, 12001, 12199])
def test_a_seeded_layout_is_the_exploration_comparisons_layout(seed):
    case = layout_case(seed)
    arena, start = seeded_layout(seed)
    assert (arena.width, arena.height) == (case.arena.width, case.arena.height)
    np.testing.assert_array_equal(arena.boxes, case.arena.boxes)
    assert start == case.start


def test_the_cores_explore_on_float32_scans_as_the_messages_carry_them():
    layout = generate_layout(np.random.default_rng(SMALL_SEED), SMALL)
    robot, core = _cores(layout.arena, layout.start, (3.0, 3.0), SMALL_SEED)
    # Probed 2026-12-09: complete in 172 steps, as test 17 is on float64 readings.
    _, statuses, _ = _play(robot, core, 250, as_float32=True)
    assert statuses[-1] == "complete", f"{statuses[-1]} after {len(statuses)} steps"


def test_the_cores_navigate_to_a_goal_and_stop_there():
    layout = generate_layout(np.random.default_rng(SMALL_SEED), SMALL)
    robot, core = _cores(layout.arena, layout.start, (3.0, 3.0), SMALL_SEED, mode="navigate")
    assert core.on_goal(Goal("map", *map(float, layout.goal))) is None
    # Probed 2026-12-09: reached in 28 steps, the true pose 0.171 m from the goal.
    commands, statuses, true_pose = _play(robot, core, 100)
    assert statuses[-1] == "reached", f"{statuses[-1]} after {len(statuses)} steps"
    assert commands[-1] == STOP
    assert math.hypot(*(true_pose[:2] - layout.goal)) < 0.25
