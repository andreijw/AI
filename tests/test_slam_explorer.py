"""rl_navigation.autonomy.slam_explorer: frontier exploration on the SLAM front end's own pose and
map, through the simulator, with nothing but encoder readings and lidar scans reaching the loop."""

import numpy as np
import pytest

from rl_navigation.autonomy import SlamExplorer, SlamNavigator, SlamNavigatorParams
from rl_navigation.mapping.evaluation import dilate
from rl_navigation.planning import Command, FollowerParams, Navigator, NavigatorParams
from rl_navigation.planning.explorer import COMPLETE, EXPLORING, LOST, STARTING, ExplorerParams
from rl_navigation.planning.frontiers import FrontierParams
from rl_navigation.planning.grid import base_inflation
from rl_navigation.sim import (
    LayoutParams,
    WheelOdometry,
    World,
    flood_distances,
    generate_layout,
    lidar,
    occupancy_grid,
)

V_MAX, OMEGA_MAX, DT, RES = 0.5, 2.0, 0.1, 0.05
FOLLOWER = FollowerParams(v_max=V_MAX, omega_max=OMEGA_MAX, dt=DT)
PARAMS = NavigatorParams()
STOP = Command(0.0, 0.0)
#: The second words of the episode's streams: the world's (sensor noise and motion) and the
#: encoders' noise, ``SeedSequence([seed, WORLD_STREAM])`` and ``SeedSequence([seed,
#: ENCODER_STREAM])``.
WORLD_STREAM, ENCODER_STREAM = 0x3071D, 0xE7C0
SMALL = LayoutParams(width=3.0, height=3.0, num_obstacles=3, min_start_goal_distance=1.0)


def _streams(seed):
    return tuple(
        np.random.default_rng(np.random.SeedSequence([seed, stream]))
        for stream in (WORLD_STREAM, ENCODER_STREAM)
    )


def _build(start, size, **kwargs):
    return SlamExplorer.build(
        lidar(num_beams=360), WheelOdometry(), start, PARAMS, FOLLOWER, size, **kwargs
    )


def test_it_commands_zero_until_a_scan_is_mapped_and_stops_for_good_when_lost():
    """A lidar that reads no echo maps nothing: zero while starting, then lost."""
    sensor = lidar(num_beams=360)
    explorer = _build([1.0, 1.0, 0.0], (3.0, 3.0), params=SlamNavigatorParams(lost_after=3))
    scan = np.full(sensor.num_readings, sensor.max_range)
    statuses = []
    for _ in range(5):
        assert explorer.step(np.zeros(2), scan) == STOP
        statuses.append(explorer.status)
    assert statuses == [STARTING, STARTING, LOST, LOST, LOST]
    assert explorer.explorer.evaluations == 0


def test_the_first_target_is_driven_to_on_the_step_it_is_chosen():
    seed = 3
    world_rng, _ = _streams(seed)
    layout = generate_layout(np.random.default_rng(seed), SMALL)
    sensor = lidar(num_beams=360)
    world = World(layout.arena, sensor, layout.start, layout.goal, dt=DT)
    explorer = _build(layout.start, (3.0, 3.0))
    readings, _ = world.read_sensors(world_rng)
    command = explorer.step(np.zeros(2), readings)
    loop = explorer.loop
    assert explorer.status == EXPLORING and explorer.explorer.target is not None
    np.testing.assert_array_equal(loop.navigator.goal, explorer.explorer.target)
    reference = Navigator(explorer.explorer.target, PARAMS, FOLLOWER)
    assert command == reference.command(loop.pose, loop.world_map), "this step's plan, not later"
    assert command != STOP


def test_build_refuses_a_frontier_radius_other_than_the_navigators():
    with pytest.raises(ValueError, match="robot_radius"):
        _build(
            [1.0, 1.0, 0.0],
            (3.0, 3.0),
            explorer=ExplorerParams(frontier=FrontierParams(robot_radius=0.12)),
        )


def test_an_explorer_refuses_a_loop_that_already_has_a_goal():
    loop = SlamNavigator.build(
        lidar(num_beams=360),
        WheelOdometry(),
        [1.0, 1.0, 0.0],
        [2.0, 2.0],
        PARAMS,
        FOLLOWER,
        (3.0, 3.0),
    )
    with pytest.raises(ValueError, match="goal"):
        SlamExplorer(loop)


def test_an_explorer_refuses_a_loop_with_a_goal_radius():
    """A frontier target is not an arrival: an arrival rule would stop the exploration there."""
    with pytest.raises(ValueError, match="goal_radius"):
        _build([1.0, 1.0, 0.0], (3.0, 3.0), params=SlamNavigatorParams(goal_radius=0.2))


#: Test 17's layout and step cap. Probed 2026-12-08 on the Jetson: seed 8 completes in 172
#: steps (2.1 s; seeds 1 to 12 took 3 to 172), the longest of the twelve. The cap adds 78 steps,
#: 45 %, for a change that explores a little less directly, and holds the test to about 3 s.
SEED, PROBED, MARGIN = 8, 172, 78
CAP = PROBED + MARGIN


def test_it_explores_a_small_arena_to_completion_on_its_own_estimate():
    """Test 17: a seeded 3 x 3 m layout with three obstacles, sensor, motion and encoder noise.
    The explorer completes by the stop rule without a collision or losing the robot, having seen
    almost all the free space it can drive to and mapped few false obstacles."""
    world_rng, encoder_rng = _streams(SEED)
    layout = generate_layout(np.random.default_rng(SEED), SMALL)
    sensor = lidar(num_beams=360)
    world = World(layout.arena, sensor, layout.start, layout.goal, dt=DT)
    odometry = WheelOdometry()
    explorer = _build(layout.start, (3.0, 3.0))
    travel = np.zeros(2)
    for _ in range(CAP):
        readings, _ = world.read_sensors(world_rng)
        command = explorer.step(travel, readings)
        if explorer.status not in (STARTING, EXPLORING):
            break
        motion = world.step(command.v, command.omega, world_rng)
        assert not motion.collided, "the explorer drove into an obstacle"
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
    assert explorer.status == COMPLETE, f"{explorer.status} after {explorer.explorer.steps} steps"
    last = explorer.loop.last_update
    assert explorer.step(travel, readings) == STOP, "complete for good"
    assert explorer.loop.last_update is last, "and SLAM is run no more"
    log_odds, observed = explorer.loop.world_map.window_state()
    blocked = occupancy_grid(layout.arena, RES, inflate=base_inflation(0.1, RES))
    start = (int(layout.start[1] // RES), int(layout.start[0] // RES))
    drivable = flood_distances(~blocked, start) >= 0
    coverage = float(np.mean((observed & (log_odds < 0.0))[drivable]))
    touching = occupancy_grid(layout.arena, RES, inflate=RES / 2.0)
    precision = float(np.mean(dilate(touching)[log_odds > 0.0]))
    assert coverage >= 0.95, f"saw {coverage:.3f} of the drivable free space"
    assert precision >= 0.95, f"{precision:.3f} of the occupied cells lie on an obstacle"
