"""The SLAM loops on the simulator, as recorded before ``GoalDrive`` took their command half.

``SlamNavigator`` turns its estimate into a command through ``GoalDrive`` since the saved-maps
item (2026-12-22); before it, the loop held the navigator, the jump distance, the previous
estimate and the arrival latch itself. The move must not change a command. This file compares
against arrays recorded on develop ``8522726``, before ``GoalDrive`` existed: ``SlamExplorer`` on
three of the navigation simulator's tuning layouts (``layout_case``'s seeds 10003 to 10005, each
explored to ``complete``), and ``SlamNavigator`` driven to the goal of two (seeds 10000 and 10002,
with a 0.2 m arrival radius and three steps past arrival, so the latch's stops are pinned too).
The loops run on the front end of that recording, a 5 cm map matched on 2.5 cm cells
(:data:`RECORDED_FRONT_END`): the map is 2.5 cm by default since 2026-12-31, which changes the
explorer's path by design, and this file pins the loops' own code, not the map's cell.
Each case pins every step's command (``v``, ``omega``) and estimate, the step count and the final
status; the world's and the encoders' noise come from ``episode_rngs(seed)``.

The step counts and statuses must match exactly; numbers agree to a relative 1e-12, as in
tests/test_scan_slam_golden.py: the file was recorded on one machine (Windows, x86-64) and other
platforms' maths libraries may differ in the last bits. On the recording machine,
SLAM_LOOP_GOLDEN_EXACT=1 demands every array bit for bit; the pull request records that run.

A deliberate change to a loop's commands regenerates the file: run this module with
RECORD_SLAM_LOOP_GOLDEN=1, check why every changed array changed, then run it again without the
variable (a recording run fails on purpose, so it can never pass by accepting any output).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from rl_navigation.autonomy import SlamExplorer, SlamNavigator, SlamNavigatorParams
from rl_navigation.planning import tuned_params
from rl_navigation.planning.explorer import EXPLORING, STARTING
from rl_navigation.sim import WheelOdometry, World, lidar
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.streams import LAYOUT_STREAM, episode_rngs
from rl_navigation.slam import ScanMatchSettings

GOLDEN = Path(__file__).parent / "data" / "slam_navigation_characterisation.npz"
RECORD = os.environ.get("RECORD_SLAM_LOOP_GOLDEN") == "1"
EXACT = os.environ.get("SLAM_LOOP_GOLDEN_EXACT") == "1"
# A closed loop of up to 192 steps carries last-bit differences between platforms' maths libraries: on Linux CI
# the commands near zero differed from this Windows recording by up to 4.4e-13 (2026-12-23), so the absolute
# tolerance is 1e-11. A different path still fails on the exact step count and status.
RTOL, ATOL = 1e-12, 1e-11
DT = 0.1
NAVIGATOR, FOLLOWER = tuned_params(0.5, 2.0, DT)
MAX_STEPS = 400
# The front end the arrays were recorded with: ScanMatchSettings' defaults before 2026-12-31.
RECORDED_FRONT_END = ScanMatchSettings(resolution=0.05, match_subdivision=2)
PAST_ARRIVAL = 3

# name: (layout seed, explore). The seeds are the exploration comparison's tuning layouts.
CASES = {
    "explore_10003": (10003, True),
    "explore_10004": (10004, True),
    "explore_10005": (10005, True),
    "navigate_10000": (10000, False),
    "navigate_10002": (10002, False),
}
# name: (steps, final status), recorded with the arrays.
EXPECTED = {
    "explore_10003": (187, "complete"),
    "explore_10004": (155, "complete"),
    "explore_10005": (192, "complete"),
    "navigate_10000": (66, "reached"),
    "navigate_10002": (51, "reached"),
}


def _layout(seed):
    """``layout_case(seed)``'s layout, with the goal it drops."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, LAYOUT_STREAM]))
    return generate_layout(rng, LayoutParams())


def _run(seed, explore):
    """Every step's command and estimate, and the final status, of one seeded episode."""
    layout = _layout(seed)
    world_rng, encoder_rng = episode_rngs(seed)
    sensor = lidar(num_beams=360)
    world = World(layout.arena, sensor, layout.start, layout.goal, dt=DT)
    odometry = WheelOdometry()
    size = (layout.arena.width, layout.arena.height)
    if explore:
        explorer = SlamExplorer.build(
            sensor, odometry, world.pose, NAVIGATOR, FOLLOWER, size, settings=RECORDED_FRONT_END
        )
        loop, step = explorer.loop, explorer.step
    else:
        params = SlamNavigatorParams(goal_radius=0.2)
        loop = SlamNavigator.build(
            sensor,
            odometry,
            world.pose,
            layout.goal,
            NAVIGATOR,
            FOLLOWER,
            size,
            settings=RECORDED_FRONT_END,
            params=params,
        )
        explorer, step = None, loop.step
    commands, estimates = [], []
    travel, status, after = np.zeros(2), "running", 0
    while len(commands) < MAX_STEPS:
        readings, _ = world.read_sensors(world_rng)
        command = step(travel, readings)
        commands.append((command.v, command.omega))
        estimates.append(loop.pose)
        if explorer is not None and explorer.status not in (STARTING, EXPLORING):
            status = explorer.status
            break
        if loop.halted:
            status = "halted"
            break
        if loop.reached:
            status = "reached"
            after += 1
            if after > PAST_ARRIVAL:
                break
        motion = world.step(command.v, command.omega, world_rng)
        assert not motion.collided, "the loop drove into an obstacle"
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
    arrays = {
        "commands": np.array(commands, dtype=np.float64),
        "estimates": np.array(estimates, dtype=np.float64),
    }
    return arrays, status


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_slam_loops_command_what_develop_commanded(name):
    outputs, status = _run(*CASES[name])
    prefix = name + "/"
    if RECORD:
        recorded = dict(np.load(GOLDEN)) if GOLDEN.exists() else {}
        recorded.update({prefix + k: v for k, v in outputs.items()})
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(GOLDEN, **recorded)
        pytest.fail(f"Recorded {prefix} ({len(outputs['commands'])} steps, {status}); rerun.")
    assert (len(outputs["commands"]), status) == EXPECTED[name]
    with np.load(GOLDEN) as golden:
        expected = {k[len(prefix) :]: golden[k] for k in golden.files if k.startswith(prefix)}
    assert sorted(outputs) == sorted(expected), f"{name} records other arrays than the file"
    for key, value in outputs.items():
        assert value.dtype == expected[key].dtype, f"{prefix}{key} changed dtype"
        assert value.shape == expected[key].shape, f"{prefix}{key} changed shape"
        if EXACT:
            np.testing.assert_array_equal(value, expected[key], err_msg=f"{prefix}{key} differs")
        else:
            np.testing.assert_allclose(
                value, expected[key], rtol=RTOL, atol=ATOL, err_msg=f"{prefix}{key} differs"
            )
