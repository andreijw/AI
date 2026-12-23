"""rl_hardware.runtime.localize: going to a place on a saved map. ``go_to_step`` is a robot step on
``MapNavigator`` that ends ``reached``, ``lost``, ``no_path`` or ``refused:<problem>``;
``load_saved_map`` reads the map for a command line that imports no mapping module.

The map is a ``SlamExplorer`` pass on the navigation simulator (``tests/saved_maps.py``); the
second session runs on noise independent of the first."""

import dataclasses

import numpy as np
import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.runtime import Sensors
from rl_hardware.runtime.localize import LocalizeStepParams, go_to_step, load_saved_map
from rl_hardware.runtime.navigation import EXPLORE_PERIOD_NS, navigation_params
from rl_navigation.mapping.saved_map import MapFileError
from rl_navigation.planning import tuned_params
from rl_navigation.sim import WheelOdometry, lidar
from tests.saved_maps import MAP_SEED, OTHER_SEED, Session, explored_map, hidden, layout

MS = 1_000_000
SENSOR = lidar(num_beams=360)
ODOMETRY = WheelOdometry()
DRIVE = DriveParams(
    max_wheel_speed=0.5, max_accel=1.0, watchdog_ns=500 * MS, period_ns=20 * MS, odometry=ODOMETRY
)
RADIUS = 0.1
STOP = (0.0, 0.0)


@pytest.fixture(scope="module")
def saved():
    navigator, follower = tuned_params(0.5, 2.0, EXPLORE_PERIOD_NS / 1e9)
    return explored_map(MAP_SEED, SENSOR, navigator, follower)


def params(start, **overrides):
    values = {"start_pose": tuple(start), "robot_radius": RADIUS, "drive": DRIVE, **overrides}
    return LocalizeStepParams(**values)


def step_for(saved_map, goal, start=None, seed=0):
    told = layout(MAP_SEED).start if start is None else start
    return go_to_step(
        saved_map, goal, SENSOR, WheelOdometry(), params(told), np.random.default_rng(seed)
    )


def run(step, session, ticks):
    """Tick ``step`` every period on ``session``'s robot until it ends; every command."""
    commands = []
    for tick in range(ticks):
        readings, travel = session.sense()
        outputs = step.step(tick * EXPLORE_PERIOD_NS, Sensors(scan=readings, wheel_travel=travel))
        commands.append(outputs.command)
        if step.ended:
            break
        session.move(*outputs.command)
    return commands


def free_place(saved_map, far_from, distance=1.0):
    """An observed free place at least 0.3 m clear and ``distance`` from ``far_from``."""
    points = np.random.default_rng(0).uniform(0.3, 4.7, size=(4000, 2))
    clear = [p for p in points if saved_map.place_problem(p, 0.3) is None]
    return next(p for p in clear if np.hypot(*(p - np.asarray(far_from)[:2])) >= distance)


# --- LocalizeStepParams -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("robot_radius", 0.0),
        ("period_ns", 0),
        ("scan_timeout_ns", 0),
        ("start_pose", (0.0, np.nan, 0.0)),
    ],
)
def test_the_params_refuse_a_value_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        params((1.0, 1.0, 0.0), **{field: value})


def test_the_params_refuse_a_short_watchdog():
    with pytest.raises(ValueError, match="watchdog"):
        params((1.0, 1.0, 0.0), drive=dataclasses.replace(DRIVE, watchdog_ns=100 * MS))


# --- load_saved_map -------------------------------------------------------------------------------


def test_load_saved_map_reads_what_was_saved_and_refuses_another_file(saved, tmp_path):
    path = tmp_path / "room.npz"
    saved.save(path)
    np.testing.assert_array_equal(load_saved_map(path).log_odds, saved.log_odds)
    other = tmp_path / "other.npz"
    other.write_bytes(b"not a map")
    with pytest.raises(MapFileError):
        load_saved_map(other)


# --- go_to_step -----------------------------------------------------------------------------------


def test_the_loop_is_built_with_the_navigation_params_of_the_drive_and_period(saved):
    start = layout(MAP_SEED).start
    step = step_for(saved, free_place(saved, start))
    navigator, follower = navigation_params(DRIVE, EXPLORE_PERIOD_NS, RADIUS)
    assert step.steering.loop.navigator.params == navigator
    assert step.steering.loop.navigator.follower_params == follower
    np.testing.assert_allclose(step.steering.loop.pose, start, atol=0.2)


def test_from_the_true_start_it_settles_drives_and_ends_reached(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    step = step_for(saved, goal)
    assert step.status == "settling" and not step.ended
    session = Session(room, SENSOR, MAP_SEED)
    commands = run(step, session, 600)
    assert step.status == "reached" and step.ended
    assert np.hypot(*(session.world.pose[:2] - goal)) < 0.3
    assert commands[0] == STOP, "zero while settling"
    assert step.step(10**12, Sensors(scan=session.sense()[0])).command == STOP, "stopped for good"


def test_in_another_room_it_ends_lost_without_moving(saved):
    other = layout(OTHER_SEED)
    step = step_for(saved, free_place(saved, layout(MAP_SEED).start), start=other.start)
    session = Session(other, SENSOR, MAP_SEED)
    commands = run(step, session, 80)
    assert step.status == "lost" and step.ended
    assert session.moved == 0.0 and set(commands) == {STOP}


def test_a_place_ringed_by_unscanned_cells_ends_no_path_without_moving(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start, distance=1.5)
    island = hidden(saved, goal, 0.25, 0.45)
    step = step_for(island, goal)
    session = Session(room, SENSOR, MAP_SEED)
    commands = run(step, session, 80)
    assert step.status == "no_path" and step.ended
    assert session.moved == 0.0 and set(commands) == {STOP}


@pytest.mark.parametrize(("where", "problem"), [("off", "off_map"), ("unscanned", "unobserved")])
def test_a_place_the_map_refuses_ends_the_step_at_once_without_stepping(saved, where, problem):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    saved_map = hidden(saved, goal, 0.0, 0.1) if where == "unscanned" else saved
    place = (saved.planning_box[2] + 0.5, 1.0) if where == "off" else goal
    step = step_for(saved_map, place)
    assert step.status == f"refused:{problem}" and step.ended
    session = Session(room, SENSOR, MAP_SEED)
    assert run(step, session, 5) == [STOP]
    assert step.steps == 0, "the loop is never stepped"


def test_the_step_takes_a_places_pose_and_goes_to_its_position(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    step = step_for(saved, (*goal, 1.0))
    np.testing.assert_array_equal(step.steering.loop.navigator.goal, goal)


def test_a_go_to_that_has_not_ended_within_its_step_budget_times_out_and_stops(saved):
    room = layout(MAP_SEED)
    step = go_to_step(
        saved,
        free_place(saved, room.start, distance=2.0),
        SENSOR,
        WheelOdometry(),
        params(room.start, max_steps=10),
        np.random.default_rng(0),
    )
    session = Session(room, SENSOR, MAP_SEED)
    commands = run(step, session, 30)
    assert step.status == "timeout" and step.ended and step.steps == 10
    assert commands[-1] == STOP


def test_the_step_budget_must_be_a_positive_whole_number():
    with pytest.raises(ValueError, match="max_steps"):
        params((1.0, 1.0, 0.0), max_steps=0)
