"""rl_hardware.runtime.localize: going to places on a saved map. ``MapSession`` is one
``MapNavigator`` stepped as a robot step; each ``GoToTask`` is a goal over it that ends
``reached``, ``lost`` or ``no_path``, or at its start when the map refuses the place, so a route
of legs localizes on one loop; ``load_saved_map`` reads the map for a command line that imports no
mapping module.

The map is a ``SlamExplorer`` pass on the navigation simulator (``tests/saved_maps.py``); the
second session runs on noise independent of the first."""

import dataclasses

import numpy as np
import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.runtime import Sensors
from rl_hardware.runtime.executive import Executive, Refused, Replace, TaskEnd, TaskResult
from rl_hardware.runtime.localize import (
    GO_TO_TIMEOUT_NS,
    GoToTask,
    LocalizeStepParams,
    go_to_order,
    go_to_session,
    load_saved_map,
)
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


def session_for(saved_map, start=None, seed=0):
    told = layout(MAP_SEED).start if start is None else start
    return go_to_session(
        saved_map, SENSOR, WheelOdometry(), params(told), np.random.default_rng(seed)
    )


def run(executive, session, ticks):
    """Tick ``executive`` every period on ``session``'s robot until its list has ended; every
    command."""
    commands = []
    for tick in range(ticks):
        readings, travel = session.sense()
        sensors = Sensors(scan=readings, wheel_travel=travel)
        outputs = executive.step(tick * EXPLORE_PERIOD_NS, sensors)
        commands.append(outputs.command)
        if executive.current is None:
            break
        session.move(*outputs.command)
    return commands


def go(saved_map, *goals, start=None, room=None):
    """An executive going to ``goals`` in turn on one session, run on ``room``'s robot (the map's
    room); the executive, its tasks and the robot."""
    session = session_for(saved_map, start)
    tasks = [GoToTask(session, f"place {k}", goal) for k, goal in enumerate(goals)]
    robot = Session(room or layout(MAP_SEED), SENSOR, MAP_SEED)
    return Executive(session, tasks), tasks, robot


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


# --- The session and its legs ---------------------------------------------------------------------


def test_the_loop_is_built_with_the_navigation_params_of_the_drive_and_period(saved):
    start = layout(MAP_SEED).start
    session = session_for(saved)
    navigator, follower = navigation_params(DRIVE, EXPLORE_PERIOD_NS, RADIUS)
    assert session.loop.navigator.params == navigator
    assert session.loop.navigator.follower_params == follower
    np.testing.assert_allclose(session.loop.pose, start, atol=0.2)


def test_from_the_true_start_it_settles_drives_and_reaches_the_place(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    executive, (task,), robot = go(saved, goal)
    commands = run(executive, robot, 600)
    (report,) = executive.results
    assert report.result.end is TaskEnd.SUCCEEDED
    assert report.result.reason == f"reached ({task.steps} steps)" and task.steps > 0
    assert np.hypot(*(robot.world.pose[:2] - goal)) < 0.3
    assert commands[0] == STOP, "zero while settling"


def test_two_legs_on_one_session_go_there_and_back(saved):
    """The second leg starts from the loop's estimate after the first: the wheels' travel between
    the two reaches MCL once."""
    room = layout(MAP_SEED)
    away = free_place(saved, room.start)
    back = np.asarray(room.start[:2], dtype=float)
    executive, (first, second), robot = go(saved, away, back)
    run(executive, robot, 1200)
    assert [report.result.end for report in executive.results] == [TaskEnd.SUCCEEDED] * 2
    assert np.hypot(*(robot.world.pose[:2] - back)) < 0.3
    assert first.steps > 0 and second.steps > 0
    assert first.session is second.session


def test_the_same_place_twice_is_reached_again_on_the_next_step(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    executive, (_, again), robot = go(saved, goal, goal)
    run(executive, robot, 600)
    assert [report.result.end for report in executive.results] == [TaskEnd.SUCCEEDED] * 2
    assert again.steps == 1


def test_in_another_room_the_leg_fails_lost_without_moving(saved):
    other = layout(OTHER_SEED)
    goal = free_place(saved, layout(MAP_SEED).start)
    executive, _, robot = go(saved, goal, start=other.start, room=other)
    commands = run(executive, robot, 80)
    assert executive.results[0].result == TaskResult(TaskEnd.FAILED, "localization lost")
    assert robot.moved == 0.0 and set(commands) <= {STOP, None}


def test_a_place_ringed_by_unscanned_cells_fails_no_path_without_moving(saved):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start, distance=1.5)
    island = hidden(saved, goal, 0.25, 0.45)
    executive, _, robot = go(island, goal)
    commands = run(executive, robot, 80)
    assert executive.results[0].result == TaskResult(TaskEnd.FAILED, "no path")
    assert robot.moved == 0.0 and set(commands) <= {STOP, None}


@pytest.mark.parametrize(("where", "problem"), [("off", "off_map"), ("unscanned", "unobserved")])
def test_a_place_the_map_refuses_fails_at_its_start_and_changes_no_goal(saved, where, problem):
    room = layout(MAP_SEED)
    goal = free_place(saved, room.start)
    saved_map = hidden(saved, goal, 0.0, 0.1) if where == "unscanned" else saved
    place = (saved.planning_box[2] + 0.5, 1.0) if where == "off" else goal
    session = session_for(saved_map)
    assert session.problem(place) == problem
    task = GoToTask(session, "dock", place)
    refused = TaskResult(TaskEnd.FAILED, f"the map refuses the place ({problem})")
    assert task.start(0) == refused
    assert session.loop.navigator.goal is None


def test_the_check_of_a_place_changes_no_goal(saved):
    session = session_for(saved)
    assert session.problem(free_place(saved, layout(MAP_SEED).start)) is None
    assert session.loop.navigator.goal is None


def test_a_leg_takes_a_places_pose_and_goes_to_its_position(saved):
    goal = free_place(saved, layout(MAP_SEED).start)
    session = session_for(saved)
    GoToTask(session, "dock", (*goal, 1.0)).start(0)
    np.testing.assert_array_equal(session.loop.navigator.goal, goal)


def test_an_abandoned_leg_lets_go_of_its_goal_and_the_session_commands_zero(saved):
    room = layout(MAP_SEED)
    session = session_for(saved)
    task = GoToTask(session, "dock", free_place(saved, room.start, distance=2.0))
    task.start(0)
    robot = Session(room, SENSOR, MAP_SEED)
    for tick in range(40):
        readings, travel = robot.sense()
        outputs = session.step(
            tick * EXPLORE_PERIOD_NS, Sensors(scan=readings, wheel_travel=travel)
        )
        robot.move(*outputs.command)
    assert outputs.command != STOP and task.status == "driving"
    task.abandon()
    assert session.loop.navigator.goal is None and session.status == "idle"
    assert task.status == "driving", "the leg keeps the status it ended on"
    readings, travel = robot.sense()
    later = session.step(40 * EXPLORE_PERIOD_NS, Sensors(scan=readings, wheel_travel=travel))
    assert later.command == STOP


def test_a_leg_counts_its_steps_from_its_own_start(saved):
    room = layout(MAP_SEED)
    session = session_for(saved)
    robot = Session(room, SENSOR, MAP_SEED)

    def tick(k):
        readings, travel = robot.sense()
        session.step(k * EXPLORE_PERIOD_NS, Sensors(scan=readings, wheel_travel=travel))

    first = GoToTask(session, "a", free_place(saved, room.start))
    first.start(0)
    for k in range(3):
        tick(k)
    second = GoToTask(session, "b", free_place(saved, room.start))
    second.start(3 * EXPLORE_PERIOD_NS)
    tick(3)
    assert (second.steps, session.steps) == (1, 4)


def test_a_leg_has_the_go_to_timeout_by_default():
    """Its constructor only stores the session, so any stand-in will do."""
    assert GoToTask(object(), "dock", (1.0, 1.0)).timeout_ns == GO_TO_TIMEOUT_NS


def test_an_abandoned_leg_keeps_the_status_it_ended_on(saved):
    session = session_for(saved)
    task = GoToTask(session, "dock", free_place(saved, layout(MAP_SEED).start))
    task.start(0)
    assert task.status == "settling"
    task.abandon()
    assert task.status == "settling" and session.loop.navigator.goal is None


class GoalStub:
    """A session as a leg sees it (``runtime.localize.GoalSession``), its status and steps set by
    the test: no map, no loop."""

    def __init__(self):
        self.status, self.steps, self.goal = "idle", 0, None

    def problem(self, goal):
        return None

    def go_to(self, goal):
        self.goal, self.status = goal, "driving"
        return None

    def idle(self):
        self.goal = None

    def advance(self, status):
        self.steps += 1
        self.status = status


def test_a_leg_halts_the_drive_when_it_fails():
    assert GoToTask(GoalStub(), "dock", (1.0, 1.0)).halt_on_failure


def test_a_leg_fails_on_the_first_no_path_by_default():
    stub = GoalStub()
    leg = GoToTask(stub, "dock", (1.0, 1.0))
    leg.start(0)
    stub.advance("no_path")
    assert leg.poll() == TaskResult(TaskEnd.FAILED, "no path")


def test_a_leg_given_no_path_steps_fails_only_after_that_many_steps_in_a_row():
    """On SLAM's growing map the navigator turns and replans once the map changes: a rescan turn."""
    stub = GoalStub()
    leg = GoToTask(stub, "dock", (1.0, 1.0), no_path_steps=3)
    leg.start(0)
    for _ in range(3):
        stub.advance("no_path")
        assert leg.poll() is None
        assert leg.poll() is None, "a poll without a new step counts nothing"
    stub.advance("no_path")
    assert leg.poll() == TaskResult(TaskEnd.FAILED, "no path")
    assert leg.status == "no_path"


def test_a_path_found_again_starts_the_count_over():
    stub = GoalStub()
    leg = GoToTask(stub, "dock", (1.0, 1.0), no_path_steps=2)
    leg.start(0)
    for status in ("no_path", "no_path", "driving", "no_path", "no_path"):
        stub.advance(status)
        assert leg.poll() is None, status
    stub.advance("reached")
    assert leg.poll() == TaskResult(TaskEnd.SUCCEEDED, "reached (6 steps)")


@pytest.mark.parametrize("steps", [-1, 1.5])
def test_no_path_steps_must_be_a_whole_number_not_below_zero(steps):
    with pytest.raises(ValueError, match="no_path_steps"):
        GoToTask(GoalStub(), "dock", (1.0, 1.0), no_path_steps=steps)


# --- A go-to asked for as the run goes (voice) ----------------------------------------------------


def test_a_go_to_order_replaces_with_a_leg_to_the_named_place_or_is_refused():
    built = []

    def leg(name, goal):
        built.append((name, goal))
        return f"leg to {name}"

    places = {"dock": (1.0, 2.0, 0.0), "start": (0.5, 0.5, 0.0)}
    assert go_to_order(places, "dock", leg) == Replace("leg to dock")
    assert built == [("dock", (1.0, 2.0, 0.0))]
    assert go_to_order(places, "kitchen", leg) == Refused("go to kitchen", "no place named kitchen")
    assert len(built) == 1, "no leg is built for a refused name"


def test_a_leg_replaced_on_a_saved_map_hands_over_to_the_new_leg_which_reaches_its_place(saved):
    room = layout(MAP_SEED)
    away = free_place(saved, room.start)
    back = np.asarray(room.start[:2], dtype=float)
    session = session_for(saved)
    executive = Executive(session, [GoToTask(session, "away", away)])
    robot = Session(room, SENSOR, MAP_SEED)
    run(executive, robot, 60)
    order = go_to_order({"start": back}, "start", lambda n, g: GoToTask(session, n, g))
    executive.replace(order.task, 60 * EXPLORE_PERIOD_NS)
    for tick in range(60, 1200):
        readings, travel = robot.sense()
        outputs = executive.step(
            tick * EXPLORE_PERIOD_NS, Sensors(scan=readings, wheel_travel=travel)
        )
        if executive.ended:
            break
        robot.move(*outputs.command)
    assert [(r.name, r.result.end) for r in executive.results] == [
        ("away", TaskEnd.REPLACED),
        ("start", TaskEnd.SUCCEEDED),
    ]
    assert np.hypot(*(robot.world.pose[:2] - back)) < 0.3
