"""rl_navigation.autonomy.driving: ``GoalDrive``, the command half of a loop on its own estimate
(the arrival latch, the replan after a pose jump and the navigator's command), and
``LostDetector.record``, the lost rule on an update's outcome."""

import math

import numpy as np
import pytest

from rl_navigation.autonomy import GoalDrive, LostDetector, driving
from rl_navigation.autonomy.driving import STOP
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.planning import Command, FollowerParams, Navigator, NavigatorParams, OccupancyMap
from rl_navigation.planning import navigator as navigator_module
from rl_navigation.sim import lidar

# lookahead + v_max dt = 0.25 + 0.25 = 0.5 m, a jump distance with no rounding in it.
FOLLOWER = FollowerParams(v_max=0.5, omega_max=2.0, dt=0.5, lookahead=0.25)
JUMP = 0.5
PARAMS = NavigatorParams()
GOAL = np.array([4.0, 2.5])
START = np.array([1.0, 2.5, 0.0])


def _map():
    """An empty 5 x 5 m map: every cell unknown, so free to the planner."""
    grid = OccupancyGrid(lidar(num_beams=4), (100, 100), 0.05, LIDAR_LOG_ODDS)
    return OccupancyMap(grid, box=(0.0, 0.0, 5.0, 5.0))


def _drive(goal=GOAL, goal_radius=None):
    return GoalDrive(goal, PARAMS, FOLLOWER, START, goal_radius=goal_radius)


# ---------------------------------------------------------------------------
# LostDetector.record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcomes, lost_at",
    [
        ([False] * 3, 2),
        ([False, False, True, False, False], None),
        ([False, False, None, False], 3),
        ([None] * 5, None),
        ([True, False, None, False, False], 4),
    ],
    ids=[
        "three-bad",
        "a-good-update-resets-the-count",
        "none-neither-counts-nor-resets",
        "none-never-loses",
        "good-then-bad-then-none",
    ],
)
def test_record_is_lost_after_n_bad_updates_in_a_row(outcomes, lost_at):
    detector = LostDetector(after=3)
    states = [detector.record(ok) for ok in outcomes]
    expected = [lost_at is not None and i >= lost_at for i in range(len(outcomes))]
    assert states == expected, f"lost from update {lost_at}, got {states}"


def test_record_counts_and_resets():
    detector = LostDetector(after=5)
    detector.record(False)
    detector.record(False)
    assert detector.count == 2
    detector.record(None)
    assert detector.count == 2, "None leaves the count"
    detector.record(True)
    assert detector.count == 0, "a good update resets it"


def test_record_latches_lost():
    detector = LostDetector(after=1)
    assert detector.record(False) and detector.lost
    assert detector.record(True) and detector.lost, "a good update does not undo lost"
    assert detector.count == 1, "a lost detector counts nothing more"


# ---------------------------------------------------------------------------
# GoalDrive
# ---------------------------------------------------------------------------


def test_the_command_is_the_navigators_on_the_pose():
    world_map = _map()
    drive = _drive()
    reference = Navigator(GOAL, PARAMS, FOLLOWER)
    for pose in (START, [1.1, 2.45, 0.2]):
        command = drive.command(np.array(pose, dtype=float), world_map)
        assert command == reference.command(pose, world_map)
        drive.remember(np.array(pose, dtype=float))
    assert drive.navigator.plans == 1


@pytest.mark.parametrize(
    "move, replans",
    [(JUMP + 1e-9, True), (JUMP, False), (0.2, False)],
    ids=["just-past", "exactly-the-window", "inside"],
)
def test_a_pose_farther_than_the_window_from_the_remembered_one_replans(move, replans):
    world_map = _map()
    drive = _drive()
    drive.command(START, world_map)
    drive.remember(START)
    moved = START + [move, 0.0, 0.0]
    drive.command(moved, world_map)
    assert drive.navigator.plans == (2 if replans else 1)
    if replans:
        np.testing.assert_allclose(drive.navigator.path[0], moved[:2])


def test_the_jump_is_measured_from_the_remembered_pose_not_the_last_commanded_one():
    world_map = _map()
    drive = _drive()
    drive.command(START, world_map)
    drive.remember(START + [0.3, 0.0, 0.0])
    drive.command(START + [0.6, 0.0, 0.0], world_map)  # 0.6 m from START, 0.3 from remembered
    assert drive.navigator.plans == 1


def test_without_a_remember_the_jump_is_measured_from_the_pose_last_commanded_from():
    """A loop that perceives without commanding (a halted tick) does not move what the jump is
    measured from: 0.4 m then 0.8 m along, each step 0.4 m from the last command, keep the plan,
    though 0.8 m is past the window from the start."""
    world_map = _map()
    drive = _drive()
    drive.command(START, world_map)
    drive.command(START + [0.4, 0.0, 0.0], world_map)
    drive.command(START + [0.8, 0.0, 0.0], world_map)
    assert drive.navigator.plans == 1


def test_a_heading_change_is_no_jump():
    world_map = _map()
    drive = _drive()
    drive.command(START, world_map)
    drive.remember(START)
    drive.command(START + [0.0, 0.0, 3.0], world_map)
    assert drive.navigator.plans == 1


def test_without_a_goal_radius_it_never_arrives():
    drive = _drive()
    assert drive.command(np.array([4.0, 2.5, 0.0]), _map()) != STOP
    assert not drive.reached


def test_without_a_goal_it_commands_zero_and_never_arrives():
    drive = _drive(goal=None, goal_radius=0.25)
    assert drive.command(START, _map()) == STOP
    assert not drive.reached


def test_inside_the_goal_radius_it_stops_and_stays_stopped():
    world_map = _map()
    drive = _drive(goal_radius=0.25)
    assert drive.command(np.array([3.8, 2.5, 0.0]), world_map) == STOP and drive.reached
    assert drive.navigator.plans == 0, "an arrival is checked before any plan"
    assert drive.command(np.array([3.0, 2.5, 0.0]), world_map) == STOP and drive.reached


def test_exactly_the_goal_radius_away_is_not_arrived():
    drive = _drive(goal_radius=0.25)
    assert drive.command(np.array([3.75, 2.5, 0.0]), _map()) != STOP
    assert not drive.reached


def test_a_retarget_clears_the_latch_even_to_the_same_goal():
    world_map = _map()
    drive = _drive(goal_radius=0.25)
    drive.command(np.array([3.9, 2.5, 0.0]), world_map)
    assert drive.reached
    drive.navigator.retarget(GOAL)
    assert not drive.reached
    assert drive.command(np.array([3.0, 2.5, 0.0]), world_map) != STOP


def test_the_goal_radius_is_kept():
    assert _drive(goal_radius=0.25).goal_radius == 0.25
    assert _drive().goal_radius is None


@pytest.mark.parametrize("radius", [0.0, -0.1, math.nan, math.inf])
def test_it_refuses_a_goal_radius_that_is_not_positive_and_finite(radius):
    with pytest.raises(ValueError, match="GoalDrive goal_radius"):
        _drive(goal_radius=radius)


def test_a_goal_sent_with_its_own_radius_is_reached_within_it():
    world_map = _map()
    drive = _drive(goal=None)  # no radius of its own
    assert drive.go_to(GOAL, None, goal_radius=0.25) is None
    assert drive.command(np.array([3.8, 2.5, 0.0]), world_map) == STOP and drive.reached
    assert drive.status == driving.REACHED


def test_a_goals_own_radius_overrides_the_drives():
    drive = _drive(goal=None, goal_radius=0.25)
    drive.go_to(GOAL, None, goal_radius=0.6)
    assert drive.command(np.array([3.5, 2.5, 0.0]), _map()) == STOP and drive.reached


def test_a_goals_own_radius_does_not_outlive_it():
    """The explorer retargets the navigator itself, with no radius: its targets are no arrivals."""
    world_map = _map()
    drive = _drive(goal=None)
    drive.go_to(GOAL, None, goal_radius=0.25)
    drive.navigator.retarget(GOAL)
    assert drive.command(np.array([3.8, 2.5, 0.0]), world_map) != STOP and not drive.reached


def test_a_refused_goal_leaves_the_radius_of_the_goal_it_had():
    world_map = _map()
    drive = _drive(goal=None)
    drive.go_to(GOAL, None, goal_radius=0.25)
    assert drive.go_to([1.0, 1.0], "occupied", goal_radius=1.0) == "occupied"
    assert drive.command(np.array([3.5, 2.5, 0.0]), world_map) != STOP, "0.5 m out of 0.25"
    assert drive.command(np.array([3.8, 2.5, 0.0]), world_map) == STOP and drive.reached


@pytest.mark.parametrize("radius", [0.0, -0.1, math.nan, math.inf])
def test_a_goals_own_radius_must_be_positive_and_finite(radius):
    with pytest.raises(ValueError, match="goal_radius"):
        _drive(goal=None).go_to(GOAL, None, goal_radius=radius)


def test_stop_is_the_zero_command():
    assert Command(0.0, 0.0) == STOP


# ---------------------------------------------------------------------------
# Where LostDetector lives
# ---------------------------------------------------------------------------


def test_the_lost_rule_lives_beside_the_drive_and_keeps_its_old_names():
    from rl_navigation.autonomy import lost, slam_navigator

    assert lost.LostDetector is LostDetector is slam_navigator.LostDetector
    assert lost.LostDetector().after == slam_navigator.SlamNavigatorParams().lost_after == 5


# ---------------------------------------------------------------------------
# GoalDrive: go_to, halt and status
# ---------------------------------------------------------------------------


def _walled_map(centre, half_width):
    """An empty 5 x 5 m map with a ring of occupied cells round ``centre``: no path in."""
    grid = OccupancyGrid(lidar(num_beams=4), (100, 100), 0.05, LIDAR_LOG_ODDS)
    log_odds = np.zeros(grid.shape)
    rows, cols = np.mgrid[0:100, 0:100]
    x, y = (cols + 0.5) * 0.05, (rows + 0.5) * 0.05
    ring = np.maximum(abs(x - centre[0]), abs(y - centre[1]))
    log_odds[(ring > half_width) & (ring < half_width + 0.2)] = LIDAR_LOG_ODDS.l_max
    walled = OccupancyGrid(lidar(num_beams=4), (100, 100), 0.05, LIDAR_LOG_ODDS, log_odds=log_odds)
    return OccupancyMap(walled, box=(0.0, 0.0, 5.0, 5.0))


def test_the_status_constants_are_distinct_and_no_path_is_the_navigators():
    names = (driving.STARTING, driving.SETTLING, driving.IDLE, driving.DRIVING)
    names += (driving.REACHED, driving.NO_PATH, driving.LOST)
    assert len(set(names)) == 7
    assert driving.NO_PATH == navigator_module.NO_PATH


def test_go_to_without_a_problem_sets_the_goal_and_clears_the_latch():
    world_map = _map()
    drive = _drive(goal=None, goal_radius=0.25)
    assert drive.status == driving.IDLE
    assert drive.go_to([4.0, 2.5], None) is None
    np.testing.assert_array_equal(drive.navigator.goal, GOAL)
    assert drive.status == driving.DRIVING
    drive.command(np.array([3.9, 2.5, 0.0]), world_map)
    assert drive.status == driving.REACHED
    assert drive.go_to([4.0, 2.5], None) is None
    assert not drive.reached and drive.status == driving.DRIVING, "the same goal again drives"


@pytest.mark.parametrize("problem", ["off_map", "unobserved", "occupied", "too_close"])
def test_go_to_with_a_problem_sets_no_goal_and_returns_it(problem):
    drive = _drive(goal=None)
    assert drive.go_to([4.0, 2.5], problem) == problem
    assert drive.navigator.goal is None and drive.status == driving.IDLE
    kept = _drive()
    goal = kept.navigator.goal
    assert kept.go_to([1.0, 1.0], problem) == problem
    assert kept.navigator.goal is goal, "a refused place leaves the goal it had"


def test_the_status_is_driving_while_following_and_no_path_when_walled_off():
    drive = _drive()
    drive.command(START, _map())
    assert drive.status == driving.DRIVING
    walled = _drive()
    walled.command(START, _walled_map(GOAL, 0.4))
    assert walled.navigator.status == navigator_module.NO_PATH
    assert walled.status == driving.NO_PATH
    assert walled.go_to(GOAL, None) is None and walled.status == driving.DRIVING, (
        "a new goal is driving until its first command finds no path"
    )


def test_a_halted_drive_commands_zero_for_good_and_says_lost():
    world_map = _map()
    drive = _drive()
    drive.command(START, world_map)
    plans = drive.navigator.plans
    assert not drive.halted
    drive.halt()
    assert drive.halted and drive.status == driving.LOST
    assert drive.command(START + [0.1, 0.0, 0.0], world_map) == STOP
    assert drive.navigator.plans == plans, "a halted drive asks the navigator nothing"
    assert drive.go_to([1.0, 1.0], None) is None
    assert drive.halted and drive.status == driving.LOST, "a new goal does not undo a halt"
    assert drive.command(START, world_map) == STOP
