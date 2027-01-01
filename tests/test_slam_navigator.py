"""rl_navigation.autonomy: the robot-side loop that plans and drives on the SLAM front end's own
pose and map, its lost detector, its not-ready rule and its replanning after a pose jump."""

import dataclasses
import math

import numpy as np
import pytest

from rl_navigation.autonomy import (
    LostDetector,
    SlamNavigator,
    SlamNavigatorParams,
)
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.planning import Command, FollowerParams, Navigator, NavigatorParams
from rl_navigation.sim import Arena, WheelOdometry, World, lidar
from rl_navigation.slam import ScanMatch, ScanMatchingSlam, ScanMatchSettings, ScanMatchUpdate
from rl_navigation.slam.frames import BOUNDS_MARGIN

V_MAX, OMEGA_MAX, DT, RES = 0.5, 2.0, 0.1, 0.05
FOLLOWER = FollowerParams(v_max=V_MAX, omega_max=OMEGA_MAX, dt=DT)
PARAMS = NavigatorParams()
STOP = Command(0.0, 0.0)
GOAL = np.array([4.0, 2.5])
START = np.array([1.0, 2.5, 0.0])


def _match(accepted, pose=START, reason=None):
    return ScanMatch(
        pose=np.asarray(pose, dtype=float),
        covariance=np.eye(3) * 1e-4,
        accepted=accepted,
        reason=reason or ("accepted" if accepted else "residual_rms"),
        termination="converged",
        iterations=1,
        beams=10,
        inliers=np.ones(10, dtype=bool),
        residual_rms=0.01,
        gate_distance=0.1,
        costs=(1.0,),
    )


def _none(mapped):
    """An update with nothing matched: the first mapped scan, or a scan without a usable reading."""
    return ScanMatchUpdate(np.zeros(4, dtype=bool), None, mapped)


def _accepted(pose=START):
    return ScanMatchUpdate(np.ones(4, dtype=bool), _match(True, pose), True)


def _rejected(reason="residual_rms"):
    return ScanMatchUpdate(np.zeros(4, dtype=bool), _match(False, reason=reason), True)


# ---------------------------------------------------------------------------
# LostDetector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "updates, lost_at",
    [
        ([_rejected()] * 5, 4),
        ([_rejected()] * 4 + [_accepted()] + [_rejected()] * 4, None),
        ([_none(mapped=False)] * 5, 4),
        ([_none(mapped=True)] + [_none(mapped=False)] * 5, 5),
        ([_rejected(), _rejected(), _none(mapped=True), _rejected(), _rejected(), _rejected()], 5),
        ([_rejected("off_bounds")] * 5, 4),
    ],
    ids=[
        "five-rejected",
        "an-accepted-match-resets-the-count",
        "five-scans-without-a-usable-reading",
        "the-first-mapped-scan-does-not-count",
        "the-first-mapped-scan-neither-counts-nor-resets",
        "off-bounds-counts",
    ],
)
def test_the_detector_is_lost_after_n_updates_in_a_row_without_an_accepted_match(updates, lost_at):
    detector = LostDetector(after=5)
    states = [detector.observe(update) for update in updates]
    expected = [lost_at is not None and i >= lost_at for i in range(len(updates))]
    assert states == expected, f"lost from update {lost_at}, got {states}"


def test_lost_is_latched():
    detector = LostDetector(after=2)
    detector.observe(_rejected())
    assert detector.count == 1 and not detector.lost
    assert detector.observe(_rejected())
    assert detector.observe(_accepted()) and detector.lost, "an accepted match does not undo lost"


@pytest.mark.parametrize("after", [0, -1, 2.0, True])
def test_the_detector_and_the_params_refuse_a_count_below_one(after):
    with pytest.raises(ValueError, match="lost_after|after"):
        LostDetector(after=after)
    with pytest.raises(ValueError, match="lost_after"):
        SlamNavigatorParams(lost_after=after)


# ---------------------------------------------------------------------------
# SlamNavigator through its SLAM seam
# ---------------------------------------------------------------------------


class ScriptedSlam:
    """A SLAM front end whose updates and poses the test scripts. ``predict`` moves the pose by the
    travel's mean as a straight line along x; ``update`` returns the next scripted update and, when
    it holds an accepted match, takes its pose. Its grid stays empty (every cell unknown)."""

    def __init__(self, updates, start=START):
        self._pose = np.array(start, dtype=float)
        self._updates = list(updates)
        self.predicted = []
        self.reanchored = []
        self.updated = 0
        self.grid = OccupancyGrid(
            lidar(num_beams=4), (140, 140), RES, LIDAR_LOG_ODDS, origin=(-1.0, -1.0)
        )

    @property
    def pose(self):
        return self._pose.copy()

    @property
    def covariance(self):
        return np.eye(3) * 1e-4

    def predict(self, wheel_travel):
        self.predicted.append(np.asarray(wheel_travel, dtype=float))
        self._pose = self._pose + [float(np.mean(wheel_travel)), 0.0, 0.0]

    def update(self, readings):
        del readings
        self.updated += 1
        update = self._updates.pop(0)
        if update.match is not None and update.match.accepted:
            self._pose = update.match.pose.copy()
        return update

    def reanchor(self, pose, covariance):
        self.reanchored.append((np.array(pose, dtype=float), np.array(covariance, dtype=float)))
        self._pose = np.array(pose, dtype=float)


def _navigator(slam, lost_after=5):
    return SlamNavigator(
        slam,
        GOAL,
        PARAMS,
        FOLLOWER,
        planning_box=(0.0, 0.0, 5.0, 5.0),
        params=SlamNavigatorParams(lost_after=lost_after),
    )


TRAVEL = np.array([0.05, 0.05])
SCAN = np.ones(4)


def test_the_first_step_maps_and_does_not_predict():
    slam = ScriptedSlam([_none(mapped=True), _accepted([1.05, 2.5, 0.0])])
    loop = _navigator(slam)
    assert loop.last_update is None
    loop.step(TRAVEL, SCAN)
    assert slam.predicted == [] and slam.updated == 1, (
        "step 0 updates only: the robot has not moved"
    )
    assert loop.last_update is not None and loop.last_update.mapped
    loop.step(TRAVEL, SCAN)
    assert len(slam.predicted) == 1 and slam.updated == 2


def test_it_commands_zero_until_the_first_scan_is_mapped():
    slam = ScriptedSlam([_none(mapped=False), _none(mapped=False), _none(mapped=True)])
    loop = _navigator(slam)
    for _ in range(2):
        assert loop.step(TRAVEL, SCAN) == STOP and not loop.ready
        assert loop.navigator.plans == 0, "no plan on an empty map"
    command = loop.step(TRAVEL, SCAN)
    assert loop.ready and loop.navigator.plans == 1 and command.v > 0.0, (
        "once a scan is mapped it plans and drives"
    )


def test_a_robot_that_never_maps_a_scan_halts_after_n_steps():
    slam = ScriptedSlam([_none(mapped=False)] * 10)
    loop = _navigator(slam, lost_after=3)
    halted = []
    for _ in range(4):
        assert loop.step(TRAVEL, SCAN) == STOP
        halted.append(loop.halted)
    assert halted == [False, False, True, True]
    assert slam.updated == 3, "a halted loop runs SLAM no more"


def test_it_halts_after_n_rejected_matches_and_stays_halted():
    slam = ScriptedSlam([_none(mapped=True)] + [_rejected()] * 3 + [_accepted()] * 3)
    loop = _navigator(slam, lost_after=3)
    commands = [loop.step(TRAVEL, SCAN) for _ in range(7)]
    assert commands[0] != STOP and commands[1] != STOP and commands[2] != STOP
    assert commands[3:] == [STOP] * 4 and loop.halted, "lost at the third rejection, for good"


def test_the_command_is_the_navigators_on_the_estimated_pose():
    """The estimate is 0.11 m and 0.5 rad from the prediction: no jump, but another command."""
    estimate = [1.1, 2.4, 0.5]
    slam = ScriptedSlam([_none(mapped=True), _accepted(estimate)])
    loop = _navigator(slam)
    loop.step(TRAVEL, SCAN)
    command = loop.step(TRAVEL, SCAN)

    def reference(pose):
        navigator = Navigator(GOAL, PARAMS, FOLLOWER)
        navigator.command(START, loop.world_map)
        return navigator.command(pose, loop.world_map)

    assert command == reference(estimate), "the loop must steer from SLAM's estimate"
    # The path runs along y = 2.5. From the estimate, 0.1 m below it, the lookahead point lies at
    # a bearing of atan2(0.1, 0.111) = 0.73 rad, left of the 0.5 rad heading: a left turn. From
    # the prediction, on the path and facing along it, the command is straight ahead.
    assert command.omega > 0.0, "below the path and facing less steeply than its target, turn left"
    assert command != reference([1.1, 2.5, 0.0]), "the prediction would give another command"
    np.testing.assert_array_equal(loop.pose, estimate)


def test_perceives_without_a_command_do_not_hide_a_jump_from_the_next_command():
    """A halted tick is perceived, not commanded (the robot runtime's ``SteeringStep``): the robot
    pushed 0.3 m in steps of 0.1 m while halted has left the follower's 0.20 m window of the pose
    it last commanded from, so the next command replans, though no one perceive moved 0.20 m."""
    poses = [[1.0 + 0.05 * k, 2.5, 0.0] for k in range(1, 4)]
    pushed = [[poses[-1][0] + 0.1 * k, 2.5, 0.0] for k in range(1, 4)]
    updates = [_none(mapped=True)] + [_accepted(p) for p in poses + pushed]
    loop = _navigator(ScriptedSlam(updates + [_accepted(pushed[-1])]))
    for _ in range(4):
        loop.step(TRAVEL, SCAN)
    plans = loop.navigator.plans
    for _ in pushed:
        loop.perceive(TRAVEL, SCAN, halted=True)
    loop.step(TRAVEL, SCAN)
    assert loop.navigator.plans == plans + 1, "replanned from where the push left it"
    np.testing.assert_allclose(loop.navigator.path[0], pushed[-1][:2])


def test_a_perceive_without_a_command_still_moves_the_reference_when_not_halted():
    """The explorer perceives without commanding on some steps of its own (it stops, it bans a
    target): the next jump is measured from the estimate before that step, as it always was, so
    0.15 m then 0.15 m keep the plan though the last command was 0.30 m back."""
    poses = [[1.0 + 0.05 * k, 2.5, 0.0] for k in range(1, 4)]
    on = [[poses[-1][0] + 0.15 * k, 2.5, 0.0] for k in range(1, 3)]
    loop = _navigator(ScriptedSlam([_none(mapped=True)] + [_accepted(p) for p in poses + on]))
    for _ in range(4):
        loop.step(TRAVEL, SCAN)
    plans = loop.navigator.plans
    loop.perceive(TRAVEL, SCAN)
    loop.step(TRAVEL, SCAN)
    assert loop.navigator.plans == plans, "0.15 m from the estimate before the step: no jump"


@pytest.mark.parametrize(
    "move, replans",
    [(0.35, True), (0.21, True), (0.19, False), (0.12, False)],
    ids=["far-past", "just-past", "just-inside", "well-inside"],
)
def test_a_jump_past_the_followers_window_replans_from_the_new_pose(move, replans):
    """The follower projects the robot onto its path within ``[progress, progress + lookahead +
    v_max dt]``, 0.15 + 0.05 = 0.20 m, where ``progress`` is the projection of the pose it was
    last given, the estimate before this step. An estimate that moves farther than that from the
    last one leaves the window and is replanned from; a nearer one is followed. The prediction is
    0.05 m ahead of the last estimate, so at 0.21 m the correction from the prediction is only
    0.16 m: measured from the prediction, or against a larger window, the jump would be missed."""
    poses = [[1.0 + 0.05 * k, 2.5, 0.0] for k in range(1, 4)]
    jumped = [poses[-1][0] + move, 2.5, 0.0]
    slam = ScriptedSlam([_none(mapped=True)] + [_accepted(p) for p in poses] + [_accepted(jumped)])
    loop = _navigator(slam)
    for _ in range(4):
        loop.step(TRAVEL, SCAN)
    plans = loop.navigator.plans
    command = loop.step(TRAVEL, SCAN)
    assert (loop.navigator.plans == plans + 1) is replans, (
        f"an estimate {move} m from the last one {'replans' if replans else 'keeps the plan'}"
    )
    if replans:
        np.testing.assert_allclose(loop.navigator.path[0], jumped[:2])
    assert command.v > 0.0 and abs(command.omega) < OMEGA_MAX, "it drives on, not turning back"


def test_a_rejected_match_never_replans_for_a_jump():
    """A rejected match keeps the prediction: there is no jump to replan from."""
    slam = ScriptedSlam([_none(mapped=True), _accepted([1.05, 2.5, 0.0]), _rejected()])
    loop = _navigator(slam)
    loop.step(TRAVEL, SCAN)
    loop.step(TRAVEL, SCAN)
    plans = loop.navigator.plans
    loop.step(TRAVEL, SCAN)
    assert loop.navigator.plans == plans


def test_a_reanchor_finds_a_lost_loop_again():
    """Lost is for good, but for a reanchor (the robot carried back to its start): the loop then
    drives again, and needs ``lost_after`` new rejections in a row to be lost once more."""
    rejected = [_rejected()] * 3
    slam = ScriptedSlam([_none(mapped=True), *rejected, *_rejected_twice_then_accepted()])
    loop = _navigator(slam, lost_after=3)
    for _ in range(4):
        loop.step(TRAVEL, SCAN)
    assert loop.halted and loop.status == "lost"
    loop.reanchor(START)
    assert not loop.halted and loop.status != "lost"
    commands = [loop.step(TRAVEL, SCAN) for _ in range(3)]
    assert not loop.halted and commands[-1] != STOP, "two rejections are not three"


def _rejected_twice_then_accepted():
    return [_rejected(), _rejected(), _accepted()]


def test_a_reanchor_starts_the_lost_count_afresh():
    slam = ScriptedSlam(
        [_none(mapped=True), _rejected(), _rejected(), *_rejected_twice_then_accepted()]
    )
    loop = _navigator(slam, lost_after=3)
    for _ in range(3):
        loop.step(TRAVEL, SCAN)  # mapped, then two rejections
    loop.reanchor(START)
    for _ in range(3):
        loop.step(TRAVEL, SCAN)
    assert not loop.halted, "the two rejections before the reanchor do not count"


def test_a_reanchor_sets_slams_estimate_with_the_start_covariance_by_default():
    from rl_navigation.autonomy.driving import START_COVARIANCE

    slam = ScriptedSlam([])
    loop = _navigator(slam)
    loop.reanchor([1.5, 2.0, 0.3])
    loop.reanchor(START, covariance=np.eye(3) * 4e-4)
    (first, default), (second, given) = slam.reanchored
    np.testing.assert_array_equal(first, [1.5, 2.0, 0.3])
    np.testing.assert_array_equal(default, START_COVARIANCE)
    np.testing.assert_array_equal(second, START)
    np.testing.assert_array_equal(given, np.eye(3) * 4e-4)


def test_a_reanchor_replans_from_the_new_pose_even_within_the_jump_window():
    """Carried back 0.1 m, inside the follower's 0.20 m window: no jump would replan, but the
    plan was made from where the robot no longer is."""
    poses = [[1.0 + 0.05 * k, 2.5, 0.0] for k in range(1, 4)]
    back = [poses[-1][0] - 0.1, 2.5, 0.0]
    slam = ScriptedSlam([_none(mapped=True)] + [_accepted(p) for p in poses] + [_accepted(back)])
    loop = _navigator(slam)
    for _ in range(4):
        loop.step(TRAVEL, SCAN)
    plans = loop.navigator.plans
    loop.reanchor(back)
    loop.step(np.zeros(2), SCAN)
    assert loop.navigator.plans == plans + 1
    np.testing.assert_allclose(loop.navigator.path[0], back[:2])


def test_the_loop_plans_in_the_arena_box_not_on_the_whole_slam_grid():
    loop = _navigator(ScriptedSlam([]))
    grid = loop.world_map.grid(0.15)
    assert grid.shape == (100, 100) and grid.origin == (0.0, 0.0)


# ---------------------------------------------------------------------------
# The default builder, and the loop closed on a simulated robot
# ---------------------------------------------------------------------------


def test_build_makes_a_scan_matching_front_end_on_the_arena_grown_by_the_slam_margin():
    loop = SlamNavigator.build(
        lidar(num_beams=360), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (5.0, 5.0)
    )
    assert isinstance(loop.slam, ScanMatchingSlam)
    margin = BOUNDS_MARGIN
    assert loop.slam.grid.origin == (-margin, -margin)
    assert loop.slam.grid.shape == (280, 280), "7 m at 2.5 cm"
    assert loop.slam.bounds == (-margin, -margin, 5.0 + margin, 5.0 + margin)
    np.testing.assert_array_equal(loop.pose, START)
    np.testing.assert_allclose(np.diag(loop.covariance), [0.05**2] * 3)
    assert loop.world_map.grid(0.15).shape == (100, 100)


def test_build_maps_a_ten_metre_arena_on_one_2_5cm_grid_planned_on_5cm_cells():
    """The largest arena the evaluations build (E-big): one 2.5 cm grid, matched and mapped, and
    the planner and the explorer on its 5 cm view."""
    loop = SlamNavigator.build(
        lidar(num_beams=360), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (10.0, 10.0)
    )
    assert isinstance(loop.slam, ScanMatchingSlam)
    assert loop.slam.grid.shape == (480, 480)
    assert loop.slam.grid.resolution == pytest.approx(0.025)
    assert loop.slam.matching_grid is loop.slam.grid
    assert loop.world_map.resolution == pytest.approx(0.05)
    assert loop.world_map.grid(0.125).shape == (200, 200)


def test_the_loop_drives_a_simulated_robot_round_a_box_on_its_own_estimate():
    """The whole loop on the simulator, with the world only stepped and read by the test: noisy
    encoders from the executed command, the lidar's scans, and nothing else reaches the loop."""
    arena = Arena(5.0, 5.0, boxes=[[2.0, 1.5, 2.6, 3.5]])
    sensor = lidar(num_beams=360)
    world = World(arena, sensor, START, GOAL, dt=DT)
    odometry = WheelOdometry()
    loop = SlamNavigator.build(sensor, odometry, START, GOAL, PARAMS, FOLLOWER, (5.0, 5.0))
    # With this seed the estimate's position error has a median of 25 mm and a maximum of 52 mm
    # over the 82 steps to the goal (2026-12-03), the same as the S-row probes' 24 mm mean RMSE.
    rng = np.random.default_rng(7)
    travel = np.zeros(2)
    errors = []
    for _ in range(300):
        readings, _ = world.read_sensors(rng)
        command = loop.step(travel, readings)
        errors.append(math.hypot(*(loop.pose[:2] - world.pose[:2])))
        motion = world.step(command.v, command.omega, rng)
        assert not motion.collided, "the loop drove into an obstacle"
        travel = odometry.read(motion.v, motion.omega, DT, rng)
        if world.at_goal:
            break
    assert world.at_goal, "the loop did not reach the goal in 300 steps"
    assert not loop.halted
    assert max(errors) < 0.10, (
        f"the estimate strayed {max(errors):.3f} m from the truth, more than the robot's radius"
    )


@pytest.mark.parametrize(
    ("resolution", "subdivision", "says"),
    [(0.025, 1, "whole planning cells"), (0.05, 2, "box")],
    ids=["2.5 cm grid", "5 cm grid"],
)
def test_build_refuses_an_arena_that_is_not_whole_cells(resolution, subdivision, says):
    """The planner's walls are its window's edges, which lie on the grid's cell lines and the
    planner's."""
    settings = dataclasses.replace(
        ScanMatchSettings(), resolution=resolution, match_subdivision=subdivision
    )
    with pytest.raises(ValueError, match=says):
        SlamNavigator.build(
            lidar(num_beams=360),
            WheelOdometry(),
            START,
            GOAL,
            PARAMS,
            FOLLOWER,
            (5.02, 5.0),
            settings=settings,
        )


def test_a_lidar_that_reads_no_echo_halts_the_real_loop_without_moving():
    """Every reading at the lidar's maximum range is unusable: nothing is ever mapped, so the loop
    commands zero and halts after ``lost_after`` steps, through the real front end."""
    sensor = lidar(num_beams=360)
    loop = SlamNavigator.build(
        sensor,
        WheelOdometry(),
        START,
        GOAL,
        PARAMS,
        FOLLOWER,
        (5.0, 5.0),
        params=SlamNavigatorParams(lost_after=3),
    )
    scan = np.full(sensor.num_readings, sensor.max_range)
    commands = []
    for _ in range(5):
        commands.append(loop.step(np.zeros(2), scan))
        assert not loop.ready
    assert commands == [STOP] * 5
    assert loop.halted and loop.navigator.plans == 0
    assert not loop.slam.grid.observed.any(), "no scan was mapped"


FINE = dataclasses.replace(ScanMatchSettings(), resolution=0.025, match_subdivision=1)


def test_a_finer_slam_grid_is_planned_on_5cm_cells():
    """Test 16: the SLAM grid at 2.5 cm, the planner on its 5 cm view, in the arena's box."""
    loop = SlamNavigator.build(
        lidar(36), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (5.0, 5.0), settings=FINE
    )
    assert loop.slam.grid.resolution == 0.025
    assert loop.world_map.resolution == 0.05
    assert loop.world_map.grid(0.125).shape == (100, 100)
    assert loop.world_map.grid_window_state()[0].shape == (200, 200)


def test_the_default_slam_grid_is_2_5cm_planned_on_5cm_cells():
    """Test 16 with the defaults: SLAM's map is 2.5 cm and the planner keeps its 5 cm cells."""
    loop = SlamNavigator.build(
        lidar(36), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (5.0, 5.0)
    )
    assert loop.slam.grid.resolution == 0.025
    assert loop.world_map.resolution == 0.05


def test_a_5cm_slam_grid_is_planned_on_its_own_cells():
    coarse = dataclasses.replace(ScanMatchSettings(), resolution=0.05, match_subdivision=2)
    loop = SlamNavigator.build(
        lidar(36), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (5.0, 5.0), settings=coarse
    )
    assert loop.slam.grid.resolution == loop.world_map.resolution == 0.05
    log_odds, _ = loop.world_map.window_state()
    assert np.shares_memory(log_odds, loop.slam.grid.log_odds), "the grid's live cells (k = 1)"


def test_build_refuses_an_arena_of_whole_grid_cells_that_is_not_whole_planning_cells():
    """5.025 m is 201 cells of 2.5 cm but 100.5 of the planner's 5 cm: refused before SLAM is
    built, saying which."""
    with pytest.raises(ValueError, match="arena"):
        SlamNavigator.build(
            lidar(36), WheelOdometry(), START, GOAL, PARAMS, FOLLOWER, (5.025, 5.0), settings=FINE
        )


def test_the_builder_crops_the_planner_to_a_given_box_of_whole_cells():
    loop = SlamNavigator.build(
        lidar(36),
        WheelOdometry(),
        START,
        GOAL,
        PARAMS,
        FOLLOWER,
        (5.0, 5.0),
        planning_box=(-0.25, -0.1, 5.2, 5.05),
    )
    assert loop.world_map.origin == pytest.approx((-0.25, -0.1))
    assert loop.world_map.grid(0.1).blocked.shape == (103, 109)


# ---------------------------------------------------------------------------
# perceive, then command; a loop without a goal
# ---------------------------------------------------------------------------


def _script():
    """A first mapped scan, a drive along y = 2.5, a jump of 0.3 m, a rejection, then lost."""
    poses = [[1.0 + 0.05 * k, 2.5, 0.0] for k in range(1, 4)]
    return (
        [_none(mapped=True)]
        + [_accepted(p) for p in poses]
        + [_accepted([1.45, 2.55, 0.1]), _rejected()]
        + [_rejected()] * 3
    )


def test_step_is_perceive_then_command():
    stepped = _navigator(ScriptedSlam(_script()), lost_after=3)
    split = _navigator(ScriptedSlam(_script()), lost_after=3)
    for k in range(len(_script()) + 1):
        expected = stepped.step(TRAVEL, SCAN)
        may_command = split.perceive(TRAVEL, SCAN)
        assert may_command is (not split.halted), f"step {k}"
        command = split.command() if may_command else STOP
        assert command == expected, f"step {k}"
        assert split.navigator.plans == stepped.navigator.plans, f"step {k}"
    assert split.halted and stepped.halted


def test_perceive_holds_the_loop_back_until_a_scan_is_mapped():
    loop = _navigator(ScriptedSlam([_none(mapped=False), _none(mapped=True)]))
    assert loop.perceive(TRAVEL, SCAN) is False
    assert loop.command() == STOP and loop.navigator.plans == 0, "nothing to plan on yet"
    assert loop.perceive(TRAVEL, SCAN) is True
    assert loop.command().v > 0.0


def test_a_loop_without_a_goal_maps_and_commands_zero():
    slam = ScriptedSlam([_none(mapped=True), _accepted([1.05, 2.5, 0.0])])
    loop = SlamNavigator(slam, None, PARAMS, FOLLOWER, planning_box=(0.0, 0.0, 5.0, 5.0))
    assert loop.step(TRAVEL, SCAN) == STOP and loop.ready
    assert loop.navigator.goal is None and loop.navigator.plans == 0
    loop.navigator.retarget(GOAL)
    assert loop.step(TRAVEL, SCAN).v > 0.0


# ---------------------------------------------------------------------------
# The opt-in arrival rule (goal_radius)
# ---------------------------------------------------------------------------


def _arriving(goal_radius, poses):
    """A loop whose scripted estimate walks through ``poses`` (each an accepted match)."""
    slam = ScriptedSlam([_none(mapped=True)] + [_accepted(p) for p in poses])
    return SlamNavigator(
        slam,
        GOAL,
        PARAMS,
        FOLLOWER,
        planning_box=(0.0, 0.0, 5.0, 5.0),
        params=SlamNavigatorParams(goal_radius=goal_radius),
    )


def test_without_a_goal_radius_the_loop_never_declares_arrival():
    """The default keeps the judged S rows unchanged: they end on the environment's own goal."""
    loop = _arriving(None, [[3.95, 2.5, 0.0]])
    loop.step(TRAVEL, SCAN)
    command = loop.step(TRAVEL, SCAN)
    assert not loop.reached and command != STOP


def test_within_the_goal_radius_the_loop_stops_and_stays_stopped():
    # 0.19 m from the goal (4.0, 2.5): inside 0.2 m; the next estimate, 0.3 m away, is outside it,
    # and the loop still commands zero: reached latches until the goal changes.
    loop = _arriving(0.2, [[3.81, 2.5, 0.0], [3.7, 2.5, 0.0]])
    loop.step(TRAVEL, SCAN)
    assert loop.step(TRAVEL, SCAN) == STOP and loop.reached
    assert loop.step(TRAVEL, SCAN) == STOP and loop.reached


def test_just_outside_the_goal_radius_the_loop_drives_on():
    loop = _arriving(0.2, [[3.79, 2.5, 0.0]])  # 0.21 m from the goal
    loop.step(TRAVEL, SCAN)
    assert loop.step(TRAVEL, SCAN) != STOP and not loop.reached


def test_the_same_goal_sent_again_after_arrival_drives_back_to_it():
    """Pushed 0.3 m off the goal it reached, the robot stays stopped until the goal is re-sent."""
    loop = _arriving(0.2, [[3.81, 2.5, 0.0], [3.7, 2.5, 0.0], [3.7, 2.5, 0.0]])
    loop.step(TRAVEL, SCAN)
    assert loop.step(TRAVEL, SCAN) == STOP and loop.reached
    loop.navigator.retarget(GOAL)
    assert loop.step(TRAVEL, SCAN) != STOP and not loop.reached


def test_a_new_goal_after_arrival_drives_again():
    loop = _arriving(0.2, [[3.9, 2.5, 0.0], [3.9, 2.5, 0.0]])
    loop.step(TRAVEL, SCAN)
    assert loop.step(TRAVEL, SCAN) == STOP and loop.reached
    loop.navigator.retarget([1.0, 2.5])
    assert loop.step(TRAVEL, SCAN) != STOP and not loop.reached


@pytest.mark.parametrize("radius", [0.0, -0.1, math.nan, math.inf])
def test_the_params_refuse_a_goal_radius_that_is_not_positive_and_finite(radius):
    with pytest.raises(ValueError, match="goal_radius"):
        SlamNavigatorParams(goal_radius=radius)


# ---------------------------------------------------------------------------
# status and go_to
# ---------------------------------------------------------------------------


def test_the_status_is_starting_until_a_scan_is_mapped_then_the_drives():
    loop = _arriving(0.2, [[3.81, 2.5, 0.0]])
    assert loop.status == "starting"
    loop.step(TRAVEL, SCAN)
    assert loop.status == "driving"
    loop.step(TRAVEL, SCAN)
    assert loop.status == "reached"


def test_a_lost_loop_says_lost_even_before_a_scan_is_mapped():
    loop = _navigator(ScriptedSlam([_none(mapped=False)] * 3), lost_after=3)
    for _ in range(3):
        loop.step(TRAVEL, SCAN)
    assert loop.halted and loop.status == "lost"


def _scanned_slam(updates=()):
    """A scripted front end whose grid is all observed and free."""
    slam = ScriptedSlam(list(updates))
    grid = slam.grid
    slam.grid = OccupancyGrid(
        grid.sensor,
        grid.shape,
        grid.resolution,
        grid.model,
        grid.origin,
        log_odds=np.full(grid.shape, grid.model.l_min),
        observed=np.ones(grid.shape, dtype=bool),
    )
    return slam


def test_go_to_checks_the_place_on_the_slam_grid_and_keeps_the_goal_when_refused():
    loop = _navigator(ScriptedSlam([]))
    assert loop.go_to([4.0, 2.0]) == "unobserved", "nothing is scanned yet"
    np.testing.assert_array_equal(loop.navigator.goal, GOAL)
    scanned = _navigator(_scanned_slam())
    assert scanned.go_to([5.5, 2.0]) == "off_map", "the planner's box is the 5 m arena"
    assert scanned.go_to([0.05, 2.0]) == "too_close", "within the footprint of the box's edge"
    assert scanned.go_to([4.0, 2.0]) is None
    np.testing.assert_array_equal(scanned.navigator.goal, [4.0, 2.0])


def test_go_to_with_a_goal_radius_arrives_within_it_on_a_loop_without_one():
    near = [3.81, 2.5, 0.0]  # 0.19 m from GOAL
    slam = _scanned_slam([_none(mapped=True), _accepted(near), _accepted(near)])
    loop = SlamNavigator(slam, None, PARAMS, FOLLOWER, planning_box=(0.0, 0.0, 5.0, 5.0))
    assert loop.params.goal_radius is None
    loop.step(TRAVEL, SCAN)  # maps the first scan
    loop.navigator.retarget(GOAL)  # as the explorer does: no radius
    loop.step(TRAVEL, SCAN)
    assert loop.status == "driving", "no radius: 0.19 m from the goal is no arrival"
    assert loop.go_to(GOAL, goal_radius=0.2) is None
    assert loop.step(TRAVEL, SCAN) == STOP and loop.status == "reached"
