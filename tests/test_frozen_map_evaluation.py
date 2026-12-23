"""The frozen-map localization desk tool: a second pass on the map pass's layout, the map's frame
and its round trip, the exact-clearance reference, per-step timing, and the row summary by hand.

The judged figures are TESTING.md's; these tests pin the machinery, on short runs."""

import math

import numpy as np
import pytest

from rl_navigation.estimation.comparison import instrumentation
from rl_navigation.estimation.comparison.instrumentation import InstrumentedLocalizer
from rl_navigation.estimation.evaluation import FactoryContext, Trial, run_trial
from rl_navigation.sim import Arena, lidar
from rl_navigation.sim.kinematics import wrap_angle

SENSOR = lidar(num_beams=64)


def _module():
    import rl_navigation.slam.frozen_map_evaluation as module

    return module


# The second pass ---------------------------------------------------------------------------------


class _Recorder:
    """A factory that keeps the trial's context and builds a filter that does nothing."""

    def __init__(self):
        self.context = None

    def __call__(self, context: FactoryContext):
        self.context = context
        return _Still(context.start, context.covariance)


class _Still:
    def __init__(self, pose, covariance):
        self.pose, self.covariance = pose, covariance

    def predict(self, wheel_travel):
        pass

    def update(self, readings):
        class _Used:
            used = np.zeros(len(readings), dtype=bool)

        return _Used()


def _pass(trajectory_seed=None, **kwargs):
    recorder = _Recorder()
    trial = run_trial(
        7, SENSOR, steps=40, make_localizer=recorder, trajectory_seed=trajectory_seed, **kwargs
    )
    return recorder.context, trial


def test_a_second_pass_keeps_the_layout_and_changes_the_path():
    first_context, first = _pass()
    second_context, second = _pass(trajectory_seed=0xB0C)
    first_arena, second_arena = first_context.range_map.arena, second_context.range_map.arena
    pairs = (
        (first_arena.segments, second_arena.segments),
        (first_arena.circle_centers, second_arena.circle_centers),
        (first_arena.circle_radii, second_arena.circle_radii),
        (first_arena.boxes, second_arena.boxes),
    )
    for first_array, second_array in pairs:
        np.testing.assert_array_equal(
            first_array,
            second_array,
            err_msg="The second pass should run on the first pass's layout.",
        )
    assert not np.allclose(first.true_poses, second.true_poses), (
        "The second pass should drive another path and read other scans."
    )


def test_no_trajectory_seed_is_the_first_pass():
    _, default = _pass()
    _, explicit = _pass(trajectory_seed=None)
    np.testing.assert_array_equal(default.true_poses, explicit.true_poses)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_a_trajectory_seed_must_be_a_non_negative_integer(bad):
    with pytest.raises(ValueError, match="trajectory_seed"):
        _pass(trajectory_seed=bad)


# The map's frame ---------------------------------------------------------------------------------


def _frame(heading=3.0, translation=(0.4, -0.2)):
    rotation = np.array(
        [[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]]
    )
    return _module().MapFrame(rotation, np.array(translation))


def test_the_map_frame_round_trips_poses_with_the_heading_wrapped():
    """A frame turned 3 rad: a map heading of 0.5 rad is 3.5 rad in the world, wrapped to
    3.5 - 2 pi; and back again."""
    frame = _frame()
    in_map = np.array([[1.0, 2.0, 0.5], [-0.3, 0.7, -3.0]])
    in_world = frame.to_world(in_map)
    assert in_world[0, 2] == pytest.approx(wrap_angle(3.5))
    assert np.all((in_world[:, 2] >= -math.pi) & (in_world[:, 2] < math.pi))
    np.testing.assert_allclose(frame.to_map(in_world), in_map, atol=1e-12)


def test_the_map_frame_is_fitted_from_the_map_pass():
    """Estimates that are the truth seen from a frame turned 0.05 rad and moved (0.04, -0.03):
    the fit recovers the frame, and the truth in the map's frame is the estimates."""
    truth_frame = _frame(heading=0.05, translation=(0.04, -0.03))
    rng = np.random.default_rng(0)
    estimates = np.column_stack([rng.uniform(0, 5, (50, 2)), rng.uniform(-math.pi, math.pi, 50)])
    truth = truth_frame.to_world(estimates)
    frame = _module().MapFrame.fit(estimates, truth)
    np.testing.assert_allclose(frame.rotation, truth_frame.rotation, atol=1e-12)
    np.testing.assert_allclose(frame.translation, truth_frame.translation, atol=1e-12)
    np.testing.assert_allclose(frame.to_map(truth), estimates, atol=1e-12)


def test_a_covariance_turns_into_the_map_frame():
    """A frame turned 90 degrees swaps the x and y variances and keeps the heading's."""
    frame = _frame(heading=math.pi / 2, translation=(0.0, 0.0))
    turned = frame.covariance_to_map(np.diag([4.0, 1.0, 0.25]))
    np.testing.assert_allclose(turned, np.diag([1.0, 4.0, 0.25]), atol=1e-12)


def test_a_covariance_turns_by_the_frames_inverse():
    """A world covariance diag(4, 1) seen from a frame turned 30 degrees: the map's axes are the
    world's turned back, so the map's xy covariance is -3 c s (c, s of 30 degrees), not +3 c s."""
    frame = _frame(heading=math.pi / 6, translation=(1.0, 2.0))
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    turned = frame.covariance_to_map(np.diag([4.0, 1.0, 0.25]))
    expected = np.array(
        [[4 * c * c + s * s, -3 * c * s, 0.0], [-3 * c * s, 4 * s * s + c * c, 0.0], [0, 0, 0.25]]
    )
    np.testing.assert_allclose(turned, expected, atol=1e-12)


# The exact-clearance reference -------------------------------------------------------------------


def test_the_exact_field_is_the_distance_from_the_true_surfaces():
    """In a 5 m square seen through an identity frame, from (2.5, 2.5) facing +x, beam 0 reading
    2.4 m ends 0.1 m short of the wall; reading 2.5 m ends on it; reading 3.0 m ends 0.5 m past it,
    clamped at the 0.3 m reach."""
    module = _module()
    exact = module.ExactFieldMap(Arena(5.0, 5.0), SENSOR, _frame(0.0, (0.0, 0.0)), reach=0.3)
    residuals = exact.beam_residuals(
        np.array([[2.5, 2.5, 0.0]] * 3), np.array([2.4, 2.5, 3.0]), np.array([0, 0, 0])
    )
    np.testing.assert_allclose(np.diag(residuals), [0.1, 0.0, 0.3], atol=1e-12)
    assert exact.free(np.array([[2.5, 2.5]]), 0.1)[0]
    assert not exact.free(np.array([[0.05, 2.5]]), 0.1)[0]


# Timing ------------------------------------------------------------------------------------------


def test_each_steps_time_is_its_update_and_estimate(monkeypatch):
    """A clock that ticks one second per reading: each step's time is its update's, pose's and
    covariance's (three seconds), and the prediction is not counted."""
    ticks = iter(range(1000))
    monkeypatch.setattr(instrumentation.time, "perf_counter", lambda: float(next(ticks)))
    timed = InstrumentedLocalizer(_Still(np.zeros(3), np.eye(3)))
    for _ in range(2):
        timed.predict([0.0, 0.0])
        timed.update(np.ones(4))
        _ = timed.pose, timed.covariance
    assert timed.step_seconds == [3.0, 3.0]


# The row summary ---------------------------------------------------------------------------------


def _trial(errors):
    """A 60-step trial 0.01 m off on x per step unless ``errors`` (step: error) says otherwise,
    with covariance 1e-4 I, so the NEES is (error / 0.01)^2."""
    error = np.full(60, 0.01)
    for step, value in errors.items():
        error[step] = value
    true_poses = np.zeros((60, 3))
    estimates = true_poses.copy()
    estimates[:, 0] = error
    return Trial(
        true_poses=true_poses,
        estimates=estimates,
        covariances=np.tile(np.diag([1e-4, 1e-4, 1e-4]), (60, 1, 1)),
        dead_reckoning=true_poses,
        beams_used=np.zeros(60, dtype=np.int_),
        collided=False,
    )


def _in_map(outside=()):
    in_map = np.ones(60, dtype=bool)
    in_map[list(outside)] = False
    return in_map


def _run(seed, slam, truth, observed_share=0.5):
    """One seed's run from ``slam`` and ``truth``, each ``(errors, outside, ms)``."""
    module = _module()
    return module.FrozenMapRun(
        seed=seed,
        frame=_frame(0.0, (0.0, 0.0)),
        map_ate=0.01 * seed,
        observed_share=observed_share,
        filters={
            name: module.FilterRun(_trial(errors), np.full(60, ms / 1e3), _in_map(outside))
            for name, (errors, outside, ms) in (("slam", slam), ("truth", truth))
        },
    )


def test_the_row_summary_by_hand():
    """Two seeds, every step in the map. The SLAM-map filter is 2 cm off (NEES 4) and the
    true-map one 1 cm (NEES 1) from step 50; each SLAM step takes 10 ms, each true-map one 20."""
    every = dict.fromkeys(range(60), 0.02)
    runs = [_run(seed, (every, (), 10.0), ({}, (), 20.0), 0.4 + 0.2 * seed) for seed in (1, 2)]
    summary = _module().summarize_frozen_map(runs)
    expected = {
        "runs": 2.0,
        "map_ate_mean": 0.015,
        "observed_share_mean": 0.7,
        "coverage_share": 1.0,
        "slam_lost": 0.0,
        "truth_lost": 0.0,
        "slam_lost_whole_run": 0.0,
        "truth_lost_whole_run": 0.0,
        "slam_rmse_mean": 0.02,
        "truth_rmse_mean": 0.01,
        "rmse_excess_mean": 0.01,
        "paired_runs": 2.0,
        "slam_nees_mean": 4.0,
        "truth_nees_mean": 1.0,
        "nees_ratio": 4.0,
        "slam_update_ms_median": 10.0,
        "slam_update_ms_p99": 10.0,
        "truth_update_ms_median": 20.0,
        "truth_update_ms_p99": 20.0,
    }
    assert sorted(summary) == sorted(expected)
    for key, value in expected.items():
        assert summary[key] == pytest.approx(value, rel=1e-9), key


@pytest.mark.parametrize(
    ("errors", "outside", "lost", "why"),
    [
        ({10: 0.6}, (), False, "0.6 m at step 10, before the settling: not scored"),
        ({56: 0.6}, range(55, 60), False, "0.6 m at step 56, outside the map: not scored"),
        (
            {52: 0.6, 53: 0.6, 54: 0.6},
            (52, 53, 54),
            False,
            "lost outside the map, recovered before it came back in",
        ),
        (
            {52: 0.6, 53: 0.6, 54: 0.6, 55: 0.6},
            (52, 53, 54),
            True,
            "lost outside the map and still wrong when it came back in at step 55",
        ),
        ({57: 0.6}, (), True, "0.6 m at step 57, inside the map"),
    ],
)
def test_a_run_is_lost_only_at_a_scored_step(errors, outside, lost, why):
    """The lost rule counts a scored step only (past the settling, truth in an observed cell);
    the whole-run rule, reported beside it, counts every step."""
    run = _run(1, (errors, outside, 10.0), ({}, (), 10.0))
    summary = _module().summarize_frozen_map([run])
    assert summary["slam_lost"] == float(lost), why
    assert summary["slam_lost_whole_run"] == 1.0, "Every case exceeds 0.5 m at some step."


def test_accuracy_is_over_runs_not_lost_and_pairs_where_neither_is():
    """Three seeds. Seed 1's SLAM-map run is lost (0.6 m at scored step 57); seed 2's true-map run
    is lost (0.6 m at step 58); seed 3 is lost by neither. Each filter's RMSE and NEES are over its
    own runs not lost (SLAM: seeds 2 at 3 cm and 3 at 2 cm, so 2.5 cm and NEES 6.5; true: seeds 1
    and 3 at 1 cm); the excess and the ratio pair seed 3 alone, where neither is lost (1 cm, 4);
    the losses are counted apart."""
    slam_off = dict.fromkeys(range(60), 0.02)
    runs = [
        _run(1, ({**slam_off, 57: 0.6}, (), 10.0), ({}, (), 10.0)),
        _run(2, (dict.fromkeys(range(60), 0.03), (), 10.0), ({58: 0.6}, (), 10.0)),
        _run(3, (slam_off, (), 10.0), ({}, (), 10.0)),
    ]
    summary = _module().summarize_frozen_map(runs)
    assert (summary["slam_lost"], summary["truth_lost"]) == (1.0, 1.0)
    assert summary["slam_rmse_mean"] == pytest.approx(0.025)
    assert summary["slam_nees_mean"] == pytest.approx(6.5)
    assert summary["truth_rmse_mean"] == pytest.approx(0.01)
    assert summary["truth_nees_mean"] == pytest.approx(1.0)
    assert summary["paired_runs"] == 1.0
    assert summary["rmse_excess_mean"] == pytest.approx(0.01)
    assert summary["nees_ratio"] == pytest.approx(4.0)


def test_steps_outside_the_map_are_not_scored():
    """Steps 55 to 59 lie outside the map and read 0.3 m: they change neither the RMSE nor the
    NEES (2 cm, 4), and half the steps past the settling are scored."""
    outside = range(55, 60)
    off = {step: (0.3 if step in outside else 0.02) for step in range(60)}
    runs = [_run(seed, (off, outside, 10.0), ({}, outside, 10.0)) for seed in (1, 2)]
    summary = _module().summarize_frozen_map(runs)
    assert summary["coverage_share"] == pytest.approx(0.5)
    assert summary["slam_rmse_mean"] == pytest.approx(0.02)
    assert summary["slam_nees_mean"] == pytest.approx(4.0)


def test_the_rows_are_slam4s_and_the_settings_are_the_tuned_ones():
    module = _module()
    from rl_navigation.slam.scan_evaluation import SLAM4_ROWS

    assert {
        "360": SLAM4_ROWS["a"],
        "drop30": SLAM4_ROWS["b"],
        "64": SLAM4_ROWS["c"],
        "big360": SLAM4_ROWS["big360"],
        "big64": SLAM4_ROWS["big64"],
    } == module.FROZEN_MAP_ROWS
    settings = module.FROZEN_MAP_SETTINGS
    assert (settings.model_std, settings.max_beams, settings.skip_distance) == (0.10, 16, 0.2)


def test_the_filters_settings_live_in_the_mcl_core_under_the_desk_tools_old_name_too():
    """A robot's localize loop uses them without importing this desk tool."""
    from rl_navigation.estimation.mcl import GRID_MAP_SETTINGS, MclSettings

    assert MclSettings(model_std=0.10, max_beams=16, skip_distance=0.2) == GRID_MAP_SETTINGS
    assert _module().FROZEN_MAP_SETTINGS is GRID_MAP_SETTINGS


# A short run, end to end -------------------------------------------------------------------------


def test_a_short_run_scores_every_filter_in_its_own_frame():
    """Seed 1, 360 beams, 80 steps a pass: every filter tracks within 5 cm in its own frame (the
    SLAM and true-raster maps in the map's, the ray cast in the world's), and each step is timed."""
    module = _module()
    run = module.frozen_map_trial(1, lidar(num_beams=360), steps=80)
    assert sorted(run.filters) == ["exact", "raycast", "slam", "truth"]
    for name, filter_run in run.filters.items():
        error = np.hypot(
            *(filter_run.trial.estimates[:, :2] - filter_run.trial.true_poses[:, :2]).T
        )
        assert error[20:].max() < 0.05, f"{name} strayed {error.max():.3f} m"
        assert len(filter_run.step_seconds) == len(filter_run.trial.true_poses)
        assert (filter_run.step_seconds > 0).all()
    assert run.map_ate < 0.05
    assert 0.0 < run.observed_share < 1.0


def test_every_filter_is_scored_on_the_same_steps_inside_the_map():
    """The four filters run the same pass, so their in-map steps are the same: the true pose,
    carried into the map's frame (the ray cast's from the world's), lies in an observed cell of
    the frozen SLAM grid, as looked up here directly. Seed 7 on the 10 m arena, 100 steps a pass,
    64 beams: the second pass leaves the mapped area from step 88."""
    module = _module()
    from rl_navigation.slam.scan_evaluation import BIG_ARENA, scan_slam_trial

    sensor = lidar(num_beams=64)
    run = module.frozen_map_trial(7, sensor, steps=100, layout_params=BIG_ARENA)
    grid = scan_slam_trial(7, sensor, steps=100, layout_params=BIG_ARENA).grid
    truth = run.filters["slam"].trial.true_poses
    cols = np.floor((truth[:, 0] - grid.origin[0]) / grid.resolution).astype(int)
    rows = np.floor((truth[:, 1] - grid.origin[1]) / grid.resolution).astype(int)
    expected = grid.observed[rows, cols]
    assert expected.any() and not expected.all(), "The test needs steps on both sides."
    for name, filter_run in run.filters.items():
        np.testing.assert_array_equal(filter_run.in_map, expected, err_msg=name)


# The frame wiring, with a frame far from the identity ----------------------------------------------

BIG_FRAME = (2.0, (3.0, -1.0))  # 2 rad and (3, -1) m: a missed turn or shift is metres off


class _CapturedMcl:
    """Stands in for MclLocalizer and keeps what the factory gave it."""

    def __init__(self, space, odometry, pose, covariance, *, rng, settings):
        self.space, self.pose, self.covariance, self.settings = space, pose, covariance, settings


def test_the_map_factory_starts_the_filter_in_the_maps_frame(monkeypatch):
    """The trial's world start and covariance reach the filter carried into the map's frame:
    the pose by to_map and the covariance by covariance_to_map (anisotropic, so a missed turn
    shows), with the trial's robot radius."""
    module = _module()
    monkeypatch.setattr(module, "MclLocalizer", _CapturedMcl)
    frame = _frame(*BIG_FRAME)
    start = np.array([1.0, 2.0, 0.5])
    covariance = np.diag([0.04, 0.01, 0.0025])
    context = FactoryContext(
        range_map=None,
        odometry=None,
        start=start,
        covariance=covariance,
        rng=np.random.default_rng(0),
        robot_radius=0.07,
    )
    built = module.map_factory("space", frame, module.FROZEN_MAP_SETTINGS)(context)
    np.testing.assert_allclose(built.pose, frame.to_map(start[None])[0], atol=1e-12)
    np.testing.assert_allclose(built.covariance, frame.covariance_to_map(covariance), atol=1e-12)
    assert built.space == "space"
    assert built.settings.robot_radius == 0.07


def _frozen_room():
    from rl_navigation.mapping import LIDAR_LOG_ODDS, FrozenGridMap, OccupancyGrid

    log_odds = np.full((40, 40), LIDAR_LOG_ODDS.l_min)
    grid = OccupancyGrid(SENSOR, (40, 40), 0.05, LIDAR_LOG_ODDS, log_odds=log_odds)
    return FrozenGridMap.from_grid(grid, reach=0.3)


@pytest.mark.parametrize("on_map", [True, False], ids=["map-frame", "world-frame"])
def test_a_pass_scores_its_truth_in_its_filters_frame(on_map):
    """A pass's truth is the second pass's world truth, carried into the map's frame by to_map
    for a filter on a map and left in the world's for the ray cast; either way, which steps are
    in the map is looked up in the map's frame."""
    module = _module()
    frame = _frame(*BIG_FRAME)
    frozen = _frozen_room()
    run = module.localization_pass(
        7,
        SENSOR,
        frozen,
        frame,
        _Recorder(),
        on_map,
        steps=20,
        dropout_prob=None,
        layout_params=None,
    )
    world = run_trial(
        7, SENSOR, steps=20, make_localizer=_Recorder(), trajectory_seed=module.LOCALIZATION_PASS
    ).true_poses
    expected = frame.to_map(world) if on_map else world
    np.testing.assert_allclose(run.trial.true_poses, expected, atol=1e-12)
    np.testing.assert_array_equal(run.in_map, module.observed_at(frozen, frame.to_map(world)))


def test_the_true_grid_marks_cells_within_half_a_cell_of_a_surface():
    """A box from 1.01 to 1.19 m on both axes, cells of 5 cm: the cells whose centres lie inside
    it (1.025 to 1.175 m, cells 20 to 23) are occupied, those beside it (centres 3.5 cm off) are
    not. Seen from a frame shifted 0.5 m along x, the box sits 10 cells lower in the map's
    columns. Every cell is observed."""
    module = _module()
    from rl_navigation.mapping import LIDAR_LOG_ODDS, OccupancyGrid

    arena = Arena(3.0, 3.0, boxes=[[1.01, 1.01, 1.19, 1.19]])
    grid = OccupancyGrid(SENSOR, (40, 40), 0.05, LIDAR_LOG_ODDS)
    for shift, columns in ((0.0, slice(20, 24)), (0.5, slice(10, 14))):
        truth = module.truth_grid(arena, grid, _frame(0.0, (shift, 0.0)))
        occupied = truth.occupied()
        window = occupied[15:30, 5:30]
        expected = np.zeros((40, 40), dtype=bool)
        expected[20:24, columns] = True
        np.testing.assert_array_equal(window, expected[15:30, 5:30], err_msg=f"shift {shift}")
        assert truth.observed.all()
