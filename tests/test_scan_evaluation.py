"""The scan-matching desk tool (``SCAN-1``, ``SLAM-4``, ``SLAM-5``): the frozen definitions, the
named perturbation stream, the denominators, and the map scored from aligned poses."""

import dataclasses
import math

import numpy as np
import pytest

from rl_navigation.estimation.evaluation import Trial
from rl_navigation.estimation.runs import record_run
from rl_navigation.mapping import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.mapping.evaluation import build_map, map_from_poses, score_map
from rl_navigation.sim import Arena, LayoutParams, lidar
from rl_navigation.slam import scan_evaluation
from rl_navigation.slam.scan_evaluation import (
    BIG_ARENA,
    BIG_STEPS,
    LOCKOUT_SHARE,
    RUN_STEPS,
    SCAN1_CORRECT,
    SCAN1_EVERY,
    SCAN1_PERTURBATION,
    SCAN1_PRIOR_VARIANCE,
    SCAN1_START,
    SCAN1_STREAM,
    SLAM4_ROWS,
    PairedFailures,
    Row,
    Scan1Trials,
    ScanSlamRun,
    arena_frame,
    paired_failures,
    run_ates,
    scan1_row,
    scan1_trials,
    scan_slam_trial,
    score_scan_slam,
    slam4_runs,
    summarize_scan1,
    summarize_scan_slam,
)
from rl_navigation.slam.scan_matching import REJECTION_REASONS, ScanMatchSettings, ScanMatchUpdate
from tests.helpers import SCAN_MATCH_3A

SENSOR = lidar(num_beams=360)


def test_the_scan1_definitions_are_frozen():
    """Registered gates read these; changing one after registration needs the maintainer."""
    assert (SCAN1_START, SCAN1_EVERY) == (100, 25)
    assert SCAN1_PERTURBATION == (0.03, 0.03, 0.03)
    assert SCAN1_PRIOR_VARIANCE == 100.0
    assert SCAN1_CORRECT == 0.05
    assert SCAN1_STREAM == 0x5CA1
    assert set(scan_evaluation.SCAN1_ROWS) == {"a", "basin", "64"}
    assert set(scan_evaluation.SLAM4_ROWS) == {"a", "b", "c", "d", "floor_5mm", "big64", "big360"}


def _sensor_figures(sensor):
    return sensor.num_readings, sensor.noise_std, sensor.dropout_prob


@pytest.mark.parametrize(
    ("table", "name", "beams", "noise", "dropout", "perturbation", "floor"),
    [
        (scan_evaluation.SCAN1_ROWS, "a", 360, 0.01, None, (0.03, 0.03, 0.03), None),
        (scan_evaluation.SCAN1_ROWS, "basin", 360, 0.01, None, (0.1, 0.1, 0.1), None),
        (scan_evaluation.SCAN1_ROWS, "64", 64, 0.01, None, (0.03, 0.03, 0.03), None),
        (scan_evaluation.SLAM4_ROWS, "a", 360, 0.01, None, (0.03, 0.03, 0.03), None),
        (scan_evaluation.SLAM4_ROWS, "b", 360, 0.01, 0.3, (0.03, 0.03, 0.03), None),
        (scan_evaluation.SLAM4_ROWS, "c", 64, 0.01, None, (0.03, 0.03, 0.03), None),
        (scan_evaluation.SLAM4_ROWS, "d", 360, 0.02, None, (0.03, 0.03, 0.03), None),
        (
            scan_evaluation.SLAM4_ROWS,
            "floor_5mm",
            360,
            0.01,
            None,
            (0.03, 0.03, 0.03),
            (0.005, 0.005, 0.005),
        ),
    ],
)
def test_each_frozen_row_is_its_registered_sensor_dropout_and_floor(
    table, name, beams, noise, dropout, perturbation, floor
):
    row = table[name]
    assert _sensor_figures(row.sensor()) == (beams, noise, 0.0)
    assert row.dropout_prob == dropout
    assert row.perturbation == perturbation
    assert row.pose_noise_floor == floor


def test_arena_frame_grows_the_arena_by_the_margin():
    shape, origin = arena_frame(Arena(5.0, 5.0), 0.05, 1.0)
    assert shape == (140, 140)
    assert origin == (-1.0, -1.0)
    shape, origin = arena_frame(Arena(4.0, 3.0), 0.05, 0.5)
    assert shape == (80, 100)
    assert origin == (-0.5, -0.5)


@pytest.fixture(scope="module")
def scan1():
    return scan1_trials(1, SENSOR, steps=160)


def test_scan1_matches_every_25th_scan_from_step_100(scan1):
    np.testing.assert_array_equal(scan1.steps, [100, 125, 150])


def test_scan1_perturbations_come_from_the_named_stream(scan1):
    rng = np.random.default_rng(np.random.SeedSequence([1, SCAN1_STREAM]))
    draws = rng.standard_normal((3, 3)) * np.array(SCAN1_PERTURBATION)
    run = record_run(1, SENSOR, steps=160)
    offsets = scan1.priors - run.true_poses[scan1.steps]
    offsets[:, 2] = (offsets[:, 2] + math.pi) % (2 * math.pi) - math.pi
    np.testing.assert_allclose(offsets, draws, atol=1e-12)
    again = scan1_trials(1, SENSOR, steps=160)
    np.testing.assert_array_equal(again.errors, scan1.errors)


@pytest.mark.parametrize("subdivision", [1, 2])
def test_scan1_matches_against_the_field_the_front_end_would_build(subdivision, monkeypatch):
    """SCAN-1 measures the matcher SLAM uses: under ``match_subdivision`` its true-pose map and
    field are at the matching resolution, with the reach the front end gives that field."""
    settings = ScanMatchSettings(match_subdivision=subdivision)
    built = []
    from_occupied = scan_evaluation.DistanceField.from_occupied

    def spy(occupied, resolution, reach, origin):
        built.append((occupied.shape, resolution, reach, origin))
        return from_occupied(occupied, resolution, reach, origin)

    monkeypatch.setattr(scan_evaluation.DistanceField, "from_occupied", spy)
    scan1_trials(1, SENSOR, settings=settings, steps=101)
    shape, origin = arena_frame(record_run(1, SENSOR, steps=1).arena, settings.resolution)
    assert built == [
        (
            (shape[0] * subdivision, shape[1] * subdivision),
            pytest.approx(settings.resolution / subdivision),
            pytest.approx(settings.field_reach),
            origin,
        )
    ], "SCAN-1 should match one scan against a field of the matching grid"


def test_scan1_on_a_true_pose_map_is_centimetre_accurate(scan1):
    position = np.hypot(scan1.errors[:, 0], scan1.errors[:, 1])
    assert (position < 0.03).all()
    assert scan1.accepted.all()


def _scan1(nees, errors, terminations, accepted, seed=1):
    count = len(nees)
    return Scan1Trials(
        seed=seed,
        steps=np.arange(count),
        priors=np.zeros((count, 3)),
        errors=np.asarray(errors, dtype=np.float64),
        nees=np.asarray(nees, dtype=np.float64),
        terminations=list(terminations),
        accepted=np.asarray(accepted, dtype=bool),
        inlier_share=np.full(count, 0.9),
        residual_rms=np.full(count, 0.01),
        seconds=np.full(count, 0.002),
    )


def test_summarize_scan1_counts_every_trial_in_the_nees():
    """A rejected or non-converged trial is not dropped: NEES is over every trial; converged and
    correct are separate shares."""
    trials = [
        _scan1(
            [2.0, 4.0, 30.0],
            [[0.001, 0.0, 0.0], [0.0, 0.004, 0.001], [0.06, 0.0, 0.0]],
            ["converged", "converged", "capped"],
            [True, True, False],
        ),
        _scan1([3.0], [[0.0, 0.002, 0.0]], ["stalled"], [True], seed=2),
    ]
    summary = summarize_scan1(trials)
    assert summary["trials"] == 4.0
    assert summary["nees_mean"] == pytest.approx((2.0 + 4.0 + 30.0 + 3.0) / 4)
    assert summary["correct_share"] == pytest.approx(0.75)
    assert summary["converged_share"] == pytest.approx(0.5)
    assert summary["capped_share"] == pytest.approx(0.25)
    assert summary["accepted_share"] == pytest.approx(0.75)
    assert summary["position_error_median"] == pytest.approx(0.003)


def test_the_residual_medians_skip_matches_without_inliers():
    """A match with no inliers has no RMS (NaN); the medians are over the matches that have one."""
    trial = _scan1([2.0, 3.0, 4.0], np.zeros((3, 3)), ["converged"] * 3, [True, True, False])
    trial = dataclasses.replace(trial, residual_rms=np.array([0.01, math.nan, 0.03]))
    assert summarize_scan1([trial])["residual_rms_median"] == pytest.approx(0.02)


def test_summarize_scan1_refuses_no_trials():
    with pytest.raises(ValueError, match="trials"):
        summarize_scan1([])


@pytest.fixture(scope="module")
def short_run():
    return scan_slam_trial(1, SENSOR, steps=60)


def test_a_short_scan_matching_run_tracks_the_robot(short_run):
    score = score_scan_slam(short_run)
    assert score["ate"] < 0.02
    assert score["accepted_share"] > 0.9
    assert short_run.readings.shape == (60, 360)
    assert len(short_run.updates) == 60 == len(short_run.update_seconds)


def test_a_runs_residual_median_skips_matches_without_inliers(short_run):
    updates = list(short_run.updates)
    first = next(k for k, u in enumerate(updates) if u.match is not None)
    updates[first] = dataclasses.replace(
        updates[first], match=dataclasses.replace(updates[first].match, residual_rms=math.nan)
    )
    run = dataclasses.replace(short_run, updates=updates)
    finite = [u.match.residual_rms for u in updates if u.match is not None][1:]
    score = score_scan_slam(run)
    assert score["residual_rms_median"] == pytest.approx(float(np.median(finite)))
    assert math.isfinite(summarize_scan_slam([run])["residual_rms_median"])


def test_the_map_is_scored_from_the_aligned_estimates():
    """A trajectory moved rigidly (rotated 0.2 rad about the origin and shifted) aligns back
    exactly, so its map scores as the true poses' map does."""
    recorded = record_run(2, SENSOR, steps=80)
    angle = 0.2
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    estimates = recorded.true_poses.copy()
    estimates[:, :2] = recorded.true_poses[:, :2] @ rotation.T + np.array([0.3, -0.2])
    estimates[:, 2] = (estimates[:, 2] + angle + math.pi) % (2 * math.pi) - math.pi
    trial = Trial(
        true_poses=recorded.true_poses,
        estimates=estimates,
        covariances=np.tile(1e-4 * np.eye(3), (80, 1, 1)),
        dead_reckoning=recorded.dead_reckoning,
        beams_used=np.zeros(80, dtype=np.int_),
        collided=False,
    )
    run = ScanSlamRun(
        seed=2,
        trial=trial,
        arena=recorded.arena,
        sensor=SENSOR,
        readings=recorded.readings,
        updates=[],
        update_seconds=np.zeros(80),
    )
    score = score_scan_slam(run)
    expected = score_map(build_map(recorded, LIDAR_LOG_ODDS), recorded.arena, recorded.true_poses)
    assert score["ate"] == pytest.approx(0.0, abs=1e-9)
    for key in ("occupied_precision", "cell_accuracy", "visible_surface_recall"):
        assert score[f"map_{key}"] == pytest.approx(expected[key], abs=1e-12)


def test_the_map_is_rebuilt_at_the_scoring_resolution_whatever_slams_grid_is(short_run):
    """``SLAM-4``'s map figures are registered at 5 cm: a front end on a 2.5 cm grid is scored
    on the same rebuilt map as one on a 5 cm grid."""
    fine = dataclasses.replace(ScanMatchSettings(), resolution=0.025, match_subdivision=1)
    default, finer = score_scan_slam(short_run), score_scan_slam(short_run, fine)
    true = short_run.trial.true_poses
    grid = map_from_poses(short_run.arena, SENSOR, true, short_run.readings, LIDAR_LOG_ODDS)
    maps = [f"map_{key}" for key in score_map(grid, short_run.arena, true)]
    assert set(maps) <= set(default), "every figure of score_map"
    assert {key: finer[key] for key in maps} == {key: default[key] for key in maps}


def test_a_2_5cm_map_tracks_a_wandering_run_exactly_as_the_5cm_map_matched_at_2_5cm():
    """Test 15 on a seeded 200-step run: every estimate and covariance of SLAM on one 2.5 cm grid
    is that of SLAM on a 5 cm map matched on its 2.5 cm grid, so no pose figure moves when the
    finer grid becomes the map."""
    settings = ScanMatchSettings()
    coarse = dataclasses.replace(settings, resolution=0.05, match_subdivision=2)
    fine = dataclasses.replace(settings, resolution=0.025, match_subdivision=1)
    a, b = (scan_slam_trial(3, SENSOR, settings=s, steps=200) for s in (coarse, fine))
    np.testing.assert_array_equal(b.trial.estimates, a.trial.estimates)
    np.testing.assert_array_equal(b.trial.covariances, a.trial.covariances)
    assert a.grid is not None and b.grid is not None
    assert (a.grid.shape, b.grid.shape) == ((140, 140), (280, 280))


def test_summarize_scan_slam_reports_the_gated_figures(short_run):
    summary = summarize_scan_slam([short_run])
    for key in (
        "ate_mean",
        "ate_median",
        "aligned_failures",
        "ate_ratio_to_dead_reckoning",
        "map_occupied_precision",
        "map_cell_accuracy",
        "map_visible_surface_recall",
        "accepted_share",
        "capped_share",
        "aligned_nees_mean",
        "update_ms_median",
        "update_ms_p99",
        "runs",
    ):
        assert key in summary, key
    assert summary["runs"] == 1.0
    assert summary["ate_ratio_to_dead_reckoning"] == pytest.approx(
        summary["ate_mean"] / summary["dead_reckoning_ate_mean"]
    )


def test_summarize_scan_slam_refuses_no_runs():
    with pytest.raises(ValueError, match="runs"):
        summarize_scan_slam([])


# The 10 m rows, the lockout count, the rejected-and-mapped counts and the pairing ----------------


def test_the_big_rows_are_the_frozen_10_m_arena_over_1200_steps():
    """Registered gates read these; changing one after registration needs the maintainer."""
    assert LayoutParams(width=10.0, height=10.0, num_obstacles=24) == BIG_ARENA
    assert BIG_STEPS == 1200 and RUN_STEPS == 600 and LOCKOUT_SHARE == 0.5
    for name, beams in (("big64", 64), ("big360", 360)):
        row = SLAM4_ROWS[name]
        assert _sensor_figures(row.sensor()) == (beams, 0.01, 0.0)
        assert (row.layout_params, row.steps) == (BIG_ARENA, BIG_STEPS)
        assert row.dropout_prob is None and row.pose_noise_floor is None
    for table in (scan_evaluation.SCAN1_ROWS, SLAM4_ROWS):
        for name, row in table.items():
            if not name.startswith("big"):
                assert (row.layout_params, row.steps) == (None, RUN_STEPS), name


def test_the_rows_pass_their_layout_and_steps_to_the_runners(monkeypatch):
    calls = []

    def record(seed, sensor, **kwargs):
        calls.append(kwargs)
        return seed

    layout = LayoutParams(width=7.0, height=6.0, num_obstacles=3)
    row = Row(lidar, layout_params=layout, steps=7)
    monkeypatch.setitem(SLAM4_ROWS, "probe", row)
    monkeypatch.setitem(scan_evaluation.SCAN1_ROWS, "probe", row)
    monkeypatch.setattr(scan_evaluation, "scan_slam_trial", record)
    monkeypatch.setattr(scan_evaluation, "scan1_trials", record)
    monkeypatch.setattr(scan_evaluation, "summarize_scan1", lambda trials: trials)
    assert slam4_runs("probe", [3, 4]) == [3, 4]
    assert scan1_row("probe", [5]) == [5]
    assert len(calls) == 3
    for kwargs in calls:
        assert (kwargs["layout_params"], kwargs["steps"]) == (layout, 7), kwargs


def _with_matches(run, outcomes):
    """``run`` with its updates replaced: one per ``(accepted, reason, mapped)``, built from the
    run's first match."""
    match = next(u.match for u in run.updates if u.match is not None)
    used = np.zeros(run.sensor.num_readings, dtype=bool)
    updates = [
        ScanMatchUpdate(used, dataclasses.replace(match, accepted=ok, reason=reason), mapped)
        for ok, reason, mapped in outcomes
    ]
    return dataclasses.replace(run, updates=updates)


def test_a_lockout_is_a_run_that_accepts_fewer_than_half_its_matches(short_run):
    half = [(True, "accepted", True), (False, "gate", True)]
    third = [(True, "accepted", True), (False, "gate", True), (False, "gate", False)]
    runs = [_with_matches(short_run, half), _with_matches(short_run, third)]
    summary = summarize_scan_slam(runs)
    assert summary["lockouts"] == 1.0, "only the run below a 0.5 accepted share is locked out"


def test_rejected_and_mapped_scans_are_counted_by_reason(short_run):
    outcomes = [
        (True, "accepted", True),
        (False, "gate", True),
        (False, "gate", True),
        (False, "inlier_share", True),
        (False, "residual_rms", False),  # rejected but not mapped (3a): not counted
    ]
    run = _with_matches(short_run, outcomes)
    score = score_scan_slam(run)
    expected = {"gate": 2, "inlier_share": 1}
    for reason in REJECTION_REASONS:
        assert score[f"rejected_mapped_{reason}"] == expected.get(reason, 0), reason
    summary = summarize_scan_slam([run, run])
    for reason in REJECTION_REASONS:
        assert summary[f"rejected_mapped_share_{reason}"] == pytest.approx(
            expected.get(reason, 0) / len(outcomes)
        ), reason


@pytest.fixture(scope="module")
def lockout_runs():
    """Seed 26 on the 64-beam lidar rejects every match from its first under 3a."""
    return {
        map_rejected: scan_slam_trial(
            26,
            lidar(),
            settings=ScanMatchSettings(map_rejected=map_rejected, **SCAN_MATCH_3A),
            steps=40,
        )
        for map_rejected in (False, True)
    }


def test_a_locked_out_run_maps_its_rejected_scans_only_with_the_switch(lockout_runs):
    off, on = (score_scan_slam(lockout_runs[flag]) for flag in (False, True))
    assert sum(off[f"rejected_mapped_{reason}"] for reason in REJECTION_REASONS) == 0
    assert sum(on[f"rejected_mapped_{reason}"] for reason in REJECTION_REASONS) > 0
    assert on["accepted_share"] > off["accepted_share"], "mapping should end the lockout"


@pytest.mark.parametrize("seed", [26, 1])
def test_the_filters_grid_is_every_mapped_scan_at_its_recorded_estimate(seed, lockout_runs):
    """Each step's estimate is recorded after its update, so a scan mapped anywhere but at that
    pose (the rejected match's pose, say) breaks the replay."""
    run = (
        lockout_runs[True]
        if seed == 26
        else scan_slam_trial(seed, lidar(), settings=ScanMatchSettings(**SCAN_MATCH_3A), steps=40)
    )
    settings = ScanMatchSettings(**SCAN_MATCH_3A)
    shape, origin = arena_frame(run.arena, settings.resolution)
    replay = OccupancyGrid(run.sensor, shape, settings.resolution, settings.model, origin)
    for estimate, readings, update in zip(
        run.trial.estimates, run.readings, run.updates, strict=True
    ):
        if update.mapped:
            replay.update(estimate, readings)
    assert run.grid is not None
    np.testing.assert_array_equal(
        run.grid.log_odds,
        replay.log_odds,
        err_msg="the filter's grid should be its mapped scans at the recorded estimates",
    )


@pytest.mark.parametrize(
    "baseline, candidate, expected",
    [
        # ATE above 0.10 m fails; exactly 0.10 m does not.
        ({1: 0.2, 2: 0.3, 3: 0.05, 4: 0.10}, {1: 0.01, 2: 0.3, 3: 0.11, 4: 0.02}, (1, 1)),
        ({1: 0.2, 2: 0.3, 3: 0.4}, {1: 0.01, 2: 0.02, 3: 0.03}, (3, 0)),
        ({1: 0.01}, {1: 0.02}, (0, 0)),
    ],
)
def test_paired_failures_counts_the_discordant_seeds(baseline, candidate, expected):
    result = paired_failures(baseline, candidate)
    assert isinstance(result, PairedFailures)
    assert (result.baseline_only, result.candidate_only) == expected
    b, c = expected
    assert result.p_value == pytest.approx(
        sum(math.comb(b + c, k) for k in range(b, b + c + 1)) / 2 ** (b + c)
    )


def test_paired_failures_refuses_runs_on_other_seeds():
    with pytest.raises(ValueError, match="same seeds"):
        paired_failures({1: 0.1, 2: 0.1}, {1: 0.1, 3: 0.1})


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_paired_failures_refuses_an_error_that_is_not_finite(bad, side):
    """A NaN compares False against the threshold, so it would count silently as no failure."""
    ates = {"baseline": {1: 0.01, 2: 0.01}, "candidate": {1: 0.01, 2: 0.01}}
    ates[side][2] = bad
    with pytest.raises(ValueError, match="finite"):
        paired_failures(ates["baseline"], ates["candidate"])


def test_paired_failures_refuses_no_runs():
    with pytest.raises(ValueError, match="at least one seed"):
        paired_failures({}, {})


def test_run_ates_are_each_runs_aligned_error_by_seed(short_run, lockout_runs):
    runs = [short_run, lockout_runs[True]]
    ates = run_ates(runs)
    assert list(ates) == [1, 26]
    for run in runs:
        assert ates[run.seed] == score_scan_slam(run)["ate"]
    with pytest.raises(ValueError, match="seed"):
        run_ates([short_run, short_run])


def test_the_slam_frame_helpers_are_still_exported_by_the_evaluation_modules():
    """They moved to the core module ``rl_navigation.slam.frames``; old imports keep working."""
    from rl_navigation.slam import evaluation, frames, scan_evaluation

    assert evaluation.BOUNDS_MARGIN == scan_evaluation.BOUNDS_MARGIN == frames.BOUNDS_MARGIN
    assert evaluation.arena_bounds is frames.arena_bounds is scan_evaluation.arena_bounds
    assert scan_evaluation.arena_frame is frames.arena_frame
