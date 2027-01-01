"""Scan-to-map matching on a distance field and the scan-matching SLAM front end: the residual
Jacobian against finite differences, recovery of known poses, the prior's role, the acceptance
rules, and the filter's predict, mapping and never-raise contract."""

import dataclasses
import math

import numpy as np
import pytest

from rl_navigation.estimation import predict_pose
from rl_navigation.estimation.kalman import symmetrized
from rl_navigation.estimation.poses import pose_difference
from rl_navigation.mapping import LIDAR_LOG_ODDS, OccupancyGrid, fields
from rl_navigation.mapping.fields import DistanceField, distance_field
from rl_navigation.sim import Arena, WheelOdometry, hc_sr04, lidar, rotation
from rl_navigation.slam.scan_matching import (
    ScanMatchingSlam,
    ScanMatchSettings,
    match_points,
    match_residuals,
    match_scan,
    scan_endpoints,
)
from rl_navigation.stats import chi2_quantile
from tests.helpers import SCAN_MATCH_3A, assert_gradients_match

# The matcher's tests pin 3a's matching settings and the front-end tests fix their own floor, so
# neither depends on the tuned defaults.
SETTINGS = ScanMatchSettings(**SCAN_MATCH_3A)
SLAM_SETTINGS = ScanMatchSettings(pose_noise_floor=(0.01, 0.01, 0.01), **SCAN_MATCH_3A)
# The room's walls and box edges lie on cell borders, so every surface is mapped half a cell
# (2.5 cm) behind itself and the nearer surfaces pull the match by up to that much: the
# correlated centre bias of a 5 cm grid. A match is right within half a cell here.
HALF_CELL = 0.025
SENSOR = lidar(num_beams=360, noise_std=0.0)
ODOMETRY = WheelOdometry()
ROOM = Arena(
    5.0,
    5.0,
    circle_centers=[[3.5, 3.5]],
    circle_radii=[0.4],
    boxes=[[1.0, 3.2, 1.8, 4.0]],
)
ORIGIN = (-1.0, -1.0)
SHAPE = (140, 140)
MAPPED_FROM = np.array([[2.5, 2.0, 0.3], [1.5, 1.5, 1.0], [3.8, 2.2, -2.0], [2.6, 4.4, 2.5]])
TRUE_POSE = np.array([2.4, 2.1, 0.4])
WIDE = 100.0 * np.eye(3)


def _room_grid(poses=MAPPED_FROM, sensor=SENSOR):
    grid = OccupancyGrid(sensor, SHAPE, SETTINGS.resolution, LIDAR_LOG_ODDS, ORIGIN)
    for pose in poses:
        grid.update(pose, sensor.true_ranges(ROOM, pose[None])[0])
    return grid


@pytest.fixture(scope="module")
def room_field():
    occupied = _room_grid().occupied()
    return DistanceField.from_occupied(occupied, SETTINGS.resolution, SETTINGS.field_reach, ORIGIN)


def _scan(pose=TRUE_POSE, sensor=SENSOR):
    return sensor.true_ranges(ROOM, np.asarray(pose)[None])[0]


def _points(pose=TRUE_POSE):
    points, _ = scan_endpoints(SENSOR, np.minimum(_scan(pose), SENSOR.max_range))
    return points


# The end points and the residuals ----------------------------------------------------------------


def test_scan_endpoints_are_the_usable_beams_in_the_robots_frame():
    sensor = lidar(num_beams=4, noise_std=0.0)
    readings = np.array([1.0, np.nan, sensor.max_range, 0.5])
    points, beams = scan_endpoints(sensor, readings)
    np.testing.assert_array_equal(beams, [0, 3])
    np.testing.assert_allclose(points, [[1.0, 0.0], [0.0, -0.5]], atol=1e-12)


def test_scan_endpoints_refuse_a_sensor_with_cones():
    with pytest.raises(ValueError, match="one ray per"):
        scan_endpoints(hc_sr04(), np.ones(5))


def test_the_residual_jacobian_matches_finite_differences(room_field):
    points = _points()
    pose = TRUE_POSE + np.array([0.013, -0.021, 0.017])
    terms = match_residuals(room_field, points, pose, SETTINGS.max_distance)
    keep = terms.inliers
    assert keep.sum() > 200

    def residuals(at):
        return match_residuals(room_field, points[keep], at, SETTINGS.max_distance).residuals

    param = pose.copy()

    def loss():
        return 0.5 * float(np.sum(residuals(param) ** 2))

    analytic = terms.jacobian[keep].T @ terms.residuals[keep]
    assert_gradients_match(loss, {"pose": param}, {"pose": analytic}, rtol=2e-3, atol=1e-6)


def test_the_residual_jacobian_matches_finite_differences_under_random_weights(room_field):
    """Each row on its own: a random weighting of the residuals, ``w @ r``, has gradient
    ``J^T w``, so one wrong row cannot hide behind the others."""
    points = _points()
    pose = TRUE_POSE + np.array([-0.017, 0.011, -0.013])
    terms = match_residuals(room_field, points, pose, SETTINGS.max_distance)
    keep = terms.inliers
    weights = np.random.default_rng(7).uniform(-1.0, 1.0, int(keep.sum()))
    param = pose.copy()

    def loss():
        return float(
            weights
            @ match_residuals(room_field, points[keep], param, SETTINGS.max_distance).residuals
        )

    analytic = terms.jacobian[keep].T @ weights
    assert_gradients_match(loss, {"pose": param}, {"pose": analytic}, rtol=2e-3, atol=1e-6)


def test_a_point_beyond_the_truncation_is_no_inlier_and_has_no_gradient():
    """Distances between ``max_distance`` and the field's reach exist in the field, but such a
    point is an outlier: residual ``max_distance``, zero Jacobian row."""
    occupied = np.zeros((30, 30), dtype=bool)
    occupied[:, 10] = True
    field = DistanceField.from_occupied(occupied, 0.05, 0.3, (0.0, 0.0))
    wall_x = 10.5 * 0.05
    points = np.array([[wall_x + 0.12, 0.73], [wall_x + 0.17, 0.73]])
    terms = match_residuals(field, points, np.zeros(3), 0.15)
    np.testing.assert_array_equal(terms.inliers, [True, False])
    assert terms.residuals[0] == pytest.approx(0.12, abs=1e-12)
    assert terms.residuals[1] == 0.15
    np.testing.assert_array_equal(terms.jacobian[1], np.zeros(3))


def test_an_inlier_near_the_truncation_keeps_its_exact_gradient():
    """The field reaches ``max_distance + resolution sqrt 2``, so an inlier's four cell centres
    are never clamped: 0.12 m from a straight wall with the truncation at 0.13 m, the gradient
    across the wall is exactly 1 (a field clamped at 0.13 would give 0.6)."""
    settings = dataclasses.replace(SETTINGS, max_distance=0.13)
    occupied = np.zeros((30, 30), dtype=bool)
    occupied[:, 10] = True
    field = DistanceField.from_occupied(occupied, 0.05, settings.field_reach, (0.0, 0.0))
    point = np.array([[10.5 * 0.05 + 0.12, 0.73]])
    terms = match_residuals(field, point, np.zeros(3), settings.max_distance)
    assert terms.inliers[0]
    np.testing.assert_allclose(terms.jacobian[0, :2], [1.0, 0.0], atol=1e-12)


# Matching -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "offset", [[0.04, -0.03, 0.03], [-0.05, 0.02, -0.04], [0.0, 0.06, 0.05], [0.03, 0.03, -0.06]]
)
def test_a_match_recovers_a_known_pose_from_an_offset_prior(room_field, offset):
    match = match_points(room_field, _points(), TRUE_POSE + np.array(offset), WIDE, SETTINGS)
    error = pose_difference(match.pose, TRUE_POSE)
    assert match.accepted, match.reason
    assert math.hypot(error[0], error[1]) < HALF_CELL
    assert abs(error[2]) < 0.01
    assert match.termination == "converged"


def test_matches_from_different_priors_land_on_one_pose(room_field):
    """The basin: from offsets up to 6 cm and 0.06 rad the match reaches the same minimum."""
    offsets = [[0.0, 0.0, 0.0], [0.04, -0.03, 0.03], [-0.05, 0.02, -0.04], [0.03, 0.06, -0.06]]
    poses = [
        match_points(room_field, _points(), TRUE_POSE + np.array(o), WIDE, SETTINGS).pose
        for o in offsets
    ]
    for pose in poses[1:]:
        error = pose_difference(pose, poses[0])
        assert math.hypot(error[0], error[1]) < 0.002 and abs(error[2]) < 0.002


def test_a_match_across_pi_wraps_the_heading(room_field):
    pose = np.array([2.4, 2.1, math.pi - 0.01])
    prior = np.array([2.41, 2.09, -math.pi + 0.01])
    covariance = np.diag([0.03, 0.03, 0.03]) ** 2
    match = match_points(room_field, _points(pose), prior, covariance, SETTINGS)
    assert match.accepted, match.reason
    assert abs(pose_difference(match.pose, pose)[2]) < 0.01


def _phantoms(count=24, radius=0.5):
    """End points in open floor, more than ``d_max`` from every surface: outliers in the grid."""
    angles = np.linspace(-math.pi, math.pi, count, endpoint=False)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def test_the_last_cost_is_the_truncated_quadratic_over_every_beam_in_the_grid(room_field):
    """Outliers in the grid count at ``d_max`` each: the cost is over the fixed set ``B``."""
    points = np.concatenate([_points(), _phantoms()])
    prior = TRUE_POSE + np.array([0.03, -0.02, 0.02])
    covariance = np.diag([0.05, 0.05, 0.05]) ** 2
    match = match_points(room_field, points, prior, covariance, SETTINGS)
    c, s = math.cos(match.pose[2]), math.sin(match.pose[2])
    world = points @ np.array([[c, s], [-s, c]]) + match.pose[:2]
    sample = room_field.sample(world)
    beams = room_field.sample(points @ rotation(prior[2]).T + prior[:2]).inside
    distances = np.where(sample.inside, np.minimum(sample.values, SETTINGS.max_distance), 0.15)
    e = pose_difference(match.pose, prior)
    expected = 0.5 * np.sum(
        distances[beams] ** 2
    ) / SETTINGS.point_std**2 + 0.5 * e @ np.linalg.solve(covariance, e)
    assert match.costs[-1] == pytest.approx(expected, rel=1e-12)
    assert match.beams == beams.sum()
    assert match.beams - np.count_nonzero(match.inliers) >= 24


def test_a_step_that_raises_the_cost_is_halved():
    """Scattered occupied cells and points (a seeded case where full Gauss-Newton steps
    overshoot): steps are halved, and the cost never rises."""
    rng = np.random.default_rng(0)
    occupied = rng.random((40, 40)) < 0.03
    field = DistanceField.from_occupied(occupied, 0.05, SETTINGS.field_reach, (0.0, 0.0))
    points = rng.uniform(-0.6, 0.6, (40, 2))
    match = match_points(field, points, np.array([1.0, 1.0, 0.0]), WIDE, SETTINGS)
    assert match.halvings > 0
    assert all(b <= a for a, b in zip(match.costs, match.costs[1:], strict=False))


def test_two_gauss_newton_steps_by_hand(room_field):
    """Two full steps under a tight prior, worked in the test from ``match_residuals``: the
    second step's gradient carries the prior's pull ``Pbar^-1 (xi - xibar)``, which the first,
    taken at the prior itself, does not."""
    settings = dataclasses.replace(SETTINGS, max_iterations=2, max_halvings=0)
    points = _points()
    prior = TRUE_POSE + np.array([0.012, -0.009, 0.008])
    covariance = np.diag([0.004, 0.004, 0.004]) ** 2
    information = symmetrized(np.linalg.inv(covariance))
    weight = settings.point_std**-2
    inside = room_field.sample(points @ rotation(prior[2]).T + prior[:2]).inside
    xi = prior.copy()
    for _ in range(2):
        terms = match_residuals(room_field, points[inside], xi, settings.max_distance)
        H = weight * terms.jacobian.T @ terms.jacobian + information
        b = weight * terms.jacobian.T @ terms.residuals + information @ pose_difference(xi, prior)
        xi = xi - np.linalg.solve(H, b)
    match = match_points(room_field, points, prior, covariance, settings)
    assert match.halvings == 0 and match.iterations == 2 and len(match.costs) == 3
    np.testing.assert_allclose(match.pose, xi, rtol=0, atol=1e-12)


def test_a_match_with_too_few_inliers_is_rejected(room_field):
    """Twenty end points that all fit the map, against a floor of 30."""
    points = _points()[::18][:20]
    match = match_points(room_field, points, TRUE_POSE, WIDE, SETTINGS)
    assert np.count_nonzero(match.inliers) == 20
    assert not match.accepted
    assert match.reason == "few_inliers"


def test_a_step_that_raises_the_cost_is_taken_at_half_length():
    """The seeded scattered case's fourth iteration, by hand: its full Gauss-Newton step raises
    the cost, and the step taken is exactly half of it."""
    rng = np.random.default_rng(0)
    occupied = rng.random((40, 40)) < 0.03
    field = DistanceField.from_occupied(occupied, 0.05, SETTINGS.field_reach, (0.0, 0.0))
    points = rng.uniform(-0.6, 0.6, (40, 2))
    prior = np.array([1.0, 1.0, 0.0])
    before = match_points(
        field, points, prior, WIDE, dataclasses.replace(SETTINGS, max_iterations=3)
    )
    after = match_points(
        field, points, prior, WIDE, dataclasses.replace(SETTINGS, max_iterations=4)
    )
    assert (before.halvings, after.halvings) == (0, 1)
    inside = field.sample(points @ rotation(prior[2]).T + prior[:2]).inside
    information = np.linalg.inv(WIDE)
    weight = SETTINGS.point_std**-2

    def cost(xi):
        r = match_residuals(field, points[inside], xi, SETTINGS.max_distance).residuals
        e = pose_difference(xi, prior)
        return 0.5 * weight * r @ r + 0.5 * e @ information @ e

    terms = match_residuals(field, points[inside], before.pose, SETTINGS.max_distance)
    H = weight * terms.jacobian.T @ terms.jacobian + information
    b = weight * terms.jacobian.T @ terms.residuals + information @ pose_difference(
        before.pose, prior
    )
    step = -np.linalg.solve(H, b)
    assert cost(before.pose + step) > cost(before.pose)
    np.testing.assert_allclose(after.pose, before.pose + 0.5 * step, rtol=0, atol=1e-12)


def test_a_scan_mostly_off_the_map_fails_the_inlier_share(room_field):
    settings = dataclasses.replace(SETTINGS, min_inlier_share=0.95)
    points = np.concatenate([_points(), _phantoms(count=60)])
    match = match_points(room_field, points, TRUE_POSE, WIDE, settings)
    assert not match.accepted
    assert match.reason == "inlier_share"
    assert match_points(room_field, _points(), TRUE_POSE, WIDE, settings).accepted


def test_inliers_that_fit_loosely_fail_the_residual_rms(room_field):
    """The noise-free scan's inliers sit about 2 cm from the cell centres (the centre bias):
    under a 5 mm limit the match is rejected for its RMS, and passes under the default."""
    tight = dataclasses.replace(SETTINGS, max_residual_rms=0.005)
    match = match_points(room_field, _points(), TRUE_POSE, WIDE, tight)
    assert not match.accepted
    assert match.reason == "residual_rms"
    assert match.residual_rms > 0.005
    assert match_points(room_field, _points(), TRUE_POSE, WIDE, SETTINGS).accepted


def test_the_cost_never_rises_between_iterates(room_field):
    prior = TRUE_POSE + np.array([0.08, -0.07, 0.09])
    match = match_points(room_field, _points(), prior, WIDE, SETTINGS)
    assert len(match.costs) >= 3
    assert all(b <= a for a, b in zip(match.costs, match.costs[1:], strict=False))


def test_the_covariance_is_the_inverse_hessian_at_the_returned_pose(room_field):
    points = _points()
    prior = TRUE_POSE + np.array([0.02, 0.01, -0.02])
    covariance = np.diag([0.04, 0.04, 0.04]) ** 2
    match = match_points(room_field, points, prior, covariance, SETTINGS)
    terms = match_residuals(room_field, points, match.pose, SETTINGS.max_distance)
    J = terms.jacobian[terms.inliers]
    H = J.T @ J / SETTINGS.point_std**2 + np.linalg.inv(covariance)
    np.testing.assert_allclose(match.covariance, np.linalg.inv(H), rtol=1e-9, atol=1e-15)
    np.testing.assert_array_equal(match.covariance, match.covariance.T)


def test_one_wall_leaves_the_along_wall_variance_to_the_prior():
    occupied = np.zeros((60, 60), dtype=bool)
    occupied[:, 40] = True
    field = DistanceField.from_occupied(occupied, 0.05, SETTINGS.field_reach, (0.0, 0.0))
    wall_x = 40.5 * 0.05
    pose = np.array([1.0, 1.5, 0.0])
    ys = np.linspace(-0.6, 0.6, 61)
    points = np.column_stack([np.full_like(ys, wall_x - pose[0]), ys])
    covariance = np.diag([0.02, 0.02, 0.02]) ** 2
    match = match_points(field, points, pose, covariance, SETTINGS)
    assert match.accepted, match.reason
    assert match.covariance[1, 1] >= 0.9 * covariance[1, 1]
    assert match.covariance[0, 0] < 0.1 * covariance[0, 0]


def test_with_no_inliers_the_prior_stands(room_field):
    far = np.full((50, 2), 30.0)
    prior = TRUE_POSE
    match = match_points(room_field, far, prior, WIDE, SETTINGS)
    assert not match.accepted
    assert match.reason == "no_beams"
    np.testing.assert_array_equal(match.pose, prior)


def test_a_match_far_from_a_tight_prior_fails_the_gate(room_field):
    """The scan pulls 5 cm from a prior that claims 5 mm: the move is far outside chi-square."""
    prior = TRUE_POSE + np.array([0.05, 0.0, 0.0])
    covariance = np.diag([0.005, 0.005, 0.005]) ** 2
    match = match_points(room_field, _points(), prior, covariance, SETTINGS)
    assert not match.accepted
    assert match.reason == "gate"
    assert match.gate_distance > chi2_quantile(SETTINGS.gate_quantile, 3)


def test_a_scan_that_does_not_fit_the_map_is_rejected(room_field):
    rng = np.random.default_rng(2)
    angles = rng.uniform(-math.pi, math.pi, 300)
    ranges = rng.uniform(0.2, 2.0, 300)
    points = np.column_stack([ranges * np.cos(angles), ranges * np.sin(angles)])
    match = match_points(room_field, points, TRUE_POSE, WIDE, SETTINGS)
    assert not match.accepted
    assert match.reason in {"few_inliers", "inlier_share", "residual_rms"}


def test_a_match_that_runs_out_of_iterations_says_so(room_field):
    settings = dataclasses.replace(SETTINGS, max_iterations=1)
    prior = TRUE_POSE + np.array([0.06, -0.05, 0.05])
    match = match_points(room_field, _points(), prior, WIDE, settings)
    assert match.termination == "capped"
    assert match.iterations == 1


def test_match_scan_is_match_points_on_the_scans_end_points(room_field):
    readings = np.minimum(_scan(), SENSOR.max_range)
    readings[::7] = np.nan
    prior = TRUE_POSE + np.array([0.02, 0.01, 0.01])
    via_scan = match_scan(room_field, SENSOR, readings, prior, WIDE, SETTINGS)
    points, _ = scan_endpoints(SENSOR, readings)
    via_points = match_points(room_field, points, prior, WIDE, SETTINGS)
    np.testing.assert_array_equal(via_scan.pose, via_points.pose)


@pytest.mark.parametrize(
    "change",
    [
        {"point_std": 0.0},
        {"max_distance": 0.0},
        {"max_iterations": 0},
        {"min_inlier_share": 1.5},
        {"gate_quantile": 1.0},
        {"pose_noise_floor": (0.0, -0.01, 0.0)},
        {"pose_noise_floor": (0.0, 0.0)},
        {"map_rejected": 1},
        {"map_rejected": "yes"},
        {"map_rejected": None},
        {"match_subdivision": 0},
        {"match_subdivision": -1},
        {"match_subdivision": 1.5},
        {"match_subdivision": 2.0},
        {"match_subdivision": True},
    ],
)
def test_bad_settings_are_refused(change):
    with pytest.raises(ValueError):
        ScanMatchSettings(**change)


@pytest.mark.parametrize("subdivision", [1, 2, 3, np.int64(2)])
def test_the_matching_resolution_divides_the_map_cell(subdivision):
    """The matching grid's cell is the map's divided by ``match_subdivision``, and the field
    reaches ``d_max`` plus that cell's diagonal: an inlier's four cell centres are never clamped."""
    settings = ScanMatchSettings(resolution=0.04, match_subdivision=subdivision)
    assert settings.matching_resolution == pytest.approx(0.04 / subdivision)
    assert settings.field_reach == pytest.approx(
        settings.max_distance + 0.04 / subdivision * math.sqrt(2.0)
    )


def test_the_default_front_end_maps_and_matches_on_one_2_5_cm_grid():
    """Test 14: the 2.5 cm matching grid tuned on 2026-12-17 (CHANGELOG.md) is the map itself:
    one grid, matched and mapped, with the point noise and inlier cap tuned for it."""
    settings = ScanMatchSettings()
    assert (
        settings.resolution,
        settings.match_subdivision,
        settings.point_std,
        settings.max_distance,
    ) == (0.025, 1, 0.021, 0.15), "the default front end should map on its 2.5 cm matching grid"
    assert settings.matching_resolution == pytest.approx(0.025)


def test_rejected_scans_are_mapped_by_default_and_a_numpy_bool_is_accepted():
    assert ScanMatchSettings().map_rejected is True
    assert not ScanMatchSettings(map_rejected=np.False_).map_rejected


# The front end ----------------------------------------------------------------------------------


def _slam(settings=SLAM_SETTINGS, start=TRUE_POSE, covariance=None, sensor=SENSOR):
    """A front end on the room's 7 m frame (:data:`SHAPE` cells of 5 cm from :data:`ORIGIN`), in
    cells of ``settings.resolution``."""
    covariance = np.diag([0.02, 0.02, 0.02]) ** 2 if covariance is None else covariance
    scale = round(SETTINGS.resolution / settings.resolution)
    shape = (SHAPE[0] * scale, SHAPE[1] * scale)
    return ScanMatchingSlam(sensor, ODOMETRY, start, covariance, shape, ORIGIN, settings)


def test_predict_is_the_shared_pose_predict_plus_the_noise_floor():
    settings = dataclasses.replace(SETTINGS, pose_noise_floor=(0.001, 0.002, 0.003))
    slam = _slam(settings)
    covariance = slam.covariance
    travel = np.array([0.031, 0.027])
    slam.predict(travel)
    prediction = predict_pose(TRUE_POSE, travel, ODOMETRY)
    expected = prediction.F @ covariance @ prediction.F.T + prediction.noise
    expected = 0.5 * (expected + expected.T) + np.diag([0.001, 0.002, 0.003]) ** 2
    np.testing.assert_array_equal(slam.pose, prediction.pose)
    np.testing.assert_allclose(slam.covariance, expected, rtol=1e-12, atol=1e-18)


def test_the_first_usable_scan_is_mapped_at_the_start():
    slam = _slam()
    result = slam.update(_scan())
    assert result.mapped and result.match is None
    expected = OccupancyGrid(SENSOR, SHAPE, SETTINGS.resolution, LIDAR_LOG_ODDS, ORIGIN)
    expected.update(TRUE_POSE, _scan())
    np.testing.assert_array_equal(slam.grid.log_odds, expected.log_odds)
    np.testing.assert_array_equal(slam.pose, TRUE_POSE)


@pytest.mark.parametrize(
    "readings",
    [
        np.full(360, np.nan),
        np.full(360, SENSOR.max_range),
        np.where(np.arange(360) % 2 == 0, np.nan, SENSOR.max_range),
    ],
)
@pytest.mark.parametrize("map_rejected", [False, True])
def test_a_scan_without_ranges_only_predicts(readings, map_rejected):
    slam = _slam(dataclasses.replace(SLAM_SETTINGS, map_rejected=map_rejected))
    slam.update(_scan())
    before = slam.grid.log_odds.copy()
    pose, covariance = slam.pose, slam.covariance
    result = slam.update(readings)
    assert not result.mapped and not result.used.any()
    np.testing.assert_array_equal(slam.grid.log_odds, before)
    np.testing.assert_array_equal(slam.pose, pose)
    np.testing.assert_array_equal(slam.covariance, covariance)


def test_a_moved_robot_is_matched_and_its_scan_mapped():
    slam = _slam()
    slam.update(_scan())
    travel = ODOMETRY.wheel_travel(0.3, 0.0, 0.1)
    moved = predict_pose(TRUE_POSE, travel, ODOMETRY).pose
    slam.predict(travel + np.array([0.004, -0.004]))  # the encoders slip a little
    readings = _scan(moved)
    readings[::5] = np.nan  # dropouts: beams that cannot be used
    result = slam.update(readings)
    _, beams = scan_endpoints(SENSOR, readings)
    expected = np.zeros(SENSOR.num_readings, dtype=bool)
    assert result.match is not None
    expected[beams[result.match.inliers]] = True
    np.testing.assert_array_equal(result.used, expected)
    assert not result.used[::5].any()
    assert result.mapped and result.match is not None and result.match.accepted
    error = pose_difference(slam.pose, moved)
    assert math.hypot(error[0], error[1]) < HALF_CELL and abs(error[2]) < 0.01
    assert result.used.sum() == np.count_nonzero(result.match.inliers)


def test_a_reanchor_moves_the_estimate_and_keeps_the_map():
    """The robot carried back to its start (the viewer's Reset): the estimate and its covariance
    are the ones given, the map is kept, and the next scan is matched against it, not mapped as a
    first scan."""
    slam = _slam()
    slam.update(_scan())
    slam.predict(ODOMETRY.wheel_travel(0.3, 0.0, 1.0))  # 0.3 m on in the estimate
    before = slam.grid.log_odds.copy()
    covariance = np.diag([0.01, 0.01, 0.01]) ** 2
    slam.reanchor(TRUE_POSE, covariance)
    np.testing.assert_array_equal(slam.pose, TRUE_POSE)
    np.testing.assert_array_equal(slam.covariance, covariance)
    np.testing.assert_array_equal(slam.grid.log_odds, before)
    result = slam.update(_scan())
    assert result.match is not None and result.match.accepted, "matched against the map kept"


@pytest.mark.parametrize(
    ("pose", "covariance"),
    [([1.0, math.nan, 0.0], np.eye(3) * 1e-4), (TRUE_POSE, -np.eye(3))],
    ids=["pose not finite", "covariance not positive-definite"],
)
def test_a_reanchor_refuses_a_bad_pose_or_covariance_and_keeps_its_own(pose, covariance):
    slam = _slam()
    with pytest.raises(ValueError, match="ScanMatchingSlam"):
        slam.reanchor(pose, covariance)
    np.testing.assert_array_equal(slam.pose, TRUE_POSE)


def _subdivided(subdivision, settings=SLAM_SETTINGS):
    return dataclasses.replace(settings, match_subdivision=subdivision)


def _fine_mapped_at(subdivision, *poses_and_scans):
    """The matching grid a front end at ``subdivision`` should hold after mapping each
    ``(pose, scan)`` in turn."""
    shape = (SHAPE[0] * subdivision, SHAPE[1] * subdivision)
    grid = OccupancyGrid(SENSOR, shape, SETTINGS.resolution / subdivision, LIDAR_LOG_ODDS, ORIGIN)
    for pose, readings in poses_and_scans:
        grid.update(pose, readings)
    return grid.log_odds


@pytest.mark.parametrize("subdivision", [2, 3])
def test_the_matching_grid_nests_in_the_map(subdivision):
    slam = _slam(_subdivided(subdivision))
    fine = slam.matching_grid
    assert fine is not slam.grid
    assert fine.shape == (SHAPE[0] * subdivision, SHAPE[1] * subdivision)
    assert fine.origin == slam.grid.origin
    assert fine.resolution == pytest.approx(SETTINGS.resolution / subdivision)
    assert fine.model == slam.grid.model and fine.sensor is slam.grid.sensor


def test_without_subdivision_the_matching_grid_is_the_map():
    """``match_subdivision`` 1 is the front end as before: one grid, matched and mapped."""
    slam = _slam()
    assert slam.matching_grid is slam.grid


@pytest.mark.parametrize("subdivision", [1, 2])
def test_each_match_reads_the_field_of_the_matching_grid_as_it_stands(subdivision):
    """The field is the matching grid's, at its resolution, rebuilt whenever its occupied cells
    changed since the last match."""
    settings = _subdivided(subdivision)
    slam = _slam(settings)
    slam.update(_scan())
    for step in range(3):
        slam.predict(ODOMETRY.wheel_travel(0.3, 0.5, 0.1))
        before = slam.matching_grid.occupied().copy()
        result = slam.update(_scan(slam.pose + np.array([0.002 * step, 0.0, 0.0])))
        assert result.mapped
        expected = distance_field(before, settings.matching_resolution, settings.field_reach)
        assert slam.field is not None
        np.testing.assert_array_equal(
            slam.field.values, expected, err_msg="the match should read the matching grid's field"
        )
        assert slam.field.resolution == pytest.approx(settings.matching_resolution)


@pytest.mark.parametrize("subdivision", [1, 2])
def test_the_field_is_patched_to_the_matching_grid_and_never_changes_one_read_before(
    subdivision, monkeypatch
):
    """Along a drive, the field each match reads is the whole field of the matching grid as it
    stood, bit for bit, though after the first it is patched rather than rebuilt; a field taken
    at an earlier update keeps its values."""
    settings = _subdivided(subdivision)
    slam = _slam(settings)
    rebuilt = []
    whole = fields.distance_field
    monkeypatch.setattr(fields, "distance_field", lambda *args: rebuilt.append(1) or whole(*args))
    truth = TRUE_POSE.copy()
    slam.update(_scan(truth))
    taken = []
    for step in range(12):
        travel = ODOMETRY.wheel_travel(0.25, 0.6 if step < 6 else -0.4, 0.1)
        truth = predict_pose(truth, travel, ODOMETRY).pose
        slam.predict(travel)
        before = slam.matching_grid.occupied().copy()
        result = slam.update(_scan(truth))
        assert result.mapped and slam.field is not None
        expected = distance_field(before, settings.matching_resolution, settings.field_reach)
        assert slam.field.values.tobytes() == expected.tobytes(), (
            f"update {step}: the match should read the matching grid's whole field, bit for bit"
        )
        assert not slam.field.values.flags.writeable
        for number, (field, values) in enumerate(taken):
            assert field.values.tobytes() == values, (
                f"update {step}: the field read at update {number} should keep its values"
            )
        taken.append((slam.field, slam.field.values.tobytes()))
    assert len({id(field) for field, _ in taken}) > 1, "the matching grid should have changed"
    assert len(rebuilt) < len({id(field) for field, _ in taken}), (
        "after the first field, a small change should patch it, not rebuild it whole"
    )


@pytest.mark.parametrize("subdivision", [2, 3])
def test_the_first_scan_is_mapped_on_both_grids_at_the_start(subdivision):
    slam = _slam(_subdivided(subdivision))
    slam.update(_scan())
    np.testing.assert_array_equal(
        slam.grid.log_odds,
        _mapped_at((TRUE_POSE, _scan())),
        err_msg="the map should be the one an undivided front end builds",
    )
    np.testing.assert_array_equal(
        slam.matching_grid.log_odds, _fine_mapped_at(subdivision, (TRUE_POSE, _scan()))
    )


def test_an_accepted_scan_is_mapped_on_both_grids_at_the_match():
    slam = _slam(_subdivided(2))
    slam.update(_scan())
    travel = ODOMETRY.wheel_travel(0.3, 0.0, 0.1)
    moved = predict_pose(TRUE_POSE, travel, ODOMETRY).pose
    slam.predict(travel + np.array([0.004, -0.004]))  # the encoders slip a little
    prediction = slam.pose
    readings = _scan(moved)
    result = slam.update(readings)
    assert result.match is not None and result.match.accepted
    assert not np.array_equal(slam.pose, prediction), "the match should move the pose"
    np.testing.assert_array_equal(
        slam.grid.log_odds, _mapped_at((TRUE_POSE, _scan()), (slam.pose, readings))
    )
    np.testing.assert_array_equal(
        slam.matching_grid.log_odds,
        _fine_mapped_at(2, (TRUE_POSE, _scan()), (slam.pose, readings)),
        err_msg="the matching grid should map the scan at the matched pose",
    )


@pytest.mark.parametrize("map_rejected", [False, True])
def test_a_rejected_scan_is_mapped_on_both_grids_only_with_the_switch(map_rejected):
    slam = _slam(
        _subdivided(2, dataclasses.replace(SLAM_SETTINGS, map_rejected=map_rejected)),
        covariance=TIGHT,
    )
    slam.update(_scan())
    slam.predict(np.zeros(2))
    pose = slam.pose
    readings = _scan(TRUE_POSE + GATE_OFFSET)
    result = slam.update(readings)
    assert result.match is not None and result.match.reason == "gate"
    assert _moved_more_than_a_cell(result.match, pose)
    mapped = ((TRUE_POSE, _scan()), (pose, readings)) if map_rejected else ((TRUE_POSE, _scan()),)
    np.testing.assert_array_equal(slam.grid.log_odds, _mapped_at(*mapped))
    np.testing.assert_array_equal(
        slam.matching_grid.log_odds,
        _fine_mapped_at(2, *mapped),
        err_msg="a rejected scan should reach the matching grid at the prediction, with the switch",
    )


def test_a_2_5cm_map_matched_on_itself_is_the_5cm_maps_matching_grid():
    """Test 15: SLAM on one 2.5 cm grid (k = 1) matches every scan exactly as SLAM on a 5 cm map
    matched at k = 2 does, and its map is that front end's matching grid, bit for bit."""
    coarse = _slam(_subdivided(2))
    fine = _slam(dataclasses.replace(SLAM_SETTINGS, resolution=0.025, match_subdivision=1))
    assert fine.grid.shape == (280, 280)
    truth = TRUE_POSE
    for step in range(6):
        travel = ODOMETRY.wheel_travel(0.3, 0.4, 0.1)
        truth = predict_pose(truth, travel, ODOMETRY).pose
        for slam in (coarse, fine):
            if step:
                slam.predict(travel + np.array([0.003, -0.002]))  # the encoders slip a little
            slam.update(_scan(truth))
        np.testing.assert_array_equal(fine.pose, coarse.pose, err_msg=f"pose at step {step}")
        np.testing.assert_array_equal(fine.covariance, coarse.covariance)
    assert fine.matching_grid is fine.grid
    np.testing.assert_array_equal(fine.grid.log_odds, coarse.matching_grid.log_odds)
    np.testing.assert_array_equal(fine.grid.observed, coarse.matching_grid.observed)


# A 2 m room seen from a grid whose cells start 12.5 mm before each wall: every wall lies a
# quarter of a map cell into its cell, so the map's occupied centres sit 12.5 mm on the +x and +y
# side of every wall, and a match on that map lands 12.5 mm off on both axes. Half that cell
# (k = 2) is centred on the walls themselves. No wall lies on a cell border at k = 1, 2 or 3,
# and 1440 noiseless beams hit every wall cell at either size.
QUARTER_ROOM = Arena(2.0, 2.0)
QUARTER_ORIGIN = (-1.0125, -1.0125)
QUARTER_SHAPE = (81, 81)
QUARTER_SENSOR = lidar(num_beams=1440, noise_std=0.0)
QUARTER_POSE = np.array([0.93, 1.07, 0.1])


def _quarter_slam(subdivision):
    return ScanMatchingSlam(
        QUARTER_SENSOR,
        ODOMETRY,
        QUARTER_POSE,
        0.05**2 * np.eye(3),
        QUARTER_SHAPE,
        QUARTER_ORIGIN,
        _subdivided(subdivision),
    )


@pytest.mark.parametrize(
    "subdivision, expected", [(1, (0.0125, 0.0125, 0.0)), (2, (0.0, 0.0, 0.0))]
)
@pytest.mark.parametrize("motion", [(0.3, 0.2), (-0.2, -0.3)])
def test_a_finer_matching_grid_moves_the_match_onto_walls_at_its_cell_centres(
    subdivision, expected, motion
):
    """The robot stands still while the encoders say it moved; the match from that prior lands
    where the matching grid puts the walls: 12.5 mm off per axis on 5 cm cells, on them at 2.5 cm.
    """
    readings = QUARTER_SENSOR.true_ranges(QUARTER_ROOM, QUARTER_POSE[None])[0]
    slam = _quarter_slam(subdivision)
    slam.update(readings)
    slam.predict(ODOMETRY.wheel_travel(*motion, 0.1))
    prior_error = pose_difference(slam.pose, QUARTER_POSE)
    assert math.hypot(prior_error[0], prior_error[1]) > 0.015, "the prior should be off the pose"
    result = slam.update(readings)
    assert result.match is not None and result.match.accepted
    np.testing.assert_allclose(
        pose_difference(slam.pose, QUARTER_POSE),
        expected,
        atol=0.001,
        err_msg="the match should land where the matching grid's cell centres put the walls",
    )


@pytest.mark.parametrize("motion", [(0.3, 0.2), (-0.2, -0.3)])
def test_the_default_front_end_matches_on_the_walls_not_the_map_cell_centres(motion):
    """The default settings map and match on 2.5 cm cells: the quarter room's walls, 12.5 mm into
    the 5 cm cells of the same frame, are centred in their 2.5 cm cells and pull the match onto
    themselves rather than onto 5 cm cell centres."""
    readings = QUARTER_SENSOR.true_ranges(QUARTER_ROOM, QUARTER_POSE[None])[0]
    shape = (2 * QUARTER_SHAPE[0], 2 * QUARTER_SHAPE[1])  # the quarter room's frame at 2.5 cm
    slam = ScanMatchingSlam(
        QUARTER_SENSOR, ODOMETRY, QUARTER_POSE, 0.05**2 * np.eye(3), shape, QUARTER_ORIGIN
    )
    slam.update(readings)
    slam.predict(ODOMETRY.wheel_travel(*motion, 0.1))
    result = slam.update(readings)
    assert result.match is not None and result.match.accepted
    np.testing.assert_allclose(
        pose_difference(slam.pose, QUARTER_POSE),
        (0.0, 0.0, 0.0),
        atol=0.001,
        err_msg="with the default settings the match should land on the walls themselves",
    )


@pytest.mark.parametrize("subdivision", [2, 3])
def test_the_first_scan_marks_the_same_surfaces_on_both_grids(subdivision):
    """With no end point on a cell border, a map cell is occupied after the first scan exactly
    when one of its k x k matching cells is: the two grids share one frame."""
    readings = QUARTER_SENSOR.true_ranges(QUARTER_ROOM, QUARTER_POSE[None])[0]
    slam = _quarter_slam(subdivision)
    slam.update(readings)
    rows, cols = QUARTER_SHAPE
    fine = slam.matching_grid.occupied()
    blocks = fine.reshape(rows, subdivision, cols, subdivision).any(axis=(1, 3))
    assert slam.grid.occupied().any()
    np.testing.assert_array_equal(
        slam.grid.occupied(),
        blocks,
        err_msg="each occupied map cell should hold an occupied matching cell, and only those",
    )


def _first_scan_occupied():
    grid = OccupancyGrid(SENSOR, SHAPE, SETTINGS.resolution, LIDAR_LOG_ODDS, ORIGIN)
    grid.update(TRUE_POSE, _scan())
    return grid.occupied()


# A scan read 6 cm from the prediction, under a 2 mm prior: the match moves more than a cell
# towards the scan and fails the gate.
GATE_OFFSET = np.array([0.06, 0.0, 0.0])
TIGHT = np.diag([0.002, 0.002, 0.002]) ** 2


def _mapped_at(*poses_and_scans):
    """The grid a front end should hold after mapping each ``(pose, scan)`` in turn."""
    grid = OccupancyGrid(SENSOR, SHAPE, SETTINGS.resolution, LIDAR_LOG_ODDS, ORIGIN)
    for pose, readings in poses_and_scans:
        grid.update(pose, readings)
    return grid.log_odds


def _moved_more_than_a_cell(match, prediction):
    error = pose_difference(match.pose, prediction)
    return math.hypot(error[0], error[1]) > SETTINGS.resolution


def test_a_rejected_match_leaves_the_map_and_keeps_the_prediction():
    """3a's front end (``map_rejected=False``): a rejected scan is not mapped."""
    slam = _slam(dataclasses.replace(SLAM_SETTINGS, map_rejected=False), covariance=TIGHT)
    slam.update(_scan())
    before = slam.grid.log_odds.copy()
    slam.predict(np.zeros(2))
    pose, covariance = slam.pose, slam.covariance
    result = slam.update(_scan(TRUE_POSE + GATE_OFFSET))
    assert result.match is not None and not result.match.accepted
    assert not result.mapped
    np.testing.assert_array_equal(slam.grid.log_odds, before)
    np.testing.assert_array_equal(slam.pose, pose)
    np.testing.assert_array_equal(slam.covariance, covariance)


def test_a_rejected_match_maps_the_scan_at_the_prediction():
    slam = _slam(covariance=TIGHT)
    slam.update(_scan())
    slam.predict(np.zeros(2))
    pose, covariance = slam.pose, slam.covariance
    readings = _scan(TRUE_POSE + GATE_OFFSET)
    result = slam.update(readings)
    assert result.match is not None and result.match.reason == "gate"
    assert _moved_more_than_a_cell(result.match, pose), (
        "the rejected match should land more than a cell from the prediction, so the test can "
        "tell mapping at the prediction from mapping at the match"
    )
    assert result.mapped and not result.used.any(), "a rejected scan is mapped, no beam used"
    np.testing.assert_array_equal(
        slam.grid.log_odds,
        _mapped_at((TRUE_POSE, _scan()), (pose, readings)),
        err_msg="the rejected scan should be mapped at the predicted pose",
    )
    np.testing.assert_array_equal(slam.pose, pose)
    np.testing.assert_array_equal(slam.covariance, covariance)


def _after_a_heading_miss(miss, heading_std=0.02):
    """The default front end, one scan mapped, then a turn of ``miss`` the odometry did not see.

    Returns the front end, its update on the next scan and the robot's true pose."""
    slam = _slam(ScanMatchSettings(), covariance=np.diag([0.02, 0.02, heading_std]) ** 2)
    slam.update(_scan())
    slam.predict(np.zeros(2))
    turned = TRUE_POSE + np.array([0.0, 0.0, miss])
    return slam, slam.update(_scan(turned)), turned


@pytest.mark.parametrize("miss", [0.1, -0.1])
def test_the_default_gate_accepts_a_right_match_after_an_unusual_odometry_step(miss):
    """Odometry misses a turn by 5 of its standard deviations, so the right match lies 23 to 27
    from the prior: past chi-square's 0.999 point (16.5), the old default, which rejected such a
    match in about one 1,200-step run in six and mapped the scan at the wrong heading (6 of 500
    lost). The check against 0.999 names the old default on purpose: the test is only meaningful
    while the match lies past it."""
    slam, result, turned = _after_a_heading_miss(miss)
    assert result.match is not None
    assert result.match.gate_distance > chi2_quantile(0.999, 3), (
        "the match should lie past the old gate, or the test shows nothing"
    )
    assert result.match.accepted, f"a right match was rejected ({result.match.reason})"
    assert abs(pose_difference(slam.pose, turned)[2]) < 0.01, "the heading should be corrected"


def test_the_default_gate_still_rejects_a_move_odometry_cannot_explain():
    """A miss of 8 standard deviations (about 61 in the gate's metric) fits the map, and only the
    gate refuses it; it lies past the default's point (32.8) and well short of a gate so wide it
    is nearly off."""
    slam, result, _ = _after_a_heading_miss(0.16)
    assert result.match is not None
    assert (
        chi2_quantile(ScanMatchSettings().gate_quantile, 3)
        < result.match.gate_distance
        < chi2_quantile(1.0 - 1e-12, 3)
    ), "the miss should lie between the default gate and a nearly open one"
    assert result.match.reason == "gate", "the default gate should refuse this move"
    np.testing.assert_allclose(slam.pose, TRUE_POSE, atol=1e-12)


def test_mapping_rejected_scans_ends_a_lockout():
    """A first map of 12 beams explains no full scan, so every match fails the inlier share.
    3a never grows that map; with ``map_rejected`` the rejected scan fills it and the next
    match is accepted."""
    sparse = np.full(SENSOR.num_readings, np.nan)
    sparse[::30] = _scan()[::30]
    results = {}
    for map_rejected in (False, True):
        slam = _slam(dataclasses.replace(SLAM_SETTINGS, map_rejected=map_rejected))
        slam.update(sparse)
        updates = []
        for _ in range(3):
            slam.predict(np.zeros(2))
            updates.append(slam.update(_scan()))
        results[map_rejected] = updates
    assert [u.match.reason for u in results[False]] == ["inlier_share"] * 3, (
        "3a's front end should stay locked out on the sparse first map"
    )
    assert results[True][0].match.reason == "inlier_share"
    assert all(u.match.accepted for u in results[True][1:]), (
        "after the rejected scan is mapped, the next matches should be accepted"
    )


def _bounded(settings):
    return ScanMatchingSlam(
        SENSOR,
        ODOMETRY,
        TRUE_POSE,
        0.05**2 * np.eye(3),
        SHAPE,
        ORIGIN,
        settings,
        bounds=(0.0, 0.0, 2.401, 5.0),
    )


@pytest.mark.parametrize("map_rejected", [False, True])
def test_a_match_off_the_bounds_is_rejected(map_rejected):
    """The match moves 8 cm, past x = 2.401: rejected, the prediction kept, and the scan mapped
    at the prediction only with ``map_rejected``."""
    slam = _bounded(dataclasses.replace(SLAM_SETTINGS, map_rejected=map_rejected))
    slam.update(_scan())
    before = slam.grid.log_odds.copy()
    readings = _scan(TRUE_POSE + np.array([0.08, 0.0, 0.0]))
    result = slam.update(readings)
    assert result.match is not None and result.match.reason == "off_bounds"
    assert _moved_more_than_a_cell(result.match, TRUE_POSE)
    assert slam.pose[0] == TRUE_POSE[0]
    assert result.mapped == map_rejected
    expected = _mapped_at((TRUE_POSE, _scan()), (TRUE_POSE, readings)) if map_rejected else before
    np.testing.assert_array_equal(
        slam.grid.log_odds,
        expected,
        err_msg="an off-bounds scan should be mapped at the prediction only with map_rejected",
    )


def test_the_front_end_is_deterministic():
    runs = []
    for _ in range(2):
        slam = _slam()
        slam.update(_scan())
        for k in range(4):
            slam.predict(ODOMETRY.wheel_travel(0.3, 0.4, 0.1))
            slam.update(_scan(slam.pose + np.array([0.003, -0.002, 0.004 * k])))
        runs.append((slam.pose, slam.covariance, slam.grid.log_odds.copy()))
    for a, b in zip(runs[0], runs[1], strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_front_end_refuses_a_sensor_with_cones():
    with pytest.raises(ValueError, match="one ray per"):
        _slam(sensor=hc_sr04())


def test_the_front_end_refuses_a_scan_of_the_wrong_length():
    with pytest.raises(ValueError, match="readings"):
        _slam().update(np.ones(10))
