"""MCL's seams to its map: it reads a scan only through the map's per-beam residuals
(``beam_residuals``), moves its particles through ``passable``, and draws them (the start and
injection) only where the map calls a pose ``free``.

The residual seam lets a map that casts no ray (the frozen grid's likelihood field) weigh particles
the same way as ``SensorMap``; ``passable`` lets a map be lenient about motion while ``free`` stays
strict for the EKF and for drawing particles. The default ray-cast filter's numbers are pinned by
tests/test_mcl_golden.py."""

import math

import numpy as np
import pytest

import rl_navigation.estimation as estimation
from rl_navigation.estimation import MclLocalizer, MclSettings, SensorMap
from rl_navigation.sim import Arena, WheelOdometry, lidar

STILL_ODOMETRY = WheelOdometry(wheel_base=0.2, noise_per_metre=0.0)
TIGHT = np.diag([1e-8, 1e-8, 1e-8])


class _ResidualMap:
    """A 10 x 10 m square seen through one beam whose residual is ``reading + x - 3``: a reading of
    1 m is explained exactly by a particle at x = 2. It has no ``expected_ranges`` or
    ``expected_beam_ranges``, so a filter that casts rays fails on it. Poses are ``free`` (a global
    start, injection) left of ``free_below`` and ``passable`` (motion, jitter) left of
    ``passable_below``, each at least ``margin`` inside."""

    min_range, max_range, noise_std, num_readings = 0.02, 4.0, 0.01, 1
    bounds = (0.0, 0.0, 10.0, 10.0)

    def __init__(self, free_below=10.0, passable_below=10.0):
        self.free_below, self.passable_below = free_below, passable_below

    @staticmethod
    def _left_of(points, margin, edge):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        inside = np.all((points > margin) & (points < 10.0 - margin), axis=1)
        return inside & (points[:, 0] + margin < edge)

    def free(self, points, margin):
        return self._left_of(points, margin, self.free_below)

    def passable(self, points, margin):
        return self._left_of(points, margin, self.passable_below)

    def beam_residuals(self, poses, readings, beams):
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        readings = np.asarray(readings, dtype=np.float64)
        return readings[None, :] + poses[:, :1] - 3.0


def _mcl(range_map, pose, covariance=TIGHT, seed=0, **settings):
    return MclLocalizer(
        range_map,
        STILL_ODOMETRY,
        pose,
        covariance,
        rng=np.random.default_rng(seed),
        settings=MclSettings(**{"num_particles": 300, **settings}),
    )


def test_sensor_map_residuals_are_the_reading_minus_the_capped_expected_range():
    """In a 20 m square from its centre every wall is 10 m away, past the lidar's 4 m: the
    expected range counts as 4 m, so a reading of 3 m is 1 m short. Facing a wall 2 m away (a box
    edge at x = 12), a reading of 1.9 m is 0.1 m short."""
    arena = Arena(20.0, 20.0, boxes=[[12.0, 9.0, 13.0, 11.0]])
    sensor = lidar(num_beams=4)  # 0, 90, 180 and 270 degrees
    range_map = SensorMap(arena, sensor)
    residuals = range_map.beam_residuals(
        np.array([[10.0, 10.0, 0.0]]), np.array([1.9, 3.0]), np.array([0, 1])
    )
    np.testing.assert_allclose(residuals, [[-0.1, -1.0]], rtol=0, atol=1e-12)
    expected = range_map.expected_beam_ranges(np.array([[10.0, 10.0, 0.0]]), np.array([0, 1]))
    np.testing.assert_array_equal(
        residuals,
        np.array([1.9, 3.0]) - np.minimum(expected, sensor.max_range),
        err_msg="SensorMap's residual should be the reading minus the expected range capped at "
        "max_range, computed exactly as the beam likelihood always has",
    )


def test_beam_log_likelihoods_by_hand():
    """sigma = hypot(0.01, 0.15); per beam log(0.9 N(r; 0, sigma^2) + 0.1 / (4 - 0.02))."""
    sigma = math.hypot(0.01, 0.15)
    peak, floor = 0.9 / (math.sqrt(2.0 * math.pi) * sigma), 0.1 / 3.98
    per_beam = estimation.beam_log_likelihoods(
        np.array([[0.0, 0.1], [-0.05, 2.0]]), _ResidualMap(), 0.15, 0.1
    )
    expected = [
        [math.log(peak + floor), math.log(peak * math.exp(-0.5 * (0.1 / sigma) ** 2) + floor)],
        [
            math.log(peak * math.exp(-0.5 * (0.05 / sigma) ** 2) + floor),
            math.log(peak * math.exp(-0.5 * (2.0 / sigma) ** 2) + floor),
        ],
    ]
    np.testing.assert_allclose(per_beam, expected, rtol=1e-12)


def test_the_old_likelihood_is_the_beam_likelihoods_of_the_capped_residuals_summed():
    """``measurement_log_likelihood`` stays, a wrapper over the seam: bit for bit the sum of
    :func:`beam_log_likelihoods` of ``z - min(z_hat, max_range)``."""
    range_map = _ResidualMap()
    readings = np.array([1.0, 3.95, 2.5])
    expected = np.array([[1.2, np.inf, 2.4], [0.9, 3.0, 7.0]])
    residuals = readings - np.minimum(expected, range_map.max_range)
    np.testing.assert_array_equal(
        estimation.measurement_log_likelihood(readings, expected, range_map, 0.15, 0.1),
        estimation.beam_log_likelihoods(residuals, range_map, 0.15, 0.1).sum(axis=-1),
    )


def test_the_filter_weighs_particles_by_the_maps_residuals_alone():
    """From equal weights, one scan gives each particle the weight of its residual's likelihood,
    normalised: the map casts no ray, so a filter that asked for one would fail."""
    range_map = _ResidualMap()
    mcl = _mcl(range_map, [2.0, 5.0, 0.0], np.diag([0.25, 0.25, 0.01]), resample_threshold=1e-9)
    particles = mcl.particles
    update = mcl.update(np.array([1.0]))
    assert not update.resampled, "The test needs the weights before any resampling."
    log_likelihood = estimation.beam_log_likelihoods(
        particles[:, :1] - 2.0, range_map, MclSettings().model_std, MclSettings().z_rand
    ).sum(axis=-1)
    expected = np.exp(log_likelihood - log_likelihood.max())
    np.testing.assert_allclose(mcl.weights, expected / expected.sum(), rtol=1e-9)
    np.testing.assert_array_equal(update.used, [True])


@pytest.mark.parametrize(
    ("free_below", "passable_below", "moves"),
    [(10.0, 5.0, False), (5.0, 10.0, True)],
    ids=["free-but-not-passable-blocks", "passable-but-not-free-moves"],
)
def test_motion_asks_passable_not_free(free_below, passable_below, moves):
    """A particle at x = 4.8 driven 0.4 m along x ends at 5.2: it moves there when the map calls
    that passable, whatever ``free`` says, and stays at 4.8 when it does not."""
    mcl = _mcl(_ResidualMap(free_below, passable_below), [4.8, 5.0, 0.0])
    mcl.predict([0.4, 0.4])
    expected_x = 5.2 if moves else 4.8
    np.testing.assert_allclose(
        mcl.particles[:, 0],
        expected_x,
        atol=1e-3,
        err_msg=(
            f"With free left of {free_below} and passable left of {passable_below}, the particles "
            f"should end at x = {expected_x}"
        ),
    )


@pytest.mark.parametrize("passable_below", [0.0, 10.0], ids=["nothing-passable", "all-passable"])
def test_the_jitter_after_resampling_asks_passable(passable_below):
    """Resampling copies parents and jitters them; a jittered particle the map does not call
    passable falls back to its parent. With nothing passable every particle is a parent exactly;
    with everything passable (``free`` the same either way) none is. The start is drawn with
    everything passable, since a start around a given pose asks it too."""
    range_map = _ResidualMap(free_below=10.0, passable_below=10.0)
    mcl = _mcl(range_map, [2.0, 5.0, 0.0], np.diag([0.01, 0.01, 0.01]), resample_threshold=1.0)
    range_map.passable_below = passable_below
    before = mcl.particles
    assert mcl.update(np.array([1.0])).resampled, "The test needs a resampling."
    is_parent = (mcl.particles[:, None, :] == before[None, :, :]).all(axis=2).any(axis=1)
    if passable_below == 0.0:
        assert is_parent.all(), "Jitter into a pose that is not passable should be undone."
    else:
        assert not is_parent.any(), "Jitter into passable poses should be kept."


def test_a_start_around_a_given_pose_asks_passable_not_free():
    """A Gaussian start at x = 4.8 with a 0.3 m spread: only x < 4 is free, everything passable.
    The caller vouches for the pose, so the particles spread past x = 4 instead of being refused
    or bunched on the free side."""
    mcl = _mcl(
        _ResidualMap(free_below=4.0, passable_below=10.0),
        [4.8, 5.0, 0.0],
        np.diag([0.09, 0.09, 0.01]),
    )
    assert (mcl.particles[:, 0] > 4.0).mean() > 0.9, "the start should ignore strict free space"


def test_a_global_start_draws_only_where_free():
    """A global start draws over the bounds and keeps poses the map calls free: everything is
    passable here, but only x < 5 is free, so every particle lies there. Injection draws through
    the same ``sample_free_poses``; the golden's kidnap run pins it."""
    mcl = MclLocalizer(
        _ResidualMap(free_below=5.0, passable_below=10.0),
        STILL_ODOMETRY,
        rng=np.random.default_rng(0),
        settings=MclSettings(num_particles=300),
    )
    assert (mcl.particles[:, 0] + MclSettings().robot_radius < 5.0).all(), (
        "Particles should be drawn only where the map calls a pose free, not merely passable."
    )


def test_sensor_map_passable_is_free():
    """The true arena has one notion of free space: ``passable`` is ``free``."""
    arena = Arena(5.0, 5.0, circle_centers=[[3.5, 3.5]], circle_radii=[0.4])
    range_map = SensorMap(arena, lidar())
    points = np.random.default_rng(0).uniform(-0.5, 5.5, (500, 2))
    for margin in (0.0, 0.1):
        np.testing.assert_array_equal(
            range_map.passable(points, margin), range_map.free(points, margin)
        )
