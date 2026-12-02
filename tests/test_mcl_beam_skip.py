"""MCL's beam skip (ROS AMCL's ``do_beamskip``): a beam that too small a share of the settled
particles explains is left out of every particle's likelihood and of ``w_avg``, so an unmapped
surface neither biases the weights nor triggers injection; when nearly every beam is skipped the
filter is probably lost, and every beam counts again. Off by default (``skip_distance=None``), so
the default filter is unchanged (tests/test_mcl_golden.py)."""

import numpy as np
import pytest

import rl_navigation.estimation as estimation
from rl_navigation.estimation import MclLocalizer, MclSettings
from rl_navigation.sim import WheelOdometry

STILL_ODOMETRY = WheelOdometry(wheel_base=0.2, noise_per_metre=0.0)
SKIP = {"skip_distance": 0.2, "skip_share": 0.3, "skip_error_share": 0.9}


class _SwitchMap:
    """A 10 x 10 m square seen through two beams, each residual ``offset + slope (x - 2)`` of a
    particle at ``x``: ``beam0`` and ``beam1`` hold ``(offset, slope)``. An offset of 3 m is a
    surface the map does not have."""

    min_range, max_range, noise_std, num_readings = 0.02, 4.0, 0.01, 2
    bounds = (0.0, 0.0, 10.0, 10.0)

    def __init__(self):
        self.beam0, self.beam1 = (0.0, 0.0), (0.0, 1.0)

    def free(self, points, margin):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.all((points > margin) & (points < 10.0 - margin), axis=1)

    passable = free

    def beam_residuals(self, poses, readings, beams):
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        columns = [
            offset + slope * (poses[:, 0] - 2.0) for offset, slope in (self.beam0, self.beam1)
        ]
        return np.column_stack(columns)[:, np.asarray(beams)]


def _mcl(range_map, **settings):
    return MclLocalizer(
        range_map,
        STILL_ODOMETRY,
        [2.0, 5.0, 0.0],
        np.diag([1e-4, 1e-4, 1e-4]),
        rng=np.random.default_rng(0),
        settings=MclSettings(**{"num_particles": 300, **settings}),
    )


SCAN = np.array([1.0, 1.0])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("skip_distance", 0.0),
        ("skip_distance", -0.1),
        ("skip_share", -0.1),
        ("skip_share", 1.0),
        ("skip_error_share", 1.0),
        ("skip_error_share", -0.1),
    ],
)
def test_skip_settings_out_of_range_are_refused(name, value):
    with pytest.raises(ValueError, match=name):
        MclSettings(**{**SKIP, name: value})


def test_skip_is_off_by_default():
    assert MclSettings().skip_distance is None


@pytest.mark.parametrize(
    ("residuals", "kept", "why"),
    [
        (
            np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.5], [0.0, 0.5], [0.0, 0.5]] * 2),
            [True, False],
            "beam 1 explained by exactly the threshold share (0.4 of 1, threshold 0.4) is skipped, "
            "as AMCL keeps a beam only above it",
        ),
        (
            np.array([[0.0] + [1.0] * 9] * 3),
            [True] * 10,
            "nine of ten skipped is the error share exactly (0.9 x 10): AMCL keeps all",
        ),
    ],
)
def test_the_skip_boundaries_are_amcls(residuals, kept, why):
    weights = np.full(len(residuals), 1.0 / len(residuals))
    result = estimation.explained_beams(residuals, weights, 0.2, 0.4, 0.9)
    np.testing.assert_array_equal(result, kept, err_msg=why)


def test_explained_beams_by_hand():
    """Weights 0.5, 0.3, 0.2. Beam 0 is within 0.2 m for all (share 1); beam 1 for the last two
    (0.5, kept at 0.3); beam 2 for the last one alone (0.2, skipped); |r| counts, not r."""
    residuals = np.array([[0.0, 0.5, 0.9], [0.1, -0.1, 0.4], [-0.15, 0.0, 0.05]])
    kept = estimation.explained_beams(residuals, np.array([0.5, 0.3, 0.2]), 0.2, 0.3, 0.9)
    np.testing.assert_array_equal(kept, [True, True, False])


@pytest.mark.parametrize(
    ("residuals", "why"),
    [
        (np.full((3, 4), 1.0), "no beam is explained"),
        (np.array([[0.0] + [1.0] * 10] * 3), "one beam in eleven (9 %) is under the 10 % floor"),
    ],
)
def test_nearly_every_beam_skipped_keeps_them_all(residuals, why):
    kept = estimation.explained_beams(residuals, np.full(3, 1 / 3), 0.2, 0.3, 0.9)
    assert kept.all(), f"All beams should count when {why}: the filter is probably lost."


def test_an_unexplained_beam_leaves_the_weights_and_is_not_used():
    """Beam 1 reads 0.4 m + (x - 2) off, x spread 0.2 m about 2: about 16 % of the particles
    explain it (|r| < 0.2), under the 0.3 share, yet it is within the likelihood's reach. With
    skip on, the weights are beam 0's alone and the update marks beam 0 only; with skip off,
    beam 1 still counts and the weights differ."""
    weights, used = {}, {}
    for name, settings in (("skip", SKIP), ("no skip", {})):
        range_map = _SwitchMap()
        range_map.beam0, range_map.beam1 = (0.0, 1.0), (0.4, 1.0)
        mcl = MclLocalizer(
            range_map,
            STILL_ODOMETRY,
            [2.0, 5.0, 0.0],
            np.diag([0.04, 0.04, 1e-4]),
            rng=np.random.default_rng(0),
            settings=MclSettings(num_particles=300, resample_threshold=1e-9, **settings),
        )
        particles = mcl.particles
        used[name] = mcl.update(SCAN).used
        weights[name] = mcl.weights
    np.testing.assert_array_equal(used["skip"], [True, False])
    np.testing.assert_array_equal(used["no skip"], [True, True])
    beam0 = estimation.beam_log_likelihoods(
        particles[:, :1] - 2.0, _SwitchMap(), MclSettings().model_std, MclSettings().z_rand
    ).sum(axis=-1)
    beam0_alone = np.exp(beam0 - beam0.max())
    np.testing.assert_allclose(weights["skip"], beam0_alone / beam0_alone.sum(), rtol=1e-9)
    assert not np.allclose(weights["no skip"], weights["skip"], rtol=1e-6), (
        "Without skip the unexplained beam should change the weights."
    )


def test_an_unmapped_surface_does_not_trigger_injection():
    """Thirty scans the map explains, then thirty with beam 1 on a surface it lacks: without skip
    the likelihood falls, w_fast drops under w_slow and particles are injected; with skip the
    beam is left out of w_avg too, and none are."""
    injected = {}
    for name, settings in (("skip", SKIP), ("no skip", {})):
        range_map = _SwitchMap()
        mcl = _mcl(range_map, **settings)
        for _ in range(30):
            mcl.update(SCAN)
        range_map.beam1 = (3.0, 0.0)
        injected[name] = sum(mcl.update(SCAN).injected for _ in range(30))
    assert injected["no skip"] > 0, "The test needs a run that injects without skip."
    assert injected["skip"] == 0, f"Skip should stop the false injection, got {injected}."


def test_injected_particles_do_not_vote():
    """A scan that explains nothing injects about 90 % of the particles (alpha_fast 0.9) over the
    square. On the next scan beam 1 is explained by the settled particles, all near x = 2, and by
    few injected ones: weighted over settled particles its share is 1 and it is kept; counted
    over all particles it would be about 0.15, under 0.3, and skipped."""
    range_map = _SwitchMap()
    mcl = _mcl(range_map, alpha_fast=0.9, **SKIP)
    for _ in range(5):
        mcl.update(SCAN)
    range_map.beam0, range_map.beam1 = (3.0, 0.0), (3.0, 0.0)
    injected = mcl.update(SCAN).injected
    assert injected > 0.7 * 300, f"The test needs most particles injected, got {injected}."
    range_map.beam0, range_map.beam1 = (0.0, 0.0), (0.0, 1.0)
    np.testing.assert_array_equal(
        mcl.update(SCAN).used,
        [True, True],
        err_msg="Beam 1 is explained by every settled particle; injected ones must not vote.",
    )
