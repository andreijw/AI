"""``MclLocalizer`` with its default measurement, as recorded before the measurement seam.

The particle filter reads a scan through its map's ``beam_residuals`` since the frozen-map item
(2026-12-01); before it, the filter cast ``expected_beam_ranges`` and called
``measurement_log_likelihood`` itself. The seam must not change a ray-cast filter's numbers. This
file compares against arrays recorded on develop ``c02d704``, before the seam existed: a lidar run
tracking from the noisy start, a lidar run localizing globally and kidnapped half-way (so particles
are injected and resampled), and an HC-SR04 run (cones: five rays per reading). Each case pins
the per-step estimates, covariances and beams used, what each update did (effective sample size,
resampled, injected) and the final particles and weights.

Names and every dtype must match exactly; numbers agree to a relative 1e-12, as in
tests/test_scan_slam_golden.py: the file was recorded on one machine (aarch64, OpenBLAS) and other
BLAS builds may differ in the last bits. On the recording machine, MCL_GOLDEN_EXACT=1 demands
every array bit for bit; the pull request records that run.

A deliberate change to the filter regenerates the file: run this module with
RECORD_MCL_GOLDEN=1, check why every changed array changed, then run it again without the
variable (a recording run fails on purpose, so it can never pass by accepting any output).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from rl_navigation.estimation import MclLocalizer
from rl_navigation.estimation.evaluation import FactoryContext, mcl, run_trial
from rl_navigation.sim import hc_sr04, lidar

GOLDEN = Path(__file__).parent / "data" / "mcl_default_measurement.npz"
RECORD = os.environ.get("RECORD_MCL_GOLDEN") == "1"
EXACT = os.environ.get("MCL_GOLDEN_EXACT") == "1"
RTOL, ATOL = 1e-12, 1e-14

# name: (seed, sensor, steps, global start, kidnap step). Seeds from EST-2's judged 101 to 150.
CASES = {
    "lidar_tracking": (101, lidar, 60, False, None),
    "lidar_global_kidnap": (104, lidar, 70, True, 30),
    "hc_sr04_tracking": (103, hc_sr04, 60, False, None),
}


class _RecordingFactory:
    """Builds :func:`mcl`'s filter and records what each update reports."""

    def __init__(self, global_start: bool) -> None:
        self.make = mcl(global_start=global_start)
        self.localizer: MclLocalizer | None = None
        self.updates: list = []

    def __call__(self, context: FactoryContext):
        localizer = self.make(context)
        assert isinstance(localizer, MclLocalizer)
        self.localizer = localizer
        update = localizer.update

        def recorded(readings):
            result = update(readings)
            self.updates.append(result)
            return result

        localizer.update = recorded  # type: ignore[method-assign]
        return localizer


def outputs(name: str) -> dict[str, np.ndarray]:
    """Case ``name``'s arrays: one short ``run_trial`` with the default MCL."""
    seed, sensor, steps, global_start, kidnap_at = CASES[name]
    factory = _RecordingFactory(global_start)
    trial = run_trial(seed, sensor(), steps=steps, make_localizer=factory, kidnap_at=kidnap_at)
    assert factory.localizer is not None
    return {
        "estimates": trial.estimates,
        "covariances": trial.covariances,
        "beams_used": trial.beams_used,
        "effective_size": np.array([u.effective_size for u in factory.updates]),
        "resampled": np.array([u.resampled for u in factory.updates], dtype=bool),
        "injected": np.array([u.injected for u in factory.updates], dtype=np.int64),
        "particles": factory.localizer.particles,
        "weights": factory.localizer.weights,
    }


def assert_matches_recording(name: str, actual: dict[str, np.ndarray]) -> None:
    """Every array of case ``name`` equals the recorded one: names, dtypes and flags exactly,
    numbers to ``RTOL`` and ``ATOL``, or bit for bit under MCL_GOLDEN_EXACT=1."""
    prefix = name + "/"
    with np.load(GOLDEN) as golden:
        expected = {k[len(prefix) :]: golden[k] for k in golden.files if k.startswith(prefix)}
    assert sorted(actual) == sorted(expected), f"{name} records other arrays than the file"
    for key, value in actual.items():
        assert value.dtype == expected[key].dtype, f"{prefix}{key} changed dtype"
        if EXACT or value.dtype.kind not in "fc":
            np.testing.assert_array_equal(
                value, expected[key], err_msg=f"{prefix}{key} differs from c02d704's recording"
            )
        else:
            np.testing.assert_allclose(
                value,
                expected[key],
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"{prefix}{key} differs from c02d704's recording",
            )


@pytest.mark.parametrize("name", list(CASES))
def test_the_default_measurement_reproduces_the_recorded_filter(name):
    actual = outputs(name)
    if RECORD:
        recorded = dict(np.load(GOLDEN)) if GOLDEN.exists() else {}
        recorded.update({f"{name}/{k}": v for k, v in actual.items()})
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(GOLDEN, **recorded)
        pytest.fail(f"Recorded {name}/; rerun without RECORD_MCL_GOLDEN.")
    assert_matches_recording(name, actual)


def test_the_kidnap_case_exercises_injection_and_resampling():
    """The recording pins a run where the recovery path runs: particles injected and resampled,
    so a change to injection or resampling cannot pass unseen."""
    with np.load(GOLDEN) as golden:
        injected = golden["lidar_global_kidnap/injected"]
        resampled = golden["lidar_global_kidnap/resampled"]
    assert injected.sum() > 0, "the global, kidnapped run should inject particles"
    assert resampled.sum() > 5, "the global, kidnapped run should resample on several scans"
