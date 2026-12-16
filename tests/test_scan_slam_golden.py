"""The scan-matching front end with ``map_rejected=False``, as recorded from 3a before the switch.

``ScanMatchSettings.map_rejected`` (default True) maps a rejected scan at the prediction; False must
stay the front end ``SLAM-4`` judged on seeds 251 to 300. This file compares against arrays recorded
on develop ``8fe05e8``, before the switch existed: a 64-beam run that locks out from its first match
(seed 26: every match rejected, the map never grows) and one that tracks (seed 1). Each case pins
the per-step estimates and covariances, which steps had an accepted match (-1: no match), which
steps were mapped, and the final log-odds grid.

Names and every dtype must match exactly; numbers agree to a relative 1e-12, as in
tests/test_ddpg_td3_golden.py: the file was recorded on one machine (aarch64, OpenBLAS) and other
BLAS builds may differ in the last bits. On the recording machine, SCAN_SLAM_GOLDEN_EXACT=1 demands
every array bit for bit; the pull request records that run.

A deliberate change to the off switch regenerates the file: run this module with
RECORD_SCAN_SLAM_GOLDEN=1, check why every changed array changed, then run it again without the
variable (a recording run fails on purpose, so it can never pass by accepting any output).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from rl_navigation.sim import lidar
from rl_navigation.slam.scan_evaluation import scan_slam_trial
from rl_navigation.slam.scan_matching import ScanMatchSettings
from tests.helpers import SCAN_MATCH_3A

GOLDEN = Path(__file__).parent / "data" / "scan_slam_3a.npz"
RECORD = os.environ.get("RECORD_SCAN_SLAM_GOLDEN") == "1"
EXACT = os.environ.get("SCAN_SLAM_GOLDEN_EXACT") == "1"
RTOL, ATOL = 1e-12, 1e-14

# name: (seed, steps). Seed 26 rejects every match from the first; seed 1 accepts them.
CASES = {"lockout": (26, 150), "tracking": (1, 150)}


def outputs(name: str, settings: ScanMatchSettings) -> dict[str, np.ndarray]:
    """Case ``name``'s arrays: one 64-beam ``SLAM-4`` run under ``settings``."""
    seed, steps = CASES[name]
    run = scan_slam_trial(seed, lidar(), settings=settings, steps=steps)
    accepted = [-1 if u.match is None else int(u.match.accepted) for u in run.updates]
    return {
        "estimates": run.trial.estimates,
        "covariances": run.trial.covariances,
        "accepted": np.array(accepted, dtype=np.int8),
        "mapped": np.array([u.mapped for u in run.updates], dtype=bool),
        "log_odds": run.grid.log_odds,
    }


def assert_matches_recording(name: str, actual: dict[str, np.ndarray]) -> None:
    """Every array of case ``name`` equals the recorded one: names, dtypes and flags exactly,
    numbers to ``RTOL`` and ``ATOL``, or bit for bit under SCAN_SLAM_GOLDEN_EXACT=1."""
    prefix = name + "/"
    with np.load(GOLDEN) as golden:
        expected = {k[len(prefix) :]: golden[k] for k in golden.files if k.startswith(prefix)}
    assert sorted(actual) == sorted(expected), f"{name} records other arrays than the file"
    for key, value in actual.items():
        assert value.dtype == expected[key].dtype, f"{prefix}{key} changed dtype"
        if EXACT or value.dtype.kind not in "fc":
            np.testing.assert_array_equal(
                value, expected[key], err_msg=f"{prefix}{key} differs from 3a's recording"
            )
        else:
            np.testing.assert_allclose(
                value,
                expected[key],
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"{prefix}{key} differs from 3a's recording",
            )


@pytest.mark.parametrize("name", list(CASES))
def test_map_rejected_off_reproduces_the_recorded_3a_front_end(name):
    actual = outputs(name, ScanMatchSettings(map_rejected=False, **SCAN_MATCH_3A))
    if RECORD:
        recorded = dict(np.load(GOLDEN)) if GOLDEN.exists() else {}
        recorded.update({f"{name}/{k}": v for k, v in actual.items()})
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(GOLDEN, **recorded)
        pytest.fail(f"Recorded {name}/; rerun without RECORD_SCAN_SLAM_GOLDEN.")
    assert_matches_recording(name, actual)


def test_the_lockout_case_exercises_the_switch():
    """With the switch on, the lockout run maps its rejected scans and so differs from 3a: the
    recording pins a run where the switch matters, and the tracking run accepts its matches."""
    with np.load(GOLDEN) as golden:
        lockout_accepted = golden["lockout/accepted"]
        tracking_accepted = golden["tracking/accepted"]
        lockout_odds = golden["lockout/log_odds"]
    assert (lockout_accepted == 0).sum() > 100, "seed 26 should reject nearly every match under 3a"
    assert (tracking_accepted == 1).mean() > 0.9, "seed 1 should accept nearly every match"
    switched_on = outputs("lockout", ScanMatchSettings(map_rejected=True))
    assert not np.array_equal(switched_on["log_odds"], lockout_odds), (
        "mapping rejected scans should change the lockout run's map"
    )
