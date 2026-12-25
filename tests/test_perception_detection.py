"""rl_hardware.perception.detection: what a detector reports, a target seen by a camera as plain
data (a label, a bearing and a range about the base's origin, its capture time, a confidence),
refused when it is not a value a tracker can use."""

import math

import pytest

from rl_hardware.perception import Detection


def test_a_detection_holds_what_it_was_given():
    seen = Detection("person", 0.25, 1.5, 1_000, confidence=0.9)
    assert (seen.label, seen.bearing, seen.range, seen.time_ns, seen.confidence) == (
        "person",
        0.25,
        1.5,
        1_000,
        0.9,
    )


def test_a_detection_without_a_range_is_allowed_and_confidence_defaults_to_one():
    seen = Detection("person", -0.1, None, 0)
    assert seen.range is None, "a detector with no depth reports no range"
    assert seen.confidence == 1.0


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [
        ("bearing", {"bearing": math.nan}),
        ("bearing", {"bearing": math.inf}),
        ("bearing", {"bearing": math.pi}),  # [-pi, pi): pi is -pi's other name
        ("bearing", {"bearing": -math.pi - 1e-9}),
        ("range", {"range": 0.0}),
        ("range", {"range": -1.0}),
        ("range", {"range": math.nan}),
        ("range", {"range": math.inf}),
        ("confidence", {"confidence": -0.01}),
        ("confidence", {"confidence": 1.01}),
        ("confidence", {"confidence": math.nan}),
        ("time_ns", {"time_ns": 1.5}),
        ("time_ns", {"time_ns": -1}),
        ("label", {"label": ""}),
    ],
)
def test_a_detection_refuses_values_a_tracker_cannot_use(field, kwargs):
    values = {"label": "person", "bearing": 0.0, "range": 1.0, "time_ns": 0, **kwargs}
    with pytest.raises(ValueError, match=field):
        Detection(**values)


def test_the_bearing_may_be_minus_pi():
    assert Detection("person", -math.pi, 1.0, 0).bearing == -math.pi
