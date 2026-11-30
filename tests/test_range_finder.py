"""rl_navigation.hardware.range_finder: the interface a range sensor's users depend on, its reading
contract, and the scripted fake that stands in for a real sensor."""

import math

import numpy as np
import pytest

from rl_navigation.hardware.fake_gpio import FakeChip, VirtualClock
from rl_navigation.hardware.fake_range_finder import FakeRangeFinder
from rl_navigation.hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_navigation.hardware.hcsr04_device import HcSr04Device, ScriptedEcho
from rl_navigation.hardware.range_finder import RangeFinder, Reading, Status, classify
from rl_navigation.sim.sensors import hc_sr04, usable_readings

LIMITS = hc_sr04()
MIN, MAX = LIMITS.min_range, LIMITS.max_range


@pytest.mark.parametrize(
    ("range_m", "expected"),
    [
        (1.0, (1.0, Status.OK)),
        (MIN, (MIN, Status.TOO_CLOSE)),  # usable_readings needs min < z: the edge is not usable
        (0.001, (MIN, Status.TOO_CLOSE)),
        (-0.5, (MIN, Status.TOO_CLOSE)),
        (MAX, (MAX, Status.NO_ECHO)),
        (6.5, (MAX, Status.NO_ECHO)),
        (math.inf, (MAX, Status.NO_ECHO)),
    ],
)
def test_classify_applies_the_simulators_reading_contract(range_m, expected):
    assert classify(range_m, MIN, MAX) == expected


def test_classify_agrees_with_usable_readings_everywhere():
    ranges = np.concatenate([np.linspace(0.0, 5.0, 2001), [MIN, MAX, np.nextafter(MIN, 1.0)]])
    statuses = [classify(float(r), MIN, MAX)[1] for r in ranges]
    readings = [classify(float(r), MIN, MAX)[0] for r in ranges]
    assert [s is Status.OK for s in statuses] == usable_readings(readings, LIMITS).tolist(), (
        "A reading is OK exactly when the estimators would use it."
    )


def test_classify_refuses_nan():
    with pytest.raises(ValueError, match="NaN"):
        classify(math.nan, MIN, MAX)


def test_the_fake_reads_its_script_through_the_contract():
    clock = VirtualClock(start_ns=7)
    fake = FakeRangeFinder([1.5, None, 0.01, 9.0], min_range=MIN, max_range=MAX, clock=clock)
    readings = [fake.measure() for _ in range(4)]
    assert [(r.range_m, r.status) for r in readings] == [
        (1.5, Status.OK),
        (MAX, Status.NO_ECHO),
        (MIN, Status.TOO_CLOSE),
        (MAX, Status.NO_ECHO),
    ]
    assert {r.clock_id for r in readings} == {clock.clock_id}
    assert [r.width_ns for r in readings] == [None] * 4, "A fake times no pulse."


def test_the_fake_advances_its_clock_by_its_period_between_readings():
    clock = VirtualClock()
    fake = FakeRangeFinder([1.0, 1.0, 1.0], min_range=MIN, max_range=MAX, clock=clock, period_ns=5)
    stamps = [fake.measure().timestamp_ns for _ in range(3)]
    assert stamps == [0, 5, 10]


def test_the_fake_says_when_its_script_runs_out_and_refuses_use_after_close():
    fake = FakeRangeFinder([1.0], min_range=MIN, max_range=MAX)
    fake.measure()
    with pytest.raises(LookupError, match="script"):
        fake.measure()
    with FakeRangeFinder([1.0], min_range=MIN, max_range=MAX) as closed:
        pass
    with pytest.raises(RuntimeError, match="closed"):
        closed.measure()


def test_the_fake_counts_readings_without_a_clock():
    fake = FakeRangeFinder([1.0, 1.0, 1.0], min_range=MIN, max_range=MAX)
    assert [fake.measure().timestamp_ns for _ in range(3)] == [0, 1, 2]


def test_the_fake_passes_a_scripted_reading_through_for_fault_handling_tests():
    stuck = Reading(MAX, None, Status.STUCK, 0, "scripted")
    fake = FakeRangeFinder([stuck, 1.0], min_range=MIN, max_range=MAX)
    assert fake.measure() == stuck
    assert fake.measure().status is Status.OK


def test_the_fake_refuses_limits_out_of_order():
    with pytest.raises(ValueError, match="min_range"):
        FakeRangeFinder([1.0], min_range=MAX, max_range=MIN)


def test_the_fake_refuses_a_nan_in_its_script():
    with pytest.raises(ValueError, match="NaN"):
        FakeRangeFinder([1.0, math.nan], min_range=MIN, max_range=MAX)


def mean_usable_range(sensor: RangeFinder, count: int) -> float:
    """What a user of a range sensor writes: it sees only the interface."""
    readings = [sensor.measure() for _ in range(count)]
    usable = usable_readings([r.range_m for r in readings], sensor)
    return float(np.mean(np.array([r.range_m for r in readings])[usable]))


def test_the_driver_and_the_fake_are_interchangeable_range_finders():
    chip = FakeChip(VirtualClock())
    HcSr04Device(chip, 23, 24, ScriptedEcho(1.25))
    with (
        HcSr04(chip, chip.clock, HcSr04Settings(trigger=23, echo=24)) as driver,
        FakeRangeFinder([1.25, None, 1.25], min_range=MIN, max_range=MAX) as fake,
    ):
        for sensor in (driver, fake):
            assert isinstance(sensor, RangeFinder)
            assert (sensor.min_range, sensor.max_range) == (MIN, MAX)
            assert mean_usable_range(sensor, 3) == pytest.approx(1.25, abs=1e-3)
