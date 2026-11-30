"""rl_navigation.hardware.hcsr04: the HC-SR04 driver, end to end on the fake chip and the simulated module."""

import dataclasses
import math
import statistics

import numpy as np
import pytest

from rl_navigation.hardware.fake_gpio import FakeChip, TimestampModel, VirtualClock
from rl_navigation.hardware.gpio import GpioError
from rl_navigation.hardware.hcsr04 import CYCLE_NS, HcSr04, HcSr04Settings
from rl_navigation.hardware.hcsr04_device import ECHO_LATENCY_NS, HcSr04Device, ScriptedEcho
from rl_navigation.hardware.range_finder import Reading, Status
from rl_navigation.sim.sensors import hc_sr04, usable_readings

TRIGGER, ECHO = 23, 24
SETTINGS = HcSr04Settings(trigger=TRIGGER, echo=ECHO)
MS = 1_000_000


def rig(source=None, settings=SETTINGS, chip_options=None, **device_options):
    """A fake chip, the simulated module on it (no module for ``source=None``), and the driver
    holding its lines."""
    chip = FakeChip(VirtualClock(start_ns=1_000), **(chip_options or {}))
    device = HcSr04Device(chip, TRIGGER, ECHO, source, **device_options) if source else None
    return chip, device, HcSr04(chip, chip.clock, settings)


# --- Settings ------------------------------------------------------------------------------------


def test_the_default_limits_are_the_simulated_sensors():
    assert (SETTINGS.min_range, SETTINGS.max_range) == (hc_sr04().min_range, hc_sr04().max_range), (
        "The driver reads the simulator's limits, so its readings and simulated ones mean the same."
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"echo": TRIGGER}, "differ"),
        ({"min_range": 5.0}, "min_range"),
        ({"echo_timeout_ns": 0}, "echo_timeout_ns"),
        ({"stuck_after_ns": 10 * MS}, "stuck_after_ns"),
        ({"median_of": 2}, "median_of"),
        ({"median_of": 0}, "median_of"),
        ({"scale": 0.0}, "scale"),
        ({"relative_humidity": 120.0}, "relative_humidity"),
        ({"cycle_ns": -1}, "cycle_ns"),
        ({"offset_m": math.nan}, "offset_m"),
        ({"scale": math.inf}, "scale"),
        ({"temperature_c": math.nan}, "temperature_c"),
        ({"temperature_c": -300.0}, "temperature_c"),
        ({"max_range": math.nan}, "max_range"),
        ({"min_range": -0.1}, "min_range"),
    ],
)
def test_invalid_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(SETTINGS, **change)


# --- Range ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("temperature_c", [-10.0, 0.0, 20.0, 40.0])
@pytest.mark.parametrize("distance_m", [0.03, 0.25, 1.0, 2.5, 3.95])
def test_a_scripted_target_reads_its_distance_within_a_millimetre(distance_m, temperature_c):
    settings = dataclasses.replace(SETTINGS, temperature_c=temperature_c)
    chip, _, sonar = rig(ScriptedEcho(distance_m, temperature_c=temperature_c), settings)
    reading = sonar.measure()
    assert reading.status is Status.OK
    assert reading.range_m == pytest.approx(distance_m, abs=1e-3), (
        f"At {temperature_c} C with the driver set to it, a target {distance_m} m away should read "
        f"within 1 mm; got {reading.range_m:.6f}."
    )


def test_the_width_and_range_are_exact_on_exact_timestamps():
    chip, _, sonar = rig(ScriptedEcho(1.0))
    reading = sonar.measure()
    c = SETTINGS.speed_of_sound
    assert reading.width_ns == round(2.0 / c * 1e9)
    assert reading.range_m == pytest.approx(c * reading.width_ns / 2e9, abs=1e-12), (
        "Range is c t / 2: the echo's width is a round trip."
    )


def test_a_driver_one_degree_off_reads_five_and_a_half_millimetres_off_at_three_metres():
    # dc/dT is 0.626 m/s per degree at 20 C, 50 % RH: 3 m x 0.626 / 343.9 = 5.46 mm.
    chip, _, sonar = rig(ScriptedEcho(3.0), dataclasses.replace(SETTINGS, temperature_c=21.0))
    error_mm = (sonar.measure().range_m - 3.0) * 1e3
    assert error_mm == pytest.approx(5.5, abs=0.2)


def test_scale_and_offset_apply_to_the_range():
    settings = dataclasses.replace(SETTINGS, scale=1.01, offset_m=-0.004)
    chip, _, sonar = rig(ScriptedEcho(2.0), settings)
    assert sonar.measure().range_m == pytest.approx(1.01 * 2.0 - 0.004, abs=1e-6)


def test_the_reading_is_timestamped_on_the_chips_clock_at_the_trigger():
    chip, _, sonar = rig(ScriptedEcho(1.0))
    before = chip.clock.now_ns()
    reading = sonar.measure()
    assert before < reading.timestamp_ns <= chip.clock.now_ns()
    assert reading.clock_id == chip.clock_id


# --- Failures read the simulator's contract ------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "status"),
    [
        (ScriptedEcho(None), Status.NO_ECHO),  # the module times out at 38 ms: 6.5 m
        (ScriptedEcho(4.2), Status.NO_ECHO),  # an echo past max_range
        (None, Status.NO_RESPONSE),  # no module on the pins: the echo never rises
    ],
)
def test_each_failure_reads_max_range_with_its_status(source, status):
    chip, _, sonar = rig(source)
    reading = sonar.measure()
    assert reading.status is status
    assert reading.range_m == SETTINGS.max_range, "A lost reading reads max_range, as simulated."


def test_a_target_closer_than_min_range_reads_min_range():
    chip, _, sonar = rig(ScriptedEcho(0.01))
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (Status.TOO_CLOSE, SETTINGS.min_range)
    assert reading.width_ns == round(2.0 * 0.01 / SETTINGS.speed_of_sound * 1e9), (
        "A too-close reading keeps the width it timed, for the calibration."
    )


def test_only_ok_readings_are_usable():
    readings = []
    for source in [ScriptedEcho(1.0), ScriptedEcho(None), ScriptedEcho(0.01), None]:
        readings.append(rig(source)[2].measure())
    usable = usable_readings(np.array([r.range_m for r in readings]), SETTINGS)
    assert (
        usable.tolist() == [r.status is Status.OK for r in readings] == [True, False, False, False]
    )


def rise_of(reading: Reading) -> int:
    """When the simulated module's echo rose for ``reading``'s ping."""
    return reading.timestamp_ns + ECHO_LATENCY_NS


def triggers(chip: FakeChip) -> int:
    return len([w for w in chip.writes if w.offset == TRIGGER and w.value])


def test_a_ping_whose_echo_never_falls_reads_no_echo_then_busy_without_a_new_trigger():
    chip, _, sonar = rig(ScriptedEcho(None), stuck_high=True)
    first, second = sonar.measure(), sonar.measure()
    assert first.status is Status.NO_ECHO, "No fall within the deadline: nothing heard this ping."
    assert second.status is Status.BUSY, "Still high soon after: the last ping has not ended."
    assert second.range_m == SETTINGS.max_range
    assert triggers(chip) == 1, "A busy line must not be triggered again."


@pytest.mark.parametrize(
    ("since_rise_ns", "status"), [(99_900_000, Status.BUSY), (100_100_000, Status.STUCK)]
)
def test_stuck_is_timed_from_the_echos_rise(since_rise_ns, status):
    chip, _, sonar = rig(ScriptedEcho(None), stuck_high=True)
    first = sonar.measure()
    chip.clock.sleep_ns(rise_of(first) + since_rise_ns - chip.clock.now_ns())
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (status, SETTINGS.max_range), (
        f"{since_rise_ns / 1e6} ms after the echo rose the line is {status.name}: stuck_after_ns "
        "is 100 ms, counted from the rise."
    )


def test_a_stuck_line_recovers_once_it_falls():
    chip, device, sonar = rig(ScriptedEcho(None), stuck_high=True)
    sonar.measure()
    chip.clock.sleep_ns(200 * MS)
    assert sonar.measure().status is Status.STUCK
    device.reset()
    assert sonar.measure().status is Status.NO_ECHO, "Once the line falls the driver pings again."
    assert triggers(chip) == 2


def test_busy_readings_are_paced_by_the_measurement_cycle():
    chip, _, sonar = rig(ScriptedEcho(None), stuck_high=True)
    stamps = [sonar.measure().timestamp_ns for _ in range(4)]
    assert min(np.diff(stamps)) >= CYCLE_NS, (
        "A busy or stuck reading counts as an attempt: the next waits out the cycle, so a loop "
        "polling a stuck line does not spin."
    )


def test_the_time_a_line_went_high_resets_once_it_is_low():
    chip, _, sonar = rig(None)  # no module: the test drives the echo line itself
    chip.drive(ECHO, True)
    assert sonar.measure().status is Status.BUSY
    chip.drive(ECHO, False)
    sonar.measure()  # NO_RESPONSE, and the line was seen low
    chip.clock.sleep_ns(200 * MS)
    chip.drive(ECHO, True)
    assert sonar.measure().status is Status.BUSY, (
        "A line high again is timed from when it was next seen high, not from the first time."
    )


def test_a_median_over_a_slow_clones_lost_pings_reports_no_echo_not_busy():
    # A clone that holds the echo 80 ms when nothing answers: ping 1 hears no fall within 50 ms
    # (NO_ECHO), ping 2, 60 ms on, finds the line still high (BUSY), ping 3 hears no fall again.
    settings = dataclasses.replace(SETTINGS, median_of=3)
    chip, _, sonar = rig(ScriptedEcho(None), settings, timeout_ns=80 * MS)
    assert sonar.measure().status is Status.NO_ECHO, (
        "Silence is the truth here; a busy look at a slow clone is not the more serious status."
    )


def test_the_median_of_lost_pings_reports_the_most_serious_status():
    # Ping 1 hears no fall (NO_ECHO), ping 2 finds the line high (BUSY), ping 3 a cycle later finds
    # it high for 120 ms (STUCK): all read max_range, and the reading says the module is stuck.
    settings = dataclasses.replace(SETTINGS, median_of=3)
    chip, _, sonar = rig(ScriptedEcho(None), settings, stuck_high=True)
    assert sonar.measure().status is Status.STUCK


def test_an_overflow_during_the_ping_is_reported_not_read_as_a_range():
    chip, _, sonar = rig(ScriptedEcho(1.0))

    def burst(value: bool, time_ns: int) -> None:  # 20 glitches on the echo line as it fires
        if not value:
            for _ in range(10):
                chip.drive(ECHO, True)
                chip.drive(ECHO, False)

    chip.listen(TRIGGER, burst)
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (Status.OVERFLOW, SETTINGS.max_range)
    assert reading.width_ns is None, "The edges timed may be other pings', so no width is kept."


# --- Stale and out-of-place edges ----------------------------------------------------------------


def test_stale_edges_from_before_the_ping_are_drained_with_their_overflow():
    # 20 ghost edges left over from before overflow the 16-deep queue; the drain clears them and the
    # flag, so this ping is read, not reported as an overflow.
    chip, _, sonar = rig(ScriptedEcho(1.0))
    for _ in range(10):
        chip.drive(ECHO, True)
        chip.clock.sleep_ns(1_000)
        chip.drive(ECHO, False)
    reading = sonar.measure()
    assert reading.status is Status.OK
    assert reading.range_m == pytest.approx(1.0, abs=1e-3)


def test_edges_before_the_trigger_and_a_fall_before_the_rise_are_ignored():
    # The echo goes high while the trigger is high (stamped before the trigger falls) and drops 5 us
    # after it falls (a fall before any rise of this ping); then the module answers.
    chip, _, sonar = rig(ScriptedEcho(1.0))

    def ghost(value: bool, time_ns: int) -> None:
        if value:
            chip.drive(ECHO, True)
        else:
            chip.clock.schedule(time_ns + 5_000, lambda: chip.drive(ECHO, False))

    chip.listen(TRIGGER, ghost)
    reading = sonar.measure()
    assert reading.status is Status.OK
    assert reading.range_m == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("relative_humidity", [0.0, 100.0])
def test_the_driver_corrects_for_humidity(relative_humidity):
    # At 30 C and 3 m, 50 points of humidity are about 10 mm of range.
    settings = dataclasses.replace(
        SETTINGS, temperature_c=30.0, relative_humidity=relative_humidity
    )
    source = ScriptedEcho(3.0, temperature_c=30.0, relative_humidity=relative_humidity)
    chip, _, sonar = rig(source, settings)
    assert sonar.measure().range_m == pytest.approx(3.0, abs=1e-3)


def test_a_slow_module_whose_echo_rises_30_ms_after_the_trigger_still_reads():
    chip, _, sonar = rig(ScriptedEcho(1.0), latency_ns=30 * MS)
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (Status.OK, pytest.approx(1.0, abs=1e-3)), (
        "The rise is awaited for the whole 50 ms echo timeout."
    )


class LateChip(FakeChip):
    """A fake chip on which the reading process stalls for ``late_ns`` once, as when it is
    descheduled: right after it drops the trigger, or right after the read that returns the rise."""

    def __init__(self, clock, late_at, late_ns):
        super().__init__(clock)
        self.late_at, self.late_ns = late_at, late_ns

    def _stall(self, where):
        if self.late_at == where:
            self.late_at = None
            self.clock.sleep_ns(self.late_ns)

    def request_output(self, offset, initial, consumer):
        line = super().request_output(offset, initial, consumer)
        write = line.set

        def late_set(value):
            write(value)
            if not value:
                self._stall("trigger")

        line.set = late_set
        return line

    def request_input(self, offset, edges, consumer):
        line = super().request_input(offset, edges, consumer)
        read = line.read_edges

        def late_read(timeout_ns):
            events = read(timeout_ns)
            if events:
                self._stall("rise")
            return events

        line.read_edges = late_read
        return line


@pytest.mark.parametrize("late_at", ["trigger", "rise"])
def test_a_reader_late_past_its_deadline_still_reads_the_queued_edges(late_at):
    # 52 ms late is past the 50 ms timeout, but the rise (0.45 ms) and the fall (6.3 ms) are queued
    # with their timestamps, well inside it.
    chip = LateChip(VirtualClock(), late_at, 52 * MS)
    HcSr04Device(chip, TRIGGER, ECHO, ScriptedEcho(1.0))
    sonar = HcSr04(chip, chip.clock, SETTINGS)
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (Status.OK, pytest.approx(1.0, abs=1e-3)), (
        "The deadline is judged by the edges' timestamps, and what is queued is always read."
    )


def test_a_late_reader_does_not_accept_a_rise_stamped_past_the_deadline():
    # The module answers 51 ms after the trigger, past the 50 ms timeout; the reader, stalled for
    # 100 ms, finds that rise queued and must still refuse it.
    chip = LateChip(VirtualClock(), "trigger", 100 * MS)
    HcSr04Device(chip, TRIGGER, ECHO, ScriptedEcho(1.0), latency_ns=51 * MS)
    reading = HcSr04(chip, chip.clock, SETTINGS).measure()
    assert reading.status is Status.NO_RESPONSE


def test_userspace_timestamps_on_a_clean_line_read_ok_and_unbiased():
    # Each edge is stamped late by an exponential 100 us (17 mm of range); both edges are, so the
    # width is unbiased, with a spread of about 24 mm.
    chip, _, sonar = rig(
        ScriptedEcho(1.0),
        chip_options={
            "timestamps": TimestampModel.userspace(100_000),
            "rng": np.random.default_rng(8),
        },
    )
    readings = [sonar.measure() for _ in range(200)]
    assert {r.status for r in readings} == {Status.OK}
    assert statistics.fmean(r.range_m for r in readings) == pytest.approx(1.0, abs=5e-3)


class InterruptingClock(VirtualClock):
    """A clock whose sleeps raise once, as a KeyboardInterrupt during the trigger pulse would."""

    def __init__(self):
        super().__init__()
        self.armed = False

    def sleep_ns(self, duration_ns):
        if self.armed:
            self.armed = False
            raise KeyboardInterrupt
        super().sleep_ns(duration_ns)


def test_an_interrupt_during_the_trigger_pulse_leaves_the_trigger_low():
    clock = InterruptingClock()
    chip = FakeChip(clock)
    sonar = HcSr04(chip, clock, SETTINGS)
    clock.armed = True
    with pytest.raises(KeyboardInterrupt):
        sonar.measure()
    assert chip.level(TRIGGER) is False, "The trigger is dropped even if the pulse is cut short."


class FailingReleaseChip(FakeChip):
    """A fake chip whose trigger line raises when released."""

    def request_output(self, offset, initial, consumer):
        line = super().request_output(offset, initial, consumer)
        release = line.release

        def failing_release():
            release()
            raise GpioError("release failed")

        line.release = failing_release
        return line


def test_close_releases_the_echo_even_if_releasing_the_trigger_fails():
    chip = FailingReleaseChip(VirtualClock())
    sonar = HcSr04(chip, chip.clock, SETTINGS)
    with pytest.raises(GpioError, match="release failed"):
        sonar.close()
    assert ECHO not in chip.held


def test_measuring_after_close_raises_whatever_the_backend_does_with_released_lines():
    chip, _, sonar = rig(ScriptedEcho(1.0))
    sonar.close()
    chip.request_input(ECHO, frozenset(), "someone else")  # the line is reused at once
    with pytest.raises(GpioError, match="closed"):
        sonar.measure()


# --- Lifetime ------------------------------------------------------------------------------------


def test_lines_are_requested_once_and_held_across_measurements():
    chip, _, sonar = rig(ScriptedEcho(1.0))
    for _ in range(5):
        sonar.measure()
    assert chip.requested == [TRIGGER, ECHO]
    assert chip.held == frozenset({TRIGGER, ECHO})


def test_lines_are_released_on_close_and_after_an_exception():
    chip, _, sonar = rig(ScriptedEcho(1.0))
    with pytest.raises(RuntimeError, match="boom"), sonar:
        sonar.measure()
        raise RuntimeError("boom")
    assert chip.held == frozenset()
    with pytest.raises(GpioError):
        sonar.measure()


def test_a_driver_refuses_a_clock_from_another_domain():
    chip = FakeChip(VirtualClock())
    with pytest.raises(ValueError, match="clock"):
        HcSr04(chip, VirtualClock(), SETTINGS)
    assert chip.held == frozenset(), "A refused driver holds no line."


def test_a_busy_echo_line_at_construction_releases_the_trigger():
    chip = FakeChip(VirtualClock())
    chip.request_input(ECHO, frozenset(), "someone else")
    with pytest.raises(GpioError):
        HcSr04(chip, chip.clock, SETTINGS)
    assert chip.held == frozenset({ECHO}), "The trigger requested first is released again."


def test_pings_are_spaced_by_the_measurement_cycle():
    chip, _, sonar = rig(ScriptedEcho(0.5))
    for _ in range(3):
        sonar.measure()
    rises = [w.time_ns for w in chip.writes if w.offset == TRIGGER and w.value]
    assert np.diff(rises).min() >= CYCLE_NS, (
        "The datasheet asks for over 60 ms between pings, so a late echo cannot answer the next."
    )


# --- Timestamp jitter ----------------------------------------------------------------------------


def test_kernel_timestamp_jitter_spreads_readings_by_root_two_sigma():
    # Two edges each jittered by 10 us: the width's sd is 14.1 us, 2.43 mm of range at 343.9 m/s.
    sigma = 10_000
    chip, _, sonar = rig(
        ScriptedEcho(2.0),
        chip_options={"timestamps": TimestampModel.kernel(sigma), "rng": np.random.default_rng(3)},
    )
    ranges = [sonar.measure().range_m for _ in range(400)]
    expected = np.sqrt(2.0) * sigma * 1e-9 * SETTINGS.speed_of_sound / 2.0
    # 400 readings: the sd's standard error is about 3.5 % of it.
    assert statistics.stdev(ranges) == pytest.approx(expected, rel=0.12)
    assert statistics.fmean(ranges) == pytest.approx(2.0, abs=0.5e-3)


# --- Median --------------------------------------------------------------------------------------


class Sequence:
    """An echo source that answers each ping with the next scripted range (None for no echo)."""

    def __init__(self, ranges):
        self._ranges = list(ranges)
        self._script = ScriptedEcho(None)

    def round_trip_ns(self, time_ns):
        self._script.range_m = self._ranges.pop(0)
        return self._script.round_trip_ns(time_ns)


@pytest.mark.parametrize(
    ("ranges", "expected", "status"),
    [
        ([1.00, 1.02, 1.01], 1.01, Status.OK),
        ([1.00, None, 1.02], 1.02, Status.OK),  # the median of 1.00, 1.02 and max_range
        ([None, 1.00, None], 4.0, Status.NO_ECHO),  # two of three lost: lost
    ],
)
def test_a_median_of_three_pings_counts_a_lost_ping_as_max_range(ranges, expected, status):
    settings = dataclasses.replace(SETTINGS, median_of=3)
    chip, _, sonar = rig(Sequence(ranges), settings)
    reading = sonar.measure()
    assert (reading.status, reading.range_m) == (status, pytest.approx(expected, abs=1e-3))
    assert len([w for w in chip.writes if w.offset == TRIGGER and w.value]) == 3
