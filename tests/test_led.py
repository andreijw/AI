"""rl_hardware.led: an LED on a GPIO line, its blink patterns, and the thread that plays them.

``play`` is the tested unit, on a VirtualClock in one thread (VirtualClock and FakeChip are not
thread-safe). The thread wrapper has a few tests on tiny patterns, with a join timeout and nothing
about precision."""

import math
import threading
import time

import pytest

from rl_hardware import led as led_module
from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.gpio import GpioError, LineBusyError
from rl_hardware.led import MIN_STEP_NS, Led, Pattern
from rl_hardware.linux_gpio import MonotonicClock

MS = 1_000_000
OFFSET = 5


@pytest.fixture
def clock():
    return VirtualClock()


@pytest.fixture
def chip(clock):
    with FakeChip(clock) as chip:
        yield chip


def led_on(chip, clock, *, active_low=False, offset=OFFSET):
    return Led.on_chip(chip, offset, clock, active_low=active_low, consumer="test-led")


def toggles(chip):
    """(time, level) of every write to the LED's line after the request."""
    return [(w.time_ns, w.value) for w in chip.writes[1:] if w.offset == OFFSET]


# --- Pattern -----------------------------------------------------------------------------------


def test_a_blink_is_an_on_step_then_an_off_step_forever():
    pattern = Pattern.blink(2.0)
    assert pattern.steps == ((True, 250 * MS), (False, 250 * MS))
    assert pattern.repeat is None


def test_a_blinks_duty_is_the_share_of_the_period_that_the_led_is_on():
    assert Pattern.blink(1.0, 0.25).steps == ((True, 250 * MS), (False, 750 * MS))


def test_a_blink_can_repeat_a_number_of_times():
    assert Pattern.blink(2.0, repeat=3).repeat == 3


@pytest.mark.parametrize("hz", [0, -1.0, math.nan, math.inf, -math.inf])
def test_a_blink_rate_must_be_a_positive_finite_number(hz):
    with pytest.raises(ValueError, match="hz"):
        Pattern.blink(hz)


@pytest.mark.parametrize("duty", [0.0, 1.0, -0.1, 1.5, math.nan, math.inf])
def test_a_blink_duty_must_be_strictly_between_0_and_1(duty):
    with pytest.raises(ValueError, match="duty"):
        Pattern.blink(2.0, duty)


def test_a_blink_whose_steps_are_shorter_than_the_minimum_is_refused():
    with pytest.raises(ValueError, match="at least"):
        Pattern.blink(1000.0)  # 0.5 ms steps


@pytest.mark.parametrize("repeat", [0, -1, math.nan, math.inf, 1.5, True, "2"])
def test_a_repeat_count_is_a_positive_whole_number_or_none(repeat):
    with pytest.raises(ValueError, match="repeat"):
        Pattern(((True, 10 * MS),), repeat=repeat)


@pytest.mark.parametrize(
    "steps", [(), ((True, 0),), ((True, -MS),), ((True, MIN_STEP_NS - 1),), ((True, 1.5 * MS),)]
)
def test_a_pattern_needs_steps_of_at_least_the_minimum_whole_nanoseconds(steps):
    with pytest.raises(ValueError):
        Pattern(steps)


def test_a_pattern_cannot_be_changed():
    pattern = Pattern.blink(2.0)
    with pytest.raises(AttributeError):
        pattern.repeat = 3  # type: ignore[misc]


# --- The LED -----------------------------------------------------------------------------------


def test_an_led_is_on_when_set_on_and_off_when_set_off(chip, clock):
    led = led_on(chip, clock)
    assert led.state is False and chip.level(OFFSET) is False
    led.on()
    assert led.state is True and chip.level(OFFSET) is True
    led.off()
    assert led.state is False and chip.level(OFFSET) is False
    led.set(True)
    assert chip.level(OFFSET) is True


def test_toggle_flips_the_state(chip, clock):
    led = led_on(chip, clock)
    led.toggle()
    assert led.state is True and chip.level(OFFSET) is True
    led.toggle()
    assert led.state is False and chip.level(OFFSET) is False


def test_an_active_low_led_is_lit_by_a_low_level_and_starts_dark(chip, clock):
    led = led_on(chip, clock, active_low=True)
    assert led.state is False and chip.level(OFFSET) is True, "dark means the pin is high"
    led.on()
    assert led.state is True and chip.level(OFFSET) is False
    led.off()
    assert chip.level(OFFSET) is True


def test_two_leds_on_one_line_are_refused(chip, clock):
    led_on(chip, clock)
    with pytest.raises(LineBusyError):
        led_on(chip, clock)


def test_closing_drives_the_inactive_level_then_releases_the_line(chip, clock):
    led = led_on(chip, clock)
    led.on()
    led.close()
    assert chip.writes[-1].value is False and chip.held == frozenset()
    assert led_on(chip, clock).state is False, "the line is free again"


def test_closing_an_active_low_led_drives_the_pin_high_before_the_release(chip, clock):
    led = led_on(chip, clock, active_low=True)
    led.on()
    led.close()
    assert chip.writes[-1].value is True and chip.held == frozenset()


def test_a_closed_led_refuses_every_use_and_closing_twice_is_fine(chip, clock):
    led = led_on(chip, clock)
    led.close()
    led.close()
    for use in (led.on, led.off, led.toggle, lambda: led.set(True)):
        with pytest.raises(GpioError, match="closed"):
            use()
    with pytest.raises(GpioError):
        led.start(Pattern.blink(2.0))


def test_leaving_a_with_block_closes_the_led(chip, clock):
    with led_on(chip, clock) as led:
        led.on()
    assert chip.level(OFFSET) is False and chip.held == frozenset()


# --- play: absolute deadlines ------------------------------------------------------------------


class WrappedLine:
    """A line that passes everything to another and lets a subclass add what a real one does."""

    def __init__(self, line, clock):
        self._line, self._clock = line, clock

    def set(self, value):
        self._line.set(value)
        self.after_set()

    def after_set(self):
        """What the write costs: nothing, here."""

    def release(self):
        self._line.release()


class CostlyLine(WrappedLine):
    """A line whose set takes time, as a real one does: it advances the virtual clock."""

    def __init__(self, line, clock, cost_ns):
        super().__init__(line, clock)
        self._cost = cost_ns

    def after_set(self):
        self._clock.sleep_ns(self._cost)


def test_a_2_hz_blink_for_10_seconds_toggles_every_250_ms_without_drift(chip, clock):
    """Each set takes 300 us. Sleeping a fixed time after each would drift 40 x 300 us by the end;
    sleeping until each step's absolute deadline does not."""
    line = CostlyLine(chip.request_output(OFFSET, False, "test"), clock, 300_000)
    led = Led(line, clock)
    led.play(Pattern.blink(2.0, repeat=20))
    times = [w.time_ns for w in chip.writes[1:41]]
    assert times == [k * 250 * MS for k in range(40)]
    assert [w.value for w in chip.writes[1:41]] == [k % 2 == 0 for k in range(40)]


def test_play_leaves_the_led_dark_when_the_pattern_ends(chip, clock):
    led = led_on(chip, clock, active_low=True)
    led.play(Pattern.blink(2.0, repeat=2))
    assert led.state is False and chip.level(OFFSET) is True and chip.held == {OFFSET}


def test_an_active_low_pattern_drives_the_pin_the_other_way(chip, clock):
    led = led_on(chip, clock, active_low=True)
    led.play(Pattern.blink(2.0, repeat=1))
    assert [level for _, level in toggles(chip)[:2]] == [False, True]


def test_a_pattern_of_several_steps_plays_each_for_its_duration(chip, clock):
    led = led_on(chip, clock)
    led.play(Pattern(((True, 100 * MS), (False, 50 * MS), (True, 200 * MS)), repeat=1))
    assert toggles(chip)[:3] == [(0, True), (100 * MS, False), (150 * MS, True)]
    assert clock.now_ns() == 350 * MS


def test_play_sleeps_in_slices_so_a_stop_is_honoured_within_20_ms(chip, clock):
    led = led_on(chip, clock)
    stop = threading.Event()
    clock.schedule(1_105 * MS, stop.set)
    led.play(Pattern.blink(0.5), stop)  # 1 s steps
    assert 1_105 * MS <= clock.now_ns() <= 1_125 * MS
    assert led.state is False and chip.level(OFFSET) is False


def test_a_stop_set_before_play_plays_nothing(chip, clock):
    led = led_on(chip, clock)
    stop = threading.Event()
    stop.set()
    led.play(Pattern.blink(2.0), stop)
    assert toggles(chip) == [(0, False)] and clock.now_ns() == 0


# --- play: late steps are skipped, not replayed ------------------------------------------------


class StallingLine(WrappedLine):
    """A line whose Nth set stalls for a while (the process was not scheduled)."""

    def __init__(self, line, clock, stall_on, stall_ns):
        super().__init__(line, clock)
        self._stall_on, self._stall_ns, self._calls = stall_on, stall_ns, 0

    def after_set(self):
        self._calls += 1
        if self._calls == self._stall_on:
            self._clock.sleep_ns(self._stall_ns)


def test_after_a_stall_the_missed_steps_are_skipped_and_the_phase_is_kept(chip, clock):
    """The write of the second step (at 250 ms) stalls for 1.3 s, until 1550 ms. Steps ending by then
    are skipped, with no burst of catch-up toggles; the step the schedule is in (True, 1500-1750 ms)
    is set at once, and the next one comes at its own deadline."""
    line = StallingLine(chip.request_output(OFFSET, False, "test"), clock, 2, 1_300 * MS)
    Led(line, clock).play(Pattern.blink(2.0, repeat=6))
    assert toggles(chip)[:6] == [
        (0, True),
        (250 * MS, False),
        (1_550 * MS, True),
        (1_750 * MS, False),
        (2_000 * MS, True),
        (2_250 * MS, False),
    ]


def test_a_stall_past_the_end_of_a_pattern_replays_nothing_and_leaves_the_led_dark(chip, clock):
    line = StallingLine(chip.request_output(OFFSET, False, "test"), clock, 1, 5_000 * MS)
    led = Led(line, clock)
    led.play(Pattern.blink(2.0, repeat=2))
    assert [value for _, value in toggles(chip)] == [True, False], "only the drive-off follows"
    assert led.state is False


class CountingClock(VirtualClock):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def now_ns(self):
        self.reads += 1
        assert self.reads < 10_000, "play is spinning through the missed steps"
        return super().now_ns()


def test_after_a_stall_of_whole_periods_the_phase_is_kept_without_walking_the_missed_steps():
    """A stall of 400 periods and 120 ms: play resumes 120 ms into a lit step, at once, and its next
    steps come at their own deadlines."""
    clock = CountingClock()
    with FakeChip(clock) as chip:
        line = StallingLine(chip.request_output(OFFSET, False, "test"), clock, 1, 200_120 * MS)
        stop = threading.Event()
        clock.schedule(203 * 1000 * MS, stop.set)
        Led(line, clock).play(Pattern.blink(2.0), stop)
        assert toggles(chip)[:5] == [
            (0, True),
            (200_120 * MS, True),
            (200_250 * MS, False),
            (200_500 * MS, True),
            (200_750 * MS, False),
        ]


def test_a_stall_of_ages_on_an_endless_pattern_costs_a_few_clock_readings_not_a_spin():
    clock = CountingClock()
    with FakeChip(clock) as chip:
        stall = 10**18
        line = StallingLine(chip.request_output(OFFSET, False, "test"), clock, 1, stall)
        stop = threading.Event()
        clock.schedule(stall + 1000 * MS, stop.set)
        Led(line, clock).play(Pattern.blink(2.0), stop)
        assert clock.reads < 200, "skipping a missed step at a time would take billions of reads"


def test_a_stall_past_some_periods_of_a_counted_pattern_counts_them_as_played(chip, clock):
    """4 periods asked, 1.2 s stalled in the first: 2 periods are over and 2 remain... of the 4."""
    line = StallingLine(chip.request_output(OFFSET, False, "test"), clock, 1, 1_200 * MS)
    Led(line, clock).play(Pattern.blink(2.0, repeat=4))
    # Periods are 500 ms; at 1200 ms the schedule is 200 ms into the third; play ends at 2000 ms.
    assert toggles(chip)[:3] == [(0, True), (1_200 * MS, True), (1_250 * MS, False)]
    assert clock.now_ns() == 2_000 * MS


def test_a_closed_led_ends_play_quietly_it_is_a_stop(chip, clock):
    led = led_on(chip, clock)
    clock.schedule(600 * MS, led.close)
    led.play(Pattern.blink(2.0))  # forever, until the LED is closed under it
    assert chip.held == frozenset() and clock.now_ns() <= 800 * MS


def test_a_line_released_behind_the_leds_back_is_an_error_not_a_stop(chip, clock):
    line = chip.request_output(OFFSET, False, "test")
    clock.schedule(600 * MS, line.release)
    with pytest.raises(GpioError):
        Led(line, clock).play(Pattern.blink(2.0))


def test_an_error_in_a_set_drives_the_led_off_and_propagates(chip, clock):
    class Failing(WrappedLine):
        def set(self, value):
            if clock.now_ns() >= 500 * MS and value:
                raise OSError("set failed")
            super().set(value)

    line = Failing(chip.request_output(OFFSET, False, "test"), clock)
    with pytest.raises(OSError, match="set failed"):
        Led(line, clock).play(Pattern.blink(2.0))
    assert chip.level(OFFSET) is False


# --- The thread --------------------------------------------------------------------------------


class RecordingLine:
    """A line on no chip: records its levels, and fails the way a released line does.

    ``fail_on`` is the number of the set that raises RuntimeError. ``explode`` makes every set raise
    OSError. ``hang`` is an Event: a set waits for it (a kernel call that does not return).

    The thread tests read ``levels``, ``released`` and ``Led.playing`` from the test's thread while the
    pattern thread writes them: appending to a list and reading a bool or its length are atomic under
    the GIL, and each test waits with ``wait_until`` rather than relying on an order of events.
    """

    def __init__(self, fail_on=None):
        self.levels = []
        self.released = False
        self.explode = False
        self.hang = None
        self._fail_on = fail_on

    def set(self, value):
        if self.released:
            raise GpioError("released")
        if self.hang is not None:
            self.hang.wait(10)
        if self.explode:
            raise OSError("the line is gone")
        self.levels.append(value)
        if self._fail_on is not None and len(self.levels) == self._fail_on:
            raise RuntimeError("the pattern failed")

    def release(self):
        self.released = True


def wait_until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def real_led(**line_args):
    line = RecordingLine(**line_args)
    return line, Led(line, MonotonicClock())


FAST = Pattern.blink(200.0)  # 2.5 ms steps


def test_a_started_pattern_plays_in_a_thread_until_stopped_and_leaves_the_led_dark():
    line, led = real_led()
    led.start(FAST)
    wait_until(lambda: len(line.levels) >= 4)
    assert led.playing
    led.stop()
    assert not led.playing
    assert line.levels[-1] is False and not line.released and led.state is False


def test_a_finite_pattern_ends_by_itself_and_the_led_is_dark():
    """Only what holds on a loaded machine: a stall skips steps (the virtual-clock tests have the exact
    sequences), so the levels are not compared, only that the thread ended with the LED dark."""
    line, led = real_led()
    led.start(Pattern.blink(200.0, repeat=2))
    wait_until(lambda: not led.playing)
    assert line.levels[-1] is False and not line.released
    led.stop()


def test_the_pattern_thread_is_a_daemon_so_it_cannot_keep_the_process_alive():
    _, led = real_led()
    led.start(FAST)
    try:
        assert all(t.daemon for t in threading.enumerate() if t.name == "rl-hardware-led")
        assert any(t.name == "rl-hardware-led" for t in threading.enumerate())
    finally:
        led.stop()


def test_a_second_start_while_playing_is_refused():
    _, led = real_led()
    led.start(FAST)
    try:
        with pytest.raises(RuntimeError, match="already playing"):
            led.start(FAST)
    finally:
        led.stop()


def test_a_pattern_can_be_started_again_after_a_stop():
    line, led = real_led()
    led.start(FAST)
    led.stop()
    count = len(line.levels)
    led.start(FAST)
    wait_until(lambda: len(line.levels) > count + 2)
    led.stop()


def test_closing_while_the_thread_plays_releases_the_line_without_error():
    """The thread's next set meets a released line: that is the stop, not an error."""
    line, led = real_led()
    led.start(FAST)
    wait_until(lambda: len(line.levels) >= 2)
    led.close()
    assert line.released and not led.playing


def test_closing_during_a_long_step_does_not_wait_for_the_step_to_end():
    """The thread is asleep in a 2.5 s step: the stop event wakes it within a slice, so close neither
    waits for the step nor reports a thread that did not stop."""
    line, led = real_led()
    led.start(Pattern.blink(0.2))
    wait_until(lambda: len(line.levels) >= 1)
    started = time.monotonic()
    led.close()
    assert time.monotonic() - started < 1.5 and not led.playing and line.released


def test_a_pattern_thread_that_will_not_stop_is_still_playing_and_blocks_a_second_one(monkeypatch):
    """A set that hangs (a kernel call that does not return) outlasts stop's wait: the LED must not
    say it is idle, or start would put a second writer on the line."""
    monkeypatch.setattr(led_module, "STOP_JOIN_S", 0.05)
    line, led = real_led()
    line.hang = threading.Event()
    led.start(FAST)
    time.sleep(0.05)  # the thread is inside the hung set
    with pytest.raises(GpioError, match="did not stop"):
        led.stop()
    assert led.playing
    with pytest.raises(RuntimeError, match="already playing"):
        led.start(FAST)
    line.hang.set()  # the kernel call returns
    wait_until(lambda: not led.playing)
    led.stop()
    led.start(FAST)  # now it may
    led.stop()


def test_a_final_set_that_fails_still_releases_the_line_and_does_not_replace_the_body_error():
    line, led = real_led()
    with pytest.raises(ValueError, match="body") as raised, led:
        line.explode = True
        raise ValueError("body")
    assert line.released
    assert isinstance(raised.value.__cause__, OSError)


def test_a_final_set_that_fails_is_raised_by_close_after_the_release():
    line, led = real_led()
    line.explode = True
    with pytest.raises(OSError, match="the line is gone"):
        led.close()
    assert line.released


def test_a_pattern_error_and_a_failing_final_set_are_both_reported_and_the_body_error_wins():
    line, led = real_led(fail_on=3)
    with pytest.raises(ValueError, match="body") as raised, led:
        led.start(FAST)
        wait_until(lambda: not led.playing)
        line.explode = True
        raise ValueError("body")
    assert line.released
    assert isinstance(raised.value.__cause__, RuntimeError), "the pattern's error is the cause"
    assert any("the line is gone" in note for note in raised.value.__cause__.__notes__)


def test_stop_without_a_pattern_does_nothing():
    line, led = real_led()
    led.stop()
    assert line.levels == []


def test_a_failing_pattern_is_raised_by_stop():
    line, led = real_led(fail_on=3)
    led.start(FAST)
    wait_until(lambda: not led.playing)
    with pytest.raises(RuntimeError, match="the pattern failed"):
        led.stop()
    assert line.levels[-1] is False, "the thread's finally drove the LED off"


def test_a_failing_pattern_is_raised_by_close_after_the_line_is_released():
    line, led = real_led(fail_on=3)
    led.start(FAST)
    wait_until(lambda: not led.playing)
    with pytest.raises(RuntimeError, match="the pattern failed"):
        led.close()
    assert line.released


def test_leaving_a_with_block_raises_the_pattern_error_when_nothing_else_is_raised():
    line, led = real_led(fail_on=3)
    with pytest.raises(RuntimeError, match="the pattern failed"), led:
        led.start(FAST)
        wait_until(lambda: not led.playing)
    assert line.released


def test_an_error_in_the_with_body_wins_and_carries_the_pattern_error_as_its_cause():
    line, led = real_led(fail_on=3)
    with pytest.raises(ValueError, match="body") as raised, led:
        led.start(FAST)
        wait_until(lambda: not led.playing)
        raise ValueError("body")
    assert isinstance(raised.value.__cause__, RuntimeError) and line.released


def test_ctrl_c_while_the_pattern_is_failing_propagates_with_the_error_chained_and_the_line_released():
    line, led = real_led(fail_on=3)
    with pytest.raises(KeyboardInterrupt) as raised, led:
        led.start(FAST)
        wait_until(lambda: not led.playing)
        raise KeyboardInterrupt
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert line.released and line.levels[-1] is False


def test_a_body_error_that_already_has_a_cause_keeps_it_and_gets_a_note():
    line, led = real_led(fail_on=3)
    original = KeyError("first")
    with pytest.raises(ValueError, match="body") as raised, led:
        led.start(FAST)
        wait_until(lambda: not led.playing)
        raise ValueError("body") from original
    assert raised.value.__cause__ is original
    assert any("the pattern failed" in note for note in raised.value.__notes__)


def test_a_pattern_on_a_virtual_clock_in_the_thread_ends_with_the_line_dark(chip, clock):
    led = led_on(chip, clock)
    led.start(Pattern.blink(2.0, repeat=3))
    wait_until(lambda: not led.playing)
    assert [v for _, v in toggles(chip)[:6]] == [True, False] * 3
    assert chip.level(OFFSET) is False
    led.close()
