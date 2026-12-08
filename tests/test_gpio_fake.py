"""rl_hardware.fake_gpio: the virtual clock and the fake GPIO chip a driver is tested on."""

import numpy as np
import pytest

from rl_hardware.fake_gpio import FakeChip, PacedClock, TimestampModel, VirtualClock, Write
from rl_hardware.gpio import (
    Clock,
    Edge,
    EdgeEvent,
    GpioChip,
    GpioError,
    InputLine,
    LineBusyError,
    OutputLine,
)

BOTH = frozenset({Edge.RISING, Edge.FALLING})


def toggle(chip: FakeChip, offset: int, times_ns: list[int]) -> None:
    """Schedule the level on ``offset`` to flip at each time, starting from low."""
    for index, time_ns in enumerate(times_ns):
        level = index % 2 == 0
        chip.clock.schedule(time_ns, lambda level=level: chip.drive(offset, level))


# --- The virtual clock -------------------------------------------------------------------------


def test_the_clock_starts_where_told_and_sleeping_advances_it_exactly():
    clock = VirtualClock(start_ns=1_000)
    clock.sleep_ns(10_000)
    assert clock.now_ns() == 11_000, "sleep_ns should advance virtual time by exactly its argument."


def test_sleeping_runs_scheduled_actions_at_their_own_times_and_in_order():
    clock = VirtualClock()
    seen: list[tuple[str, int]] = []
    clock.schedule(300, lambda: seen.append(("b", clock.now_ns())))
    clock.schedule(100, lambda: seen.append(("a", clock.now_ns())))
    clock.schedule(900, lambda: seen.append(("late", clock.now_ns())))
    clock.sleep_ns(500)
    assert seen == [("a", 100), ("b", 300)], (
        "Actions due within the sleep run in time order, each with the clock at its own time; one "
        "due after the sleep does not run."
    )
    assert clock.now_ns() == 500


def test_the_clock_refuses_to_go_back():
    clock = VirtualClock(start_ns=50)
    with pytest.raises(ValueError, match="past"):
        clock.schedule(49, lambda: None)
    with pytest.raises(ValueError, match="negative"):
        clock.sleep_ns(-1)


class WallClock:
    """A wall clock for :class:`PacedClock`: ``sleep`` moves it, and so does slow work (``lag``)."""

    def __init__(self):
        self.now = 100.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_a_paced_clock_keeps_virtual_time_with_the_wall_clock_without_drifting():
    wall = WallClock()
    clock = PacedClock(monotonic=wall.monotonic, sleep=wall.sleep)
    for _ in range(1000):
        clock.sleep_ns(1_000_000)
        wall.now += 0.0002  # each step's own work takes wall time too
    assert clock.now_ns() == 1_000_000_000
    assert wall.now - 100.0 == pytest.approx(1.0 + 0.0002, abs=1e-9)  # no drift: only the last step


def test_a_paced_clock_never_sleeps_to_catch_up_a_wall_clock_that_is_ahead():
    wall = WallClock()
    clock = PacedClock(monotonic=wall.monotonic, sleep=wall.sleep)
    wall.now += 5.0
    clock.sleep_ns(1_000_000_000)
    assert wall.slept == []
    assert clock.now_ns() == 1_000_000_000


def test_a_paced_clock_runs_its_actions_at_their_own_virtual_times():
    wall = WallClock()
    clock = PacedClock(monotonic=wall.monotonic, sleep=wall.sleep)
    seen = []
    clock.schedule(500_000_000, lambda: seen.append((clock.now_ns(), wall.now - 100.0)))
    clock.sleep_ns(1_000_000_000)
    assert seen == [(500_000_000, pytest.approx(0.5))]


def test_two_virtual_clocks_are_two_clock_domains():
    first, second = VirtualClock(), VirtualClock()
    assert first.clock_id != second.clock_id, (
        "Timestamps from one virtual clock mean nothing on another, so their ids must differ."
    )
    assert FakeChip(first).clock_id == first.clock_id, (
        "A fake chip stamps edges on the clock it was given, so it shares that clock's id."
    )


def test_the_fakes_satisfy_the_gpio_protocols():
    chip = FakeChip(VirtualClock())
    assert isinstance(chip.clock, Clock)
    assert isinstance(chip, GpioChip)
    assert isinstance(chip.request_output(1, False, "t"), OutputLine)
    assert isinstance(chip.request_input(2, BOTH, "t"), InputLine)


# --- Lines: requests, writes, lifetime -----------------------------------------------------------


def test_writes_are_recorded_in_order_with_their_virtual_times():
    chip = FakeChip(VirtualClock())
    line = chip.request_output(4, False, "test")
    chip.clock.sleep_ns(2_000)
    line.set(True)
    chip.clock.sleep_ns(10_000)
    line.set(False)
    assert chip.writes == [
        Write(4, False, 0),
        Write(4, True, 2_000),
        Write(4, False, 12_000),
    ], "The initial level counts as the first write; each later one carries its virtual time."


def test_a_listener_hears_each_write_on_its_offset_only():
    chip = FakeChip(VirtualClock())
    heard: list[tuple[bool, int]] = []
    chip.listen(4, lambda value, time_ns: heard.append((value, time_ns)))
    chip.request_output(5, False, "other").set(True)
    line = chip.request_output(4, False, "test")
    chip.clock.sleep_ns(7)
    line.set(True)
    assert heard == [(False, 0), (True, 7)], "A listener hears writes to its own offset, timed."


def test_a_held_line_cannot_be_requested_twice():
    chip = FakeChip(VirtualClock())
    chip.request_output(3, False, "first")
    with pytest.raises(LineBusyError, match="3"):
        chip.request_input(3, BOTH, "second")
    assert isinstance(LineBusyError("x"), GpioError)


def test_a_released_line_can_be_requested_again_and_refuses_use():
    chip = FakeChip(VirtualClock())
    line = chip.request_output(3, False, "first")
    line.release()
    assert chip.held == frozenset()
    with pytest.raises(GpioError, match="released"):
        line.set(True)
    chip.request_output(3, False, "second")
    assert chip.requested == [3, 3], "The record lists every request, in order."


def test_lines_are_held_until_close_and_released_on_an_exception():
    chip = FakeChip(VirtualClock())
    with pytest.raises(RuntimeError, match="boom"), chip:
        chip.request_output(1, False, "t")
        echo = chip.request_input(2, BOTH, "t")
        assert chip.held == frozenset({1, 2}), "Requested lines stay held while the chip is open."
        raise RuntimeError("boom")
    assert chip.held == frozenset(), "Leaving the with block, even by an exception, releases all."
    with pytest.raises(GpioError, match="released"):
        echo.read_edges(1_000)
    with pytest.raises(GpioError, match="closed"):
        chip.request_output(1, False, "again")


# --- Edges: reading, timeouts, stale events, overflow --------------------------------------------


def test_read_edges_returns_empty_exactly_at_the_timeout_and_never_past_it():
    chip = FakeChip(VirtualClock(start_ns=100))
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [100 + 5_001])
    assert echo.read_edges(5_000) == [], "An edge due 1 ns after the timeout is not returned."
    assert chip.clock.now_ns() == 5_100, "A read that times out leaves the clock at its deadline."
    assert [e.timestamp_ns for e in echo.read_edges(5_000)] == [5_101]
    assert chip.clock.now_ns() == 5_101, (
        "A read that gets an edge returns as it arrives, without waiting out the timeout."
    )


def test_an_edge_exactly_at_the_deadline_is_returned():
    chip = FakeChip(VirtualClock())
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [5_000])
    assert [e.timestamp_ns for e in echo.read_edges(5_000)] == [5_000], (
        "The wait includes its deadline: an edge due exactly then is read, not left for later."
    )


def test_an_exact_timestamp_model_returns_the_true_edge_times_in_sequence():
    chip = FakeChip(VirtualClock())
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [1_000, 1_250])
    first = echo.read_edges(10_000)
    second = echo.read_edges(10_000)
    assert first + second == [
        EdgeEvent(Edge.RISING, 1_000, 1),
        EdgeEvent(Edge.FALLING, 1_250, 2),
    ]
    assert echo.value() is False


def test_a_line_watching_rising_edges_ignores_falling_ones():
    chip = FakeChip(VirtualClock())
    line = chip.request_input(2, frozenset({Edge.RISING}), "t")
    toggle(chip, 2, [10, 20, 30])
    chip.clock.sleep_ns(100)
    assert [e.edge for e in line.read_edges(0)] == [Edge.RISING, Edge.RISING]


def test_a_level_that_does_not_change_makes_no_edge_and_changes_before_the_request_none():
    chip = FakeChip(VirtualClock())
    chip.drive(2, True)
    line = chip.request_input(2, BOTH, "t")
    assert line.value() is True, "The level driven before the request is the line's value."
    chip.drive(2, True)
    assert line.read_edges(1_000) == []


def test_a_stale_event_is_returned_by_the_next_read_and_drain_removes_and_counts_it():
    chip = FakeChip(VirtualClock())
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [10, 20, 30, 40])
    chip.clock.sleep_ns(1_000)
    events = echo.read_edges(0)
    assert [e.timestamp_ns for e in events] == [10, 20, 30, 40], (
        "Edges queued before a read are returned by it, oldest first, even with a zero timeout."
    )
    toggle(chip, 2, [1_100, 1_200])  # low again after four flips: up, then down
    chip.clock.sleep_ns(1_000)
    assert echo.drain() == 2, "drain() discards the queued edges and says how many."
    assert echo.read_edges(0) == []


def test_a_full_v1_queue_keeps_the_first_events_drops_the_newest_and_flags_overflow():
    chip = FakeChip(VirtualClock(), queue_depth=16)
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [10 * (i + 1) for i in range(20)])
    chip.clock.sleep_ns(1_000)
    assert echo.overflowed() is True, "20 edges into a 16-deep queue overflow it."
    events = echo.read_edges(0)
    assert [e.sequence for e in events] == list(range(1, 17)), "The first 16 are kept, in order."
    toggle(chip, 2, [2_000])
    chip.clock.sleep_ns(1_000)
    assert [e.sequence for e in echo.read_edges(0)] == [21], (
        "Dropped edges still use up sequence numbers, so a gap shows the loss (libgpiod 2's line "
        "sequence)."
    )
    assert echo.drain() == 0
    assert echo.overflowed() is False, "drain() clears the overflow flag with the queue."


def test_a_queue_exactly_at_its_depth_has_not_overflowed():
    chip = FakeChip(VirtualClock(), queue_depth=4)
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [10, 20, 30, 40])
    chip.clock.sleep_ns(100)
    assert echo.overflowed() is False
    assert len(echo.read_edges(0)) == 4


def test_kernel_timestamps_jitter_around_the_true_time_with_their_sigma():
    sigma = 10_000
    chip = FakeChip(
        VirtualClock(), timestamps=TimestampModel.kernel(sigma), rng=np.random.default_rng(7)
    )
    echo = chip.request_input(2, BOTH, "t")
    true_times = [1_000_000 * (i + 1) for i in range(400)]
    toggle(chip, 2, true_times)
    stamps: list[int] = []
    while len(stamps) < len(true_times):
        stamps.extend(e.timestamp_ns for e in echo.read_edges(10_000_000))
    errors = [s - t for s, t in zip(stamps, true_times, strict=True)]
    mean = sum(errors) / len(errors)
    sd = (sum((e - mean) ** 2 for e in errors) / (len(errors) - 1)) ** 0.5
    # 400 draws: the mean's standard error is 500 ns, the sd's about 3.5 % of sigma.
    assert abs(mean) < 2_000, f"Kernel stamps should be unbiased; mean error {mean:.0f} ns."
    assert 0.85 * sigma < sd < 1.15 * sigma, f"Kernel stamps' sd should be near {sigma}; got {sd}."


def test_userspace_timestamps_are_late_and_the_event_arrives_when_stamped():
    latency = 200_000
    chip = FakeChip(
        VirtualClock(), timestamps=TimestampModel.userspace(latency), rng=np.random.default_rng(3)
    )
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [1_000])
    (event,) = echo.read_edges(10_000_000)
    assert event.timestamp_ns > 1_000, "A userspace stamp is taken after the edge, never before."
    assert chip.clock.now_ns() == event.timestamp_ns, (
        "Userspace sees an edge when it stamps it, so the read returns at the stamp's time."
    )


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: TimestampModel.kernel(-1), "sigma"),
        (lambda: TimestampModel.userspace(-1), "latency"),
        (lambda: FakeChip(VirtualClock(), queue_depth=0), "queue_depth"),
        (lambda: FakeChip(VirtualClock(), timestamps=TimestampModel.kernel(5)), "rng"),
    ],
)
def test_invalid_settings_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_the_same_seed_gives_the_same_stamps():
    def stamps(seed: int) -> list[int]:
        chip = FakeChip(
            VirtualClock(), timestamps=TimestampModel.kernel(1_000), rng=np.random.default_rng(seed)
        )
        echo = chip.request_input(2, BOTH, "t")
        toggle(chip, 2, [10_000, 20_000, 30_000])
        chip.clock.sleep_ns(100_000)
        return [e.timestamp_ns for e in echo.read_edges(0)]

    assert stamps(1) == stamps(1)
    assert stamps(1) != stamps(2)


def test_a_full_v2_queue_drops_the_oldest_events():
    # Linux's v2 uAPI makes room for a new event by dropping the oldest (gpiolib-cdev.c).
    chip = FakeChip(VirtualClock(), queue_depth=16, drop_oldest=True)
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [10 * (i + 1) for i in range(20)])
    chip.clock.sleep_ns(1_000)
    assert echo.overflowed() is True
    assert [e.sequence for e in echo.read_edges(0)] == list(range(5, 21)), (
        "A drop-oldest queue keeps the newest 16 of 20 edges; the gap is at the front."
    )


def test_a_read_with_edges_queued_returns_them_at_once_without_moving_the_clock():
    chip = FakeChip(VirtualClock())
    echo = chip.request_input(2, BOTH, "t")
    toggle(chip, 2, [10, 5_000_000])
    chip.clock.sleep_ns(100)
    assert [e.timestamp_ns for e in echo.read_edges(10_000_000)] == [10], (
        "A queued edge is returned at once; the read must not wait for the next one."
    )
    assert chip.clock.now_ns() == 100, "Returning what is already queued takes no virtual time."


def test_a_negative_read_timeout_is_refused():
    echo = FakeChip(VirtualClock()).request_input(2, BOTH, "t")
    with pytest.raises(ValueError, match="timeout"):
        echo.read_edges(-1)


@pytest.mark.parametrize(
    "timestamps",
    [TimestampModel.kernel(50_000), TimestampModel.userspace(200_000)],
    ids=["kernel", "userspace"],
)
def test_jittered_stamps_on_one_line_stay_in_order(timestamps):
    # Edges 10 us apart, far closer than the jitter: the kernel stamps a line's events in the order
    # they happen, so neither the order read nor the stamps may cross.
    chip = FakeChip(VirtualClock(), timestamps=timestamps, rng=np.random.default_rng(5))
    echo = chip.request_input(2, BOTH, "t")
    true_times = [
        t for i in range(300) for t in (1_000_000 * (i + 1), 1_000_000 * (i + 1) + 10_000)
    ]
    toggle(chip, 2, true_times)
    events: list[EdgeEvent] = []
    while len(events) < len(true_times):
        events.extend(echo.read_edges(10_000_000))
    assert [e.sequence for e in events] == list(range(1, len(true_times) + 1)), (
        "Edges must be read in the order they happened."
    )
    stamps = [e.timestamp_ns for e in events]
    assert stamps == sorted(stamps), "A line's timestamps must never go backwards."


def test_userspace_delays_average_their_mean():
    latency = 200_000
    chip = FakeChip(
        VirtualClock(), timestamps=TimestampModel.userspace(latency), rng=np.random.default_rng(9)
    )
    echo = chip.request_input(2, BOTH, "t")
    true_times = [10_000_000 * (i + 1) for i in range(400)]
    toggle(chip, 2, true_times)
    stamps: list[int] = []
    while len(stamps) < len(true_times):
        stamps.extend(e.timestamp_ns for e in echo.read_edges(100_000_000))
    delays = [s - t for s, t in zip(stamps, true_times, strict=True)]
    # 400 exponential draws: the mean's standard error is 5 % of the mean.
    assert 0.85 * latency < sum(delays) / len(delays) < 1.15 * latency


def test_an_unknown_timestamp_kind_is_refused():
    with pytest.raises(ValueError, match="kind"):
        TimestampModel("kernal", 5.0)
