"""rl_hardware.linux_gpio: the libgpiod backend, tested on a stand-in for gpiod (tests/gpiod_stub.py).

The behaviour every GpioChip shares (busy, release, edges, overflow) is in test_gpio_contract.py; this
file holds what only this backend has: how it talks to gpiod, how it maps gpiod's errors, and its lock,
its exit hook and its signal helper."""

import gc
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import timedelta

import pytest

from rl_hardware import linux_gpio
from rl_hardware.fake_gpio import KERNEL_QUEUE_DEPTH
from rl_hardware.gpio import Clock, Edge, EdgeEvent, GpioChip, GpioError, LineBusyError
from rl_hardware.linux_gpio import (
    EVENT_BUFFER_SIZE,
    MAX_DRAIN_READS,
    GpiodChip,
    MonotonicClock,
    exit_on_signals,
    open_chip,
)
from tests import gpiod_stub
from tests.gpiod_stub import Direction, Kernel
from tests.helpers import heeded, needs_posix_signals

PATH = "/dev/gpiochip0"
BOTH = frozenset({Edge.RISING, Edge.FALLING})


@pytest.fixture
def kernel(monkeypatch):
    kernel = Kernel(
        {
            PATH: ("tegra234-gpio", [f"L{i}" for i in range(32)]),
            "/dev/gpiochip1": ("tegra234-gpio-aon", [f"A{i}" for i in range(8)]),
        },
        now_ns=time.monotonic_ns,
    )
    gpiod_stub.install(kernel, monkeypatch)
    return kernel


@pytest.fixture
def chip(kernel):
    with GpiodChip(PATH) as chip:
        yield chip


def drive(kernel, offset, levels):
    for level in levels:
        kernel.drive(PATH, offset, level)


# --- The clock ---------------------------------------------------------------------------------


def test_the_monotonic_clock_is_the_chips_timestamp_clock(chip):
    clock = MonotonicClock()
    assert isinstance(clock, Clock) and isinstance(chip, GpioChip)
    assert clock.clock_id == chip.clock_id == linux_gpio.MONOTONIC_CLOCK_ID


def test_the_monotonic_clock_reads_and_sleeps_on_the_kernel_clock():
    clock = MonotonicClock()
    before = time.monotonic_ns()
    start = clock.now_ns()
    clock.sleep_ns(20_000_000)
    elapsed = clock.now_ns() - start
    assert before <= start <= time.monotonic_ns()
    assert 20_000_000 <= elapsed < 500_000_000, "sleep_ns waits at least what it is told"


def test_a_sleep_lasts_its_duration_on_the_clock_itself(monkeypatch):
    """On Windows (Python 3.12) ``time.monotonic_ns`` ticks every 15.625 ms while ``time.sleep`` is
    exact: a 20 ms sleep read 15.6 ms on the clock. A caller pacing by ``now_ns`` must see it all."""
    tick, real = 15_625_000, [3 * 15_625_000 + 1]
    monkeypatch.setattr(linux_gpio.time, "monotonic_ns", lambda: real[0] // tick * tick)
    monkeypatch.setattr(
        linux_gpio.time, "sleep", lambda s: real.__setitem__(0, real[0] + round(s * 1e9))
    )
    clock = MonotonicClock()
    start = clock.now_ns()
    clock.sleep_ns(20_000_000)
    assert clock.now_ns() - start >= 20_000_000
    assert real[0] - (3 * tick + 1) < 20_000_000 + tick, "one tick at most past the duration"


def test_the_monotonic_clock_refuses_a_negative_sleep():
    with pytest.raises(ValueError, match="negative"):
        MonotonicClock().sleep_ns(-1)


# --- Opening a chip ----------------------------------------------------------------------------


def test_without_gpiod_the_error_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "gpiod", None)
    with pytest.raises(GpioError, match=r"rl-hardware\[gpio\]"):
        GpiodChip(PATH)


def test_a_chip_nobody_may_open_says_to_join_the_gpio_group(kernel):
    kernel.denied.add(PATH)
    with pytest.raises(GpioError, match="gpio group"):
        GpiodChip(PATH)


def test_a_chip_that_does_not_exist_is_a_gpio_error(kernel):
    with pytest.raises(GpioError, match="gpiochip9"):
        GpiodChip("/dev/gpiochip9")


def test_the_chip_reports_its_label_and_line_count(chip):
    assert (chip.label, chip.num_lines) == ("tegra234-gpio", 32)


def test_a_chip_is_found_by_its_label_not_its_number(kernel, monkeypatch, tmp_path):
    for name in ("gpiochip0", "gpiochip1", "i2c-1"):
        (tmp_path / name).touch()
    paths = {tmp_path / n: label for n, label in (("gpiochip0", "other"), ("gpiochip1", "wanted"))}
    kernel = Kernel({str(p): (label, ["a", "b"]) for p, label in paths.items()})
    gpiod_stub.install(kernel, monkeypatch)
    with open_chip("wanted", dev_dir=str(tmp_path)) as found:
        assert found.label == "wanted"


def test_a_label_no_chip_has_lists_the_ones_there_are(kernel, tmp_path):
    (tmp_path / "gpiochip0").touch()
    kernel.lines[str(tmp_path / "gpiochip0")] = []
    kernel.labels[str(tmp_path / "gpiochip0")] = "only"
    with pytest.raises(GpioError, match="only"):
        open_chip("missing", dev_dir=str(tmp_path))


# --- Requests ----------------------------------------------------------------------------------


def test_an_output_is_requested_as_an_output_at_its_initial_level_with_a_consumer(kernel, chip):
    chip.request_output(3, True, "alpha")
    chip.request_output(4, False, "beta")
    assert kernel.lines[PATH][3].level is True and kernel.lines[PATH][4].level is False
    request = kernel.lines[PATH][3].request
    assert request.consumer == "alpha"
    assert request.settings[3].direction is Direction.OUTPUT
    assert chip.line_status(3).consumer == "alpha"


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        (frozenset(), gpiod_stub.Edge.NONE),
        (frozenset({Edge.RISING}), gpiod_stub.Edge.RISING),
        (frozenset({Edge.FALLING}), gpiod_stub.Edge.FALLING),
        (BOTH, gpiod_stub.Edge.BOTH),
    ],
    ids=["none", "rising", "falling", "both"],
)
def test_the_edges_asked_for_are_mapped_one_to_one(kernel, chip, edges, expected):
    chip.request_input(5, edges, "probe")
    settings = kernel.lines[PATH][5].request.settings[5]
    assert settings.edge_detection is expected
    assert settings.direction is Direction.INPUT


def test_an_input_stamps_edges_on_the_monotonic_clock_with_a_buffer_the_fake_matches(kernel, chip):
    chip.request_input(5, BOTH, "probe")
    request = kernel.lines[PATH][5].request
    assert request.settings[5].event_clock is gpiod_stub.Clock.MONOTONIC
    assert request.event_buffer_size == EVENT_BUFFER_SIZE == KERNEL_QUEUE_DEPTH


def test_an_output_is_given_back_as_an_input_before_the_request_is_released(kernel, chip):
    """A released output may keep driving its last level; reconfiguring it first leaves it listening."""
    line = chip.request_output(3, True, "led")
    kernel.events.clear()
    line.release()
    assert kernel.events == [("reconfigure", 3, Direction.INPUT), ("release", 3)]


def test_an_input_is_released_without_reconfiguring_it(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    kernel.events.clear()
    line.release()
    assert kernel.events == [("release", 5)]


def test_the_request_is_released_even_when_the_reconfigure_fails(kernel, chip):
    line = chip.request_output(3, True, "led")
    request = kernel.lines[PATH][3].request

    def refuse(config):
        raise OSError(5, "Input/output error")

    request.reconfigure_lines = refuse
    with pytest.raises(GpioError, match="input"):
        line.release()
    assert kernel.lines[PATH][3].request is None, "the line must not stay held"


def test_closing_gives_every_output_back_as_an_input_and_releases_all(kernel):
    chip = GpiodChip(PATH)
    chip.request_output(1, True, "a")
    chip.request_input(2, BOTH, "b")
    chip.request_output(3, False, "c")
    kernel.events.clear()
    chip.close()
    reconfigured = [e[1] for e in kernel.events if e[0] == "reconfigure"]
    released = [e[1] for e in kernel.events if e[0] == "release"]
    assert sorted(reconfigured) == [1, 3] and sorted(released) == [1, 2, 3]
    for offset in reconfigured:
        assert kernel.events.index(("reconfigure", offset, Direction.INPUT)) < kernel.events.index(
            ("release", offset)
        )


def test_a_failed_release_does_not_keep_the_other_lines_held(kernel):
    chip = GpiodChip(PATH)
    chip.request_output(1, True, "a")
    chip.request_output(2, True, "b")

    def refuse(config):
        raise OSError(5, "Input/output error")

    kernel.lines[PATH][1].request.reconfigure_lines = refuse
    with pytest.raises(GpioError):
        chip.close()
    assert kernel.lines[PATH][1].request is None and kernel.lines[PATH][2].request is None


def test_an_interrupt_mid_close_still_releases_every_line(kernel):
    """A KeyboardInterrupt or SystemExit is not a GpioError: it must not leave the other lines held."""
    chip = GpiodChip(PATH)
    chip.request_output(1, True, "a")
    chip.request_output(2, True, "b")

    def interrupt(config):
        raise KeyboardInterrupt

    kernel.lines[PATH][1].request.reconfigure_lines = interrupt
    with pytest.raises(KeyboardInterrupt):
        chip.close()
    assert kernel.lines[PATH][1].request is None and kernel.lines[PATH][2].request is None
    assert ("reconfigure", 2, Direction.INPUT) in kernel.events
    assert all(opened.closed for opened in kernel.opened), "the gpiod chip must be closed too"


def test_the_exit_hook_still_releases_after_an_interrupted_close(kernel, exit_hooks):
    registered, unregistered = exit_hooks
    chip = GpiodChip(PATH)
    chip.request_output(1, True, "a")
    chip.request_output(2, True, "b")
    kernel.lines[PATH][1].request.reconfigure_lines = lambda config: (_ for _ in ()).throw(
        KeyboardInterrupt()
    )
    with pytest.raises(KeyboardInterrupt):
        chip.close()
    registered[0]()  # at exit: nothing is left to release, and nothing fails
    assert kernel.lines[PATH][2].request is None
    assert unregistered == registered


def test_a_chip_that_cannot_say_what_it_is_is_closed_again(kernel):
    kernel.broken_info.add(PATH)
    with pytest.raises(GpioError, match="Cannot read"):
        GpiodChip(PATH)
    assert all(opened.closed for opened in kernel.opened)


# --- Busy lines --------------------------------------------------------------------------------


def test_a_line_held_here_is_busy_and_the_error_names_who_holds_it(chip):
    chip.request_output(3, False, "alpha")
    with pytest.raises(LineBusyError, match="alpha"):
        chip.request_input(3, BOTH, "beta")


def test_a_line_the_kernel_holds_is_busy_although_gpiod_says_invalid_argument(kernel, chip):
    kernel.hold_in_kernel(PATH, 7)
    with pytest.raises(LineBusyError, match="kernel"):
        chip.request_output(7, False, "led")


def test_the_errno_mapping_guards_a_line_taken_after_the_check(kernel, chip):
    """The used check is advisory: another process can take the line right after it. The request's own
    errors are the guard, EBUSY and, as the Jetson's kernel gives for its own lines, EINVAL."""
    holder = chip.request_output(3, False, "other process")
    kernel.stale_checks[3] = 1  # the check sees the line free; the request finds it held
    with pytest.raises(LineBusyError):
        chip.request_output(3, False, "led")  # EBUSY from the request
    holder.release()
    kernel.hold_in_kernel(PATH, 7)
    kernel.stale_checks[7] = 1
    with pytest.raises(LineBusyError):
        chip.request_output(7, False, "led")  # EINVAL from the request, held on a second look


def test_an_offset_the_chip_does_not_have_is_a_gpio_error_not_a_busy_line(chip):
    with pytest.raises(GpioError) as raised:
        chip.request_output(99, False, "led")
    assert not isinstance(raised.value, LineBusyError)


def test_a_line_is_free_again_after_its_release(chip):
    chip.request_output(3, False, "a").release()
    chip.request_output(3, True, "b")


def test_a_closed_chip_hands_out_nothing(kernel):
    chip = GpiodChip(PATH)
    chip.close()
    chip.close()
    with pytest.raises(GpioError, match="closed"):
        chip.request_output(1, False, "a")
    with pytest.raises(GpioError, match="closed"):
        chip.line_status(1)


# --- Reading edges -----------------------------------------------------------------------------


def test_edges_are_converted_with_kernel_stamps_and_the_lines_own_sequence(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    before = time.monotonic_ns()
    drive(kernel, 5, [True, False, True])
    events = line.read_edges(0)
    assert [(e.edge, e.sequence) for e in events] == [
        (Edge.RISING, 1),
        (Edge.FALLING, 2),
        (Edge.RISING, 3),
    ]
    assert all(isinstance(e, EdgeEvent) for e in events)
    stamps = [e.timestamp_ns for e in events]
    assert stamps == sorted(stamps) and before <= stamps[0] and stamps[-1] <= time.monotonic_ns()


def test_the_timeout_is_passed_as_seconds_and_zero_stays_a_poll(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    line.read_edges(250_000_000)
    line.read_edges(0)
    waited = kernel.waits
    assert waited[0] == pytest.approx(0.25)
    assert waited[1] is not None and waited[1] == 0, "a zero timeout must not become 'wait forever'"
    assert not isinstance(waited[1], timedelta) or waited[1] == timedelta(0)


def test_nothing_is_read_when_the_wait_times_out(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    request = kernel.lines[PATH][5].request
    request.read_edge_events = lambda max_events=None: pytest.fail("read after a timeout")
    assert line.read_edges(1_000_000) == []


def test_a_negative_timeout_is_refused(chip):
    line = chip.request_input(5, BOTH, "probe")
    with pytest.raises(ValueError, match="timeout"):
        line.read_edges(-1)


def test_the_levels_are_the_pins(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    assert line.value() is False
    kernel.drive(PATH, 5, True)
    assert line.value() is True


def test_an_unknown_edge_type_from_gpiod_is_an_error_not_a_guess(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    kernel.drive(PATH, 5, True)
    kernel.corrupt_next_event(PATH, 5, "sideways")
    with pytest.raises(GpioError, match="sideways"):
        line.read_edges(0)


# --- Overflow and drain ------------------------------------------------------------------------


def test_the_first_event_is_number_one_so_a_first_event_above_one_is_a_drop(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    drive(kernel, 5, [True, False] * 10)  # 20 edges into a 16-deep queue: the oldest 4 are lost
    events = line.read_edges(0)
    assert events[0].sequence == 5 and len(events) == KERNEL_QUEUE_DEPTH
    assert line.overflowed() is True


def test_a_gap_between_two_events_is_a_drop(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    drive(kernel, 5, [True, False])
    line.read_edges(0)
    assert line.overflowed() is False
    kernel.lose_edges(PATH, 5, 3)  # three edges the kernel counted and dropped
    drive(kernel, 5, [True])
    line.read_edges(0)
    assert line.overflowed() is True


def test_overflowed_stays_set_until_drain(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    drive(kernel, 5, [True, False] * 10)
    line.read_edges(0)
    drive(kernel, 5, [True])
    line.read_edges(0)  # an ordinary read after the drop does not forget it
    assert line.overflowed() is True
    line.drain()
    assert line.overflowed() is False


def test_drain_counts_what_it_discards_and_moves_the_baseline_past_it(kernel, chip):
    """Edges discarded by drain are not drops: the next event is numbered from where drain left off."""
    line = chip.request_input(5, BOTH, "probe")
    drive(kernel, 5, [True, False, True])
    assert line.drain() == 3
    drive(kernel, 5, [False])
    events = line.read_edges(0)
    assert [e.sequence for e in events] == [4]
    assert line.overflowed() is False


def test_drain_is_bounded_when_edges_keep_arriving(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    request = kernel.lines[PATH][5].request
    request.wait_edge_events = lambda timeout=None: True
    counter = iter(range(1, 10_000))
    request.read_edge_events = lambda max_events=None: [
        gpiod_stub.EdgeEvent(gpiod_stub.EdgeEvent.Type.RISING_EDGE, 0, 5, next(counter))
    ]
    assert line.drain() == MAX_DRAIN_READS


def test_drain_after_a_gap_does_not_leave_the_gap_to_be_found_later(kernel, chip):
    line = chip.request_input(5, BOTH, "probe")
    drive(kernel, 5, [True, False] * 10)
    line.drain()
    drive(kernel, 5, [True])
    line.read_edges(0)
    assert line.overflowed() is False


# --- Released lines ----------------------------------------------------------------------------


def test_every_use_of_a_released_line_is_a_gpio_error(chip):
    out, inp = chip.request_output(1, False, "a"), chip.request_input(2, BOTH, "b")
    out.release()
    inp.release()
    out.release()
    inp.release()
    with pytest.raises(GpioError):
        out.set(True)
    for use in (inp.value, lambda: inp.read_edges(0), inp.drain, inp.overflowed):
        with pytest.raises(GpioError):
            use()


# --- The lock ----------------------------------------------------------------------------------


def test_a_release_waits_for_a_set_in_progress(kernel, chip):
    """set and release share one lock: a line is never given back in the middle of a write."""
    line = chip.request_output(3, False, "led")
    request = kernel.lines[PATH][3].request
    started, proceed = threading.Event(), threading.Event()
    original = request.set_value

    def slow_set(offset, value):
        started.set()
        assert proceed.wait(5), "the test never let the set finish"
        original(offset, value)
        kernel.events.append(("set done", offset))

    request.set_value = slow_set
    kernel.events.clear()
    setter = threading.Thread(target=lambda: line.set(True))
    setter.start()
    assert started.wait(5)
    releaser = threading.Thread(target=line.release)
    releaser.start()
    releaser.join(0.2)
    assert releaser.is_alive(), "release ran while a set was still writing"
    proceed.set()
    setter.join(5)
    releaser.join(5)
    assert not setter.is_alive() and not releaser.is_alive()
    assert kernel.events[0] == ("set done", 3)
    assert ("release", 3) in kernel.events


def test_a_set_after_a_release_in_another_thread_is_a_gpio_error(chip):
    line = chip.request_output(3, False, "led")
    releaser = threading.Thread(target=line.release)
    releaser.start()
    releaser.join(5)
    with pytest.raises(GpioError, match="released"):
        line.set(True)


# --- The exit hook -----------------------------------------------------------------------------


@pytest.fixture
def exit_hooks(monkeypatch):
    registered: list = []
    unregistered: list = []
    monkeypatch.setattr(linux_gpio.atexit, "register", lambda fn, *a: registered.append(fn) or fn)
    monkeypatch.setattr(linux_gpio.atexit, "unregister", lambda fn: unregistered.append(fn))
    return registered, unregistered


def test_a_chip_registers_an_exit_hook_and_takes_it_back_on_close(kernel, exit_hooks):
    registered, unregistered = exit_hooks
    chip = GpiodChip(PATH)
    assert len(registered) == 1 and unregistered == []
    chip.close()
    assert unregistered == registered


def test_the_exit_hook_releases_the_lines_of_a_chip_nobody_closed(kernel, exit_hooks):
    registered, _ = exit_hooks
    chip = GpiodChip(PATH)
    chip.request_output(3, True, "led")
    registered[0]()
    assert kernel.lines[PATH][3].request is None
    assert ("reconfigure", 3, Direction.INPUT) in kernel.events
    chip.close()


def test_the_exit_hook_does_not_keep_the_chip_alive(kernel, exit_hooks):
    registered, _ = exit_hooks
    chip = GpiodChip(PATH)
    chip.request_output(3, True, "led")
    del chip
    gc.collect()
    registered[0]()  # nothing to close, and no error


def test_a_reader_that_finds_the_queue_emptied_by_another_reader_does_not_block(kernel, chip):
    """wait says ready, but a drain or a second reader takes the events before the read: a read on an
    empty queue blocks in read(2) with the chip's lock held, so the read is only made when events wait."""
    line = chip.request_input(4, BOTH, "listen")
    drive(kernel, 4, [True, False])
    request = kernel.lines[PATH][4].request
    real_wait = request.wait_edge_events

    def wait_then_lose_the_events(timeout=None):
        ready = real_wait(timeout)
        if timeout != 0:  # the first, unlocked wait
            request.take_queued_events()
        return ready

    request.wait_edge_events = wait_then_lose_the_events
    assert line.read_edges(10_000_000) == []


# --- Signals -----------------------------------------------------------------------------------

#: The signals of :data:`~rl_hardware.linux_gpio.MOTOR_SIGNALS` that Windows' ``signal`` module lacks.
UNIX_ONLY_SIGNALS = ("SIGHUP", "SIGQUIT", "SIGTSTP", "SIGTTIN", "SIGTTOU")


def signals_named(*names: str) -> list[int]:
    """The numbers of ``names`` that this platform's ``signal`` module has, in order."""
    return [int(signal.Signals[name]) for name in names if name in signal.Signals.__members__]


def import_without_unix_signals(*modules: str) -> subprocess.CompletedProcess[str]:
    """Import ``modules`` in a fresh interpreter whose ``signal`` module has none of
    :data:`UNIX_ONLY_SIGNALS`, as on Windows, and print the signals the helpers take there."""
    script = "\n".join(
        [
            "import signal",
            f"for name in {UNIX_ONLY_SIGNALS!r}:",
            "    if hasattr(signal, name):",
            "        delattr(signal, name)",
            *(f"import {module}" for module in modules),
            "from rl_hardware import linux_gpio",
            "print(sorted(map(int, linux_gpio.MOTOR_SIGNALS)))",
            "print(sorted(map(int, linux_gpio.EXIT_SIGNALS)))",
        ]
    )
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )


def test_the_signal_helpers_import_where_the_unix_only_signals_do_not_exist():
    """On Windows ``linux_gpio`` read SIGHUP and the job-control signals at import, so every module
    importing it (the voice and virtual-robot launchers among them) failed with an AttributeError.
    There the helpers take the signals that exist: Ctrl-C, SIGTERM and Ctrl-Break (SIGBREAK). On
    Windows itself this deletes nothing: it fails only where the POSIX signals exist (CI)."""
    done = import_without_unix_signals(
        "rl_hardware.linux_gpio", "rl_hardware.voice.cli", "rl_hardware.virtual.cli"
    )
    assert done.returncode == 0, done.stderr
    motor, exit_ = done.stdout.split("\n")[:2]
    assert motor == str(sorted(signals_named("SIGINT", "SIGTERM", "SIGBREAK")))
    assert exit_ == str(sorted(signals_named("SIGTERM", "SIGBREAK")))


def test_the_helpers_take_every_signal_this_platform_has():
    assert list(linux_gpio.MOTOR_SIGNALS) == signals_named(
        "SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGTSTP", "SIGTTIN", "SIGTTOU", "SIGBREAK"
    )
    assert list(linux_gpio.EXIT_SIGNALS) == signals_named("SIGTERM", "SIGHUP", "SIGBREAK")


@pytest.mark.parametrize("sig", linux_gpio.EXIT_SIGNALS, ids=lambda sig: signal.Signals(sig).name)
def test_each_default_signal_becomes_a_system_exit(sig):
    """``raise_signal`` delivers a signal on every platform, Windows included."""
    with heeded([sig]), pytest.raises(SystemExit) as raised, exit_on_signals():
        signal.raise_signal(sig)
    assert raised.value.code == 128 + sig


@needs_posix_signals
@pytest.mark.parametrize(("name", "code"), [("SIGTERM", 143), ("SIGHUP", 129)])
def test_a_signal_becomes_a_system_exit_so_the_with_block_unwinds(kernel, name, code):
    with pytest.raises(SystemExit) as raised, GpiodChip(PATH) as chip, exit_on_signals():
        chip.request_output(3, True, "led")
        os.kill(os.getpid(), signal.Signals[name])
        time.sleep(1)  # the handler runs before this returns
    assert raised.value.code == code
    assert kernel.lines[PATH][3].request is None


def test_the_previous_handlers_come_back(kernel):
    def handlers():
        return [signal.getsignal(number) for number in linux_gpio.EXIT_SIGNALS]

    with heeded(linux_gpio.EXIT_SIGNALS):
        before = handlers()
        with exit_on_signals():
            assert all(now is not then for now, then in zip(handlers(), before, strict=True))
        assert handlers() == before
        with pytest.raises(RuntimeError), exit_on_signals():
            raise RuntimeError
        assert handlers() == before


@pytest.mark.parametrize(
    ("first", "kind"), [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)]
)
def test_a_second_signal_while_the_first_unwinds_the_block_is_dropped(monkeypatch, first, kind):
    """Two signals sent together: the second would be raised at the entry of a ``with`` block's
    ``__exit__``, before anything is closed."""
    now = [100.0]
    monkeypatch.setattr(linux_gpio.time, "monotonic", lambda: now[0])
    # SIGHUP, or SIGBREAK on Windows: an exit code of its own, should it not be dropped.
    other = next(s for s in linux_gpio.MOTOR_SIGNALS if s not in (signal.SIGINT, signal.SIGTERM))
    caught = []
    with (
        heeded(linux_gpio.MOTOR_SIGNALS),
        pytest.raises(SystemExit) as raised,
        exit_on_signals(linux_gpio.MOTOR_SIGNALS),
    ):
        try:
            signal.raise_signal(first)
        except kind as error:
            caught.append(error)
            now[0] += linux_gpio.UNWIND_S / 2
            signal.raise_signal(other)  # dropped
            signal.raise_signal(signal.SIGINT)  # dropped
            now[0] += linux_gpio.UNWIND_S  # the first one ended nothing: the next counts again
            signal.raise_signal(signal.SIGTERM)
    assert len(caught) == 1
    assert raised.value.code == 143


@pytest.mark.parametrize("sig", linux_gpio.EXIT_SIGNALS, ids=lambda sig: signal.Signals(sig).name)
def test_a_signal_the_process_ignores_stays_ignored(sig):
    """``nohup`` ignores SIGHUP, and a shell's background job SIGINT: neither may end the block."""
    before = signal.signal(sig, signal.SIG_IGN)
    try:
        with exit_on_signals():
            signal.raise_signal(sig)
            assert signal.getsignal(sig) is signal.SIG_IGN
        assert signal.getsignal(sig) is signal.SIG_IGN
    finally:
        signal.signal(sig, before)


def test_the_signal_helper_is_for_the_main_thread_only():
    errors = []

    def attempt():
        try:
            with exit_on_signals():
                pass
        except GpioError as error:
            errors.append(error)

    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join(5)
    assert len(errors) == 1 and "main thread" in str(errors[0])
