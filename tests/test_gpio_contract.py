"""The GpioChip contract, run on every backend: the fake chip, the libgpiod backend on a stand-in for
gpiod, and (when asked, on the robot) the libgpiod backend on the real chip with a jumper wire.

A driver is written against :mod:`rl_hardware.gpio` and tested on the fake, so each rule here is
what the fake promises and the real backend must keep. The rig gives each backend the same two pins:
an output line to drive and an input line to read, and a way to move the level a device on the input
would move."""

import time
from dataclasses import dataclass

import pytest

from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.gpio import Clock, Edge, GpioChip, GpioError, LineBusyError
from rl_hardware.linux_gpio import GpiodChip, MonotonicClock
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from tests import gpiod_stub
from tests.helpers import (
    needs_gpio_hardware,
    needs_gpio_wiring,
    wired_header_pins,
)

BOTH = frozenset({Edge.RISING, Edge.FALLING})
PATH = "/dev/gpiochip0"
OUT, IN = 3, 4  # offsets on the fake and the stub


@dataclass
class Rig:
    """One backend on a pair of pins: ``make_chip()`` opens a chip, ``drive(level)`` moves the input
    pin as a device would, ``read_level(offset)`` reads what an output pin is at, ``clock`` is the
    chip's timestamp clock."""

    make_chip: object
    drive: object
    read_level: object
    clock: Clock
    out: int
    inp: int


def fake_rig(request):
    clock = VirtualClock()
    chips: list[FakeChip] = []

    def make_chip():
        # v2's overflow rule (drop the oldest), which is the real chip's
        chips.append(FakeChip(clock, drop_oldest=True))
        return chips[-1]

    return Rig(
        make_chip,
        lambda level: chips[-1].drive(IN, level),
        lambda offset: chips[-1].level(offset),
        clock,
        OUT,
        IN,
    )


def stub_rig(request):
    monkeypatch = request.getfixturevalue("monkeypatch")
    kernel = gpiod_stub.Kernel({PATH: ("stub", [f"L{i}" for i in range(16)])}, time.monotonic_ns)
    gpiod_stub.install(kernel, monkeypatch)
    return Rig(
        lambda: GpiodChip(PATH),
        lambda level: kernel.drive(PATH, IN, level),
        lambda offset: kernel.lines[PATH][offset].level,
        MonotonicClock(),
        OUT,
        IN,
    )


def hardware_rig(request):
    """The robot's chip, with the LED pin wired to the loopback pin (TESTING.md GPIO-3). The pin that
    drives the loop is requested on the first ``drive``, by a chip of its own, so the tests that request
    that pin themselves find it free."""
    from rl_hardware.linux_gpio import open_chip

    led_number, loop_number = wired_header_pins()
    led = ORIN_NANO_HEADER.by_header(led_number)
    loop = ORIN_NANO_HEADER.by_header(loop_number)
    held = {}

    def drive(level):
        if "line" not in held:
            held["chip"] = open_chip(CHIP_LABEL)
            request.addfinalizer(held["chip"].close)
            held["line"] = held["chip"].request_output(led.offset, False, "contract-drive")
        held["line"].set(level)

    def read_level(offset):
        with open_chip(CHIP_LABEL) as reader:
            return reader.request_input(loop.offset, frozenset(), "contract-read").value()

    return Rig(
        lambda: open_chip(CHIP_LABEL), drive, read_level, MonotonicClock(), led.offset, loop.offset
    )


@pytest.fixture(
    params=[
        pytest.param(fake_rig, id="fake"),
        pytest.param(stub_rig, id="gpiod-stub"),
        pytest.param(hardware_rig, id="hardware", marks=[needs_gpio_hardware, needs_gpio_wiring]),
    ]
)
def rig(request):
    return request.param(request)


@pytest.fixture
def chip(rig, request):
    chip = rig.make_chip()
    request.addfinalizer(chip.close)
    return chip


def settle(rig):
    """A moment for the kernel to see a wire's level change (the fake and the stub need none)."""
    if rig.clock.clock_id == "monotonic":
        time.sleep(0.002)


def read(rig, line, timeout_ns=50_000_000):
    return line.read_edges(timeout_ns)


# --- The chip ----------------------------------------------------------------------------------


def test_the_chip_is_a_gpio_chip_that_stamps_edges_on_the_rigs_clock(rig, chip):
    assert isinstance(chip, GpioChip)
    assert chip.clock_id == rig.clock.clock_id


# --- Outputs -----------------------------------------------------------------------------------


@pytest.mark.parametrize("initial", [True, False])
def test_an_output_starts_at_its_initial_level_and_follows_set(rig, chip, initial):
    line = chip.request_output(rig.out, initial, "contract")
    assert line.offset == rig.out
    assert rig.read_level(rig.out) is initial
    line.set(not initial)
    settle(rig)
    assert rig.read_level(rig.out) is (not initial)


# --- Busy lines --------------------------------------------------------------------------------


@pytest.mark.parametrize("first", ["output", "input"])
@pytest.mark.parametrize("second", ["output", "input"])
def test_a_held_line_is_busy_until_it_is_released(rig, chip, first, second):
    def request(kind):
        if kind == "output":
            return chip.request_output(rig.out, False, "contract")
        return chip.request_input(rig.out, BOTH, "contract")

    held = request(first)
    with pytest.raises(LineBusyError):
        request(second)
    held.release()
    request(second)


# --- Release -----------------------------------------------------------------------------------


def test_releasing_a_line_twice_is_a_no_op(rig, chip):
    out = chip.request_output(rig.out, False, "contract")
    inp = chip.request_input(rig.inp, BOTH, "contract")
    for line in (out, inp):
        line.release()
        line.release()


def test_a_released_line_refuses_every_use(rig, chip):
    out = chip.request_output(rig.out, False, "contract")
    inp = chip.request_input(rig.inp, BOTH, "contract")
    out.release()
    inp.release()
    with pytest.raises(GpioError):
        out.set(True)
    for use in (inp.value, lambda: inp.read_edges(0), inp.drain, inp.overflowed):
        with pytest.raises(GpioError):
            use()


def test_a_released_line_is_refused_before_a_bad_timeout_is_looked_at(rig, chip):
    inp = chip.request_input(rig.inp, BOTH, "contract")
    with pytest.raises(ValueError, match="timeout_ns"):
        inp.read_edges(-1)
    inp.release()
    with pytest.raises(GpioError):
        inp.read_edges(-1)


def test_closing_the_chip_releases_every_line_and_hands_out_no_more(rig, chip):
    out = chip.request_output(rig.out, True, "contract")
    inp = chip.request_input(rig.inp, BOTH, "contract")
    chip.close()
    with pytest.raises(GpioError):
        out.set(False)
    with pytest.raises(GpioError):
        inp.value()
    with pytest.raises(GpioError):
        chip.request_output(rig.out, False, "contract")
    chip.close()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_leaving_the_with_block_releases_the_lines_also_on_an_error_or_ctrl_c(rig, error):
    chip = rig.make_chip()
    with pytest.raises(error), chip:
        chip.request_output(rig.out, True, "contract")
        chip.request_input(rig.inp, BOTH, "contract")
        raise error
    with pytest.raises(GpioError):
        chip.request_output(rig.out, False, "contract")
    again = rig.make_chip()
    with again:
        again.request_output(rig.out, False, "contract")  # the line is free for the next process


# --- Inputs and edges --------------------------------------------------------------------------


def test_an_input_reports_the_level_of_its_pin(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    settle(rig)
    assert line.value() is False
    rig.drive(True)
    settle(rig)
    assert line.value() is True


def test_edges_come_in_order_numbered_one_after_another_and_stamped_on_the_clock(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    line.drain()
    before = rig.clock.now_ns()
    for level in (True, False, True):
        rig.drive(level)
    events = read(rig, line)
    after = rig.clock.now_ns()
    while len(events) < 3:
        events += read(rig, line)
    assert [e.edge for e in events] == [Edge.RISING, Edge.FALLING, Edge.RISING]
    assert [e.sequence for e in events] == [events[0].sequence + i for i in range(3)]
    stamps = [e.timestamp_ns for e in events]
    assert stamps == sorted(stamps)
    assert before <= stamps[0] and stamps[-1] <= max(after, rig.clock.now_ns())


def test_only_the_edges_asked_for_are_queued(rig, chip):
    line = chip.request_input(rig.inp, frozenset({Edge.RISING}), "contract")
    rig.drive(False)
    line.drain()
    for level in (True, False, True):
        rig.drive(level)
    events = read(rig, line)
    assert [e.edge for e in events] == [Edge.RISING, Edge.RISING]
    assert events[1].sequence == events[0].sequence + 1


def test_no_edges_are_queued_when_none_are_asked_for(rig, chip):
    line = chip.request_input(rig.inp, frozenset(), "contract")
    for level in (True, False, True):
        rig.drive(level)
    assert line.read_edges(0) == []
    assert line.value() is True


def test_a_wait_on_a_quiet_line_times_out_with_nothing(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    line.drain()
    assert line.read_edges(2_000_000) == []


def test_a_zero_timeout_polls(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    line.drain()
    assert line.read_edges(0) == []
    rig.drive(True)
    settle(rig)
    assert [e.edge for e in line.read_edges(0)] == [Edge.RISING]


def test_a_negative_timeout_is_refused(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    with pytest.raises(ValueError, match="timeout"):
        line.read_edges(-1)


# --- Overflow and drain ------------------------------------------------------------------------


def test_a_full_queue_flags_an_overflow_that_only_drain_clears(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    line.drain()
    for index in range(40):
        rig.drive(index % 2 == 0)
    settle(rig)
    events = line.read_edges(0)
    assert 0 < len(events) < 40, "a bounded queue keeps only the newest edges"
    assert line.overflowed() is True
    assert line.overflowed() is True, "reading does not forget a drop"
    line.drain()
    assert line.overflowed() is False
    rig.drive(True)  # the loop above ended low
    rig.drive(False)
    settle(rig)
    assert len(line.read_edges(0)) == 2
    assert line.overflowed() is False, "edges after a drain are not drops"


def test_drain_discards_what_is_queued_and_counts_it(rig, chip):
    line = chip.request_input(rig.inp, BOTH, "contract")
    rig.drive(False)
    line.drain()
    for level in (True, False, True):
        rig.drive(level)
    settle(rig)
    assert line.drain() == 3
    assert line.read_edges(0) == []
    assert line.drain() == 0
