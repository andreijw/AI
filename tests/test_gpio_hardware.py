"""The robot's own GPIO chip, through the libgpiod backend (TESTING.md GPIO-1 and GPIO-3).

This machine is the robot, so nothing here runs unless asked. With ``RL_GPIO_HARDWARE=1`` the tests read
chip and line information and request nothing. With also ``RL_GPIO_LED_PIN`` and ``RL_GPIO_LOOPBACK_PIN``
(header pin numbers of an LED, or just its wire, and a jumper from it to a second pin) the tests drive
the first pin and listen on the second. They are the only tests that ever request an output line.
"""

import os
import statistics
import time

import pytest

from rl_hardware.gpio import Edge
from rl_hardware.linux_gpio import MonotonicClock, open_chip
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER, check_board
from tests.helpers import (
    GPIO_HARDWARE_ENV,
    GPIO_LED_PIN_ENV,
    GPIO_LOOPBACK_PIN_ENV,
    NEEDS_GPIO_HARDWARE_REASON,
    NEEDS_GPIO_WIRING_REASON,
    needs_gpio_hardware,
    needs_gpio_wiring,
    wired_header_pins,
)

BOTH = frozenset({Edge.RISING, Edge.FALLING})


def test_ci_has_no_gpio_hardware():
    """CI has no robot: none of the variables that switch the hardware tests on may be set there, or
    they would run (and fail) instead of skipping."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip("only asserted on CI")
    for name in (GPIO_HARDWARE_ENV, GPIO_LED_PIN_ENV, GPIO_LOOPBACK_PIN_ENV):
        assert name not in os.environ, f"{name} is set on CI"


def test_the_skip_reasons_say_what_to_set():
    assert GPIO_HARDWARE_ENV in NEEDS_GPIO_HARDWARE_REASON
    assert GPIO_LED_PIN_ENV in NEEDS_GPIO_WIRING_REASON
    assert GPIO_LOOPBACK_PIN_ENV in NEEDS_GPIO_WIRING_REASON


def test_the_wired_pins_must_be_two_different_header_numbers(monkeypatch):
    monkeypatch.setenv(GPIO_LED_PIN_ENV, "7")
    monkeypatch.setenv(GPIO_LOOPBACK_PIN_ENV, "12")
    assert wired_header_pins() == (7, 12)
    monkeypatch.setenv(GPIO_LOOPBACK_PIN_ENV, "7")
    with pytest.raises(ValueError, match="different"):
        wired_header_pins()
    monkeypatch.setenv(GPIO_LOOPBACK_PIN_ENV, "pin12")
    with pytest.raises(
        ValueError, match=f"{GPIO_LOOPBACK_PIN_ENV} must be a header pin number, got 'pin12'"
    ):
        wired_header_pins()


# --- Read-only: nothing is requested -----------------------------------------------------------


@needs_gpio_hardware
def test_this_is_the_board_the_pin_table_describes():
    assert check_board().startswith("nvidia,p3")


@needs_gpio_hardware
def test_the_main_chip_is_found_by_its_label_and_has_164_lines():
    with open_chip(CHIP_LABEL) as chip:
        assert (chip.label, chip.num_lines) == (CHIP_LABEL, 164)
        assert chip.clock_id == MonotonicClock().clock_id


@needs_gpio_hardware
def test_every_header_pins_kernel_name_is_the_name_the_chip_gives_its_line():
    with open_chip(CHIP_LABEL) as chip:
        wrong = {
            pin.header_pin: (pin.kernel_name, chip.line_status(pin.offset).name)
            for pin in ORIN_NANO_HEADER.pins
            if chip.line_status(pin.offset).name != pin.kernel_name
        }
    assert wrong == {}, "header pin: (table, chip)"


# --- Wired: the first pin drives, the second listens -------------------------------------------


def wired_pins():
    led, loop = wired_header_pins()
    return ORIN_NANO_HEADER.by_header(led), ORIN_NANO_HEADER.by_header(loop)


@needs_gpio_hardware
@needs_gpio_wiring
def test_the_loopback_gives_kernel_stamped_edges_and_the_period_is_reported(capsys):
    """GPIO-3: toggle the first pin every 125 ms (a 4 Hz square wave, 2 Hz blink periods) from Python and
    read the second pin's edges. The kernel's stamps are on CLOCK_MONOTONIC, between the clock's reading
    before the first toggle and after the last, and their spacing is what the pin really did."""
    led, loop = wired_pins()
    toggles = 41
    with open_chip(CHIP_LABEL) as chip:
        listener = chip.request_input(loop.offset, BOTH, "rl-hardware-test-listen")
        driver = chip.request_output(led.offset, False, "rl-hardware-test-drive")
        listener.drain()
        clock = MonotonicClock()
        start = clock.now_ns()
        for index in range(toggles):
            clock.sleep_ns(max(0, start + (index + 1) * 125_000_000 - clock.now_ns()))
            driver.set(index % 2 == 0)
        end = clock.now_ns()
        events = []
        while len(events) < toggles:
            batch = listener.read_edges(200_000_000)
            if not batch:
                break
            events.extend(batch)
        driver.set(False)
    assert len(events) == toggles, "an edge was lost or never came"
    stamps = [e.timestamp_ns for e in events]
    assert stamps == sorted(stamps) and start <= stamps[0] and stamps[-1] <= end + 50_000_000
    assert [e.edge for e in events[:4]] == [Edge.RISING, Edge.FALLING] * 2
    assert [e.sequence for e in events] == list(
        range(events[0].sequence, events[0].sequence + toggles)
    )
    steps_ms = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:], strict=False)]
    mean, spread = statistics.mean(steps_ms), statistics.stdev(steps_ms)
    with capsys.disabled():
        print(
            f"\nGPIO-3 loopback: {toggles} edges, step mean {mean:.3f} ms, std {spread:.3f} ms, "
            f"min {min(steps_ms):.3f} ms, max {max(steps_ms):.3f} ms (125 ms asked)"
        )
    assert abs(mean - 125.0) < 2.0
    assert time.monotonic_ns() >= end
