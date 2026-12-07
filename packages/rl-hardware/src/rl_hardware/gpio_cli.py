"""The header's pins and what holds them, and a blink on one of them.

A tool run as a module, imported by nothing::

    python -m rl_hardware.gpio_cli list
    python -m rl_hardware.gpio_cli blink --pin 29 --hz 2 --seconds 10

``list`` checks the board, opens the GPIO chip and prints each of the header's 40 pins: for a GPIO its
line offset, kernel name, board name, PWM controller and whether anything holds the line (the kernel,
or a process, and its name); for the others, what they are. It only asks the chip about each line and
requests none, so it can run on a robot that is using its pins. A line whose name on the chip is not the
name in the pin table is flagged: a table for another board, or a typo.

``blink`` is the one command that drives a pin, so it has no default pin: ``--pin`` (a header pin
number) and ``--hz`` are required. It checks the board, refuses a pin that is not a GPIO and a line
something already holds, then blinks an LED wired to that pin for ``--seconds`` and leaves it dark.
SIGTERM and SIGHUP end it as Ctrl-C does, with the LED dark and the line released.

Standard library only; gpiod (the gpio extra) is imported when the chip is opened.
"""

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

from rl_hardware.gpio import Clock, GpioError
from rl_hardware.led import Led, Pattern
from rl_hardware.linux_gpio import GpiodChip, MonotonicClock, exit_on_signals, open_chip
from rl_hardware.orin_nano_pins import CHIP_LABEL, COMPATIBLE_PATH, ORIN_NANO_HEADER, check_board
from rl_hardware.pin_map import PinMap

HEADER_PINS = 40
CONSUMER = "rl-hardware-gpio-cli"
INTERRUPTED = 130  # the shell's code for Ctrl-C


def render(pins: PinMap, chip: GpiodChip) -> str:
    """The table of every header pin, from the chip's information alone."""
    lines = [f"{'pin':>3}  {'line':>4}  {'kernel':<7} {'board':<11} {'pwm':<12} status"]
    for number in range(1, HEADER_PINS + 1):
        if number in pins.non_gpio:
            lines.append(f"{number:>3}  {'':>4}  {pins.non_gpio[number]}")
            continue
        pin = pins.by_header(number)
        status = chip.line_status(pin.offset)
        state = "free" if not status.used else f"used by {status.consumer or 'something'}"
        if status.name != pin.kernel_name:
            state += f"  NAME MISMATCH: the chip calls line {pin.offset} {status.name!r}"
        lines.append(
            f"{number:>3}  {pin.offset:>4}  {pin.kernel_name:<7} {pin.board_name:<11} "
            f"{pin.pwm_chip or '':<12} {state}"
        )
    return "\n".join(lines)


def _bounded(low: float, high: float, what: str) -> Callable[[str], float]:
    """An argparse type: a number strictly between ``low`` and ``high`` (NaN is neither)."""

    def parse(text: str) -> float:
        value = float(text)
        if not low < value < high:
            raise argparse.ArgumentTypeError(f"must be {what}, got {text!r}")
        return value

    return parse


_POSITIVE = _bounded(0, math.inf, "a positive finite number")
_FRACTION = _bounded(0, 1, "strictly between 0 and 1")


def _blink(args: argparse.Namespace, dev_dir: str, clock: Clock) -> int:
    pin = ORIN_NANO_HEADER.by_header(args.pin)
    cycles = max(1, round(args.seconds * args.hz))
    pattern = Pattern.blink(args.hz, args.duty, repeat=cycles)
    with open_chip(CHIP_LABEL, dev_dir=dev_dir) as chip:
        status = chip.line_status(pin.offset)
        if status.used:
            holder = status.consumer or "something"
            print(
                f"gpio_cli: pin {args.pin} (line {pin.offset}) is held by {holder}.",
                file=sys.stderr,
            )
            return 2
        print(
            f"Blinking pin {args.pin} (line {pin.offset}, {pin.kernel_name}) at {args.hz} Hz, "
            f"duty {args.duty}, {cycles} blinks"
            + (", active low" if args.active_low else "")
            + ".",
            flush=True,
        )
        try:
            with (
                exit_on_signals(),
                Led.on_chip(
                    chip,
                    pin.offset,
                    clock,
                    active_low=args.active_low,
                    consumer=CONSUMER,
                ) as led,
            ):
                led.play(pattern)
        except KeyboardInterrupt:
            print("interrupted: the LED is dark and the line released.", file=sys.stderr)
            return INTERRUPTED
    return 0


def main(
    argv: list[str] | None = None,
    *,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
    clock: Clock | None = None,
) -> int:
    """Run the tool; returns the exit code (0, 130 after Ctrl-C, or 2 when the board, the pin or the
    chip cannot be used). ``clock`` is what ``blink`` waits on (the monotonic clock if None), so that a
    test can give it a virtual one."""
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.gpio_cli", description="The GPIO header: list it, blink an LED."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every header pin, its line and what holds it (read-only)")
    blink = commands.add_parser("blink", help="blink an LED wired to one header pin")
    blink.add_argument("--pin", type=int, required=True, help="the header pin number (1-40)")
    blink.add_argument("--hz", type=_POSITIVE, required=True, help="blinks a second")
    blink.add_argument("--duty", type=_FRACTION, default=0.5, help="the share of a blink lit")
    blink.add_argument("--seconds", type=_POSITIVE, default=10.0, help="how long to blink")
    blink.add_argument("--active-low", action="store_true", help="the LED is lit by a low level")
    args = parser.parse_args(argv)
    try:
        check_board(compatible_path)
        if args.command == "blink":
            return _blink(args, dev_dir, clock or MonotonicClock())
        with open_chip(CHIP_LABEL, dev_dir=dev_dir) as chip:
            print(render(ORIN_NANO_HEADER, chip))
    except (GpioError, ValueError) as error:  # ValueError includes PinError
        print(f"gpio_cli: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
