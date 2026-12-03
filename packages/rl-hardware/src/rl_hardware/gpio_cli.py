"""The header's pins and what holds them, read-only.

A tool run as a module, imported by nothing::

    python -m rl_hardware.gpio_cli list

It checks the board, opens the GPIO chip and prints each of the header's 40 pins: for a GPIO its line
offset, kernel name, board name, PWM controller and whether anything holds the line (the kernel, or a
process, and its name); for the others, what they are. It only asks the chip about each line and
requests none, so it can run on a robot that is using its pins. A line whose name on the chip is not the
name in the pin table is flagged: a table for another board, or a typo.

Standard library only; gpiod (the gpio extra) is imported when the chip is opened.
"""

import argparse
import sys
from pathlib import Path

from rl_hardware.gpio import GpioError
from rl_hardware.linux_gpio import GpiodChip, open_chip
from rl_hardware.orin_nano_pins import CHIP_LABEL, COMPATIBLE_PATH, ORIN_NANO_HEADER, check_board
from rl_hardware.pin_map import PinError, PinMap

HEADER_PINS = 40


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


def main(
    argv: list[str] | None = None,
    *,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
) -> int:
    """Run the tool; returns the exit code (0, or 2 when the board or the chip cannot be used)."""
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.gpio_cli", description="Read-only view of the GPIO header."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every header pin, its line and what holds it")
    parser.parse_args(argv)
    try:
        check_board(compatible_path)
        with open_chip(CHIP_LABEL, dev_dir=dev_dir) as chip:
            print(render(ORIN_NANO_HEADER, chip))
    except (PinError, GpioError) as error:
        print(f"gpio_cli: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
