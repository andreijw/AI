"""Find the MOTORplate on the header, and stop its motors.

A tool run as a module, imported by nothing::

    python -m rl_hardware.motorplate_cli probe
    python -m rl_hardware.motorplate_cli stop

Both check the board, request the FRAME line (header pin 22) and open the SPI device (SPI0 chip select
1, ``/dev/spidev0.1``), then open the plate, which checks that it answers at ``--address`` and resets
it: every motor stops. ``probe`` then prints the plate's ID and hardware and firmware revisions; it
drives no motor, so it is the first thing to run on the robot, with the motor supply off. ``stop`` sends
STOP to all four motors and gives everything back: the recovery after a process that drove them was
killed, since the board keeps its last speed with no watchdog of its own.

A FRAME line something holds means another process has the plate: the tool says so and sends nothing.
SIGTERM and SIGHUP end it as Ctrl-C does, the motors stopped and the line released.

Standard library only; gpiod (the gpio extra) is imported when the chip is opened.
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from rl_hardware.gpio import Clock, GpioError
from rl_hardware.linux_gpio import MonotonicClock, exit_on_signals, open_chip
from rl_hardware.linux_spi import LinuxSpiDevice
from rl_hardware.motorplate import MAX_ADDRESS, MotorPlate
from rl_hardware.motors import MotorError
from rl_hardware.orin_nano_pins import CHIP_LABEL, COMPATIBLE_PATH, ORIN_NANO_HEADER, check_board
from rl_hardware.spi import SpiDevice, SpiError

FRAME_PIN = 22
CONSUMER = "rl-hardware-motorplate-cli"
INTERRUPTED = 130  # the shell's code for Ctrl-C


def _open_linux_spi(bus: int, cs: int) -> SpiDevice:
    return LinuxSpiDevice(bus, cs)


def _run(
    args: argparse.Namespace,
    dev_dir: str,
    clock: Clock,
    open_spi: Callable[[int, int], SpiDevice],
) -> int:
    frame = ORIN_NANO_HEADER.by_header(FRAME_PIN)
    where = f"/dev/spidev{args.bus}.{args.cs}, FRAME on pin {FRAME_PIN} (line {frame.offset})"
    with open_chip(CHIP_LABEL, dev_dir=dev_dir) as chip:
        status = chip.line_status(frame.offset)
        if status.used:
            holder = status.consumer or "something"
            print(
                f"motorplate_cli: FRAME, pin {FRAME_PIN} (line {frame.offset}), is held by {holder}: "
                "another process has the plate. Stop it first (after kill -9 the kernel frees the "
                "line), then run this again.",
                file=sys.stderr,
            )
            return 2
        spi = open_spi(args.bus, args.cs)
        try:
            with (
                exit_on_signals(),
                MotorPlate.on_chip(
                    chip, spi, clock, frame.offset, address=args.address, consumer=CONSUMER
                ) as plate,
            ):
                if args.command == "probe":
                    info = plate.info()
                    print(
                        f"MOTORplate at address {info.address}: ID {info.ident!r}, hardware "
                        f"{info.hardware}, firmware {info.firmware}; {where}. Reset: its motors are "
                        "stopped."
                    )
            if args.command == "stop":
                print(f"MOTORplate at address {args.address}: all four motors stopped; {where}.")
        except KeyboardInterrupt:
            print(
                "interrupted: the FRAME line and the SPI device are given back; run stop if a motor "
                "may still be running.",
                file=sys.stderr,
            )
            return INTERRUPTED
    return 0


def main(
    argv: list[str] | None = None,
    *,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
    clock: Clock | None = None,
    open_spi: Callable[[int, int], SpiDevice] = _open_linux_spi,
) -> int:
    """Run the tool; returns the exit code (0, 130 after Ctrl-C, or 2 when the board, the line, the
    SPI device or the plate cannot be used). ``clock`` and ``open_spi`` let a test give it a virtual
    clock and a simulated plate."""
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.motorplate_cli",
        description="The Pi-Plates MOTORplate on the header: find it, stop its motors.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("probe", "the plate's ID and revisions; drives no motor"),
        ("stop", "reset the plate and stop all four motors"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument(
            "--address",
            type=int,
            choices=range(MAX_ADDRESS + 1),
            default=0,
            metavar="0-7",
            help="the plate's jumpered address (default 0)",
        )
        command.add_argument(
            "--bus", type=int, choices=(0, 1), default=0, help="the SPI controller (default 0)"
        )
        command.add_argument(
            "--cs", type=int, choices=(0, 1), default=1, help="the chip select (default 1)"
        )
    args = parser.parse_args(argv)
    try:
        check_board(compatible_path)
        return _run(args, dev_dir, clock or MonotonicClock(), open_spi)
    except (GpioError, SpiError, MotorError, ValueError) as error:  # ValueError includes PinError
        print(f"motorplate_cli: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
