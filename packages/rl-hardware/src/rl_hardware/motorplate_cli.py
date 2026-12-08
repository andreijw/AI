"""Find the MOTORplate on the header, stop its motors, and spin one wheel with the wheels lifted.

A tool run as a module, imported by nothing::

    python -m rl_hardware.motorplate_cli probe
    python -m rl_hardware.motorplate_cli stop
    python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.5 --seconds 10 --yes-wheels-lifted
    python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.4 --breakaway --yes-wheels-lifted

Both check the board, request the FRAME line (header pin 22) and open the SPI device (SPI0 chip select
1, ``/dev/spidev0.1``), then open the plate, which checks that it answers at ``--address`` and resets
it: every motor stops. ``probe`` then prints the plate's ID and hardware and firmware revisions; it
drives no motor, so it is the first thing to run on the robot, with the motor supply off. ``stop`` sends
STOP to all four motors and gives everything back: the recovery after a process that drove them was
killed, since the board keeps its last speed with no watchdog of its own.

``spin`` drives one channel for the spins ``rl_hardware.drive_calibration`` fits (TESTING.md ``MOT-2``):
it refuses to run without ``--yes-wheels-lifted``. It ramps the duty up from rest over ``--ramp`` seconds
(no full-duty start, whose stall current is the largest), holds it ``--settle`` seconds for the wheel to
reach its speed, then prints when to start counting revolutions, holds it ``--seconds`` more, prints when
to stop, and writes 0. The duty is written every 20 ms throughout, so a lost frame is put right at once.
``spin --breakaway`` steps the duty up from 0 by ``--step`` every ``--hold`` seconds towards ``--duty``,
printing each; press Ctrl-C the moment the wheel starts to turn, and it prints that duty, the wheel's
breakaway, and stops. Either way the motor is stopped when it ends.

A FRAME line something holds means another process has the plate: the tool says so and sends nothing.
SIGTERM and SIGHUP end it as Ctrl-C does, the motors stopped and the line released.

Standard library only; gpiod (the gpio extra) is imported when the chip is opened.
"""

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

from rl_hardware.cli_args import bounded
from rl_hardware.gpio import Clock, GpioError
from rl_hardware.linux_gpio import MonotonicClock, exit_on_signals, open_chip
from rl_hardware.linux_spi import LinuxSpiDevice
from rl_hardware.motorplate import MAX_ADDRESS, MotorPlate
from rl_hardware.motors import MotorChannel, MotorError
from rl_hardware.orin_nano_pins import CHIP_LABEL, COMPATIBLE_PATH, ORIN_NANO_HEADER, check_board
from rl_hardware.spi import SpiDevice, SpiError

FRAME_PIN = 22
PERIOD_NS = 20_000_000  # how often spin writes the duty
NS_PER_S = 1_000_000_000
MAX_SPIN_S = 60.0
SPIN_RAMP_S = 0.5
SPIN_SETTLE_S = 1.0
CONSUMER = "rl-hardware-motorplate-cli"
INTERRUPTED = 130  # the shell's code for Ctrl-C


def _duty(text: str) -> float:
    value = bounded(-1.0, 1.0, "in [-1, 1]", inclusive=True)(text)
    if value == 0.0:
        raise argparse.ArgumentTypeError("must not be 0")
    return value


def _spin_seconds(text: str) -> float:
    value = bounded(0.0, MAX_SPIN_S, f"in (0, {MAX_SPIN_S:g}]", inclusive=True)(text)
    if value == 0.0:
        raise argparse.ArgumentTypeError("must be more than 0")
    return value


_STEP = bounded(0.0, 0.5, "in (0, 0.5)")  # 0 would never reach the duty


def _open_linux_spi(bus: int, cs: int) -> SpiDevice:
    return LinuxSpiDevice(bus, cs)


def _hold(channel: MotorChannel, duty: float, seconds: float, clock: Clock) -> None:
    """Write ``duty`` every period for ``seconds``."""
    end = clock.now_ns() + round(seconds * NS_PER_S)
    deadline = clock.now_ns()
    while clock.now_ns() < end:
        channel.set_duty(duty)
        deadline += PERIOD_NS
        clock.sleep_ns(max(0, min(deadline, end) - clock.now_ns()))


def _spin(args: argparse.Namespace, plate: MotorPlate, clock: Clock) -> None:
    channel = plate.request_channel(args.channel, CONSUMER)
    steps = max(1, round(args.ramp * NS_PER_S / PERIOD_NS))
    for step in range(1, steps + 1):
        _hold(channel, args.duty * step / steps, PERIOD_NS / NS_PER_S, clock)
    _hold(channel, args.duty, args.settle, clock)
    print(
        f"Spinning channel {args.channel} at duty {args.duty:g}: count from now for {args.seconds:g} s.",
        flush=True,
    )
    _hold(channel, args.duty, args.seconds, clock)
    channel.set_duty(0.0)
    print("Now stop counting: the motor is stopped.", flush=True)


def _breakaway(args: argparse.Namespace, plate: MotorPlate, clock: Clock) -> None:
    channel = plate.request_channel(args.channel, CONSUMER)
    sign = math.copysign(1.0, args.duty)
    duty = 0.0  # the last duty written
    print("Press Ctrl-C the moment the wheel starts to turn.", flush=True)
    try:
        while abs(duty) + args.step <= abs(args.duty) + 1e-9:
            duty = round(duty + sign * args.step, 6)
            print(f"duty {duty:g}", flush=True)
            _hold(channel, duty, args.hold, clock)
    except KeyboardInterrupt:
        channel.set_duty(0.0)
        print(f"breakaway at duty {duty:g}: the motor is stopped.")
        return
    channel.set_duty(0.0)
    print(f"The wheel did not start up to duty {duty:g}: the motor is stopped.")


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
                if args.command == "spin":
                    (_breakaway if args.breakaway else _spin)(args, plate, clock)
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


def _spin_arguments(spin: argparse.ArgumentParser) -> None:
    spin.add_argument("--channel", type=int, choices=range(4), required=True, metavar="0-3")
    spin.add_argument(
        "--duty",
        type=_duty,
        required=True,
        help="the duty to spin at, or (--breakaway) to step towards: in [-1, 1], not 0",
    )
    spin.add_argument(
        "--seconds", type=_spin_seconds, help="how long to count, up to 60 s (not with --breakaway)"
    )
    spin.add_argument(
        "--yes-wheels-lifted",
        action="store_true",
        required=True,
        help="say that the robot's wheels are off the ground",
    )
    spin.add_argument("--ramp", type=_spin_seconds, help="seconds to ramp up from rest (0.5)")
    spin.add_argument("--settle", type=_spin_seconds, help="seconds before the count (1.0)")
    spin.add_argument("--breakaway", action="store_true", help="step the duty up from 0 instead")
    spin.add_argument("--step", type=_STEP, default=0.01, help="the breakaway's duty step")
    spin.add_argument(
        "--hold", type=_spin_seconds, default=0.5, help="seconds at each breakaway step"
    )


def _check_spin(args: argparse.Namespace, spin: argparse.ArgumentParser) -> None:
    """Refuse what argparse cannot: a count without --seconds, or a breakaway given options it
    would ignore; then fill in the spin's defaults."""
    counted = {"--seconds": args.seconds, "--ramp": args.ramp, "--settle": args.settle}
    if args.breakaway:
        given = [option for option, value in counted.items() if value is not None]
        if given:
            spin.error(f"--breakaway steps the duty instead of spinning: drop {', '.join(given)}")
    elif args.seconds is None:
        spin.error("the following arguments are required: --seconds")
    args.ramp = SPIN_RAMP_S if args.ramp is None else args.ramp
    args.settle = SPIN_SETTLE_S if args.settle is None else args.settle


def main(
    argv: list[str] | None = None,
    *,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
    clock: Clock | None = None,
    open_spi: Callable[[int, int], SpiDevice] = _open_linux_spi,
) -> int:
    """Run the tool; returns the exit code (0, 130 after a Ctrl-C other than the one that ends a
    breakaway, or 2 when the board, the line, the SPI device or the plate cannot be used). ``clock``
    and ``open_spi`` let a test give it a virtual clock and a simulated plate."""
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.motorplate_cli",
        description="The Pi-Plates MOTORplate on the header: find it, stop its motors.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("probe", "the plate's ID and revisions; drives no motor"),
        ("stop", "reset the plate and stop all four motors"),
        ("spin", "spin one wheel, the wheels lifted: for counting revolutions, or its breakaway"),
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
        if name == "spin":
            _spin_arguments(command)
    args = parser.parse_args(argv)
    if args.command == "spin":
        _check_spin(args, commands.choices["spin"])
    try:
        check_board(compatible_path)
        return _run(args, dev_dir, clock or MonotonicClock(), open_spi)
    except (GpioError, SpiError, MotorError, ValueError) as error:  # ValueError includes PinError
        print(f"motorplate_cli: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
