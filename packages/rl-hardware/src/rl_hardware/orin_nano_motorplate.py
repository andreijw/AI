"""The MOTORplate on the Jetson Orin Nano's 40-pin header: the board check, the GPIO chip, the FRAME line
and the SPI device behind one ``with``, for the tools and programs that drive the real motors.

:func:`open_motorplate` gives an open :class:`~rl_hardware.motorplate.MotorPlate`::

    with exit_on_signals(MOTOR_SIGNALS), open_motorplate(MonotonicClock()) as plate:
        ...

Enter :func:`~rl_hardware.linux_gpio.exit_on_signals` first, as here: the plate has no failsafe, and
Ctrl-Z would leave its motors running. :func:`open_header` stops before the plate, for a caller that
opens it itself. Each refuses another board, then a FRAME line something holds (another process has the
plate), before the SPI device is opened; nothing is sent before that.

Standard library only; gpiod (the gpio extra) is imported when the chip is opened.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from rl_hardware.gpio import Clock, GpioChip, LineBusyError
from rl_hardware.linux_gpio import open_chip
from rl_hardware.linux_spi import LinuxSpiDevice
from rl_hardware.motorplate import CONSUMER, FRAME_PIN, MotorPlate
from rl_hardware.orin_nano_pins import CHIP_LABEL, COMPATIBLE_PATH, ORIN_NANO_HEADER, check_board
from rl_hardware.spi import SpiDevice

#: The plate's SPI controller and chip select on the header: ``/dev/spidev0.1``.
SPI_BUS, SPI_CS = 0, 1

OpenSpi = Callable[[int, int], SpiDevice]


class PlateHeader(NamedTuple):
    """What a plate on the header is opened with; the SPI device is the plate's to close."""

    chip: GpioChip
    spi: SpiDevice
    frame_offset: int


@contextmanager
def open_header(
    *,
    bus: int = SPI_BUS,
    cs: int = SPI_CS,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
    open_spi: OpenSpi = LinuxSpiDevice,
) -> Iterator[PlateHeader]:
    """The header's GPIO chip, open for the block, and the plate's SPI device.

    Raises:
        PinError: This is another board.
        LineBusyError: Something holds the FRAME line; the SPI device was not opened.
        GpioError, SpiError: The chip or the SPI device cannot be opened.
    """
    check_board(compatible_path)
    frame = ORIN_NANO_HEADER.by_header(FRAME_PIN).offset
    with open_chip(CHIP_LABEL, dev_dir=dev_dir) as chip:
        status = chip.line_status(frame)
        if status.used:
            raise LineBusyError(
                f"FRAME, pin {FRAME_PIN} (line {frame}), is held by "
                f"{status.consumer or 'something'}: another process has the plate. Stop it first "
                "(after kill -9 the kernel frees the line), then run this again."
            )
        yield PlateHeader(chip, open_spi(bus, cs), frame)


@contextmanager
def open_motorplate(
    clock: Clock,
    *,
    address: int = 0,
    consumer: str = CONSUMER,
    check_address: bool = True,
    dev_dir: str = "/dev",
    compatible_path: Path = COMPATIBLE_PATH,
    open_spi: OpenSpi = LinuxSpiDevice,
) -> Iterator[MotorPlate]:
    """The plate at ``address``, reset on opening, its motors stopped on leaving the block.

    Raises:
        MotorError: No MOTORplate answers at ``address`` (not with ``check_address=False``).
        PinError, GpioError, SpiError: As :func:`open_header`.
    """
    with (
        open_header(dev_dir=dev_dir, compatible_path=compatible_path, open_spi=open_spi) as header,
        MotorPlate.on_chip(
            header.chip,
            header.spi,
            clock,
            header.frame_offset,
            address=address,
            consumer=consumer,
            check_address=check_address,
        ) as plate,
    ):
        yield plate
