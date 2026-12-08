"""An SPI device through Linux's spidev driver, with the standard library alone.

:class:`LinuxSpiDevice` opens ``/dev/spidev<bus>.<cs>``, sets SPI mode 0 and 8-bit words (and reads
both back), and makes each transfer one ``SPI_IOC_MESSAGE(1)`` ioctl, as py-spidev's ``xfer`` does: the
chip select is held for the transfer and drops after its delay. The request is built by hand from
``linux/spi/spidev.h`` (:class:`SpiTransfer`, 32 bytes), so no compiled package (``spidev``) is
needed. ``fcntl`` is imported when a device is opened, so the module
imports on Windows, where there is no spidev.

On the Jetson Orin Nano the header's SPI pins must be muxed to SPI with ``jetson-io``, and the device
files belong to the ``gpio`` group.

Standard library and :mod:`rl_hardware.spi` only.
"""

import ctypes
import os
from typing import Any, Self

from rl_hardware.spi import SpiError

# _IOW('k', 0, char[32]), _IOW('k', 1, __u8), _IOR('k', 1, __u8), and the same for bits per word (3).
SPI_IOC_MESSAGE_1 = 0x40206B00
SPI_IOC_WR_MODE = 0x40016B01
SPI_IOC_RD_MODE = 0x80016B01
SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
SPI_IOC_RD_BITS_PER_WORD = 0x80016B03
MODE = 0
BITS_PER_WORD = 8


class SpiTransfer(ctypes.Structure):
    """``struct spi_ioc_transfer`` of ``linux/spi/spidev.h``."""

    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("word_delay_usecs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class LinuxSpiDevice:
    """Chip select ``cs`` of SPI controller ``bus``; implements :class:`~rl_hardware.spi.SpiDevice`.

    Args:
        bus: The controller's number (``/dev/spidev<bus>.<cs>``).
        cs: The chip select's number.
        dev_dir: Where the device files are.

    Raises:
        SpiError: The device is missing, may not be opened, is not an SPI device, or does not keep mode 0
            with 8-bit words. The message says what to do.
    """

    def __init__(self, bus: int, cs: int, *, dev_dir: str = "/dev") -> None:
        import fcntl  # noqa: PLC0415 - Linux only; the module imports anywhere

        self._fcntl: Any = fcntl
        self.path = os.path.join(dev_dir, f"spidev{bus}.{cs}")
        try:
            self._fd: int | None = os.open(self.path, os.O_RDWR)
        except FileNotFoundError as error:
            raise SpiError(
                f"{self.path} does not exist: check that the spidev module is loaded "
                "(sudo modprobe spidev), and that the controller is enabled in the device tree."
            ) from error
        except PermissionError as error:
            raise SpiError(
                f"{self.path} may not be opened: join the gpio group (sudo usermod -aG gpio $USER), "
                "then log in again."
            ) from error
        try:
            self._set(SPI_IOC_WR_MODE, SPI_IOC_RD_MODE, MODE, "mode")
            self._set(
                SPI_IOC_WR_BITS_PER_WORD, SPI_IOC_RD_BITS_PER_WORD, BITS_PER_WORD, "bits per word"
            )
        except BaseException:
            self.close()
            raise

    def _set(self, write: int, read: int, value: int, name: str) -> None:
        try:
            self._fcntl.ioctl(self._fd, write, bytes([value]))
            back = bytearray(1)
            self._fcntl.ioctl(self._fd, read, back, True)
        except OSError as error:
            raise SpiError(f"{self.path} is not an SPI device ({error.strerror}).") from error
        if back[0] != value:
            raise SpiError(f"{self.path} keeps {name} {back[0]}, not {value}.")

    def transfer(self, tx: bytes, *, speed_hz: int, delay_us: int = 0) -> bytes:
        if self._fd is None:
            raise SpiError(f"{self.path} is closed.")
        if not tx:
            return b""
        out = ctypes.create_string_buffer(bytes(tx), len(tx))
        into = ctypes.create_string_buffer(len(tx))
        request = SpiTransfer(
            tx_buf=ctypes.addressof(out),
            rx_buf=ctypes.addressof(into),
            len=len(tx),
            speed_hz=speed_hz,
            delay_usecs=delay_us,
            bits_per_word=BITS_PER_WORD,
        )
        try:
            self._fcntl.ioctl(self._fd, SPI_IOC_MESSAGE_1, request, True)
        except OSError as error:
            raise SpiError(f"A transfer on {self.path} failed: {error.strerror}.") from error
        return into.raw  # out and into stay alive to here: the kernel read and wrote them

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
