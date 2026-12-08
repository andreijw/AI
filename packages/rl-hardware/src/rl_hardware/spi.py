"""The interface an SPI device implements: full-duplex transfers, one chip select at a time.

A :class:`SpiDevice` is one chip select on one SPI controller, as Linux's ``/dev/spidevB.C`` is
(:class:`~rl_hardware.linux_spi.LinuxSpiDevice`, or :class:`~rl_hardware.fake_spi.FakeSpiDevice` in
tests). A transfer clocks ``tx`` out and returns the bytes clocked in at the same time, at the rate it
names, then holds the bus for ``delay_us`` before the chip select drops. A driver above it (the
MOTORplate's, :mod:`rl_hardware.motorplate`) frames commands its own way.

Standard library only, as :mod:`rl_hardware.gpio`.
"""

from typing import Protocol, Self, runtime_checkable


class SpiError(RuntimeError):
    """An SPI device could not be opened, refused a transfer, or is closed."""


@runtime_checkable
class SpiDevice(Protocol):
    """One chip select of an SPI controller, held open until closed."""

    def transfer(self, tx: bytes, *, speed_hz: int, delay_us: int = 0) -> bytes:
        """Send ``tx`` and return the ``len(tx)`` bytes received meanwhile.

        Args:
            tx: The bytes to send.
            speed_hz: The clock rate of this transfer.
            delay_us: How long to wait after the last byte before the chip select drops.

        Raises:
            SpiError: The transfer failed, or the device is closed.
        """
        ...

    def close(self) -> None:
        """Give the device back; later transfers raise :class:`SpiError`. Closing twice is harmless."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...
