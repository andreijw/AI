"""An SPI device in memory on a virtual clock: records every transfer, answers through a peer.

:class:`FakeSpiDevice` implements :class:`~rl_hardware.spi.SpiDevice` on a
:class:`~rl_hardware.fake_gpio.VirtualClock`. Each transfer is recorded (:attr:`FakeSpiDevice.transfers`)
with the time it started and ended, and moves the clock on by the time the bytes take at its rate plus
its delay, so a driver's waits and its transfers add up as on the bus. What comes back is the
connected peer's answer (a simulated device, :meth:`FakeSpiDevice.connect`), or 0xFF for every byte
when nothing is connected: a MISO line nobody drives reads high. :meth:`FakeSpiDevice.fail_next`
makes the next transfer raise, as a broken bus would.

Standard library and :mod:`rl_hardware.spi` / :mod:`rl_hardware.fake_gpio` only.
"""

import math
from collections.abc import Callable
from typing import NamedTuple, Self

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.spi import SpiError


class Transfer(NamedTuple):
    """One transfer: what was sent, at what rate and delay, from when to when (virtual time)."""

    time_ns: int
    end_ns: int
    tx: bytes
    speed_hz: int
    delay_us: int


class FakeSpiDevice:
    """A fake SPI chip select; see the module docstring.

    Args:
        clock: The virtual clock its transfers take time on.
    """

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.transfers: list[Transfer] = []
        self.closed = False
        self.peer: Callable[[bytes], bytes] | None = None  # what answers; a test may wrap it
        self._failure: Exception | None = None

    def connect(self, peer: Callable[[bytes], bytes]) -> None:
        """Answer every transfer with ``peer(tx)``, which must return as many bytes."""
        self.peer = peer

    def fail_next(self, error: Exception) -> None:
        """Raise ``error`` from the next transfer instead of sending it."""
        self._failure = error

    def transfer(self, tx: bytes, *, speed_hz: int, delay_us: int = 0) -> bytes:
        if self.closed:
            raise SpiError("The SPI device is closed.")
        if self._failure is not None:
            error, self._failure = self._failure, None
            raise error
        start = self.clock.now_ns()
        rx = self.peer(bytes(tx)) if self.peer is not None else b"\xff" * len(tx)
        if len(rx) != len(tx):
            raise AssertionError(f"The peer answered {len(rx)} bytes to {len(tx)}.")
        self.clock.sleep_ns(math.ceil(len(tx) * 8 * 1e9 / speed_hz) + delay_us * 1_000)
        self.transfers.append(Transfer(start, self.clock.now_ns(), bytes(tx), speed_hz, delay_us))
        return rx

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
