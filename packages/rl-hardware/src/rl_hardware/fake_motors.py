"""A motor board in memory: records every duty written, refuses what a real board would.

:class:`FakeMotorBoard` implements :class:`~rl_hardware.motors.MotorBoard` on any
:class:`~rl_hardware.gpio.Clock` (a :class:`~rl_hardware.fake_gpio.VirtualClock` in tests), so the
drive's tests check the duties it writes and when, without a board. It also guards the drive: a
duty outside [-1, 1] or not a number is refused, so a bug above it cannot reach a motor. Not
thread-safe, like the fake GPIO chip.

Standard library and :mod:`rl_hardware.gpio` / :mod:`rl_hardware.motors` only.
"""

import math
from typing import NamedTuple, Self

from rl_hardware.gpio import Clock
from rl_hardware.motors import ChannelBusyError, MotorError


class DutyWrite(NamedTuple):
    """One duty written to a channel, at the clock's time."""

    time_ns: int
    channel: int
    duty: float


class FakeMotorChannel:
    """A channel of a :class:`FakeMotorBoard`; implements :class:`~rl_hardware.motors.MotorChannel`."""

    def __init__(self, board: "FakeMotorBoard", index: int) -> None:
        self._board = board
        self._index = index
        self._released = False

    @property
    def index(self) -> int:
        return self._index

    def set_duty(self, duty: float) -> None:
        if self._released:
            raise MotorError(f"Motor channel {self._index} has been released.")
        if not (math.isfinite(duty) and -1.0 <= duty <= 1.0):
            raise ValueError(f"A motor duty must be a number in [-1, 1], got {duty!r}.")
        self._board._write(self._index, float(duty))

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._board._release(self._index)


class FakeMotorBoard:
    """A board with ``channels`` motor outputs, every write recorded in :attr:`writes`.

    Args:
        clock: Stamps the writes.
        channels: How many channels the board has, numbered from 0.
    """

    def __init__(self, clock: Clock, channels: int = 4) -> None:
        self._clock = clock
        self._channels = channels
        self._duties = [0.0] * channels
        self._holders: dict[int, str] = {}
        self._held: dict[int, FakeMotorChannel] = {}
        self._closed = False
        #: Every duty written, in order.
        self.writes: list[DutyWrite] = []

    @property
    def held(self) -> frozenset[int]:
        """The channels held now."""
        return frozenset(self._held)

    def duty(self, index: int) -> float:
        """The duty channel ``index`` is at now; 0 for one never written or released."""
        return self._duties[index]

    def request_channel(self, index: int, consumer: str) -> FakeMotorChannel:
        if self._closed:
            raise MotorError("The motor board is closed.")
        if not 0 <= index < self._channels:
            raise ValueError(
                f"The board has channels 0 to {self._channels - 1}, not channel {index}."
            )
        if index in self._holders:
            raise ChannelBusyError(f"Motor channel {index} is held by {self._holders[index]!r}.")
        channel = FakeMotorChannel(self, index)
        self._holders[index] = consumer
        self._held[index] = channel
        return channel

    def _write(self, index: int, duty: float) -> None:
        self._duties[index] = duty
        self.writes.append(DutyWrite(self._clock.now_ns(), index, duty))

    def _release(self, index: int) -> None:
        if self._duties[index] != 0.0:
            self._write(index, 0.0)
        del self._holders[index]
        del self._held[index]

    def close(self) -> None:
        for channel in list(self._held.values()):
            channel.release()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
