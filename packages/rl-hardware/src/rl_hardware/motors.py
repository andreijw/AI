"""The interface a motor board implements: channels that take a signed duty.

A :class:`MotorBoard` (the fake, or a real board's backend) hands out :class:`MotorChannel` objects,
one per motor output, as :class:`~rl_hardware.gpio.GpioChip` hands out lines. A channel's duty is a
number in [-1, 1]: its size is the share of full power, its sign the direction (positive is the
board's forward). Which way a wheel turns for a positive duty depends on the wiring; the drive
corrects for that (:class:`~rl_hardware.drive.DriveParams`), never the board.

Standard library only, so the interface moves with the GPIO interface if the hardware code ever
leaves ``rl_navigation``'s company.
"""

from typing import Protocol, Self, runtime_checkable


class MotorError(RuntimeError):
    """A motor board or channel refused an operation, or is closed or released."""


class ChannelBusyError(MotorError):
    """A channel is already held, by this process or another."""


@runtime_checkable
class MotorChannel(Protocol):
    """One motor output of a board, held until released."""

    @property
    def index(self) -> int:
        """The channel's number on its board."""
        ...

    def set_duty(self, duty: float) -> None:
        """Drive the motor at ``duty``, in [-1, 1].

        Raises:
            ValueError: ``duty`` is outside [-1, 1] or not a number; nothing is written.
            MotorError: The channel has been released, or its board closed.
        """
        ...

    def release(self) -> None:
        """Stop the motor and give the channel back. Releasing twice is harmless."""
        ...


@runtime_checkable
class MotorBoard(Protocol):
    """A board with numbered motor channels."""

    def request_channel(self, index: int, consumer: str) -> MotorChannel:
        """Hold channel ``index``, its motor stopped.

        Args:
            index: The channel's number on the board.
            consumer: Who holds it, named in the error a second request gets.

        Raises:
            ValueError: The board has no channel ``index``.
            ChannelBusyError: Something already holds the channel.
            MotorError: The board is closed.
        """
        ...

    def close(self) -> None:
        """Stop and release every channel; later requests raise :class:`MotorError`."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...
