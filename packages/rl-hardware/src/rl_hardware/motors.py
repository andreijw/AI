"""The interface a motor board implements (channels that take a signed duty), and what a command
source needs of a drive (:class:`Commands`, :class:`DriveLike`, :class:`Halts`).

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


@runtime_checkable
class Commands(Protocol):
    """What the runner needs of a drive to command it (every source asks the runner, through its
    step's outputs): :class:`~rl_hardware.drive.DifferentialDrive` is one."""

    def command(self, v: float, omega: float) -> None:
        """Drive at forward speed ``v`` (m/s) and turn rate ``omega`` (rad/s); ignored while halted."""
        ...

    def halt(self) -> object:
        """Stop the motors now and ignore commands until :meth:`resume`; any return value is
        ignored."""
        ...

    def resume(self) -> None:
        """End a halt; the robot stays still until the next command."""
        ...


@runtime_checkable
class Halts(Protocol):
    """What a source that only stops the drive needs of it (the voice listener, which halts at once
    from its own thread and leaves driving to the loop): :class:`~rl_hardware.drive.DifferentialDrive`
    is one, and its halt is safe from any thread."""

    def halt(self) -> object:
        """Stop the motors now and ignore commands until a resume; any return value is ignored."""
        ...


@runtime_checkable
class DriveLike(Commands, Protocol):
    """A drive whose halt can be seen: what a source that must not release another's halt needs."""

    def halt(self) -> bool:
        """Stop the motors now and ignore commands until :meth:`resume`; returns whether this call
        set the latch (False when the drive was already halted)."""
        ...

    @property
    def halted(self) -> bool:
        """Whether a halt holds until a resume."""
        ...
