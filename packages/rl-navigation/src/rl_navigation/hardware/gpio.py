"""A small GPIO interface: lines on a chip, held from request until release, with timestamped edges.

A driver talks to these protocols only, so it runs unchanged on the fake backend
(:mod:`rl_navigation.hardware.fake_gpio`) and on a real one. Standard library only, and nothing of
``rl_navigation``, so the module can move to a distribution of its own by a rename.

**One clock domain.** A chip's edge timestamps and its :class:`Clock` count on the same clock, named
by ``clock_id``; a driver compares the two ids and refuses a mismatch rather than mixing domains. On
Linux's GPIO character device that clock is ``CLOCK_MONOTONIC`` (the v1 uAPI's from Linux 5.7; v2
lets the request choose), which a backend asks for and asserts.

**Edges come in batches.** :meth:`InputLine.read_edges` waits up to a timeout and returns every
event queued by then. That fits both libgpiod Python APIs without an adapter in the driver: 1.6
waits with ``event_wait`` and reads with ``event_read`` or ``event_read_multiple``, 2.x waits with
``wait_edge_events`` and reads a batch with ``read_edge_events``.

**Queues are bounded.** The kernel queues a few events (v1: 16 per line, dropping the new event
when full; v2: by default 16 per line in a buffer shared by the request, dropping the oldest). v2
numbers each line's events (``line_seqno``), so a gap is a drop; v1 does not report drops, so a
backend infers one when a read returns the queue's capacity. Either way it is
:meth:`InputLine.overflowed`.

Lines are named by their offset on the chip; header pin numbers and board names belong to a pin map
above this interface.
"""

from enum import Enum
from typing import NamedTuple, Protocol, Self, runtime_checkable


class GpioError(RuntimeError):
    """A GPIO operation that cannot be done: a released line, or a closed chip."""


class LineBusyError(GpioError):
    """A line requested while another request holds it."""


class Edge(Enum):
    """The direction of a level change on an input line."""

    RISING = "rising"
    FALLING = "falling"


class EdgeEvent(NamedTuple):
    """One edge on an input line.

    Attributes:
        edge: Rising or falling.
        timestamp_ns: When it happened, in nanoseconds on the chip's clock (``clock_id``).
        sequence: The line's count of edges so far, from 1, dropped ones included, so a gap
            between two events read means events were lost. A v2 backend fills it from the event's
            ``line_seqno`` (``seqno`` counts across the request's lines).
    """

    edge: Edge
    timestamp_ns: int
    sequence: int


@runtime_checkable
class Clock(Protocol):
    """The time a driver waits on, in the same domain as its chip's edge timestamps."""

    @property
    def clock_id(self) -> str:
        """Which clock this is; equal ids mean timestamps compare."""
        ...

    def now_ns(self) -> int:
        """The time now, in nanoseconds."""
        ...

    def sleep_ns(self, duration_ns: int) -> None:
        """Wait at least ``duration_ns`` nanoseconds."""
        ...


@runtime_checkable
class OutputLine(Protocol):
    """A line this process drives."""

    @property
    def offset(self) -> int:
        """The line's offset on its chip."""
        ...

    def set(self, value: bool) -> None:
        """Drive the line high (True) or low (False).

        Raises:
            GpioError: The line has been released.
        """
        ...

    def release(self) -> None:
        """Give the line back to the chip; it may be requested again. Releasing twice is a no-op."""
        ...


@runtime_checkable
class InputLine(Protocol):
    """A line this process reads, with edge events queued by the kernel (or the fake)."""

    @property
    def offset(self) -> int:
        """The line's offset on its chip."""
        ...

    def value(self) -> bool:
        """The line's level now."""
        ...

    def read_edges(self, timeout_ns: int) -> list[EdgeEvent]:
        """Wait up to ``timeout_ns`` for an edge, then return every queued one, oldest first.

        Returns at once with what is queued if anything is; returns an empty list on timeout.

        Raises:
            GpioError: The line has been released.
        """
        ...

    def drain(self) -> int:
        """Discard every queued event without waiting, clear :meth:`overflowed`, and return how
        many were discarded."""
        ...

    def overflowed(self) -> bool:
        """Whether events were dropped because the queue was full, since the last :meth:`drain`."""
        ...

    def release(self) -> None:
        """Give the line back to the chip; it may be requested again. Releasing twice is a no-op."""
        ...


@runtime_checkable
class GpioChip(Protocol):
    """A GPIO chip that hands out lines. Lines are held from request until released or the chip is
    closed; as a context manager the chip closes on leaving the block, also after an exception."""

    @property
    def clock_id(self) -> str:
        """The clock its edge timestamps count on."""
        ...

    def request_output(self, offset: int, initial: bool, consumer: str) -> OutputLine:
        """Hold ``offset`` as an output at level ``initial``, labelled ``consumer``.

        Raises:
            LineBusyError: The line is already held.
            GpioError: The chip is closed.
        """
        ...

    def request_input(self, offset: int, edges: frozenset[Edge], consumer: str) -> InputLine:
        """Hold ``offset`` as an input that queues the ``edges`` it is asked for.

        Raises:
            LineBusyError: The line is already held.
            GpioError: The chip is closed.
        """
        ...

    def close(self) -> None:
        """Release every line the chip holds; it hands out no more."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...
