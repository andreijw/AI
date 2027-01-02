"""A fake GPIO backend on a virtual clock, for testing drivers without hardware or waiting.

:class:`VirtualClock` keeps virtual time and a queue of scheduled actions; nothing sleeps. Time moves
only when a caller waits: :meth:`VirtualClock.sleep_ns`, or :meth:`FakeInputLine.read_edges`, which
runs the clock to the next queued edge or to its timeout, whichever comes first.

:class:`FakeChip` implements :class:`~rl_hardware.gpio.GpioChip` on that clock. It
records every write with its virtual time (:attr:`FakeChip.writes`) and every request
(:attr:`FakeChip.requested`), tells listeners about writes (:meth:`FakeChip.listen`), and lets a
simulated device set an input's level (:meth:`FakeChip.drive`), which queues an edge on a line
watching for it. Each input line's queue is bounded (16 deep by default). A full queue flags
:meth:`FakeInputLine.overflowed` and drops the new edge, as Linux's v1 GPIO uAPI does, or with
``drop_oldest`` the oldest queued one, as v2 does. Either way a dropped edge still uses up a
sequence number, so the gap shows the loss (v2's ``line_seqno``; v1 reports no drops, which its
backend infers). v2's buffer is shared by every line of one request; the fake keeps one per line.

Edge timestamps pass through a :class:`TimestampModel`: exact, ``kernel`` (stamped in the interrupt,
Gaussian jitter) or ``userspace`` (stamped when a thread notices, later by an exponential delay).
Both spreads are **placeholders** until measured with a loopback on the robot. A line's stamps never
go backwards (each is at least the one before), as the kernel stamps a line's events in the order
they happen; a late stamp is also when the edge becomes readable, so edges are read in order and a
read never returns an event stamped after the clock's now.

Standard library only, and nothing of ``rl_navigation``, as :mod:`~rl_hardware.gpio`.
"""

import heapq
import itertools
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, Protocol, Self

from rl_hardware.gpio import Edge, EdgeEvent, GpioError, LineBusyError

# The v1 uAPI's per-line kernel event FIFO, 16 events (Linux drivers/gpio/gpiolib-cdev.c; v2's
# default buffer is 16 per line of a request, shared by the request). To confirm on the target kernel.
KERNEL_QUEUE_DEPTH = 16

TIMESTAMP_KINDS = ("exact", "kernel", "userspace")

_clock_numbers = itertools.count(1)


class Draws(Protocol):
    """The draws a timestamp model makes, as a NumPy ``Generator`` names them; pass a seeded
    ``np.random.default_rng(seed)``. A protocol, so this module needs no NumPy."""

    def normal(self, loc: float, scale: float) -> float: ...

    def exponential(self, scale: float) -> float: ...


class VirtualClock:
    """Virtual time in nanoseconds, with actions scheduled on it.

    Implements :class:`~rl_hardware.gpio.Clock`. Each instance is its own clock domain.

    Args:
        start_ns: The time it starts at.
    """

    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns
        self._actions: list[tuple[int, int, Callable[[], None]]] = []
        self._order = itertools.count()
        self._id = f"virtual:{next(_clock_numbers)}"

    @property
    def clock_id(self) -> str:
        """``virtual:<n>``, unique to this clock."""
        return self._id

    def now_ns(self) -> int:
        """The virtual time now."""
        return self._now

    def schedule(self, time_ns: int, action: Callable[[], None]) -> None:
        """Run ``action`` when the clock reaches ``time_ns``; actions due at the same time run in
        the order they were scheduled.

        Raises:
            ValueError: ``time_ns`` is in the past.
        """
        if time_ns < self._now:
            raise ValueError(f"Cannot schedule at {time_ns} ns, in the past (now {self._now} ns).")
        heapq.heappush(self._actions, (time_ns, next(self._order), action))

    def sleep_ns(self, duration_ns: int) -> None:
        """Advance by ``duration_ns``, running every action due on the way at its own time.

        Raises:
            ValueError: ``duration_ns`` is negative.
        """
        if duration_ns < 0:
            raise ValueError(f"Cannot sleep a negative duration, {duration_ns} ns.")
        self.run_until(self._now + duration_ns)

    def run_until(self, deadline_ns: int, stop: Callable[[], bool] | None = None) -> bool:
        """Run the actions due up to ``deadline_ns`` in time order, each with the clock at its time.

        Args:
            deadline_ns: The latest time to advance to.
            stop: Checked after each action; when it returns True the clock stays at that action's
                time.

        Returns:
            Whether ``stop`` ended the run; otherwise the clock is at ``deadline_ns``.
        """
        while self._actions and self._actions[0][0] <= deadline_ns:
            time_ns, _, action = heapq.heappop(self._actions)
            self._now = time_ns
            action()
            if stop is not None and stop():
                return True
        self._now = max(self._now, deadline_ns)
        return False


class PacedClock(VirtualClock):
    """A :class:`VirtualClock` that keeps pace with the wall clock, for a simulation a person watches:
    before virtual time reaches a moment (an action's time, or the end of a sleep) it sleeps until
    the wall clock, since it was made, has caught up with that much virtual time. It never sleeps to
    catch up a wall clock that is ahead, and it is anchored to its start, so slow work between
    sleeps does not add up to drift (the rule of the virtual robot's viewer,
    ``rl_hardware.virtual.launch.paced``). Ctrl-C during its sleep raises as on the robot.

    Args:
        start_ns: The virtual time it starts at.
        monotonic: The wall clock in seconds (a test gives a fake one).
        sleep: How to wait wall-clock seconds.
    """

    def __init__(
        self,
        start_ns: int = 0,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(start_ns)
        self._monotonic = monotonic
        self._sleep = sleep
        self._wall_start = monotonic()
        self._virtual_start = start_ns

    def _pace(self, time_ns: int) -> None:
        ahead = (time_ns - self._virtual_start) / 1e9 - (self._monotonic() - self._wall_start)
        if ahead > 0:
            self._sleep(ahead)

    def run_until(self, deadline_ns: int, stop: Callable[[], bool] | None = None) -> bool:
        """As :meth:`VirtualClock.run_until`, each action and the deadline met in wall-clock time."""
        while self._actions and self._actions[0][0] <= deadline_ns:
            due = self._actions[0][0]
            self._pace(due)
            if super().run_until(due, stop):
                return True
        self._pace(deadline_ns)
        return super().run_until(deadline_ns, stop)


@dataclass(frozen=True)
class TimestampModel:
    """How a backend stamps an edge it saw at ``true_ns``. Use the constructors:
    :meth:`exact`, :meth:`kernel` and :meth:`userspace`."""

    kind: str = "exact"
    scale_ns: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in TIMESTAMP_KINDS:
            raise ValueError(
                f"TimestampModel kind must be one of {TIMESTAMP_KINDS}, got {self.kind!r}."
            )

    @classmethod
    def exact(cls) -> "TimestampModel":
        """The true time."""
        return cls()

    @classmethod
    def kernel(cls, sigma_ns: float) -> "TimestampModel":
        """Stamped in the interrupt handler: the true time plus Gaussian jitter of ``sigma_ns``
        (placeholder spread).

        Raises:
            ValueError: ``sigma_ns`` is negative.
        """
        if sigma_ns < 0:
            raise ValueError(f"Kernel timestamp sigma_ns must be at least 0, got {sigma_ns}.")
        return cls("kernel", sigma_ns)

    @classmethod
    def userspace(cls, mean_latency_ns: float) -> "TimestampModel":
        """Stamped by a thread that notices the edge: the true time plus an exponential delay of
        mean ``mean_latency_ns`` (placeholder law and mean).

        Raises:
            ValueError: ``mean_latency_ns`` is negative.
        """
        if mean_latency_ns < 0:
            raise ValueError(
                f"Userspace timestamp mean latency must be at least 0, got {mean_latency_ns}."
            )
        return cls("userspace", mean_latency_ns)

    @property
    def draws(self) -> bool:
        """Whether stamping draws from a generator."""
        return self.kind != "exact" and self.scale_ns > 0

    def stamp(self, true_ns: int, rng: Draws | None) -> int:
        """The timestamp of an edge at ``true_ns``; ``rng`` is used when :attr:`draws`."""
        if not self.draws or rng is None:
            return true_ns
        if self.kind == "kernel":
            return true_ns + round(float(rng.normal(0.0, self.scale_ns)))
        return true_ns + round(float(rng.exponential(self.scale_ns)))


class Write(NamedTuple):
    """One write to an output line: its offset, the level and the virtual time."""

    offset: int
    value: bool
    time_ns: int


class FakeOutputLine:
    """An output line held on a :class:`FakeChip`; see :class:`~rl_hardware.gpio.OutputLine`."""

    def __init__(self, chip: "FakeChip", offset: int) -> None:
        self._chip = chip
        self._offset = offset
        self._released = False

    @property
    def offset(self) -> int:
        return self._offset

    def set(self, value: bool) -> None:
        if self._released:
            raise GpioError(f"Line {self._offset} has been released.")
        self._chip._write(self._offset, value)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._chip._release(self._offset)


class FakeInputLine:
    """An input line held on a :class:`FakeChip`; see :class:`~rl_hardware.gpio.InputLine`."""

    def __init__(self, chip: "FakeChip", offset: int, edges: frozenset[Edge]) -> None:
        self._chip = chip
        self._offset = offset
        self._edges = edges
        self._queue: deque[EdgeEvent] = deque()
        self._sequence = 0
        self._last_stamp: int | None = None
        self._overflow = False
        self._released = False

    @property
    def offset(self) -> int:
        return self._offset

    def _check(self) -> None:
        if self._released:
            raise GpioError(f"Line {self._offset} has been released.")

    def value(self) -> bool:
        self._check()
        return self._chip.level(self._offset)

    def read_edges(self, timeout_ns: int) -> list[EdgeEvent]:
        self._check()
        if timeout_ns < 0:
            raise ValueError(f"read_edges timeout_ns must be at least 0, got {timeout_ns}.")
        if not self._queue:
            clock = self._chip.clock
            clock.run_until(clock.now_ns() + timeout_ns, stop=lambda: bool(self._queue))
        events = list(self._queue)
        self._queue.clear()
        return events

    def drain(self) -> int:
        self._check()
        count = len(self._queue)
        self._queue.clear()
        self._overflow = False
        return count

    def overflowed(self) -> bool:
        self._check()
        return self._overflow

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._queue.clear()
            self._chip._release(self._offset)

    def _edge(self, edge: Edge, true_ns: int) -> None:
        """The level changed at ``true_ns``: number the edge, stamp it, and queue it once readable."""
        if edge not in self._edges:
            return
        self._sequence += 1
        stamp = self._chip.timestamps.stamp(true_ns, self._chip.rng)
        if self._last_stamp is not None:
            stamp = max(stamp, self._last_stamp)
        self._last_stamp = stamp
        event = EdgeEvent(edge, stamp, self._sequence)
        if stamp <= true_ns:
            self._enqueue(event)
        else:
            self._chip.clock.schedule(stamp, lambda: self._enqueue(event))

    def _enqueue(self, event: EdgeEvent) -> None:
        if self._released:
            return
        if len(self._queue) >= self._chip.queue_depth:
            self._overflow = True
            if not self._chip.drop_oldest:
                return
            self._queue.popleft()
        self._queue.append(event)


class FakeChip:
    """A fake GPIO chip on a :class:`VirtualClock`; implements
    :class:`~rl_hardware.gpio.GpioChip`.

    Args:
        clock: The virtual clock its edges are stamped on.
        timestamps: How edges are stamped (default exact).
        rng: The generator a non-exact ``timestamps`` draws from (:class:`Draws`); the caller
            seeds it.
        queue_depth: Edge events each input line queues before dropping (default 16).
        drop_oldest: When a queue is full, drop its oldest event for the new one (v2 uAPI) rather
            than the new one (v1, the default).

    Raises:
        ValueError: ``queue_depth`` under 1, or a ``timestamps`` that draws without an ``rng``.
    """

    def __init__(
        self,
        clock: VirtualClock,
        timestamps: TimestampModel | None = None,
        rng: Draws | None = None,
        queue_depth: int = KERNEL_QUEUE_DEPTH,
        drop_oldest: bool = False,
    ) -> None:
        self.timestamps = timestamps if timestamps is not None else TimestampModel.exact()
        if queue_depth < 1:
            raise ValueError(f"FakeChip queue_depth must be at least 1, got {queue_depth}.")
        if self.timestamps.draws and rng is None:
            raise ValueError("FakeChip needs an rng for a timestamp model that draws.")
        self.clock = clock
        self.rng = rng
        self.queue_depth = queue_depth
        self.drop_oldest = drop_oldest
        self.writes: list[Write] = []
        self.requested: list[int] = []
        self._levels: dict[int, bool] = {}
        self._held: dict[int, FakeOutputLine | FakeInputLine] = {}
        self._listeners: dict[int, list[Callable[[bool, int], None]]] = {}
        self._closed = False

    @property
    def clock_id(self) -> str:
        """The id of the clock the chip stamps on."""
        return self.clock.clock_id

    @property
    def held(self) -> frozenset[int]:
        """The offsets currently held."""
        return frozenset(self._held)

    def level(self, offset: int) -> bool:
        """The level on ``offset`` now, held or not (low until driven or written)."""
        return self._levels.get(offset, False)

    def listen(self, offset: int, callback: Callable[[bool, int], None]) -> None:
        """Call ``callback(value, time_ns)`` on every write to ``offset``, the initial one included."""
        self._listeners.setdefault(offset, []).append(callback)

    def drive(self, offset: int, value: bool) -> None:
        """Set the level on ``offset`` now, as a device on the pin would; a change queues an edge on
        an input line holding it."""
        previous = self.level(offset)
        self._levels[offset] = value
        line = self._held.get(offset)
        if value != previous and isinstance(line, FakeInputLine):
            line._edge(Edge.RISING if value else Edge.FALLING, self.clock.now_ns())

    def _request(self, offset: int) -> None:
        if self._closed:
            raise GpioError("The chip is closed.")
        if offset in self._held:
            raise LineBusyError(f"Line {offset} is already held.")
        self.requested.append(offset)

    def request_output(self, offset: int, initial: bool, consumer: str) -> FakeOutputLine:
        self._request(offset)
        line = FakeOutputLine(self, offset)
        self._held[offset] = line
        self._write(offset, initial)
        return line

    def request_input(self, offset: int, edges: frozenset[Edge], consumer: str) -> FakeInputLine:
        self._request(offset)
        line = FakeInputLine(self, offset, edges)
        self._held[offset] = line
        return line

    def _write(self, offset: int, value: bool) -> None:
        time_ns = self.clock.now_ns()
        self.writes.append(Write(offset, value, time_ns))
        self._levels[offset] = value
        for callback in self._listeners.get(offset, []):
            callback(value, time_ns)

    def _release(self, offset: int) -> None:
        self._held.pop(offset, None)

    def close(self) -> None:
        for line in list(self._held.values()):
            line.release()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
