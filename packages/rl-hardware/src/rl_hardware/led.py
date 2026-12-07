"""An LED on a GPIO line, and the blink patterns it plays.

``Led`` drives any :class:`~rl_hardware.gpio.OutputLine` (the fake, or the real chip), turning an
"on" into the right level for an LED wired to ground (active high) or to the supply (active low).
``Pattern`` is a list of timed steps; :meth:`Led.play` plays one on the calling thread, against the
the clock it is given, and :meth:`Led.start` plays one on a daemon thread until :meth:`Led.stop`.

Standard library and :mod:`rl_hardware.gpio` only.
"""

import contextlib
import math
import threading
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from rl_hardware.gpio import Clock, GpioChip, GpioError, OutputLine

#: The shortest step of a pattern, in nanoseconds. Python's scheduling jitter on the robot is some
#: hundreds of microseconds, so a shorter step would not be the step that was asked for.
MIN_STEP_NS = 1_000_000

#: ``play`` sleeps in slices of at most this long, so that a stop is honoured within one slice.
SLICE_NS = 20_000_000

#: How long :meth:`Led.stop` and :meth:`Led.close` wait for the pattern thread, in seconds.
STOP_JOIN_S = 2.0

THREAD_NAME = "rl-hardware-led"


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Pattern:
    """Timed steps of an LED: ``(on, duration_ns)`` pairs, played in order and then ``repeat`` times.

    Args:
        steps: At least one step; each lasts a whole number of nanoseconds, at least
            :data:`MIN_STEP_NS`.
        repeat: How many times the steps play: a positive whole number, or ``None`` for ever.

    Raises:
        ValueError: There are no steps, a step is too short or not a whole number of nanoseconds, or
            ``repeat`` is not a positive whole number or ``None`` (``0``, negatives, NaN and
            infinity included).
    """

    steps: tuple[tuple[bool, int], ...]
    repeat: int | None = None

    def __post_init__(self) -> None:
        steps = tuple((bool(on), duration) for on, duration in self.steps)
        if not steps:
            raise ValueError("A pattern needs at least one step.")
        for index, (_, duration) in enumerate(steps):
            if not _whole(duration) or duration < MIN_STEP_NS:
                raise ValueError(
                    f"Step {index} lasts {duration!r} ns: a step is a whole number of nanoseconds, "
                    f"at least {MIN_STEP_NS}."
                )
        if self.repeat is not None and (not _whole(self.repeat) or self.repeat < 1):
            raise ValueError(
                f"repeat must be a positive whole number or None, got {self.repeat!r}."
            )
        object.__setattr__(self, "steps", steps)

    @classmethod
    def blink(cls, hz: float, duty: float = 0.5, repeat: int | None = None) -> Self:
        """``hz`` blinks a second, lit for the share ``duty`` of each blink.

        Raises:
            ValueError: ``hz`` is not a positive finite number, ``duty`` is not strictly between 0 and
                1, or a step comes out shorter than :data:`MIN_STEP_NS`.
        """
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not 0 < hz < math.inf:
            raise ValueError(f"hz must be a positive finite number, got {hz!r}.")
        if isinstance(duty, bool) or not isinstance(duty, (int, float)) or not 0 < duty < 1:
            raise ValueError(f"duty must be strictly between 0 and 1, got {duty!r}.")
        period_ns = 1e9 / hz
        if period_ns > 1e18:
            raise ValueError(f"hz {hz!r} is too slow to be a blink.")
        on_ns = round(period_ns * duty)
        return cls(((True, on_ns), (False, round(period_ns) - on_ns)), repeat)


class Led:
    """An LED on an output line; implements nothing but itself, and uses the line's own errors.

    The line must already be at the LED's dark level (:meth:`on_chip` requests it so). One lock covers
    every write and the release, so a pattern thread and a ``close`` from another cannot interleave.
    Closing drives the dark level and then releases the line; the LED owns the line, not its chip.

    Args:
        line: The line the LED is wired to.
        clock: The clock :meth:`play` waits on.
        active_low: The LED is lit by a low level (wired to the supply), not a high one.
    """

    def __init__(self, line: OutputLine, clock: Clock, active_low: bool = False) -> None:
        self._line = line
        self._clock = clock
        self._active_low = active_low
        self._lock = threading.RLock()
        self._on = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._error: Exception | None = None

    @classmethod
    def on_chip(
        cls,
        chip: GpioChip,
        offset: int,
        clock: Clock,
        *,
        active_low: bool = False,
        consumer: str = "rl-hardware-led",
    ) -> Self:
        """An LED on line ``offset`` of ``chip``, requested dark.

        Raises:
            LineBusyError: Something already holds the line (another LED on it included).
        """
        return cls(chip.request_output(offset, active_low, consumer), clock, active_low)

    @property
    def state(self) -> bool:
        """Whether the LED is lit, as last set."""
        return self._on

    @property
    def playing(self) -> bool:
        """Whether the pattern thread started by :meth:`start` is running."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def set(self, on: bool) -> None:
        """Light (True) or darken (False) the LED.

        Raises:
            GpioError: The LED is closed, or the line has been released.
        """
        with self._lock:
            if self._closed:
                raise GpioError("The LED is closed.")
            self._line.set(on != self._active_low)
            self._on = on

    def on(self) -> None:
        """Light the LED."""
        self.set(True)

    def off(self) -> None:
        """Darken the LED."""
        self.set(False)

    def toggle(self) -> None:
        """Flip the LED."""
        with self._lock:
            self.set(not self._on)

    # --- Patterns ------------------------------------------------------------------------------

    def play(self, pattern: Pattern, stop: threading.Event | None = None) -> None:
        """Play ``pattern`` on this thread, then leave the LED dark.

        Each step ends at an absolute deadline (the start plus the steps so far), so the time a write
        takes does not add up. If the process stalls past a step's end, that step is skipped, not
        replayed: the LED goes to the step the schedule is in now and the phase is kept, with no burst
        of catch-up toggles. Closing the LED from another thread ends the play, like ``stop``.

        Args:
            pattern: What to play.
            stop: Set it to end the play within :data:`SLICE_NS`.

        Raises:
            GpioError: The line was released behind the LED's back.
        """
        try:
            self._play_steps(pattern, stop)
        except GpioError:
            if self._closed:
                return  # closed under the play: that is the stop
            self._dark_quietly()
            raise
        except BaseException:
            self._dark_quietly()
            raise
        self._dark()

    def _play_steps(self, pattern: Pattern, stop: threading.Event | None) -> None:
        cycle_ns = sum(duration for _, duration in pattern.steps)
        cycle_start = self._clock.now_ns()
        done = 0
        while pattern.repeat is None or done < pattern.repeat:
            behind = self._clock.now_ns() - cycle_start
            if behind >= cycle_ns:
                # A stall of whole periods: count them as played, in one step (not one step at a
                # time: with an endless pattern and a far-ahead clock that would never return).
                skipped = behind // cycle_ns
                cycle_start += skipped * cycle_ns
                done += skipped
                continue
            deadline = cycle_start
            for on, duration in pattern.steps:
                deadline += duration
                if stop is not None and stop.is_set():
                    return
                if self._clock.now_ns() >= deadline:
                    continue  # late: skipped, the next step is the one the schedule is in
                self.set(on)
                if not self._sleep_until(deadline, stop):
                    return
            cycle_start = deadline
            done += 1

    def _sleep_until(self, deadline_ns: int, stop: threading.Event | None) -> bool:
        """Sleep to ``deadline_ns`` in slices; False if ``stop`` was set first."""
        while True:
            if stop is not None and stop.is_set():
                return False
            remaining = deadline_ns - self._clock.now_ns()
            if remaining <= 0:
                return True
            self._clock.sleep_ns(min(remaining, SLICE_NS))

    def _dark(self) -> None:
        with self._lock:
            if not self._closed:
                self.set(False)

    def _dark_quietly(self) -> None:
        with contextlib.suppress(Exception):
            self._dark()

    def start(self, pattern: Pattern) -> None:
        """Play ``pattern`` on a daemon thread; the LED is dark when it ends, however it ends.

        Raises:
            GpioError: The LED is closed.
            RuntimeError: A pattern is already playing.
        """
        if self.playing:  # before the lock: a hung set in the thread holds it
            raise RuntimeError("The LED is already playing a pattern.")
        with self._lock:
            if self._closed:
                raise GpioError("The LED is closed.")
            if self.playing:
                raise RuntimeError("The LED is already playing a pattern.")
            self._error = None
            event = threading.Event()
            thread = threading.Thread(
                target=self._run, args=(pattern, event), name=THREAD_NAME, daemon=True
            )
            self._stop_event, self._thread = event, thread
            thread.start()

    def _run(self, pattern: Pattern, stop: threading.Event) -> None:
        try:
            self.play(pattern, stop)
        except Exception as error:
            self._error = error

    def _join(self) -> Exception | None:
        """Wait for the pattern thread; the error that ended it, if any.

        A thread that outlasts the wait stays ours: ``playing`` stays true and ``start`` refuses a
        second one, so two threads never write the line.
        """
        thread = self._thread
        if thread is None:
            return None
        thread.join(STOP_JOIN_S)
        if thread.is_alive():
            return self._error or GpioError(f"The pattern did not stop within {STOP_JOIN_S} s.")
        self._thread = None
        error, self._error = self._error, None
        return error

    def stop(self) -> None:
        """End the pattern started by :meth:`start` and wait for it; the LED is dark afterwards.

        Raises:
            Exception: Whatever ended the pattern early, if it failed.
        """
        if self._stop_event is not None:
            self._stop_event.set()
        error = self._join()
        if error is not None:
            raise error

    # --- Closing -------------------------------------------------------------------------------

    def _close(self) -> Exception | None:
        """Stop the thread, drive the dark level, release the line; what went wrong, if anything.

        The line is released whatever fails. The pattern's error comes first (it is the cause), with a
        failure to drive the dark level or release noted on it; without one, that failure is returned.
        A set in the thread that meets the released line is the stop, not an error.
        """
        if self._stop_event is not None:
            self._stop_event.set()
        close_error: Exception | None = None
        try:
            with self._lock:
                if not self._closed:
                    self._closed = True
                    try:
                        try:
                            self._line.set(self._active_low)
                            self._on = False
                        finally:
                            self._line.release()
                    except Exception as error:
                        close_error = error
        finally:
            pattern_error = self._join()
        if pattern_error is None:
            return close_error
        if close_error is not None:
            pattern_error.add_note(f"The LED also failed to close: {close_error!r}")
        return pattern_error

    def close(self) -> None:
        """Stop any pattern, drive the dark level, then release the line. Closing twice is a no-op.

        Raises:
            Exception: Whatever ended the pattern early, raised after the line is released.
        """
        error = self._close()
        if error is not None:
            raise error

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close. A failed pattern is raised unless something else is already propagating, which
        then carries it as its cause (or, if it has a cause, as a note)."""
        error = self._close()
        if error is None:
            return
        if exc is None:
            raise error
        if exc.__cause__ is None:
            exc.__cause__ = error
        else:
            exc.add_note(f"The LED's pattern also failed: {error!r}")
