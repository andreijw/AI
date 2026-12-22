"""A GPIO backend for Linux over libgpiod's Python binding (gpiod 2.x, the kernel's v2 character device).

:class:`GpiodChip` implements :class:`~rl_hardware.gpio.GpioChip` unchanged: code written and tested
against :class:`~rl_hardware.fake_gpio.FakeChip` runs on it as it is. Edges are stamped by the kernel,
in the interrupt, on ``CLOCK_MONOTONIC``, which is what :class:`MonotonicClock` reads, so a driver
that compares a timestamp with the clock's time (the HC-SR04's) sees one clock.

**The gpio extra.** ``gpiod`` is imported when a chip is opened, never when this module is imported
(``pip install "rl-hardware[gpio]"``); a robot without it can import everything else, and gets an error
naming the extra here.

**What it promises**, and the fake with it (``tests/test_gpio_contract.py`` runs one suite on both):

* A line is requested once at a time. A line another process or the kernel holds raises
  :class:`~rl_hardware.gpio.LineBusyError`. Checking ``used`` first only gives the message a holder's
  name; another process can take the line right after the check, so the request's own errors are the
  guard: ``EBUSY``, and ``EINVAL``, which is what the Jetson's kernel gives for a line it holds itself
  (probed on gpiod 2.6.0, kernel 6.8).
* **Every line is released** on :meth:`GpiodChip.close`, so on leaving a ``with`` block (after an
  exception or Ctrl-C too), and from an :mod:`atexit` hook if a chip was never closed. An output is
  given back as an input before its request is released, so a line this process drove is left listening,
  not driving; whether the kernel would do the same on its own is not relied on. A process that is
  killed (SIGKILL) runs no code: the kernel releases its requests, and what a driven line is left at is
  measured, not assumed (TESTING.md GPIO-4). SIGTERM and SIGHUP end a process the same way unless
  :func:`exit_on_signals` turns them into :class:`SystemExit`, which unwinds the ``with`` block.
* One lock covers the writes and the releases of a chip's lines, so a line is never given back in the
  middle of a write, and a write on a released line is an error, not a write to a dead file.
* Edge events carry ``line_seqno`` from 1. A first event above 1, or a gap, means the kernel dropped
  events (its queue is :data:`EVENT_BUFFER_SIZE` deep and drops the oldest): :meth:`overflowed` stays
  set until :meth:`drain`, which moves the baseline past what it discards, so that edges it threw away
  are not mistaken for drops.

Standard library only (and gpiod when a chip is opened), and nothing of ``rl_navigation``.
"""

import atexit
import contextlib
import errno
import functools
import math
import os
import re
import signal
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple, Self

from rl_hardware.gpio import Edge, EdgeEvent, GpioError, LineBusyError

MONOTONIC_CLOCK_ID = "monotonic"

# How many edge events the kernel queues for an input line before dropping the oldest. The fake chip's
# default queue is as deep (tests/test_linux_gpio.py checks); v2's own default is 16 per line, shared by
# a request, and each of our requests is one line.
EVENT_BUFFER_SIZE = 16

# drain() reads at most this many batches, so a pin that toggles faster than it can be read does not
# keep it reading for ever.
MAX_DRAIN_READS = 64

GPIO_GROUP_HINT = (
    "join the gpio group (sudo usermod -aG gpio $USER, then log in again) or run as a user that may "
    "open it"
)


class MonotonicClock:
    """``CLOCK_MONOTONIC``: the clock the kernel stamps edges on. Implements
    :class:`~rl_hardware.gpio.Clock`."""

    @property
    def clock_id(self) -> str:
        """``"monotonic"``, which a :class:`GpiodChip` also reports as its ``clock_id``."""
        return MONOTONIC_CLOCK_ID

    def now_ns(self) -> int:
        """The monotonic time now, in nanoseconds."""
        return time.monotonic_ns()

    def sleep_ns(self, duration_ns: int) -> None:
        """Wait at least ``duration_ns`` nanoseconds as :meth:`now_ns` reads them (a kernel timer, not
        a busy loop). Where the clock is coarser than the timer (Windows, Python 3.12: 15.6 ms ticks),
        it sleeps on until the clock has moved on by the duration, at most one tick more.

        Raises:
            ValueError: ``duration_ns`` is negative.
        """
        if duration_ns < 0:
            raise ValueError(f"Cannot sleep a negative duration, {duration_ns} ns.")
        deadline = time.monotonic_ns() + duration_ns
        while (remaining := deadline - time.monotonic_ns()) > 0:
            time.sleep(remaining / 1e9)


class LineStatus(NamedTuple):
    """What the chip says about a line, without requesting it: its kernel name, whether anything holds
    it (the kernel, or a process) and the holder's consumer string."""

    name: str
    used: bool
    consumer: str


def _import_gpiod() -> Any:
    try:
        import gpiod
    except ImportError:
        raise GpioError(
            'The libgpiod binding is not installed: pip install "rl-hardware[gpio]" '
            "(gpiod 2.x, Linux only)."
        ) from None
    return gpiod


class _GpiodLine:
    """A line held as one gpiod request; the base of :class:`GpiodOutput` and :class:`GpiodInput`."""

    def __init__(self, chip: "GpiodChip", offset: int, request: Any, consumer: str) -> None:
        self._chip = chip
        self._offset = offset
        self._request = request
        self.consumer = consumer
        self._released = False

    @property
    def offset(self) -> int:
        return self._offset

    def _check(self) -> None:
        """Raise if released; call with the chip's lock held."""
        if self._released:
            raise GpioError(f"Line {self._offset} has been released.")

    def _give_back(self) -> None:
        """Before the request is released: nothing for an input."""

    def release(self) -> None:
        with self._chip._lock:
            if self._released:
                return
            self._released = True
            problem: Exception | None = None
            try:
                self._give_back()
            except Exception as error:
                problem = error
            finally:
                try:
                    self._request.release()
                except Exception as error:
                    problem = problem or error
                self._chip._lines.pop(self._offset, None)
            if problem is not None:
                raise GpioError(
                    f"Line {self._offset} was released, but not cleanly given back as an input: "
                    f"{problem}"
                ) from problem


class GpiodOutput(_GpiodLine):
    """An output line; see :class:`~rl_hardware.gpio.OutputLine`."""

    def set(self, value: bool) -> None:
        gpiod = self._chip._gpiod
        with self._chip._lock:
            self._check()
            level = gpiod.line.Value.ACTIVE if value else gpiod.line.Value.INACTIVE
            try:
                self._request.set_value(self._offset, level)
            except (OSError, ValueError) as error:
                raise GpioError(f"Cannot set line {self._offset}: {error}") from error

    def _give_back(self) -> None:
        gpiod = self._chip._gpiod
        settings = gpiod.LineSettings(direction=gpiod.line.Direction.INPUT)
        self._request.reconfigure_lines({self._offset: settings})


class GpiodInput(_GpiodLine):
    """An input line with kernel-stamped edge events; see :class:`~rl_hardware.gpio.InputLine`.

    Read one input from one thread. Another thread may release it meanwhile: the wait is outside the
    chip's lock, and the next step then raises :class:`~rl_hardware.gpio.GpioError`.
    """

    def __init__(self, chip: "GpiodChip", offset: int, request: Any, consumer: str) -> None:
        super().__init__(chip, offset, request, consumer)
        self._baseline = 0  # the sequence number of the last event seen or drained
        self._overflow = False

    def value(self) -> bool:
        gpiod = self._chip._gpiod
        with self._chip._lock:
            self._check()
            try:
                return bool(self._request.get_value(self._offset) == gpiod.line.Value.ACTIVE)
            except (OSError, ValueError) as error:
                raise GpioError(f"Cannot read line {self._offset}: {error}") from error

    def _edge(self, event: Any) -> Edge:
        kinds = self._chip._gpiod.EdgeEvent.Type
        if event.event_type == kinds.RISING_EDGE:
            return Edge.RISING
        if event.event_type == kinds.FALLING_EDGE:
            return Edge.FALLING
        raise GpioError(f"Line {self._offset}: unexpected edge event type {event.event_type!r}.")

    def read_edges(self, timeout_ns: int) -> list[EdgeEvent]:
        with self._chip._lock:
            self._check()  # a released line is refused before the argument is looked at
        if timeout_ns < 0:
            raise ValueError(f"read_edges timeout_ns must be at least 0, got {timeout_ns}.")
        # The wait is outside the lock, so that another thread can release this line meanwhile.
        try:
            ready = self._request.wait_edge_events(timeout_ns / 1e9)
        except Exception as error:
            with self._chip._lock:
                self._check()
            raise GpioError(f"Cannot wait for edges on line {self._offset}: {error}") from error
        with self._chip._lock:
            self._check()
            if not ready:
                return []
            # Another reader or a drain may have taken the events since the wait: reading an empty
            # queue blocks in read(2) with the lock held, so look again (a poll) before reading.
            if not self._request.wait_edge_events(0):
                return []
            try:
                raw = self._request.read_edge_events()
            except (OSError, ValueError) as error:
                raise GpioError(f"Cannot read edges on line {self._offset}: {error}") from error
            events = []
            for event in raw:
                events.append(EdgeEvent(self._edge(event), event.timestamp_ns, event.line_seqno))
                if event.line_seqno != self._baseline + 1:
                    self._overflow = True
                self._baseline = event.line_seqno
            return events

    def drain(self) -> int:
        with self._chip._lock:
            self._check()
            count = 0
            try:
                for _ in range(MAX_DRAIN_READS):
                    if not self._request.wait_edge_events(0):
                        break
                    raw = self._request.read_edge_events()
                    count += len(raw)
                    if raw:
                        self._baseline = raw[-1].line_seqno
            except (OSError, ValueError) as error:
                raise GpioError(f"Cannot drain line {self._offset}: {error}") from error
            self._overflow = False
            return count

    def overflowed(self) -> bool:
        with self._chip._lock:
            self._check()
            return self._overflow


def _close_if_alive(chip_ref: "weakref.ReferenceType[GpiodChip]") -> None:
    """The exit hook: close the chip if it is still there (the hook holds no strong reference)."""
    chip = chip_ref()
    if chip is not None:
        with contextlib.suppress(
            Exception
        ):  # at exit nobody is left to tell; the lines are released
            chip.close()


class GpiodChip:
    """A GPIO chip through libgpiod; implements :class:`~rl_hardware.gpio.GpioChip`.

    Use it as a context manager (or call :meth:`close`): every line is released on leaving the block.
    A chip dropped without ``close()`` is released by its exit hook at exit, or, if gpiod finalises it
    earlier, by gpiod alone: the lines are released but not given back as inputs first.

    Args:
        path: The chip's device file, ``/dev/gpiochip0``; :func:`open_chip` finds one by label.

    Raises:
        GpioError: gpiod is not installed, the device cannot be opened (the message says to join the
            ``gpio`` group when permission is the reason).
    """

    def __init__(self, path: str) -> None:
        self._gpiod = _import_gpiod()
        try:
            self._chip = self._gpiod.Chip(path)
        except PermissionError:
            raise GpioError(f"Permission denied opening {path}: {GPIO_GROUP_HINT}.") from None
        except OSError as error:
            raise GpioError(f"Cannot open {path}: {error}") from None
        try:
            info = self._chip.get_info()
        except Exception as error:
            self._chip.close()
            raise GpioError(f"Cannot read what {path} is: {error}") from error
        self.path = path
        self.label: str = info.label
        self.num_lines: int = info.num_lines
        self._lock = threading.RLock()
        self._lines: dict[int, _GpiodLine] = {}
        self._closed = False
        self._exit_hook = functools.partial(_close_if_alive, weakref.ref(self))
        atexit.register(self._exit_hook)

    @property
    def clock_id(self) -> str:
        """``"monotonic"``: edges are stamped on ``CLOCK_MONOTONIC`` (see :class:`MonotonicClock`)."""
        return MONOTONIC_CLOCK_ID

    def _check_open(self) -> None:
        if self._closed:
            raise GpioError("The chip is closed.")

    def line_status(self, offset: int) -> LineStatus:
        """What the chip says about ``offset``; requests nothing.

        Raises:
            GpioError: The chip is closed, or has no such line.
        """
        with self._lock:
            self._check_open()
            if not 0 <= offset < self.num_lines:
                raise GpioError(f"Line {offset} is not on {self.label} ({self.num_lines} lines).")
            try:
                info = self._chip.get_line_info(offset)
            except (OSError, ValueError) as error:
                raise GpioError(f"Cannot read line {offset}'s information: {error}") from error
            return LineStatus(info.name, bool(info.used), info.consumer)

    def _busy(self, offset: int, status: LineStatus) -> LineBusyError:
        holder = status.consumer or "another request"
        return LineBusyError(f"Line {offset} ({status.name}) is already held, by {holder!r}.")

    def _request(self, offset: int, settings: Any, consumer: str, buffer: int | None) -> Any:
        """The gpiod request for one line, or an error that says whether the line was busy."""
        status = self.line_status(offset)  # advisory: it names the holder
        if status.used:
            raise self._busy(offset, status)
        try:
            return self._chip.request_lines(
                {offset: settings}, consumer=consumer, event_buffer_size=buffer
            )
        except (OSError, ValueError) as error:
            code = error.errno if isinstance(error, OSError) else (error.args or [None])[0]
            if code == errno.EBUSY:
                raise LineBusyError(f"Line {offset} ({status.name}) is already held.") from error
            if code == errno.EINVAL:
                # The Jetson's kernel answers EINVAL for a line it holds itself: look again.
                again = self.line_status(offset)
                if again.used:
                    raise self._busy(offset, again) from error
            raise GpioError(f"Cannot request line {offset}: {error}") from error

    def request_output(self, offset: int, initial: bool, consumer: str) -> GpiodOutput:
        with self._lock:
            self._check_open()
            line_module = self._gpiod.line
            settings = self._gpiod.LineSettings(
                direction=line_module.Direction.OUTPUT,
                output_value=line_module.Value.ACTIVE if initial else line_module.Value.INACTIVE,
            )
            line = GpiodOutput(
                self, offset, self._request(offset, settings, consumer, None), consumer
            )
            self._lines[offset] = line
            return line

    def request_input(self, offset: int, edges: frozenset[Edge], consumer: str) -> GpiodInput:
        with self._lock:
            self._check_open()
            line_module = self._gpiod.line
            detection = {
                (False, False): line_module.Edge.NONE,
                (True, False): line_module.Edge.RISING,
                (False, True): line_module.Edge.FALLING,
                (True, True): line_module.Edge.BOTH,
            }[(Edge.RISING in edges, Edge.FALLING in edges)]
            settings = self._gpiod.LineSettings(
                direction=line_module.Direction.INPUT,
                edge_detection=detection,
                event_clock=line_module.Clock.MONOTONIC,
            )
            request = self._request(offset, settings, consumer, EVENT_BUFFER_SIZE)
            line = GpiodInput(self, offset, request, consumer)
            self._lines[offset] = line
            return line

    def close(self) -> None:
        """Release every line (outputs given back as inputs first), then close the chip. Closing twice
        is a no-op.

        Raises:
            GpioError: A line could not be given back cleanly; every line was released all the same.
                An interrupt (``KeyboardInterrupt``, ``SystemExit``) during the release is raised
                after the rest are released.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            first: BaseException | None = None
            for line in list(self._lines.values()):
                try:
                    line.release()
                except BaseException as error:  # an interrupt must not leave the other lines held
                    first = first or error
            try:
                self._chip.close()
            finally:
                atexit.unregister(self._exit_hook)
            if first is not None:
                raise first

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def open_chip(label: str, dev_dir: str = "/dev") -> GpiodChip:
    """Open the GPIO chip whose label is ``label`` (``tegra234-gpio``); ``gpiochipN`` numbers change.

    Raises:
        GpioError: No chip has that label (the message lists those found), or one cannot be opened.
    """
    names = sorted(
        (name for name in os.listdir(dev_dir) if re.fullmatch(r"gpiochip\d+", name)),
        key=lambda name: int(name.removeprefix("gpiochip")),
    )
    found = []
    for name in names:
        chip = GpiodChip(os.path.join(dev_dir, name))
        if chip.label == label:
            return chip
        found.append(f"{name}: {chip.label}")
        chip.close()
    raise GpioError(f"No GPIO chip is labelled {label!r} in {dev_dir} (found: {found or 'none'}).")


def _signals(*names: str) -> tuple[int, ...]:
    """The signals of ``names`` this platform has, in order. Windows has SIGINT, SIGTERM and SIGBREAK
    of those used here, and no SIGHUP or job control; POSIX has no SIGBREAK. Read by name, so that
    this module imports everywhere."""
    return tuple(getattr(signal, name) for name in names if hasattr(signal, name))


#: What :func:`exit_on_signals` takes for a process that drives motors: Ctrl-C (SIGINT), so that it
#: and another signal sent with it count as one, SIGTERM and SIGHUP, Ctrl-\ (SIGQUIT), which kills
#: it, and Ctrl-Z (SIGTSTP) and a background job's use of the terminal (SIGTTIN, SIGTTOU), which
#: suspend it, its watchdog thread included. Each would leave a motor board with no failsafe at its
#: last duty, as SIGKILL and SIGSTOP, which cannot be caught, and a signal not listed here (SIGUSR1)
#: still do. On Windows it is SIGINT, SIGTERM and SIGBREAK (Ctrl-Break), each of which ends the
#: process unless caught. Closing the console window there still ends the process at once.
MOTOR_SIGNALS = _signals(
    "SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGTSTP", "SIGTTIN", "SIGTTOU", "SIGBREAK"
)

#: What :func:`exit_on_signals` takes by default: SIGTERM and SIGHUP, or on Windows SIGTERM and
#: SIGBREAK (Ctrl-Break), which has no SIGHUP.
EXIT_SIGNALS = _signals("SIGTERM", "SIGHUP", "SIGBREAK")


#: How long after a signal :func:`exit_on_signals` drops further ones, in seconds: the block is unwinding,
#: and one raised at the entry of a ``with`` block's ``__exit__`` would skip its close. A close of the
#: motors takes milliseconds. A signal after this counts again, in case the first ended nothing.
UNWIND_S = 1.0


@contextmanager
def exit_on_signals(signals: tuple[int, ...] = EXIT_SIGNALS) -> Iterator[None]:
    """Turn ``signals`` into :class:`SystemExit` for the block, so that a ``with GpiodChip`` inside it
    releases its lines when the process is told to stop, as it does for Ctrl-C. A block that drives
    motors passes :data:`MOTOR_SIGNALS`. SIGINT, if given, stays a :class:`KeyboardInterrupt`. Further
    signals within :data:`UNWIND_S` of one are dropped, and one the process ignores (``nohup``) stays
    ignored.

    Opt-in: the library installs no signal handler of its own. The handlers are the previous ones again
    afterwards. SIGKILL cannot be caught.

    Raises:
        GpioError: Not called from the main thread (Python delivers signals there only).
    """
    if threading.current_thread() is not threading.main_thread():
        raise GpioError(
            "exit_on_signals works in the main thread only: Python delivers signals there."
        )

    last = -math.inf

    def handler(signum: int, frame: object) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < UNWIND_S:
            return
        last = now
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    previous = {}
    try:
        for number in signals:
            if signal.getsignal(number) is signal.SIG_IGN:
                continue
            previous[number] = signal.signal(number, handler)
        yield
    finally:
        for number, old in previous.items():
            signal.signal(number, old if old is not None else signal.SIG_DFL)
