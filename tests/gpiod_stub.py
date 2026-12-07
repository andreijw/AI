"""A stand-in for the ``gpiod`` package (libgpiod 2.x's Python binding), so that
:class:`rl_hardware.linux_gpio.GpiodChip` is tested in CI, where gpiod is not installed.

Built from what the real package did on the Jetson Orin Nano (gpiod 2.6.0, kernel 6.8, probed
2026-12-03), not from its documentation alone:

* a line another holder has (here: the kernel) refuses a request with ``ValueError(22, ...)``, not
  EBUSY;
* a line held by another request refuses with ``OSError(16, ...)``;
* ``get_line_info`` reports ``used`` and ``consumer`` while a request holds the line;
* ``wait_edge_events(0)`` is a poll, and a wait that times out returns False;
* a released request raises ``RequestReleasedError`` on any use;
* events carry ``line_seqno``, counted from 1.

``tests/test_gpiod_stub.py`` checks the stub's signatures and enums against the real package when it
is installed, so the stub cannot drift from it unnoticed. Only what the backend uses is modelled.
"""

import errno
import sys
import types
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Any

# Tegra234's main GPIO chip numbers its lines port by port, in this order and with these sizes
# (read from `gpioinfo gpiochip0` on the Orin Nano, 2026-12-03: every name PA.00 to PAG.07 fell in
# these runs). It is a second source for the data: an offset that disagrees with its name is a typo.
PORT_SIZES = {
    "A": 8, "B": 1, "C": 8, "D": 4, "E": 8, "F": 6, "G": 8, "H": 8, "I": 7, "J": 6, "K": 8,
    "L": 4, "M": 8, "N": 8, "P": 8, "Q": 8, "R": 6, "X": 8, "Y": 8, "Z": 8, "AC": 8, "AD": 4,
    "AE": 2, "AF": 4, "AG": 8,
}  # fmt: skip


def tegra234_line_names() -> list[str]:
    """The 164 line names of Tegra234's main GPIO chip: PA.00, PA.01, ..., PAG.07."""
    return [f"P{port}.{index:02d}" for port, size in PORT_SIZES.items() for index in range(size)]


class Direction(Enum):
    AS_IS = 1
    INPUT = 2
    OUTPUT = 3


class Edge(Enum):
    NONE = 1
    RISING = 2
    FALLING = 3
    BOTH = 4


class Clock(Enum):
    MONOTONIC = 1
    REALTIME = 2
    HTE = 3


class Value(Enum):
    INACTIVE = 0
    ACTIVE = 1

    def __bool__(self) -> bool:
        return self is Value.ACTIVE


class Bias(Enum):
    AS_IS = 1


@dataclass
class LineSettings:
    direction: Direction = Direction.AS_IS
    edge_detection: Edge = Edge.NONE
    bias: Bias = Bias.AS_IS
    active_low: bool = False
    debounce_period: timedelta = field(default_factory=timedelta)
    event_clock: Clock = Clock.MONOTONIC
    output_value: Value = Value.INACTIVE


@dataclass(frozen=True)
class ChipInfo:
    name: str
    label: str
    num_lines: int


@dataclass(frozen=True)
class LineInfo:
    offset: int
    name: str
    used: bool
    consumer: str
    direction: Direction
    edge_detection: Edge
    event_clock: Clock


class EdgeEvent:
    class Type(Enum):
        RISING_EDGE = 1
        FALLING_EDGE = 2

    def __init__(
        self, event_type: "EdgeEvent.Type", timestamp_ns: int, line_offset: int, line_seqno: int
    ) -> None:
        self.event_type = event_type
        self.timestamp_ns = timestamp_ns
        self.line_offset = line_offset
        self.line_seqno = line_seqno


class WouldBlockError(Exception):
    """``read_edge_events`` on an empty queue: the real call blocks in read(2), so a test must fail."""


class RequestReleasedError(Exception):
    def __init__(self) -> None:
        super().__init__("GPIO lines have been released")


class ChipClosedError(Exception):
    def __init__(self) -> None:
        super().__init__("I/O operation on closed chip")


class _Line:
    def __init__(self, name: str) -> None:
        self.name = name
        self.level = False
        self.kernel_held = False
        self.request: Request | None = None


class Kernel:
    """The GPIO chips of a fake machine: ``chips`` maps a device path to ``(label, line names)``.

    ``events`` records every call that changes a line's state, in order (``("request", offset)``,
    ``("reconfigure", offset, direction)``, ``("release", offset)``), so a test can check the
    order. ``waits`` records the timeouts passed to ``wait_edge_events``.
    """

    def __init__(
        self,
        chips: dict[str, tuple[str, list[str]]] | None = None,
        now_ns: Callable[[], int] | None = None,
    ) -> None:
        chips = (
            chips
            if chips is not None
            else {"/dev/gpiochip0": ("fake-gpio", [f"L{i}" for i in range(32)])}
        )
        self.lines = {path: [_Line(name) for name in names] for path, (_, names) in chips.items()}
        self.labels = {path: label for path, (label, _) in chips.items()}
        self.now_ns = now_ns if now_ns is not None else lambda: 0
        self.events: list[tuple] = []
        self.waits: list[float | timedelta | None] = []
        self.denied: set[str] = set()
        self.sets: list[tuple[int, bool]] = []  # every set_value: (offset, level)
        self.on_set: Callable[[int, bool], None] | None = None  # called after each one
        self.broken_info: set[str] = set()  # paths whose chip opens but cannot say what it is
        self.opened: list[Any] = []  # every chip object opened, to see which were closed
        # offset -> how many get_line_info calls still report the line unused although it is held: the
        # moment between a check and a request in which another process can take a line.
        self.stale_checks: dict[int, int] = {}

    def hold_in_kernel(self, path: str, offset: int) -> None:
        self.lines[path][offset].kernel_held = True

    def drive(self, path: str, offset: int, value: bool) -> None:
        """What a device on the pin does: set its level, queueing an edge on a request watching it."""
        line = self.lines[path][offset]
        previous, line.level = line.level, value
        request = line.request
        if request is not None and previous != value:
            request._edge(offset, value)

    def lose_edges(self, path: str, offset: int, count: int) -> None:
        """The kernel counted ``count`` edges on a line and dropped them (a gap in ``line_seqno``)."""
        request = self.lines[path][offset].request
        assert request is not None
        request.lose(offset, count)

    def corrupt_next_event(self, path: str, offset: int, event_type: object) -> None:
        """Make the oldest queued event on a line carry an event type gpiod never reports."""
        request = self.lines[path][offset].request
        assert request is not None
        request.corrupt_oldest(event_type)

    def module(self) -> types.ModuleType:
        """The ``gpiod`` module object: install it with ``sys.modules['gpiod'] = kernel.module()``."""
        kernel = self

        class Chip:
            def __init__(self, path: str) -> None:
                if path in kernel.denied:
                    raise PermissionError(errno.EACCES, "Permission denied", path)
                if path not in kernel.lines:
                    raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
                self._path = path
                self._closed = False
                kernel.opened.append(self)

            def _check_closed(self) -> None:
                if self._closed:
                    raise ChipClosedError()

            @property
            def closed(self) -> bool:
                return self._closed

            def close(self) -> None:
                self._closed = True

            def __enter__(self) -> "Chip":
                return self

            def __exit__(self, *exc_info: object) -> None:
                self.close()

            def get_info(self) -> ChipInfo:
                self._check_closed()
                if self._path in kernel.broken_info:
                    raise OSError(errno.EIO, "Input/output error")
                lines = kernel.lines[self._path]
                return ChipInfo(
                    self._path.rsplit("/", 1)[-1], kernel.labels[self._path], len(lines)
                )

            def get_line_info(self, line: int | str) -> LineInfo:
                self._check_closed()
                lines = kernel.lines[self._path]
                if not isinstance(line, int) or not 0 <= line < len(lines):
                    raise OSError(errno.EINVAL, "Invalid argument")
                entry = lines[line]
                used = entry.kernel_held or entry.request is not None
                if kernel.stale_checks.get(line, 0) > 0:
                    kernel.stale_checks[line] -= 1
                    used = False
                consumer = (
                    "kernel"
                    if entry.kernel_held
                    else (entry.request.consumer if entry.request is not None else "")
                )
                settings = entry.request.settings[line] if entry.request is not None else None
                return LineInfo(
                    line,
                    entry.name,
                    used,
                    consumer,
                    settings.direction if settings else Direction.INPUT,
                    settings.edge_detection if settings else Edge.NONE,
                    settings.event_clock if settings else Clock.MONOTONIC,
                )

            def request_lines(
                self,
                config: dict,
                consumer: str | None = None,
                event_buffer_size: int | None = None,
                output_values: dict | None = None,
            ) -> "Request":
                self._check_closed()
                lines = kernel.lines[self._path]
                for offset in config:
                    if not isinstance(offset, int) or not 0 <= offset < len(lines):
                        raise OSError(errno.EINVAL, "Invalid argument")
                    if lines[offset].kernel_held:
                        # Recorded on the Jetson: a kernel-held line is EINVAL as a ValueError.
                        raise ValueError(errno.EINVAL, "Invalid argument")
                    if lines[offset].request is not None:
                        raise OSError(errno.EBUSY, "Device or resource busy")
                return Request(kernel, self._path, config, consumer or "?", event_buffer_size)

        module = types.ModuleType("gpiod")
        line_module = types.ModuleType("gpiod.line")
        for enum in (Direction, Edge, Clock, Value, Bias):
            setattr(line_module, enum.__name__, enum)
        module.line = line_module  # type: ignore[attr-defined]
        module.Chip = Chip  # type: ignore[attr-defined]
        module.LineSettings = LineSettings  # type: ignore[attr-defined]
        module.EdgeEvent = EdgeEvent  # type: ignore[attr-defined]
        module.RequestReleasedError = RequestReleasedError  # type: ignore[attr-defined]
        module.ChipClosedError = ChipClosedError  # type: ignore[attr-defined]
        module.kernel = kernel  # type: ignore[attr-defined]
        return module


class Request:
    """A line request: one or more lines held until ``release()``."""

    def __init__(
        self,
        kernel: Kernel,
        path: str,
        config: dict,
        consumer: str,
        event_buffer_size: int | None,
    ) -> None:
        self._kernel = kernel
        self._path = path
        self.consumer = consumer
        self.settings = {offset: settings or LineSettings() for offset, settings in config.items()}
        self.event_buffer_size = event_buffer_size
        self._queue: deque[EdgeEvent] = deque()
        self._seqno = dict.fromkeys(self.settings, 0)
        self._released = False
        for offset, settings in self.settings.items():
            line = kernel.lines[path][offset]
            line.request = self
            if settings.direction is Direction.OUTPUT:
                line.level = bool(settings.output_value)
            kernel.events.append(("request", offset, settings.direction))

    def _check_released(self) -> None:
        if self._released:
            raise RequestReleasedError()

    def take_queued_events(self) -> None:
        """Another reader (or a drain) takes every queued event."""
        self._queue.clear()

    def lose(self, offset: int, count: int) -> None:
        self._seqno[offset] += count

    def corrupt_oldest(self, event_type: object) -> None:
        self._queue[0].event_type = event_type  # type: ignore[assignment]

    def _edge(self, offset: int, value: bool) -> None:
        settings = self.settings[offset]
        wanted = settings.edge_detection
        rising = value
        if wanted is Edge.NONE or (wanted is Edge.RISING and not rising):
            return
        if wanted is Edge.FALLING and rising:
            return
        self._seqno[offset] += 1
        kind = EdgeEvent.Type.RISING_EDGE if rising else EdgeEvent.Type.FALLING_EDGE
        event = EdgeEvent(kind, self._kernel.now_ns(), offset, self._seqno[offset])
        capacity = self.event_buffer_size or 16
        if len(self._queue) >= capacity:
            self._queue.popleft()  # v2 drops the oldest; the sequence number still counts it
        self._queue.append(event)

    def get_value(self, line: int | str) -> Value:
        self._check_released()
        return Value.ACTIVE if self._kernel.lines[self._path][line].level else Value.INACTIVE

    def set_value(self, line: int | str, value: Value) -> None:
        self._check_released()
        self._kernel.lines[self._path][line].level = bool(value)
        self._kernel.sets.append((int(line), bool(value)))
        if self._kernel.on_set is not None:
            self._kernel.on_set(int(line), bool(value))

    def reconfigure_lines(self, config: dict) -> None:
        self._check_released()
        for offset, settings in config.items():
            self.settings[offset] = settings or LineSettings()
            self._kernel.events.append(("reconfigure", offset, self.settings[offset].direction))

    def wait_edge_events(self, timeout: timedelta | float | None = None) -> bool:
        self._check_released()
        self._kernel.waits.append(timeout)
        return bool(self._queue)

    def read_edge_events(self, max_events: int | None = None) -> list[EdgeEvent]:
        self._check_released()
        if not self._queue:
            raise WouldBlockError()
        count = len(self._queue) if max_events is None else min(max_events, len(self._queue))
        return [self._queue.popleft() for _ in range(count)]

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for offset in self.settings:
            line = self._kernel.lines[self._path][offset]
            if line.request is self:
                line.request = None
            self._kernel.events.append(("release", offset))


def install(kernel: Kernel, monkeypatch) -> types.ModuleType:
    """Put the stub in ``sys.modules`` as ``gpiod`` and ``gpiod.line`` for one test."""
    module = kernel.module()
    monkeypatch.setitem(sys.modules, "gpiod", module)
    monkeypatch.setitem(sys.modules, "gpiod.line", module.line)  # type: ignore[attr-defined]
    return module
