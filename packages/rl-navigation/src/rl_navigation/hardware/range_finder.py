"""The interface a range sensor's users depend on: :class:`RangeFinder`, its :class:`Reading` and
:class:`Status`, and :func:`classify`, the one rule that turns a range into a reading.

Code that uses ranges to navigate (a control loop, a mapper fed with readings) takes a
:class:`RangeFinder`, so a real driver (:class:`~rl_navigation.hardware.hcsr04.HcSr04` on a GPIO
backend), the same driver on the fake chip with a simulated module, or the scripted
:class:`~rl_navigation.hardware.fake_range_finder.FakeRangeFinder` can stand in for one another. A
calibration is not such a user: it needs each ping's echo width and the driver's air and calibration
settings, so it logs from the driver itself, with ``median_of=1``, ``scale=1`` and ``offset_m=0``.

**The reading contract** is the simulator's (:meth:`~rl_navigation.sim.sensors.RangeSensor.read`):
a reading carries a range only when ``min_range < range < max_range``, the rule
:func:`~rl_navigation.sim.sensors.usable_readings` applies; a lost reading reads exactly
``max_range``, and one at or below ``min_range`` reads ``min_range``. A :class:`RangeFinder` has
``min_range`` and ``max_range``, so it can be passed to ``usable_readings`` as the limits.

Standard library only, and nothing of ``rl_navigation``, like :mod:`~rl_navigation.hardware.gpio`.
"""

import math
from enum import Enum
from typing import NamedTuple, Protocol, Self, runtime_checkable


class Status(Enum):
    """What became of a measurement."""

    OK = "ok"
    TOO_CLOSE = "too_close"
    NO_ECHO = "no_echo"
    NO_RESPONSE = "no_response"
    BUSY = "busy"
    STUCK = "stuck"
    OVERFLOW = "overflow"


class Reading(NamedTuple):
    """One measurement.

    Attributes:
        range_m: The range in metres; ``max_range`` for a lost reading, ``min_range`` for
            ``TOO_CLOSE``.
        width_ns: The echo pulse's width, or None when no pulse was timed.
        status: What became of the measurement.
        timestamp_ns: When it was taken, on the clock named by ``clock_id``.
        clock_id: The clock ``timestamp_ns`` counts on.
    """

    range_m: float
    width_ns: int | None
    status: Status
    timestamp_ns: int
    clock_id: str


def classify(range_m: float, min_range: float, max_range: float) -> tuple[float, Status]:
    """The reading a measured range gives: ``(range_m, OK)`` inside ``(min_range, max_range)``,
    ``(min_range, TOO_CLOSE)`` at or below it, ``(max_range, NO_ECHO)`` at or beyond it (``inf``
    included).

    Raises:
        ValueError: ``range_m`` is NaN.
    """
    if math.isnan(range_m):
        raise ValueError("A measured range cannot be NaN.")
    if range_m >= max_range:
        return max_range, Status.NO_ECHO
    if range_m <= min_range:
        return min_range, Status.TOO_CLOSE
    return range_m, Status.OK


@runtime_checkable
class RangeFinder(Protocol):
    """A range sensor that measures on request. Closes its hardware on :meth:`close`, or on leaving
    a ``with`` block, also after an exception."""

    @property
    def min_range(self) -> float:
        """Nearest range reported, in metres."""
        ...

    @property
    def max_range(self) -> float:
        """Farthest range reported, in metres; a lost reading reads it."""
        ...

    def measure(self) -> Reading:
        """Take one reading; a failure is a status, not an exception."""
        ...

    def close(self) -> None:
        """Release the sensor's hardware; measuring afterwards raises."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...
