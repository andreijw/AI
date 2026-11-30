"""A driver for one HC-SR04 ultrasonic range sensor, written against :mod:`rl_navigation.hardware.gpio`.

:class:`HcSr04` is a :class:`~rl_navigation.hardware.range_finder.RangeFinder`: code that consumes
ranges depends on that interface, so the scripted
:class:`~rl_navigation.hardware.fake_range_finder.FakeRangeFinder` can stand in for it. The driver
itself runs unchanged on the fake chip with the simulated module
(:mod:`~rl_navigation.hardware.fake_gpio`, :mod:`~rl_navigation.hardware.hcsr04_device`) and on a real
GPIO backend: swapping one for the other is passing another chip and clock. It requests its trigger and
echo lines once, holds them across measurements, and releases them in :meth:`HcSr04.close` (or on
leaving a ``with`` block, also after an exception). It refuses a clock from another domain than the
chip's edge timestamps.

One ping (:meth:`HcSr04.measure` takes ``median_of`` of them):

1. Wait until ``cycle_ns`` has passed since the last attempt, a trigger or a look at a busy line (the
   datasheet asks for over 60 ms, so a late echo cannot answer the next ping, and a loop polling a
   stuck line does not spin).
2. If the echo line is still high, the last ping has not ended: ``BUSY``, or ``STUCK`` once it has been
   high for ``stuck_after_ns`` (from the rise the driver saw, or from when it first found the line
   high). No trigger is sent.
3. Drain the edges queued since the last ping, which clears an overflow they caused.
4. Hold the trigger high for 10 us (datasheet) and drop it, also if the wait is interrupted.
5. Read edges: ignore any stamped before the trigger fell and any fall before this ping's rise. The
   rise must be stamped within ``echo_timeout_ns`` of the trigger (else ``NO_RESPONSE``: no module, or
   a dead one) and the fall within ``echo_timeout_ns`` of the rise (else ``NO_ECHO``, and the line is
   watched for a stuck module). Deadlines are judged by the edges' timestamps, and whatever is queued
   is read, so a reader that runs late still reads the edges it missed waiting for.
6. An overflow during the ping is ``OVERFLOW``, with no range and no width: the edges that were read
   may not be this ping's.
7. The range is ``scale * c(T, RH) * width / 2 + offset_m``, with ``c`` from
   :func:`~rl_navigation.sim.ultrasound.speed_of_sound`, never the datasheet's 340 m/s or "us / 58",
   which disagree by 1.4 %; :func:`~rl_navigation.hardware.range_finder.classify` turns it into a
   reading (the module's own 38 ms timeout gives 6.5 m, so ``NO_ECHO``).

**The reading is the simulator's contract**: ``max_range`` for every status but ``OK`` and
``TOO_CLOSE``, which reads ``min_range``, so :func:`~rl_navigation.sim.sensors.usable_readings`
treats driver readings as simulated ones. The limits default to
:func:`~rl_navigation.sim.sensors.hc_sr04`'s. A median whose middle ping is lost reports the most
serious status among the lost pings (``STUCK``, ``OVERFLOW``, ``NO_RESPONSE``, ``NO_ECHO``, then
``BUSY``: a busy look at a module slower than ``cycle_ns`` is not news).

**Timestamps.** The driver is meant for a backend that stamps edges in the kernel. One that stamps
them in user space adds its delay to each edge, which spreads the width (a 100 us mean delay is about
24 mm of range), and a glitch on the echo line within that delay before the trigger is stamped after
it, so it cannot be told from the echo and may be read as one.
"""

import math
from dataclasses import dataclass
from typing import Self

from rl_navigation.hardware.gpio import Clock, Edge, EdgeEvent, GpioChip, GpioError
from rl_navigation.hardware.range_finder import Reading, Status, classify
from rl_navigation.sim.sensors import hc_sr04
from rl_navigation.sim.ultrasound import speed_of_sound

NS_PER_S = 1_000_000_000
TRIGGER_PULSE_NS = 10_000  # datasheet: at least 10 us
CYCLE_NS = 60_000_000  # datasheet: "over 60 ms" between measurements
ECHO_TIMEOUT_NS = 50_000_000  # past the module's own 38 ms (forum reports)
STUCK_AFTER_NS = 100_000_000

_SIMULATED = hc_sr04()
BOTH_EDGES = frozenset({Edge.RISING, Edge.FALLING})
ABSOLUTE_ZERO_C = -273.15
# The status a lost median reports, most serious first.
LOST_SEVERITY = (Status.STUCK, Status.OVERFLOW, Status.NO_RESPONSE, Status.NO_ECHO, Status.BUSY)


@dataclass(frozen=True)
class HcSr04Settings:
    """How one HC-SR04 is wired and read.

    Args:
        trigger: The trigger line's offset on the chip.
        echo: The echo line's offset (through a level shifter: the module drives it at 5 V).
        min_range: Nearest range reported, metres (default ``hc_sr04()``'s).
        max_range: Farthest range reported; lost readings read it (default ``hc_sr04()``'s).
        echo_timeout_ns: How long to wait for the echo to rise after the trigger, and to fall
            after it rose.
        stuck_after_ns: A line high this long is a stuck module; more than ``echo_timeout_ns``.
        cycle_ns: Least time from one attempt to the next; longer than the module's own timeout
            (38 ms for the HC-SR04), or a ping can find the line still high from the last one.
        temperature_c: Air temperature for the speed of sound.
        relative_humidity: Relative humidity in percent, for the speed of sound.
        scale: Multiplies the timed range (calibration).
        offset_m: Added to the scaled range (calibration).
        median_of: Pings per reading, odd; the reading is their median, a lost ping counting as
            ``max_range``.

    Raises:
        ValueError: A limit, temperature, humidity, scale or offset that is not finite, the same
            offset for trigger and echo, ``min_range`` not below ``max_range``, a timeout that is
            not positive, ``stuck_after_ns`` not past ``echo_timeout_ns``, a negative ``cycle_ns``,
            a ``scale`` that is not positive, a temperature at or below absolute zero, a humidity
            outside ``[0, 100]``, or an even or non-positive ``median_of``.
    """

    trigger: int
    echo: int
    min_range: float = _SIMULATED.min_range
    max_range: float = _SIMULATED.max_range
    echo_timeout_ns: int = ECHO_TIMEOUT_NS
    stuck_after_ns: int = STUCK_AFTER_NS
    cycle_ns: int = CYCLE_NS
    temperature_c: float = 20.0
    relative_humidity: float = 50.0
    scale: float = 1.0
    offset_m: float = 0.0
    median_of: int = 1

    def __post_init__(self) -> None:
        for name in (
            "min_range",
            "max_range",
            "temperature_c",
            "relative_humidity",
            "scale",
            "offset_m",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(
                    f"HcSr04Settings {name} must be finite, got {getattr(self, name)}."
                )
        if self.trigger == self.echo:
            raise ValueError(f"Trigger and echo offsets must differ, both are {self.trigger}.")
        if not 0.0 <= self.min_range < self.max_range:
            raise ValueError(
                f"HcSr04Settings needs 0 <= min_range < max_range, got {self.min_range} and "
                f"{self.max_range}."
            )
        if self.echo_timeout_ns <= 0:
            raise ValueError(f"echo_timeout_ns must be positive, got {self.echo_timeout_ns}.")
        if self.stuck_after_ns <= self.echo_timeout_ns:
            raise ValueError(
                f"stuck_after_ns must exceed echo_timeout_ns ({self.echo_timeout_ns}), got "
                f"{self.stuck_after_ns}."
            )
        if self.cycle_ns < 0:
            raise ValueError(f"cycle_ns must be at least 0, got {self.cycle_ns}.")
        if not self.scale > 0:
            raise ValueError(f"scale must be positive, got {self.scale}.")
        if not self.temperature_c > ABSOLUTE_ZERO_C:
            raise ValueError(
                f"temperature_c must be above absolute zero, got {self.temperature_c}."
            )
        if not 0.0 <= self.relative_humidity <= 100.0:
            raise ValueError(
                f"relative_humidity must be in [0, 100], got {self.relative_humidity}."
            )
        if self.median_of < 1 or self.median_of % 2 == 0:
            raise ValueError(f"median_of must be a positive odd number, got {self.median_of}.")

    @property
    def speed_of_sound(self) -> float:
        """The speed of sound in m/s at the set temperature and humidity."""
        return speed_of_sound(self.temperature_c, self.relative_humidity)


class HcSr04:
    """One HC-SR04 on a GPIO chip; a :class:`~rl_navigation.hardware.range_finder.RangeFinder`.

    Args:
        chip: The chip its lines are on.
        clock: The clock to wait on; it must be the chip's timestamp clock (same ``clock_id``).
        settings: Wiring, limits, air and calibration.

    Raises:
        ValueError: ``clock`` is not the chip's timestamp clock.
        GpioError: A line cannot be requested; any line already requested is released.
    """

    def __init__(self, chip: GpioChip, clock: Clock, settings: HcSr04Settings) -> None:
        if chip.clock_id != clock.clock_id:
            raise ValueError(
                f"The clock ({clock.clock_id}) is not the chip's timestamp clock ({chip.clock_id})."
            )
        self.settings = settings
        self._clock = clock
        self._clock_id = clock.clock_id
        self._speed = settings.speed_of_sound
        self._trigger = chip.request_output(settings.trigger, False, "hc-sr04 trigger")
        try:
            self._echo = chip.request_input(settings.echo, BOTH_EDGES, "hc-sr04 echo")
        except BaseException:
            self._trigger.release()
            raise
        self._last_attempt_ns: int | None = None
        self._high_since_ns: int | None = None
        self._pending: list[EdgeEvent] = []  # read but not yet used in this ping
        self._closed = False

    @property
    def min_range(self) -> float:
        return self.settings.min_range

    @property
    def max_range(self) -> float:
        return self.settings.max_range

    def close(self) -> None:
        """Release both lines. Measuring afterwards raises ``GpioError``."""
        self._closed = True
        try:
            self._trigger.release()
        finally:
            self._echo.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def measure(self) -> Reading:
        """One reading: the median of ``median_of`` pings by range, a lost ping counting as
        ``max_range``; a lost median reports the most serious status among the lost pings.

        Raises:
            GpioError: The driver is closed.
        """
        if self._closed:
            raise GpioError("The HC-SR04 driver is closed.")
        pings = sorted((self._ping() for _ in range(self.settings.median_of)), key=_range)
        median = pings[len(pings) // 2]
        if median.status in LOST_SEVERITY:
            lost = [reading for reading in pings if reading.status in LOST_SEVERITY]
            return min(lost, key=lambda reading: LOST_SEVERITY.index(reading.status))
        return median

    def _lost(self, status: Status, timestamp_ns: int, width_ns: int | None = None) -> Reading:
        return Reading(self.settings.max_range, width_ns, status, timestamp_ns, self._clock_id)

    def _ping(self) -> Reading:
        settings = self.settings
        if self._last_attempt_ns is not None:
            wait = self._last_attempt_ns + settings.cycle_ns - self._clock.now_ns()
            if wait > 0:
                self._clock.sleep_ns(wait)
        now = self._last_attempt_ns = self._clock.now_ns()
        if self._echo.value():
            if self._high_since_ns is None:
                self._high_since_ns = now
            stuck = now - self._high_since_ns >= settings.stuck_after_ns
            return self._lost(Status.STUCK if stuck else Status.BUSY, now)
        self._high_since_ns = None
        self._echo.drain()
        self._pending.clear()

        self._trigger.set(True)
        try:
            self._clock.sleep_ns(TRIGGER_PULSE_NS)
        finally:
            fired = self._last_attempt_ns = self._clock.now_ns()
            self._trigger.set(False)

        rise = self._next_edge(Edge.RISING, after_ns=fired)
        if rise is None:
            return self._finish(self._lost(Status.NO_RESPONSE, fired))
        fall = self._next_edge(Edge.FALLING, after_ns=rise.timestamp_ns)
        if fall is None:
            self._high_since_ns = rise.timestamp_ns
            return self._finish(self._lost(Status.NO_ECHO, fired))
        width = fall.timestamp_ns - rise.timestamp_ns
        timed = settings.scale * self._speed * width / (2.0 * NS_PER_S) + settings.offset_m
        range_m, status = classify(timed, settings.min_range, settings.max_range)
        return self._finish(Reading(range_m, width, status, fired, self._clock_id))

    def _finish(self, reading: Reading) -> Reading:
        """``OVERFLOW`` instead of ``reading`` if edges were dropped during the ping."""
        if self._echo.overflowed():
            self._echo.drain()
            return self._lost(Status.OVERFLOW, reading.timestamp_ns)
        return reading

    def _next_edge(self, edge: Edge, after_ns: int) -> EdgeEvent | None:
        """The first ``edge`` stamped from ``after_ns`` to ``echo_timeout_ns`` past it; other edges
        read on the way are discarded, later ones kept for the next call. What is queued is always
        read, and the deadline is judged by timestamp, so a late reader misses nothing."""
        end = after_ns + self.settings.echo_timeout_ns
        pending = self._pending
        while True:
            while pending:
                event = pending.pop(0)
                if event.timestamp_ns > end:
                    pending.clear()
                    return None
                if event.edge is edge and event.timestamp_ns >= after_ns:
                    return event
            events = self._echo.read_edges(max(0, end - self._clock.now_ns()))
            if not events and self._clock.now_ns() >= end:
                return None
            pending.extend(events)


def _range(reading: Reading) -> float:
    return reading.range_m
