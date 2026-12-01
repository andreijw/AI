"""An HC-SR04 module simulated at its pins, on a :class:`~rl_navigation.hardware.fake_gpio.FakeChip`.

The device listens to writes on its trigger line and drives its echo line, as the module does:

1. A trigger held high for at least 10 us (datasheet) starts a ping when it falls; a shorter pulse
   starts nothing, and a trigger while a ping is under way (from the accepted trigger until the echo
   falls) is ignored.
2. The echo line rises :data:`ECHO_LATENCY_NS` after the trigger falls, once the burst is sent.
3. It stays high for the echo's round trip and falls. With no echo, or one later than the timeout,
   it falls at :data:`ECHO_TIMEOUT_NS`; a clone with ``stuck_high`` instead stays high until
   :meth:`HcSr04Device.reset` (a power cycle).

The round trip comes from an :class:`EchoSource`: :class:`ScriptedEcho`, a set range, for unit tests
of a driver; or :class:`EchoScene`, the physical model (:func:`~rl_navigation.sim.echoes.ping`) in
an arena, from the transducer's pose at the moment the trigger falls. One device; several sonars
and the sound between them are not modelled.

| Constant | Value | Source |
| :--- | :--- | :--- |
| Shortest trigger | 10 us | Datasheet (ElecFreaks HC-SR04) |
| Echo-rise latency | 450 us | Placeholder: it cancels in the echo's width, which is what a driver times |
| Timeout without an echo | 38 ms | Placeholder from forum reports, not the datasheet; some clones never time out |
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.hardware.fake_gpio import FakeChip
from rl_navigation.sim.echoes import ping
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.ultrasound import HC_SR04_MODEL, TransducerModel, speed_of_sound

NS_PER_S = 1_000_000_000
TRIGGER_MIN_NS = 10_000  # datasheet
ECHO_LATENCY_NS = 450_000  # placeholder; cancels in the width
ECHO_TIMEOUT_NS = 38_000_000  # placeholder, forum reports


def round_trip_ns(range_m: float, speed_m_per_s: float) -> int:
    """The echo width for a target ``range_m`` away: ``2 r / c``, in whole nanoseconds."""
    return round(2.0 * range_m / speed_m_per_s * NS_PER_S)


class EchoSource(Protocol):
    """What a ping hears: the echo's round trip for a ping that starts at ``time_ns``, or None."""

    def round_trip_ns(self, time_ns: int) -> int | None: ...


@dataclass
class ScriptedEcho:
    """A target at a set range, in air at a set temperature and humidity. ``None`` or ``inf`` (what
    :func:`~rl_navigation.sim.echoes.ping` reads for silence) is no echo.

    Mutable: change ``range_m`` between pings to script a sequence.

    Raises:
        ValueError: A negative or NaN ``range_m``, at construction or when it is changed.
    """

    range_m: float | None
    temperature_c: float = 20.0
    relative_humidity: float = 50.0

    def __setattr__(self, name: str, value: object) -> None:
        valid = value is None or (isinstance(value, int | float) and value >= 0)
        if name == "range_m" and not valid:
            raise ValueError(f"ScriptedEcho range_m must be at least 0, got {value}.")
        super().__setattr__(name, value)

    def round_trip_ns(self, time_ns: int) -> int | None:
        if self.range_m is None or math.isinf(self.range_m):
            return None
        return round_trip_ns(
            self.range_m, speed_of_sound(self.temperature_c, self.relative_humidity)
        )


class EchoScene:
    """One transducer in an arena, read with :func:`~rl_navigation.sim.echoes.ping`.

    Args:
        arena: The arena.
        pose: The transducer's ``(origin, axis)`` at a virtual time in nanoseconds: ``(2,)`` metres
            and the direction it points in radians.
        model: The transducer and the air (temperature, humidity).
        rng: Draws each ping's amplitude jitter, ``normal(0, model.amplitude_jitter_db)``; None for
            no jitter.
    """

    def __init__(
        self,
        arena: Arena,
        pose: Callable[[int], tuple[ArrayLike, float]],
        model: TransducerModel = HC_SR04_MODEL,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.arena = arena
        self.pose = pose
        self.model = model
        self.rng = rng

    def round_trip_ns(self, time_ns: int) -> int | None:
        origin, axis = self.pose(time_ns)
        jitter = 0.0 if self.rng is None else self.rng.normal(0.0, self.model.amplitude_jitter_db)
        reading, _ = ping(self.arena, origin, axis, self.model, jitter_db=float(jitter))
        if not math.isfinite(reading):
            return None
        return round_trip_ns(reading, self.model.speed_of_sound)


class HcSr04Device:
    """An HC-SR04 on a fake chip's ``trigger`` and ``echo`` offsets.

    Args:
        chip: The fake chip; the device listens to its trigger writes and drives its echo level.
        trigger: The trigger line's offset.
        echo: The echo line's offset.
        source: What each ping hears.
        latency_ns: From the trigger's fall to the echo's rise.
        timeout_ns: How long the echo stays high when nothing is heard.
        stuck_high: Without an echo, leave the line high until :meth:`reset` (a clone's fault).

    Raises:
        ValueError: The same offset for trigger and echo, a negative latency or a timeout that is
            not positive.
    """

    def __init__(
        self,
        chip: FakeChip,
        trigger: int,
        echo: int,
        source: EchoSource,
        *,
        latency_ns: int = ECHO_LATENCY_NS,
        timeout_ns: int = ECHO_TIMEOUT_NS,
        stuck_high: bool = False,
    ) -> None:
        if trigger == echo:
            raise ValueError(f"Trigger and echo offsets must differ, both are {trigger}.")
        if latency_ns < 0:
            raise ValueError(f"HcSr04Device latency_ns must be at least 0, got {latency_ns}.")
        if timeout_ns <= 0:
            raise ValueError(f"HcSr04Device timeout_ns must be positive, got {timeout_ns}.")
        self._chip = chip
        self._echo = echo
        self._source = source
        self._latency_ns = latency_ns
        self._timeout_ns = timeout_ns
        self._stuck_high = stuck_high
        self._trigger_rose_ns: int | None = None
        self._busy = False
        self._generation = 0  # bumped by reset(), so a reset cancels the ping under way
        chip.drive(echo, False)
        chip.listen(trigger, self._on_trigger)

    def reset(self) -> None:
        """Power-cycle the module: any ping under way is abandoned and the echo line drops."""
        self._generation += 1
        self._busy = False
        self._trigger_rose_ns = None
        self._chip.drive(self._echo, False)

    def _on_trigger(self, value: bool, time_ns: int) -> None:
        if value:
            if self._trigger_rose_ns is None:
                self._trigger_rose_ns = time_ns
            return
        rose, self._trigger_rose_ns = self._trigger_rose_ns, None
        if rose is None or self._busy or time_ns - rose < TRIGGER_MIN_NS:
            return
        self._busy = True
        width = self._source.round_trip_ns(time_ns)
        rise = time_ns + self._latency_ns
        generation = self._generation
        self._chip.clock.schedule(rise, lambda: self._set_echo(generation, True))
        if width is None or width > self._timeout_ns:
            if self._stuck_high:
                return
            width = self._timeout_ns
        self._chip.clock.schedule(rise + width, lambda: self._set_echo(generation, False))

    def _set_echo(self, generation: int, value: bool) -> None:
        if generation != self._generation:
            return
        self._chip.drive(self._echo, value)
        if not value:
            self._busy = False
