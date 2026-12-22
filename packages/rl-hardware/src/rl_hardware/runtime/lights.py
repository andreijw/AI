"""An LED pattern that advances each tick: no blocking, no thread.

:meth:`Led.play <rl_hardware.led.Led.play>` blocks its caller until the pattern ends, and
:meth:`Led.start <rl_hardware.led.Led.start>` plays on a thread, which the single-threaded virtual
robot does not allow. A :class:`PatternPlayer` follows the same schedule
(:meth:`Pattern.step_at <rl_hardware.led.Pattern.step_at>`) one tick at a time: each
:meth:`~PatternPlayer.tick` sets the light to the step in force then, writing only on a change, so
a step shorter than the tick period is seen only if a tick falls in it.

Standard library and :mod:`rl_hardware.led` only.
"""

from rl_hardware.led import LightsLike, Pattern


class PatternPlayer:
    """Plays patterns on ``light``, one tick at a time.

    Args:
        light: The light it drives.
    """

    def __init__(self, light: LightsLike) -> None:
        self._light = light
        self._pattern: Pattern | None = None
        self._start_ns = 0
        self._lit: bool | None = None  # as last written; None before the first write

    @property
    def playing(self) -> bool:
        """Whether a pattern is playing."""
        return self._pattern is not None

    def start(self, pattern: Pattern, now_ns: int) -> None:
        """Play ``pattern`` from ``now_ns``, replacing the one playing; the next :meth:`tick` writes."""
        self._pattern = pattern
        self._start_ns = now_ns

    def set(self, on: bool) -> None:
        """Set the light steady now, ending the pattern playing."""
        self._pattern = None
        self._write(on)

    def darken(self) -> None:
        """Turn the light off now, ending the pattern, whatever the player last wrote: something
        else may have lit it since, so the write is never skipped."""
        self._pattern = None
        self._lit = None
        self._write(False)

    def tick(self, now_ns: int) -> None:
        """Set the light to the pattern's step in force at ``now_ns``; dark once it has ended.

        Raises:
            ValueError: ``now_ns`` is before the pattern's start.
        """
        if self._pattern is None:
            return
        step = self._pattern.step_at(now_ns - self._start_ns)
        if step is None:
            self._pattern = None
            self._write(False)
        else:
            self._write(step[0])

    def _write(self, on: bool) -> None:
        if on != self._lit:
            if on:
                self._light.on()
            else:
                self._light.off()
            self._lit = on
