"""A scripted :class:`~rl_navigation.hardware.range_finder.RangeFinder`, for testing code that consumes
ranges without a driver, a chip or a simulated module.

Each :meth:`FakeRangeFinder.measure` takes the next scripted range (``None`` or ``inf`` for no echo)
through :func:`~rl_navigation.hardware.range_finder.classify`, the same contract a real driver's
readings follow, or returns a scripted :class:`~rl_navigation.hardware.range_finder.Reading` as it
is, to test how a consumer handles ``STUCK``, ``OVERFLOW`` or any other status. To test the driver itself, use it on the fake chip with the simulated module
(:mod:`~rl_navigation.hardware.fake_gpio`, :mod:`~rl_navigation.hardware.hcsr04_device`).

Standard library only, and nothing of ``rl_navigation`` but the hardware interfaces.
"""

import itertools
import math
from collections.abc import Iterable
from typing import Self

from rl_navigation.hardware.gpio import Clock
from rl_navigation.hardware.range_finder import Reading, classify


class FakeRangeFinder:
    """A range finder that reads a script.

    Args:
        ranges: The ranges to read, in order, in metres; ``None`` or ``inf`` for no echo; a
            :class:`~rl_navigation.hardware.range_finder.Reading` is returned as it is.
        min_range: Nearest range reported.
        max_range: Farthest range reported.
        clock: Timestamps readings, and is advanced ``period_ns`` after each; None stamps each
            reading with its index (0, 1, 2, ...), not a time, on the clock id ``"fake-range-finder"``.
        period_ns: Time between readings on ``clock``.

    Raises:
        ValueError: A NaN in ``ranges``, or ``min_range`` not below ``max_range``.
    """

    def __init__(
        self,
        ranges: Iterable[float | Reading | None],
        *,
        min_range: float,
        max_range: float,
        clock: Clock | None = None,
        period_ns: int = 0,
    ) -> None:
        script = [
            r if isinstance(r, Reading) else math.inf if r is None else float(r) for r in ranges
        ]
        if any(not isinstance(r, Reading) and math.isnan(r) for r in script):
            raise ValueError("A FakeRangeFinder script cannot hold NaN; use None for no echo.")
        if not min_range < max_range:
            raise ValueError(f"min_range ({min_range}) must be below max_range ({max_range}).")
        self._script = iter(script)
        self._min_range = min_range
        self._max_range = max_range
        self._clock = clock
        self._period_ns = period_ns
        self._count = itertools.count()
        self._closed = False

    @property
    def min_range(self) -> float:
        return self._min_range

    @property
    def max_range(self) -> float:
        return self._max_range

    def measure(self) -> Reading:
        """The next scripted reading.

        Raises:
            RuntimeError: The fake is closed.
            LookupError: The script has run out.
        """
        if self._closed:
            raise RuntimeError("The FakeRangeFinder is closed.")
        try:
            item = next(self._script)
        except StopIteration:
            raise LookupError("The FakeRangeFinder's script has run out.") from None
        if isinstance(item, Reading):
            return item
        range_m = item
        value, status = classify(range_m, self._min_range, self._max_range)
        if self._clock is None:
            stamp, clock_id = next(self._count), "fake-range-finder"
        else:
            stamp, clock_id = self._clock.now_ns(), self._clock.clock_id
            self._clock.sleep_ns(self._period_ns)
        return Reading(value, None, status, stamp, clock_id)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
