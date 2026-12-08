"""The least-squares line the calibration tools fit, with 95 % intervals and the readings behind them.

:func:`fit_line` fits ``y = slope x + intercept`` by ordinary least squares. With ``n - 2`` degrees of
freedom of at least three (:func:`~rl_navigation.stats.t_quantile`'s floor) each value carries a t
interval; with fewer, the value alone. Beside the slope and intercept, a fit gives:

* :meth:`LineFit.at`, the line's value at ``x`` with its mean-response interval,
  ``t s sqrt(1/n + (x - mean x)^2 / Sxx)``;
* :meth:`LineFit.root`, where the line crosses zero, ``x0 = -intercept / slope``, with the delta
  method's interval ``t s / |slope| sqrt(1/n + (x0 - mean x)^2 / Sxx)`` (the first-order inverse
  prediction of a calibration line; it is good while the slope is well away from zero relative to its
  own interval, and the tool that uses it checks its coverage).

All of them assume the same noise at every ``x``. :func:`sd_interval` gives a standard deviation its
chi-square interval from ten degrees of freedom, where its lower quantile holds, and :func:`varies`
says whether some pair of intervals does not overlap.

The HC-SR04 calibration (:mod:`rl_hardware.calibration`) and the drive's
(:mod:`rl_hardware.drive_calibration`) share it.
"""

import math
import statistics
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from rl_navigation.stats import chi2_quantile, t_quantile

MIN_T_DOF = 3  # t_quantile's floor
MIN_CHI2_DOF = 10  # where chi2_quantile's lower quantile holds


class Interval(NamedTuple):
    """An estimate, its 95 % interval (None when too few readings), and the readings behind it."""

    value: float
    low: float | None
    high: float | None
    readings: int


def _interval(value: float, half: float | None, readings: int) -> Interval:
    if half is None:
        return Interval(value, None, None, readings)
    return Interval(value, value - half, value + half, readings)


class LineFit(NamedTuple):
    """A fitted line ``y = slope x + intercept``; see the module docstring."""

    slope: Interval
    intercept: Interval
    residual_sd: float
    dof: int
    n: int
    mean_x: float
    sxx: float

    def _t(self) -> float | None:
        return t_quantile(0.975, self.dof) if self.dof >= MIN_T_DOF else None

    def at(self, x: float) -> Interval:
        """The line's value at ``x``, with its mean-response interval."""
        t = self._t()
        value = self.intercept.value + self.slope.value * x
        if t is None:
            return Interval(value, None, None, self.n)
        spread = math.sqrt(1.0 / self.n + (x - self.mean_x) ** 2 / self.sxx)
        return _interval(value, t * self.residual_sd * spread, self.n)

    def root(self) -> Interval:
        """Where the line crosses zero, with the delta method's interval.

        Raises:
            ValueError: The line is flat: it has no root.
        """
        if self.slope.value == 0.0:
            raise ValueError("A flat line has no root.")
        x0 = -self.intercept.value / self.slope.value
        t = self._t()
        if t is None:
            return Interval(x0, None, None, self.n)
        spread = math.sqrt(1.0 / self.n + (x0 - self.mean_x) ** 2 / self.sxx)
        return _interval(x0, t * self.residual_sd / abs(self.slope.value) * spread, self.n)


def fit_line(points: Sequence[tuple[float, float]]) -> LineFit:
    """Least squares of ``y`` on ``x`` over ``points``.

    Raises:
        ValueError: Fewer than two distinct ``x``: no line can be told.
    """
    distinct = len({x for x, _ in points})
    if distinct < 2:
        raise ValueError(f"A line needs points at two or more x values; there are {distinct}.")
    n = len(points)
    mean_x = statistics.fmean(x for x, _ in points)
    mean_y = statistics.fmean(y for _, y in points)
    sxx = math.fsum((x - mean_x) ** 2 for x, _ in points)
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in points)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    dof = n - 2
    ssr = math.fsum((y - intercept - slope * x) ** 2 for x, y in points)
    residual_sd = math.sqrt(ssr / dof) if dof > 0 else math.nan
    if dof >= MIN_T_DOF:
        t = t_quantile(0.975, dof)
        slope_half: float | None = t * residual_sd / math.sqrt(sxx)
        intercept_half: float | None = t * residual_sd * math.sqrt(1.0 / n + mean_x**2 / sxx)
    else:
        slope_half = intercept_half = None
    return LineFit(
        slope=_interval(slope, slope_half, n),
        intercept=_interval(intercept, intercept_half, n),
        residual_sd=residual_sd,
        dof=dof,
        n=n,
        mean_x=mean_x,
        sxx=sxx,
    )


def sd_interval(sd: float, dof: int, count: int) -> Interval:
    """A standard deviation with its chi-square 95 % interval, from ``MIN_CHI2_DOF`` up."""
    if dof < MIN_CHI2_DOF:
        return Interval(sd, None, None, count)
    variance = sd * sd * dof
    low = math.sqrt(variance / chi2_quantile(0.975, dof))
    high = math.sqrt(variance / chi2_quantile(0.025, dof))
    return Interval(sd, low, high, count)


def varies(intervals: Iterable[Interval | None]) -> bool | None:
    """Whether some pair of the bounded intervals does not overlap; None with fewer than two."""
    bounds: list[tuple[float, float]] = []
    for interval in intervals:
        if interval is not None and interval.low is not None and interval.high is not None:
            bounds.append((interval.low, interval.high))
    if len(bounds) < 2:
        return None
    return any(
        high_a < low_b or high_b < low_a
        for k, (low_a, high_a) in enumerate(bounds)
        for low_b, high_b in bounds[k + 1 :]
    )
