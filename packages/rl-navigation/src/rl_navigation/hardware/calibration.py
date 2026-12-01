"""Calibrating an HC-SR04 from a log of pings at measured distances: its scale and offset, its range noise
and its dropout, each with a 95 % interval and the number of readings behind it.

A desk tool that :mod:`rl_navigation.hardware` does not import. Run it on a log::

    python -m rl_navigation.hardware.calibration --log pings.csv --report calibration.md

**The log** has one row per ping (:data:`LOG_FIELDS`): the measured ``true_distance_m`` to a flat target,
its ``incidence_deg`` (0 for the fit; other rows are set aside), the air's ``temperature_c`` and
``relative_humidity`` (50 when the column is missing), the echo's ``width_ns`` (empty when there was none)
and the reading's ``status``. :func:`log_pings` takes such rows from an
:class:`~rl_navigation.hardware.hcsr04.HcSr04`, on the fake chip with the simulated module or on a real
backend, and :func:`write_log` writes them; a calibration takes the driver itself, not a
:class:`~rl_navigation.hardware.range_finder.RangeFinder`, since it needs each ping's width and air.

**The fits**, from the rows at normal incidence. Each range is recomputed from its width and air,
``c(T, RH) width / 2``, so the fit does not depend on the driver's settings.

1. *Dropout*: the share of pings with no echo (``NO_ECHO``), per distance and pooled, with Wilson 95 %
   intervals (:func:`~rl_navigation.stats.wilson_interval`). ``NO_RESPONSE``, ``BUSY``, ``STUCK``,
   ``OVERFLOW`` and ``TOO_CLOSE`` are faults of the module or the wiring, counted apart, not the target
   failing to echo.
2. *Scale and offset*: least squares of the measured range on the true distance over the ``OK`` readings,
   ``measured = scale * distance + offset``, with t intervals on ``n - 2`` degrees of freedom
   (:func:`~rl_navigation.stats.t_quantile`, which needs three or more: fewer give the value alone). A
   log at one distance cannot tell scale from offset and is refused. The intervals assume the same noise
   at every distance: when it grows with distance they are too narrow (a σ proportional to distance gave
   89 % coverage of the scale in a 200-log check), and the report says so when it sees the noise vary. The driver settings that undo the
   response are ``HcSr04Settings.scale = 1 / scale`` and ``offset_m = -offset / scale``.
3. *Noise*: the residual standard deviation of that fit, pooled, and the standard deviation about the
   mean at each distance, with chi-square 95 % intervals (:func:`~rl_navigation.stats.chi2_quantile`, used
   only from ten degrees of freedom, where its lower quantile holds; fewer give the value alone). When two
   distances' intervals do not overlap, the noise varies with distance, which ``hc_sr04()``'s single
   ``noise_std`` cannot represent, and the report says so; with fewer than two intervals it cannot tell.
   The dropout's per-distance Wilson intervals are compared the same way.

The scale is relative to the air logged with each ping: a wrong temperature at logging time is folded into
the fitted scale, so the report shows the logged air and the driver should run with the same air setting.

**The report** names the fields the values would fill, ``hc_sr04()``'s ``noise_std`` and
``dropout_prob`` and ``HcSr04Settings``' ``scale`` and ``offset_m``. It never edits them.
"""

import argparse
import csv
import math
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from rl_navigation.hardware.hcsr04 import HcSr04
from rl_navigation.hardware.range_finder import Status
from rl_navigation.sim.ultrasound import speed_of_sound
from rl_navigation.stats import chi2_quantile, t_quantile, wilson_interval

LOG_FIELDS = (
    "true_distance_m",
    "incidence_deg",
    "temperature_c",
    "relative_humidity",
    "width_ns",
    "status",
)
DEFAULT_HUMIDITY = 50.0
NS_PER_S = 1_000_000_000
# Statuses that are a fault of the module or the wiring, not the target failing to echo.
FAULTS = (Status.NO_RESPONSE, Status.BUSY, Status.STUCK, Status.OVERFLOW, Status.TOO_CLOSE)
MIN_T_DOF = 3  # t_quantile's floor
MIN_CHI2_DOF = 10  # where chi2_quantile's lower quantile holds


class LogRow(NamedTuple):
    """One ping of a calibration log; see the module docstring for the fields."""

    true_distance_m: float
    incidence_deg: float
    temperature_c: float
    relative_humidity: float
    width_ns: int | None
    status: Status

    @property
    def measured_m(self) -> float | None:
        """The range the echo's width gives at the row's air, or None without an echo."""
        if self.width_ns is None:
            return None
        speed = speed_of_sound(self.temperature_c, self.relative_humidity)
        return speed * self.width_ns / (2.0 * NS_PER_S)


class Interval(NamedTuple):
    """An estimate, its 95 % interval (None when too few readings), and the readings behind it."""

    value: float
    low: float | None
    high: float | None
    readings: int


class DistanceFit(NamedTuple):
    """What the log says at one distance.

    Attributes:
        distance_m: The true distance.
        ok: ``OK`` readings.
        lost: ``NO_ECHO`` readings.
        dropout: ``lost / (ok + lost)`` with its Wilson interval.
        mean_m: The mean measured range, or None with no ``OK`` reading.
        noise: The standard deviation about that mean with its chi-square interval; None with fewer
            than two readings, its interval None below ten degrees of freedom.
    """

    distance_m: float
    ok: int
    lost: int
    dropout: Interval
    mean_m: float | None
    noise: Interval | None


class Calibration(NamedTuple):
    """The fitted response of one sensor.

    Attributes:
        distances: Per distance, nearest first.
        dropout: Pooled dropout.
        scale: The response's slope, measured over true.
        offset_m: The response's intercept.
        noise_std: The fit's residual standard deviation.
        residual_dof: The fit's residual degrees of freedom, ``n - 2``.
        noise_varies: Whether two distances' noise intervals do not overlap; None with fewer than two
            intervals.
        dropout_varies: The same for the dropout's intervals.
        air: The lowest and highest logged temperature (C) and humidity (%) of the fitted rows.
        faults: Counts of each fault status, by status value.
        set_aside: Rows not at normal incidence.
    """

    distances: tuple[DistanceFit, ...]
    dropout: Interval
    scale: Interval
    offset_m: Interval
    noise_std: Interval
    residual_dof: int
    noise_varies: bool | None
    dropout_varies: bool | None
    air: tuple[float, float, float, float]
    faults: dict[str, int]
    set_aside: int

    @property
    def settings_scale(self) -> float:
        """``HcSr04Settings.scale`` that undoes the response: ``1 / scale``."""
        return 1.0 / self.scale.value

    @property
    def settings_offset_m(self) -> float:
        """``HcSr04Settings.offset_m`` that undoes the response: ``-offset / scale``."""
        return -self.offset_m.value / self.scale.value


def log_pings(
    sonar: HcSr04, true_distance_m: float, count: int, incidence_deg: float = 0.0
) -> list[LogRow]:
    """``count`` pings of a target ``true_distance_m`` away, as log rows with the driver's air.

    Raises:
        ValueError: The driver filters or corrects its readings (``median_of``, ``scale`` or
            ``offset_m`` other than 1, 1 and 0): a calibration needs raw pings.
    """
    settings = sonar.settings
    if (settings.median_of, settings.scale, settings.offset_m) != (1, 1.0, 0.0):
        raise ValueError(
            "A calibration log needs raw pings: median_of 1, scale 1 and offset_m 0, got "
            f"{settings.median_of}, {settings.scale} and {settings.offset_m}."
        )
    rows = []
    for _ in range(count):
        reading = sonar.measure()
        rows.append(
            LogRow(
                true_distance_m,
                incidence_deg,
                settings.temperature_c,
                settings.relative_humidity,
                reading.width_ns,
                reading.status,
            )
        )
    return rows


def write_log(rows: Iterable[LogRow], path: str | Path) -> None:
    """Write ``rows`` as a CSV log with a header of :data:`LOG_FIELDS`."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(LOG_FIELDS)
        for item in rows:
            width = "" if item.width_ns is None else str(item.width_ns)
            writer.writerow(
                [
                    repr(item.true_distance_m),
                    repr(item.incidence_deg),
                    repr(item.temperature_c),
                    repr(item.relative_humidity),
                    width,
                    item.status.value,
                ]
            )


def read_log(path: str | Path) -> list[LogRow]:
    """Read a CSV log (a UTF-8 byte-order mark is allowed); ``relative_humidity`` may be missing (50 %
    is assumed).

    Raises:
        ValueError: A missing column other than ``relative_humidity``, or a row with an unknown status,
            a number that does not parse or is not finite, a width that is not a whole number, or an
            ``ok`` row without a width; each names the file and line.
    """
    statuses = {status.value: status for status in Status}
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = [f for f in LOG_FIELDS if f != "relative_humidity" and f not in header]
        if missing:
            raise ValueError(f"{path}: the log has no column {', '.join(missing)}.")
        for line, record in enumerate(reader, start=2):
            try:
                rows.append(_parse_row(record, statuses))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{line}: {error}") from None
    return rows


def _parse_row(record: dict[str, str], statuses: dict[str, Status]) -> LogRow:
    status = record["status"]
    if status not in statuses:
        raise ValueError(f"unknown status {status!r}.")
    numbers = [
        float(record["true_distance_m"]),
        float(record["incidence_deg"]),
        float(record["temperature_c"]),
        float(record.get("relative_humidity") or DEFAULT_HUMIDITY),
    ]
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError(f"every number must be finite, got {numbers}.")
    width = int(record["width_ns"]) if record["width_ns"] else None
    if width is None and statuses[status] is Status.OK:
        raise ValueError("an ok row needs the echo's width_ns.")
    distance, incidence, temperature, humidity = numbers
    return LogRow(distance, incidence, temperature, humidity, width, statuses[status])


def _sd_interval(sd: float, dof: int, count: int) -> Interval:
    """A standard deviation with its chi-square 95 % interval, from ``MIN_CHI2_DOF`` up."""
    if dof < MIN_CHI2_DOF:
        return Interval(sd, None, None, count)
    variance = sd * sd * dof
    low = math.sqrt(variance / chi2_quantile(0.975, dof))
    high = math.sqrt(variance / chi2_quantile(0.025, dof))
    return Interval(sd, low, high, count)


def _share(lost: int, total: int) -> Interval:
    low, high = wilson_interval(lost, total)
    return Interval(lost / total, low, high, total)


def _distance_fit(distance: float, rows: Sequence[LogRow]) -> DistanceFit:
    ranges = [r.measured_m for r in rows if r.status is Status.OK and r.measured_m is not None]
    lost = sum(r.status is Status.NO_ECHO for r in rows)
    ok = len(ranges)
    dropout = _share(lost, ok + lost) if ok + lost else Interval(math.nan, None, None, 0)
    if not ranges:
        return DistanceFit(distance, ok, lost, dropout, None, None)
    noise = _sd_interval(statistics.stdev(ranges), ok - 1, ok) if ok >= 2 else None
    return DistanceFit(distance, ok, lost, dropout, statistics.fmean(ranges), noise)


def _varies(intervals: Iterable[Interval | None]) -> bool | None:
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


def calibrate(rows: Iterable[LogRow]) -> Calibration:
    """Fit dropout, scale, offset and noise from a log; see the module docstring.

    Raises:
        ValueError: Fewer than two distances with ``OK`` readings at normal incidence, so scale and
            offset cannot be told apart.
    """
    rows = list(rows)
    level = [r for r in rows if r.incidence_deg == 0.0]
    faults = Counter(r.status.value for r in level if r.status in FAULTS)
    by_distance: dict[float, list[LogRow]] = {}
    for item in level:
        by_distance.setdefault(item.true_distance_m, []).append(item)
    distances = tuple(_distance_fit(d, by_distance[d]) for d in sorted(by_distance))

    points = [
        (r.true_distance_m, r.measured_m)
        for r in level
        if r.status is Status.OK and r.measured_m is not None
    ]
    if len({x for x, _ in points}) < 2:
        raise ValueError(
            "Scale and offset need OK readings at two or more distances; the log has "
            f"{len({x for x, _ in points})}."
        )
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
        slope_half = t * residual_sd / math.sqrt(sxx)
        intercept_half = t * residual_sd * math.sqrt(1.0 / n + mean_x**2 / sxx)
        scale = Interval(slope, slope - slope_half, slope + slope_half, n)
        offset = Interval(intercept, intercept - intercept_half, intercept + intercept_half, n)
    else:
        scale = Interval(slope, None, None, n)
        offset = Interval(intercept, None, None, n)

    fitted = [r for r in level if r.status is Status.OK and r.measured_m is not None]
    air = (
        min(r.temperature_c for r in fitted),
        max(r.temperature_c for r in fitted),
        min(r.relative_humidity for r in fitted),
        max(r.relative_humidity for r in fitted),
    )
    ok_total = sum(d.ok for d in distances)
    lost_total = sum(d.lost for d in distances)
    return Calibration(
        distances=distances,
        dropout=_share(lost_total, ok_total + lost_total),
        scale=scale,
        offset_m=offset,
        noise_std=_sd_interval(residual_sd, dof, n),
        residual_dof=dof,
        noise_varies=_varies(d.noise for d in distances),
        dropout_varies=_varies(d.dropout for d in distances if d.ok + d.lost),
        air=air,
        faults=dict(faults),
        set_aside=len(rows) - len(level),
    )


def _show(interval: Interval | None, digits: int, unit: str = "") -> str:
    if interval is None or interval.readings == 0:
        return "no readings"
    if math.isnan(interval.value):
        return "too few readings"
    value = f"{interval.value:.{digits}f}{unit}"
    if interval.low is None or interval.high is None:
        return f"{value} (too few readings for an interval)"
    return f"{value} [{interval.low:.{digits}f}, {interval.high:.{digits}f}]"


def render_report(fit: Calibration) -> str:
    """The calibration as a Markdown report."""
    lines = [
        "# HC-SR04 calibration",
        "",
        "Values with their 95 % intervals and the readings behind them. Nothing is applied: copy the "
        "values you accept into the fields named.",
        "",
        "| Quantity | Value [95 % interval] | Readings | Fills |",
        "| :--- | :--- | ---: | :--- |",
        f"| Scale (measured / true) | {_show(fit.scale, 5)} | {fit.scale.readings} | "
        f"`HcSr04Settings.scale` = {fit.settings_scale:.5f} |",
        f"| Offset | {_show(fit.offset_m, 4, ' m')} | {fit.offset_m.readings} | "
        f"`HcSr04Settings.offset_m` = {fit.settings_offset_m:.4f} |",
        f"| Range noise (residual sd, {fit.residual_dof} degrees of freedom) | "
        f"{_show(fit.noise_std, 4, ' m')} | {fit.noise_std.readings} | `hc_sr04()` `noise_std` |",
        f"| Dropout (no echo) | {_show(fit.dropout, 4)} | {fit.dropout.readings} | "
        "`hc_sr04()` `dropout_prob` |",
        "",
        "## Per distance",
        "",
        "| Distance | OK | No echo | Dropout | Mean range | Noise (sd) |",
        "| ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for d in fit.distances:
        mean = "no readings" if d.mean_m is None else f"{d.mean_m:.4f} m"
        lines.append(
            f"| {d.distance_m:g} m | {d.ok} | {d.lost} | {_show(d.dropout, 4)} | {mean} | "
            f"{_show(d.noise, 4, ' m')} |"
        )
    lines += ["", "## Notes", ""]
    if fit.noise_varies is None:
        lines.append(
            "- Whether the noise varies with distance: cannot tell (fewer than two distances with "
            "ten or more readings)."
        )
    elif fit.noise_varies:
        lines.append(
            "- The noise differs between distances (their intervals do not overlap): one "
            "`noise_std` cannot represent it, and the scale and offset intervals, which assume the "
            "same noise at every distance, are too narrow."
        )
    else:
        lines.append(
            "- The noise is consistent across distances (every pair of intervals overlaps)."
        )
    if fit.dropout_varies:
        lines.append(
            "- The dropout differs between distances (their intervals do not overlap): one "
            "`dropout_prob` cannot represent it."
        )
    low_t, high_t, low_rh, high_rh = fit.air
    lines.append(
        f"- Logged air: {low_t:.1f} to {high_t:.1f} °C, {low_rh:.0f} to {high_rh:.0f} % humidity. "
        "The scale is relative to it: run the driver with the air it was logged at."
    )
    faults = ", ".join(f"{name} {count}" for name, count in sorted(fit.faults.items())) or "none"
    lines.append(f"- Faults, counted apart from dropout: {faults}.")
    lines.append(f"- Readings at an angle, set aside: {fit.set_aside}.")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Fit a log and write the report; 2 if the log cannot be fitted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--log", required=True, help="CSV log of pings (see LOG_FIELDS).")
    parser.add_argument("--report", required=True, help="Markdown report to write.")
    args = parser.parse_args(argv)
    try:
        fit = calibrate(read_log(args.log))
    except ValueError as error:
        print(f"Cannot calibrate from {args.log}: {error}", file=sys.stderr)
        return 2
    Path(args.report).write_text(render_report(fit), encoding="utf-8")
    print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
