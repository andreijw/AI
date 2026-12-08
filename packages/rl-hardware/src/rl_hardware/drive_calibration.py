"""Calibrating the drive from spins with the wheels lifted: each wheel's dead zone, top speed and
direction, and the ``[drive]`` settings that undo them.

A desk tool that :mod:`rl_hardware` does not import. Run it on a log::

    python -m rl_hardware.drive_calibration --spins spins.csv --wheel-diameter 0.065

**The log** has one row per spin (:data:`SPIN_FIELDS`): ``kind`` ``spin``, the ``wheel`` (``left`` or
``right``), the ``duty`` written (``python -m rl_hardware.motorplate_cli spin``), the counted window in
``seconds`` and the ``revolutions`` counted in it, **positive when the wheel turned the way that would
move the robot forward**. A ``breakaway`` row (``spin --breakaway``) has the duty at which the wheel first
started from rest, and no seconds or revolutions.

**The fit.** The drive writes ``duty = sign(s) (dz + (1 - dz) |s| / max)`` for a wheel speed ``s``
(:func:`~rl_hardware.drive.speed_to_duty`), so a wheel turns at ``|s| = a |d| + c`` above its dead zone:
one line for each direction of the duty, with ``dz = -c / a`` and ``max = a + c`` (the line at full
duty). The two directions are fitted apart, because a single line through signed speeds would lay their
opposite intercepts on top of each other and lose the dead zone. Each fit uses the duties that turned the
wheel (:func:`~rl_hardware.line_fit.fit_line`): ``max`` with its mean-response interval, ``dz`` with the
delta method's, from three degrees of freedom (five turning duties) up. The largest duty that did not turn
the wheel is kept beside it, and so is the breakaway duty: static friction makes the duty that starts a
wheel from rest larger than the dead zone of a turning one.

**Into the drive's settings.** A wheel turning backward for a positive duty is ``<side>_inverted`` (every
turning row must agree). The drive has one model per wheel but not per direction, so each wheel takes its
directions' larger dead zone and smaller top speed, and the report says when the two differ. Then
``max_wheel_speed`` is the slower wheel's top speed, ``<side>_gain = max_wheel_speed / max_side`` trims
the faster one, and each wheel keeps its own dead zone (``left_dead_zone``, ``right_dead_zone``): with
both the inversion is exact. These are unloaded speeds: on the floor the straight runs check them (MOT-3).

**The report** prints the ``[drive]`` lines for the robot's settings file
(:mod:`rl_hardware.drive_config`). It never edits a file.

**A rehearsal.** A log made on the simulated plate (``motorplate_cli spin ... --simulate``,
:mod:`rl_hardware.motorplate_sim`) is checked with ``--compare-simulated``: each fitted dead zone and top
speed beside the simulated wheels' truth, whether the truth is within its interval, and the ``[drive]``
lines a perfect fit would give (:func:`compare_report`).
"""

import argparse
import csv
import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from rl_hardware.cli_args import POSITIVE
from rl_hardware.drive_config import DriveSettings, WheelSettings, drive_settings, wheel_settings
from rl_hardware.line_fit import Interval, LineFit, fit_line, varies
from rl_hardware.motorplate_sim import DEFAULT_DIAMETER_M, DEFAULT_WHEELS, SimWheel

TRUTH_TOLERANCE = 1e-9  # a noiseless log's interval is a point, the truth up to rounding
SPIN_FIELDS = ("kind", "wheel", "duty", "seconds", "revolutions")
WHEELS = ("left", "right")
KINDS = ("spin", "breakaway")


class SpinRow(NamedTuple):
    """One row of a spin log; see the module docstring for the fields."""

    kind: str
    wheel: str
    duty: float
    seconds: float | None
    revolutions: float | None


class DirectionFit(NamedTuple):
    """One wheel's response to one sign of duty.

    Attributes:
        sign: +1 for positive duties, -1 for negative ones.
        line: ``|speed|`` on ``|duty|`` over the duties that turned the wheel.
        dead_zone: Where the line reaches 0, with its interval.
        max_speed: The line at full duty, in m/s, with its interval.
        still_at: The largest duty (signed) that did not turn the wheel, or None.
        breakaway: The logged duty (signed) that first started it from rest, or None.
    """

    sign: int
    line: LineFit
    dead_zone: Interval
    max_speed: Interval
    still_at: float | None
    breakaway: float | None


class WheelFit(NamedTuple):
    """One wheel's fit: its direction and the two signs of duty."""

    wheel: str
    inverted: bool
    directions: tuple[DirectionFit, ...]

    @property
    def settings(self) -> WheelSettings:
        """What the drive needs of it: the cautious direction's dead zone and top speed."""
        return wheel_settings(
            ((d.dead_zone.value, d.max_speed.value) for d in self.directions),
            inverted=self.inverted,
        )

    @property
    def dead_zone(self) -> float:
        """The larger of the two directions' dead zones, at least 0."""
        return self.settings.dead_zone

    @property
    def max_speed(self) -> float:
        """The smaller of the two directions' top speeds."""
        return self.settings.max_speed

    @property
    def directions_differ(self) -> bool:
        """Whether the two directions' dead zones or top speeds have intervals that do not overlap."""
        return bool(
            varies(d.dead_zone for d in self.directions)
            or varies(d.max_speed for d in self.directions)
        )


class SpinCalibration(NamedTuple):
    """Both wheels' fits, and the drive settings they give."""

    wheels: dict[str, WheelFit]
    wheel_diameter_m: float

    @property
    def settings(self) -> DriveSettings:
        """The drive's settings the two wheels give."""
        return drive_settings(self.wheels["left"].settings, self.wheels["right"].settings)

    @property
    def max_wheel_speed(self) -> float:
        """The slower wheel's top speed."""
        return self.settings.max_wheel_speed

    @property
    def gains(self) -> tuple[float, float]:
        """``(left, right)`` trims: the top speed over each wheel's own."""
        return self.settings.gains

    @property
    def dead_zones(self) -> tuple[float, float]:
        """``(left, right)`` dead zones."""
        return self.settings.dead_zones

    @property
    def inverted(self) -> tuple[bool, bool]:
        """``(left, right)``: whether a positive duty turns the wheel backward."""
        return self.settings.inverted

    def drive_settings(self) -> str:
        """The fitted ``[drive]`` keys, as TOML lines for the robot's settings file."""
        return self.settings.toml()


def _speed(row: SpinRow, diameter: float) -> float:
    assert row.seconds is not None and row.revolutions is not None
    return row.revolutions * math.pi * diameter / row.seconds


def _check(row: SpinRow) -> None:
    if row.kind not in KINDS:
        raise ValueError(f"A row's kind must be one of {KINDS}, got {row.kind!r}.")
    if row.wheel not in WHEELS:
        raise ValueError(f"A row's wheel must be left or right, got {row.wheel!r}.")
    if not (math.isfinite(row.duty) and 0.0 < abs(row.duty) <= 1.0):
        raise ValueError(f"A row's duty must be in [-1, 1] and not 0, got {row.duty!r}.")
    if row.kind == "spin" and not (
        row.seconds is not None
        and row.revolutions is not None
        and math.isfinite(row.seconds)
        and row.seconds > 0
        and math.isfinite(row.revolutions)
    ):
        raise ValueError(f"A spin needs positive seconds and counted revolutions: {row}.")


def _direction(
    wheel: str, sign: int, spins: list[tuple[float, float]], breakaways: list[float]
) -> DirectionFit:
    mine = [(d, s) for d, s in spins if (d > 0) == (sign > 0)]
    turning = [(abs(d), abs(s)) for d, s in mine if s != 0.0]
    if len({d for d, _ in turning}) < 2:
        side = "positive" if sign > 0 else "negative"
        raise ValueError(
            f"The {wheel} wheel's {side} duties turned it at fewer than two duties: the fit needs two "
            "or more (five give it intervals)."
        )
    still = [d for d, s in mine if s == 0.0]
    line = fit_line(turning)
    if line.slope.value <= 0.0:
        side = "positive" if sign > 0 else "negative"
        raise ValueError(
            f"The {wheel} wheel's {side} duties do not turn it faster as they rise (slope "
            f"{line.slope.value:.3g} m/s per unit duty): check the log for a miscounted spin."
        )
    own_breakaways = [d for d in breakaways if (d > 0) == (sign > 0)]
    return DirectionFit(
        sign=sign,
        line=line,
        dead_zone=line.root(),
        max_speed=line.at(1.0),
        still_at=max(still, key=abs) if still else None,
        breakaway=own_breakaways[-1] if own_breakaways else None,
    )


def _wheel(wheel: str, rows: list[SpinRow], diameter: float) -> WheelFit:
    spins = [(r.duty, _speed(r, diameter)) for r in rows if r.kind == "spin" and r.wheel == wheel]
    if not spins:
        raise ValueError(f"The log has no spins of the {wheel} wheel.")
    agree = {math.copysign(1.0, d * s) for d, s in spins if s != 0.0}
    if len(agree) > 1:
        raise ValueError(
            f"The {wheel} wheel turned both ways against the sign of its duty: check the signs of "
            "its revolutions (positive is the way that moves the robot forward)."
        )
    inverted = agree == {-1.0}
    breakaways = [r.duty for r in rows if r.kind == "breakaway" and r.wheel == wheel]
    directions = tuple(_direction(wheel, sign, spins, breakaways) for sign in (1, -1))
    return WheelFit(wheel, inverted, directions)


def fit_spins(rows: Iterable[SpinRow], wheel_diameter_m: float) -> SpinCalibration:
    """Fit both wheels from a spin log; see the module docstring.

    Raises:
        ValueError: A bad row or diameter, a wheel missing, a wheel whose turns disagree with its duty's
            sign, or a direction with fewer than two duties that turned the wheel.
    """
    if not (math.isfinite(wheel_diameter_m) and wheel_diameter_m > 0):
        raise ValueError(f"The wheel diameter must be positive, got {wheel_diameter_m!r}.")
    rows = list(rows)
    for row in rows:
        _check(row)
    wheels = {wheel: _wheel(wheel, rows, wheel_diameter_m) for wheel in WHEELS}
    return SpinCalibration(wheels, wheel_diameter_m)


def _show(interval: Interval, digits: int) -> str:
    if interval.low is None or interval.high is None:
        return f"{interval.value:.{digits}f} (no interval: fewer than five duties)"
    return f"{interval.value:.{digits}f} [{interval.low:.{digits}f}, {interval.high:.{digits}f}]"


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f}"


def render_report(fit: SpinCalibration) -> str:
    """The calibration as text: each wheel and direction, then the ``[drive]`` lines."""
    lines = [f"Spins with the wheels lifted, wheel diameter {fit.wheel_diameter_m} m.", ""]
    for name, wheel in fit.wheels.items():
        turn = "backward (inverted)" if wheel.inverted else "forward"
        lines.append(f"{name} wheel: a positive duty turns it {turn}.")
        for direction in wheel.directions:
            sign = "positive" if direction.sign > 0 else "negative"
            lines.append(
                f"  {sign} duties: dead zone {_show(direction.dead_zone, 3)}, top speed "
                f"{_show(direction.max_speed, 3)} m/s, from {direction.line.n} spins; still at "
                f"{_signed(direction.still_at)}, breakaway {_signed(direction.breakaway)}"
            )
            if (
                direction.breakaway is not None
                and abs(direction.breakaway) > direction.dead_zone.value
            ):
                lines.append(
                    "    the breakaway is above the dead zone: from rest the wheel needs more (static "
                    "friction); the drive lifts a speed past the dead zone only."
                )
        if wheel.directions_differ:
            lines.append(
                "  the two directions differ: the drive takes the larger dead zone and the smaller top "
                "speed, so one direction runs a little slow."
            )
        lines.append("")
    left, right = fit.dead_zones
    lines.append(f"Dead zones: left {left:.3f}, right {right:.3f}; each wheel keeps its own.")
    lines += ["", "For the robot's settings file, under [drive]:", "", fit.drive_settings()]
    return "\n".join(lines) + "\n"


def _optional(text: str | None) -> float | None:
    # A short row (``breakaway,left,0.3``, its commas left off) reads its missing fields as None
    return float(text) if text is not None and text.strip() else None


def _required(record: dict[str, str | None], field: str, line: int) -> str:
    text = record.get(field)
    if text is None or not text.strip():
        raise ValueError(f"Line {line} of the log has no {field}.")
    return text.strip()


def read_spins(path: str | Path) -> list[SpinRow]:
    """The rows of a spin log.

    Raises:
        ValueError: A column is missing or a value is not a number.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in SPIN_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} lacks the columns {', '.join(missing)}.")
        return [
            SpinRow(
                _required(record, "kind", reader.line_num),
                _required(record, "wheel", reader.line_num),
                float(_required(record, "duty", reader.line_num)),
                _optional(record["seconds"]),
                _optional(record["revolutions"]),
            )
            for record in reader
        ]


def write_spins(rows: Sequence[SpinRow], path: str | Path) -> None:
    """Write ``rows`` as a spin log."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SPIN_FIELDS)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def _within(interval: Interval, truth: float) -> str:
    if interval.low is None or interval.high is None:
        return "no interval to judge by"
    inside = interval.low - TRUTH_TOLERANCE <= truth <= interval.high + TRUTH_TOLERANCE
    return "within its interval" if inside else "outside its interval"


def truth_settings(wheels: Sequence[SimWheel]) -> DriveSettings:
    """The ``[drive]`` settings a perfect fit of simulated ``wheels`` (``left`` and ``right``) gives."""
    by_name = {
        wheel.name: wheel_settings(
            [
                (wheel.truth.positive.dead_zone, wheel.truth.positive.max_wheel_speed),
                (wheel.truth.negative.dead_zone, wheel.truth.negative.max_wheel_speed),
            ],
            inverted=wheel.truth.inverted,
        )
        for wheel in wheels
    }
    return drive_settings(by_name["left"], by_name["right"])


def compare_report(fit: SpinCalibration, wheels: Sequence[SimWheel]) -> str:
    """A rehearsal's fit beside the simulated ``wheels`` it was made on: each dead zone and top speed
    against the truth, then the settings a perfect fit would give."""
    lines = ["Against the simulated wheels' truth (rl_hardware.motorplate_sim):", ""]
    for wheel in wheels:
        fitted = fit.wheels[wheel.name]
        agree = "agrees" if fitted.inverted == wheel.truth.inverted else "DISAGREES"
        lines.append(
            f"{wheel.name} wheel: inverted {str(fitted.inverted).lower()}, {agree} with the truth."
        )
        for direction in fitted.directions:
            model = wheel.truth.positive if direction.sign > 0 else wheel.truth.negative
            sign = "positive" if direction.sign > 0 else "negative"
            lines.append(
                f"  {sign} duties: dead zone {_show(direction.dead_zone, 3)}, truth "
                f"{model.dead_zone:.3f}: {_within(direction.dead_zone, model.dead_zone)}"
            )
            lines.append(
                f"  {sign} duties: top speed {_show(direction.max_speed, 3)} m/s, truth "
                f"{model.max_wheel_speed:.3f}: {_within(direction.max_speed, model.max_wheel_speed)}"
            )
        lines.append("")
    lines += ["A perfect fit would give:", "", truth_settings(wheels).toml()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tool; returns 0, or 2 when the log cannot be read or fitted."""
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.drive_calibration",
        description="Fit each wheel's dead zone, top speed and direction from spins, wheels lifted.",
    )
    parser.add_argument("--spins", required=True, help="the spin log (CSV)")
    parser.add_argument(
        "--wheel-diameter", type=POSITIVE, required=True, help="the wheels' diameter in metres"
    )
    parser.add_argument(
        "--compare-simulated",
        action="store_true",
        help="a rehearsal's log: put the fit beside the simulated wheels' truth",
    )
    args = parser.parse_args(argv)
    try:
        if args.compare_simulated and args.wheel_diameter != DEFAULT_DIAMETER_M:
            raise ValueError(
                f"The simulated wheels are {DEFAULT_DIAMETER_M} m across: give --wheel-diameter "
                f"{DEFAULT_DIAMETER_M} with --compare-simulated."
            )
        fit = fit_spins(read_spins(args.spins), args.wheel_diameter)
    except (OSError, ValueError) as error:
        print(f"drive_calibration: {error}", file=sys.stderr)
        return 2
    print(render_report(fit), end="")
    if args.compare_simulated:
        print()
        print(compare_report(fit, DEFAULT_WHEELS), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
