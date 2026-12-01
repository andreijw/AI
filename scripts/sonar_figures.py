"""The HC-SR04 figures of ``docs/learn/navigation/sim-and-sensors.md``, drawn from the real code.

``make_doc_media.py`` makes them from a ``sonar`` recipe and loads this file only then. Each figure is a
data function (NumPy and the library, no matplotlib) and a drawing function; :func:`render` turns one into
an RGB image. ``tests/test_sonar_figures.py`` pins the claim each caption makes against the data.

- ``cone``: the two-way beam pattern, and the tilts at which a flat wall answers, by range.
- ``sweep``: a sonar turned through 360° in a room, its readings beside a lidar along its axis.
- ``echoes``: every candidate echo of one ping, against the detection threshold.
- ``timing``: the trigger and echo lines on the fake chip over four scripted pings.
- ``calibration``: a simulated sensor with a known error, logged through the driver and fitted.

Only ``calibration`` draws random numbers, from the recipe's ``seed``; the other four are the same for any
seed. Plain classes and NamedTuples only: the file is loaded by path without registering in
``sys.modules``, which a dataclass needs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from PIL import Image

from rl_navigation.hardware.calibration import Calibration, LogRow, calibrate, log_pings
from rl_navigation.hardware.fake_gpio import FakeChip, VirtualClock
from rl_navigation.hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_navigation.hardware.hcsr04_device import HcSr04Device, ScriptedEcho, round_trip_ns
from rl_navigation.hardware.range_finder import Reading, Status
from rl_navigation.sim.echoes import Echo, EchoKind, echoes, ping
from rl_navigation.sim.geometry import Arena, cast_rays
from rl_navigation.sim.ultrasound import HC_SR04_MODEL, piston_directivity, speed_of_sound

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FIGURES = ("cone", "sweep", "echoes", "timing", "calibration")
MODEL = HC_SR04_MODEL
DPI = 100

# The room of the sweep and the echo list: 4 x 3 m, a 0.25 m cylinder and a 0.6 x 0.5 m box.
ROOM = Arena(
    4.0,
    3.0,
    circle_centers=np.array([[2.9, 2.0]]),
    circle_radii=np.array([0.25]),
    boxes=np.array([[2.4, 0.5, 3.0, 1.0]]),
)
ORIGIN = (1.2, 1.4)
ECHO_AXIS_DEG = 35.0

TRIGGER, ECHO = 23, 24
TIMING_SCRIPT = (0.5, 1.5, None, 3.0)  # metres; None is nothing to hear

# The simulated sensor the calibration figure recovers: measured = scale * d + offset, plus noise, and
# a share of pings lost. Illustrative values, not a real sensor's.
TRUTH = {"scale": 1.03, "offset_m": 0.012, "noise_std": 0.004, "dropout": 0.05}
CALIBRATION_DISTANCES = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
PINGS_PER_DISTANCE = 40

# Colours: the first three categorical slots (they stay apart for colour-blind readers when all are on
# screen together), grey ink for everything that is not data.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, LIGHT = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
KIND_STYLE = {
    EchoKind.PLANE: (BLUE, "o", "plane (wall, box side)"),
    EchoKind.CYLINDER: (ORANGE, "s", "cylinder"),
    EchoKind.CORNER: (AQUA, "^", "concave corner"),
    EchoKind.EDGE: (MUTED, "D", "convex edge"),
}


# --- data ----------------------------------------------------------------------------------------


def first_null_deg() -> float:
    """The piston's first null: ``sin(theta) = j11 / (k a)``, ``j11 = 3.8317`` the first zero of J1."""
    ka = 2.0 * math.pi * MODEL.piston_radius_m / MODEL.wavelength_m
    return math.degrees(math.asin(3.8317 / ka))


def _wall_answers(range_m: float, tilt_deg: float) -> bool:
    """Does a flat wall ``range_m`` away answer a sensor tilted ``tilt_deg`` off its normal?

    The wall is x = 0 of a 20 m arena, so every other wall and corner is out of range.
    """
    reading, kind = ping(_OPEN, np.array([range_m, 10.0]), math.pi + math.radians(tilt_deg), MODEL)
    return kind is EchoKind.PLANE and abs(reading - range_m) < 0.05


_OPEN = Arena(20.0, 20.0)


def main_lobe_edge_deg(range_m: float) -> float:
    """The widest tilt inside the main lobe at which a wall ``range_m`` away answers (0 if none)."""
    if not _wall_answers(range_m, 0.0):
        return 0.0
    low, high = 0.0, first_null_deg()
    for _ in range(30):  # 41° / 2^30: far below a pixel
        middle = (low + high) / 2.0
        low, high = (middle, high) if _wall_answers(range_m, middle) else (low, middle)
    return low


class Cone(NamedTuple):
    pattern_deg: np.ndarray  # off-axis angle
    pattern_db: np.ndarray  # two-way directivity, D^2 in dB
    ranges_m: np.ndarray  # rows of ``answers``
    tilts_deg: np.ndarray  # columns of ``answers``
    answers: np.ndarray  # does the wall answer, (ranges, tilts)
    edge_ranges_m: np.ndarray
    edge_deg: np.ndarray  # main_lobe_edge_deg at each edge range


def cone_data() -> Cone:
    pattern_deg = np.linspace(0.0, 90.0, 361)
    gain = (
        piston_directivity(np.radians(pattern_deg), MODEL.piston_radius_m, MODEL.wavelength_m) ** 2
    )
    pattern_db = 20.0 * np.log10(np.maximum(gain, 1e-12))  # D^2 is the two-way amplitude
    ranges = np.round(np.arange(0.1, 4.55, 0.1), 2)
    tilts = np.arange(0.0, 71.0, 2.0)
    answers = np.array([[_wall_answers(r, t) for t in tilts] for r in ranges])
    edge_ranges = np.round(np.arange(0.5, 4.45, 0.1), 2)
    edge = np.array([main_lobe_edge_deg(r) for r in edge_ranges])
    return Cone(pattern_deg, pattern_db, ranges, tilts, answers, edge_ranges, edge)


class Sweep(NamedTuple):
    axes_rad: np.ndarray
    readings: np.ndarray  # inf where nothing answered
    kinds: list[EchoKind | None]
    lidar: np.ndarray  # cast_rays along each axis


def sweep_data() -> Sweep:
    origin = np.array(ORIGIN)
    axes = np.radians(np.arange(0.0, 360.0, 1.0))
    pings = [ping(ROOM, origin, float(axis), MODEL) for axis in axes]
    lidar = cast_rays(ROOM, origin[None, :], axes[None, :])[0]
    return Sweep(axes, np.array([r for r, _ in pings]), [k for _, k in pings], lidar)


class Echoes(NamedTuple):
    axis_deg: float
    found: Echo
    reading: float
    kind: EchoKind | None
    axis_reach: float  # cast_rays along the axis


def echoes_data() -> Echoes:
    origin, axis = np.array(ORIGIN), math.radians(ECHO_AXIS_DEG)
    reading, kind = ping(ROOM, origin, axis, MODEL)
    reach = float(cast_rays(ROOM, origin[None, :], np.array([[axis]]))[0, 0])
    return Echoes(ECHO_AXIS_DEG, echoes(ROOM, origin, axis, MODEL), reading, kind, reach)


class _RecordingChip(FakeChip):
    """A fake chip that also records the levels a device drives on ``ECHO``; ``writes`` has the
    driver's own."""

    def __init__(self, clock: VirtualClock) -> None:
        self.echo_levels: list[tuple[int, bool]] = []
        super().__init__(clock)

    def drive(self, offset: int, value: bool) -> None:
        if offset == ECHO:
            self.echo_levels.append((self.clock.now_ns(), value))
        super().drive(offset, value)


class Timing(NamedTuple):
    trigger: list[
        tuple[int, bool]
    ]  # (time_ns, level) of every trigger write, the initial one first
    echo: list[tuple[int, bool]]  # (time_ns, level) the module drove, the initial low first
    readings: list[Reading]
    end_ns: int


def timing_data() -> Timing:
    chip = _RecordingChip(VirtualClock(start_ns=0))
    target = ScriptedEcho(TIMING_SCRIPT[0])
    HcSr04Device(chip, TRIGGER, ECHO, target)
    readings = []
    with HcSr04(chip, chip.clock, HcSr04Settings(trigger=TRIGGER, echo=ECHO)) as sonar:
        for range_m in TIMING_SCRIPT:
            target.range_m = range_m
            readings.append(sonar.measure())
    trigger = [(write.time_ns, write.value) for write in chip.writes if write.offset == TRIGGER]
    return Timing(trigger, chip.echo_levels, readings, chip.clock.now_ns() + 25_000_000)


class _Target:
    """A target ``distance_m`` away, seen as ``TRUTH`` says (as tests/test_hcsr04_calibration.py's)."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.distance_m = CALIBRATION_DISTANCES[0]

    def round_trip_ns(self, time_ns: int) -> int | None:
        if self.rng.random() < TRUTH["dropout"]:
            return None
        noise = TRUTH["noise_std"] * self.rng.standard_normal()
        seen = TRUTH["scale"] * self.distance_m + TRUTH["offset_m"] + noise
        return round_trip_ns(seen, speed_of_sound(20.0, 50.0))


class CalibrationRun(NamedTuple):
    rows: list[LogRow]
    fit: Calibration


def calibration_data(seed: int) -> CalibrationRun:
    target = _Target(np.random.default_rng(seed))
    chip = FakeChip(VirtualClock())
    HcSr04Device(chip, TRIGGER, ECHO, target)
    rows: list[LogRow] = []
    with HcSr04(chip, chip.clock, HcSr04Settings(trigger=TRIGGER, echo=ECHO)) as sonar:
        for distance in CALIBRATION_DISTANCES:
            target.distance_m = distance
            rows += log_pings(sonar, distance, PINGS_PER_DISTANCE)
    return CalibrationRun(rows, calibrate(rows))


# --- drawing -------------------------------------------------------------------------------------


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _legend(ax: Axes, **options: Any) -> None:
    legend = ax.legend(fontsize=7.5, frameon=False, labelcolor=MUTED, **options)
    legend.set_zorder(5)


def _draw_cone(fig: Figure, data: Cone) -> None:
    pattern, region = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})
    pattern.plot(data.pattern_deg, data.pattern_db, color=BLUE, linewidth=1.6)
    pattern.axhline(-6.0, color=LIGHT, linewidth=0.8, linestyle="--")
    pattern.annotate(
        "-6 dB",
        (88.0, -6.0),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=7.5,
        color=MUTED,
        ha="right",
    )
    pattern.set_ylim(-70.0, 2.0)
    pattern.set_xlim(0.0, 90.0)
    pattern.set_xlabel("angle off the axis (°)")
    pattern.set_ylabel("two-way gain (dB)")
    _style(pattern, "Beam pattern (a piston, out and back)")

    step = data.tilts_deg[1] - data.tilts_deg[0]
    extent = (
        data.tilts_deg[0] - step / 2,
        data.tilts_deg[-1] + step / 2,
        0.05,
        data.ranges_m[-1] + 0.05,
    )
    region.imshow(
        data.answers.astype(float),
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=_two_tone(),
        interpolation="nearest",
    )
    region.plot(
        data.edge_deg, data.edge_ranges_m, color=BLUE, linewidth=1.6, label="main-lobe edge"
    )
    region.axvline(first_null_deg(), color=MUTED, linewidth=0.8, linestyle=":", label="first null")
    region.set_xlabel("wall tilt off the sensor's axis (°)")
    region.set_ylabel("distance to the wall (m)")
    region.set_xlim(0.0, 70.0)
    _style(region, "Where a flat wall answers (shaded)")
    region.grid(False)
    _legend(region, loc="upper right")


def _two_tone() -> Any:
    from matplotlib.colors import ListedColormap

    return ListedColormap(["#ffffff", "#cfe2f8"])


def _draw_sweep(fig: Figure, data: Sweep) -> None:
    room, trace = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1]})
    from matplotlib.patches import Circle, Rectangle

    origin = np.array(ORIGIN)
    room.add_patch(
        Rectangle((0.0, 0.0), ROOM.width, ROOM.height, fill=False, edgecolor=INK, linewidth=1.4)
    )
    for centre, radius in zip(ROOM.circle_centers, ROOM.circle_radii, strict=True):
        room.add_patch(Circle(tuple(centre), float(radius), color=LIGHT))
    for x0, y0, x1, y1 in ROOM.boxes:
        room.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=LIGHT))
    for axis, reach in zip(data.axes_rad[::10], data.lidar[::10], strict=True):
        end = origin + reach * np.array([math.cos(axis), math.sin(axis)])
        room.plot(*zip(origin, end, strict=True), color=GRID, linewidth=0.6, zorder=0)
    for kind, (colour, marker, label) in KIND_STYLE.items():
        mask = np.array([k is kind for k in data.kinds])
        if mask.any():
            points = origin + data.readings[mask, None] * np.column_stack(
                [np.cos(data.axes_rad[mask]), np.sin(data.axes_rad[mask])]
            )
            room.scatter(*points.T, s=9, color=colour, marker=marker, label=label, linewidths=0)
    room.scatter(*origin, s=60, color=INK, marker="^", zorder=4)
    room.set_aspect("equal")
    room.set_xlim(-0.6, 4.6)
    room.set_ylim(-0.6, 3.4)
    _style(room, "Each reading drawn along the sensor's axis")
    room.grid(False)
    _legend(room, loc="lower left", ncol=3, bbox_to_anchor=(0.0, -0.25))

    degrees = np.degrees(data.axes_rad)
    trace.plot(degrees, data.lidar, color=LIGHT, linewidth=1.4, label="lidar along the axis")
    for kind, (colour, marker, _label) in KIND_STYLE.items():
        mask = np.array([k is kind for k in data.kinds])
        if mask.any():
            trace.scatter(
                degrees[mask], data.readings[mask], s=7, color=colour, marker=marker, linewidths=0
            )
    silent = ~np.isfinite(data.readings)
    trace.scatter(
        degrees[silent],
        np.full(silent.sum(), 4.2),
        s=8,
        color=MUTED,
        marker="x",
        linewidths=0.8,
        label="no echo (plotted at 4.2 m)",
    )
    trace.set_xlim(0.0, 360.0)
    trace.set_ylim(0.0, 4.4)
    trace.set_xticks(range(0, 361, 60))
    trace.set_xlabel("sensor axis (°, 0 = +x)")
    trace.set_ylabel("range (m)")
    _style(trace, "Reading and lidar range, by axis")
    _legend(trace, loc="lower right")


def _draw_echoes(fig: Figure, data: Echoes) -> None:
    ax = fig.subplots()
    snr_db = 20.0 * np.log10(np.maximum(data.found.snr, 1e-6))
    for kind, (colour, marker, label) in KIND_STYLE.items():
        mask = data.found.kinds == kind
        if mask.any():
            ax.scatter(
                data.found.ranges[mask],
                snr_db[mask],
                s=36,
                color=colour,
                marker=marker,
                label=label,
                linewidths=0,
            )
    for r, s, off in zip(data.found.ranges, snr_db, data.found.off_axis, strict=True):
        ax.annotate(
            f"{math.degrees(off):.0f}°",
            (r, s),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7.5,
            color=MUTED,
        )
    ax.axhline(0.0, color=INK, linewidth=0.8, linestyle="--")
    ax.annotate(
        "detection threshold",
        (data.axis_reach + 0.05, 0.0),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=7.5,
        color=INK,
    )
    ax.axvline(data.reading, color=BLUE, linewidth=1.0)
    ax.annotate(
        f"reading {data.reading:.3f} m",
        (data.reading, -58.0),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7.5,
        color=INK,
    )
    ax.axvline(data.axis_reach, color=LIGHT, linewidth=1.0, linestyle=":")
    ax.annotate(
        f"lidar along the axis {data.axis_reach:.2f} m",
        (data.axis_reach, -58.0),
        xytext=(-4, 0),
        textcoords="offset points",
        fontsize=7.5,
        color=MUTED,
        ha="right",
    )
    ax.set_ylim(-60.0, None)
    ax.set_xlabel("range of the reflecting point (m)")
    ax.set_ylabel("echo over threshold (dB)")
    _style(
        ax, f"Candidate echoes of one ping, axis {data.axis_deg:.0f}° (label: angle off the axis)"
    )
    _legend(ax, loc="center", bbox_to_anchor=(0.62, 0.45))


def _steps(levels: list[tuple[int, bool]], end_ns: int) -> tuple[list[float], list[int]]:
    times = [time / 1e6 for time, _ in levels] + [end_ns / 1e6]
    values = [int(value) for _, value in levels] + [int(levels[-1][1])]
    return times, values


def _draw_timing(fig: Figure, data: Timing) -> None:
    trigger, echo = fig.subplots(2, 1, sharex=True)
    trigger.step(*_steps(data.trigger, data.end_ns), where="post", color=BLUE, linewidth=1.2)
    echo.step(*_steps(data.echo, data.end_ns), where="post", color=BLUE, linewidth=1.2)
    rises = [time for time, value in data.echo if value]
    falls = [time for time, value in data.echo[1:] if not value]  # [0] is the initial low
    pulses = zip(rises, falls, data.readings, TIMING_SCRIPT, strict=True)
    for rise, fall, reading, scripted in pulses:
        target = "nothing" if scripted is None else f"{scripted} m"
        result = f"{reading.range_m:.3f} m" if reading.status is Status.OK else "max_range"
        # After a short pulse; inside a long one, where the next ping's edges would cross the label.
        at = fall if fall - rise < 20_000_000 else rise
        echo.annotate(
            f"target {target}\n{reading.status.name}, {result}",
            (at / 1e6, 0.5),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
            va="center",
        )
    for ax, name in ((trigger, "TRIG"), (echo, "ECHO")):
        ax.set_ylim(-0.15, 1.25)
        ax.set_yticks([0, 1], ["low", "high"])
        ax.set_ylabel(name)
        _style(ax, "")
    trigger.set_title(
        "Driver pulses TRIG for 10 µs; the module holds ECHO high for the round trip",
        fontsize=10,
        color=INK,
        loc="left",
    )
    echo.set_xlabel("virtual time (ms)")


def _draw_calibration(fig: Figure, data: CalibrationRun) -> None:
    fit = data.fit
    scatter, residual, dropout = fig.subplots(1, 3)
    ok = [(row.true_distance_m, row.measured_m) for row in data.rows if row.status is Status.OK]
    true, measured = (np.array(column, dtype=float) for column in zip(*ok, strict=True))
    line = np.array([0.0, 3.7])
    scatter.plot(line, line, color=LIGHT, linewidth=1.0, linestyle=":", label="measured = true")
    scatter.scatter(true, measured, s=6, color=BLUE, alpha=0.5, linewidths=0, label="pings")
    scatter.plot(
        line,
        fit.scale.value * line + fit.offset_m.value,
        color=ORANGE,
        linewidth=1.2,
        label=f"fit {fit.scale.value:.4f} d + {fit.offset_m.value * 1e3:.1f} mm",
    )
    scatter.set_xlabel("true distance (m)")
    scatter.set_ylabel("measured (m)")
    _style(scatter, "Pings and the fitted line")
    _legend(scatter, loc="upper left")

    off = (measured - (fit.scale.value * true + fit.offset_m.value)) * 1e3
    residual.scatter(true, off, s=6, color=BLUE, alpha=0.5, linewidths=0)
    residual.axhline(0.0, color=LIGHT, linewidth=0.8)
    residual.set_xlabel("true distance (m)")
    residual.set_ylabel("residual (mm)")
    _style(residual, f"Residuals: noise sd {fit.noise_std.value * 1e3:.2f} mm")

    distances = np.array([d.distance_m for d in fit.distances])
    share = np.array([d.dropout.value for d in fit.distances]) * 100.0
    low = np.array([d.dropout.low for d in fit.distances]) * 100.0
    high = np.array([d.dropout.high for d in fit.distances]) * 100.0
    dropout.errorbar(
        distances,
        share,
        yerr=[share - low, high - share],
        fmt="o",
        color=BLUE,
        markersize=4,
        capsize=3,
        linewidth=1.0,
    )
    dropout.axhline(
        TRUTH["dropout"] * 100.0,
        color=LIGHT,
        linewidth=1.0,
        linestyle=":",
        label=f"true {TRUTH['dropout'] * 100:.0f} %",
    )
    dropout.set_xlabel("true distance (m)")
    dropout.set_ylabel("lost pings (%)")
    _style(dropout, "Dropout per distance, 95 % intervals")
    _legend(dropout, loc="upper left")


_FIGURES: dict[
    str, tuple[tuple[float, float], Callable[[int], Any], Callable[[Figure, Any], None]]
] = {
    "cone": ((10.0, 3.6), lambda seed: cone_data(), _draw_cone),
    "sweep": ((11.0, 4.4), lambda seed: sweep_data(), _draw_sweep),
    "echoes": ((8.0, 3.6), lambda seed: echoes_data(), _draw_echoes),
    "timing": ((10.0, 3.4), lambda seed: timing_data(), _draw_timing),
    "calibration": ((12.0, 3.6), calibration_data, _draw_calibration),
}


def render(figure: str, seed: int) -> Image.Image:
    """Draw ``figure`` (one of :data:`FIGURES`) and return it as an RGB image.

    Raises:
        ImportError: matplotlib is not installed.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    size, data, draw = _FIGURES[figure]
    fig = Figure(figsize=size, dpi=DPI, layout="constrained")
    FigureCanvasAgg(fig)
    draw(fig, data(seed))
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
    return Image.fromarray(rgba).convert("RGB")
