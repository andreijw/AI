"""The motor figures of ``docs/learn/navigation/motors.md``, drawn from the real code.

``make_doc_media.py`` makes them from a ``motor`` recipe and loads this file only then. Each figure is a
data function (the library and the simulated plate, no matplotlib) and a drawing function; :func:`render`
turns one into an RGB image. ``tests/test_motor_figures.py`` pins the claim each caption makes against the
data.

- ``model``: the simulated wheels' truth: wheel speed against duty, the dead zone in which a wheel does
  not turn, and the breakaway band in which a wheel at rest stays at rest but a turning one keeps going.
- ``calibration``: a whole wheels-lifted calibration rehearsed on the simulated plate, through the tool
  the robot uses (``motorplate_cli ... --simulate --fast``), fitted by ``drive_calibration``, beside the
  truth.

Only ``calibration`` draws random numbers (the counting errors), from the recipe's ``seed``. Plain classes
and NamedTuples only: the file is loaded by path without registering in ``sys.modules``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from PIL import Image

from rl_hardware import motorplate_cli
from rl_hardware.drive_calibration import SpinCalibration, SpinRow, fit_spins
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.motorplate_sim import DEFAULT_DIAMETER_M, DEFAULT_WHEELS, SimWheel

if TYPE_CHECKING:
    from matplotlib.figure import Figure

FIGURES = ("model", "calibration")
SPIN_SECONDS = 10.0  # each rehearsed spin's counted window, as TESTING.md MOT-2 asks


def _load_style() -> Any:
    path = Path(__file__).resolve().parent / "figure_style.py"
    spec = importlib.util.spec_from_file_location("figure_style", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STYLE = _load_style()


# --- data ----------------------------------------------------------------------------------------


class WheelCurve(NamedTuple):
    """One simulated wheel's truth along a grid of duties."""

    wheel: SimWheel
    duty: np.ndarray
    speed: np.ndarray  # turning, forward positive, m/s
    dead_zone: tuple[float, float]  # (negative duties' edge, positive duties'), signed
    breakaway: tuple[float, float]  # the duties that start it from rest, signed


def model_data() -> list[WheelCurve]:
    """Each default simulated wheel's speed for every duty once turning, its dead zone and breakaway."""
    duty = np.linspace(-1.0, 1.0, 801)
    curves = []
    for wheel in DEFAULT_WHEELS:
        truth = wheel.truth
        speed = np.array([truth.speed(float(d), turning=True)[0] for d in duty])
        positive, negative = truth.positive.dead_zone, truth.negative.dead_zone
        margin = truth.breakaway_margin
        curves.append(
            WheelCurve(
                wheel,
                duty,
                speed,
                (-negative, positive),
                (-(negative + margin), positive + margin),
            )
        )
    return curves


class Rehearsal(NamedTuple):
    """A rehearsed calibration: the log the tools printed, and its fit."""

    rows: list[SpinRow]
    fit: SpinCalibration


def _tool(argv: list[str]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = motorplate_cli.main([*argv, "--simulate", "--fast"], clock=VirtualClock())
    if code != 0:
        raise RuntimeError(f"motorplate_cli {' '.join(argv)} exited {code}")
    return out.getvalue()


def calibration_data(seed: int) -> Rehearsal:
    """TESTING.md MOT-2 on the simulated plate: each wheel's breakaway each way, then a spin at every
    0.1 from above it up to 1.0, counted as a person would (counting errors from ``seed``)."""
    rows = []
    spin = 0
    for wheel in DEFAULT_WHEELS:
        for sign in (1, -1):
            argv = ["spin", "--channel", str(wheel.channel), "--yes-wheels-lifted"]
            out = _tool([*argv, "--duty", f"{sign * 0.6}", "--breakaway"])
            match = re.search(r"breakaway at duty (-?[\d.]+)", out)
            if match is None:
                raise RuntimeError(f"no breakaway for the {wheel.name} wheel: {out}")
            breakaway = float(match.group(1))
            rows.append(SpinRow("breakaway", wheel.name, breakaway, None, None))
            for tenth in range(math.floor(abs(breakaway) * 10) + 1, 11):
                duty = sign * tenth / 10
                spin += 1
                out = _tool(
                    [*argv, "--duty", f"{duty}", "--seconds", f"{SPIN_SECONDS:g}"]
                    + ["--seed", f"{seed * 1000 + spin}"]
                )
                counted = re.search(r"Simulated count: (-?[\d.]+)", out)
                if counted is None:
                    raise RuntimeError(f"no count for the {wheel.name} wheel: {out}")
                rows.append(
                    SpinRow("spin", wheel.name, duty, SPIN_SECONDS, float(counted.group(1)))
                )
    return Rehearsal(rows, fit_spins(rows, DEFAULT_DIAMETER_M))


# --- drawing -------------------------------------------------------------------------------------


def _draw_model(fig: Figure, curves: list[WheelCurve]) -> None:
    for ax, curve in zip(fig.subplots(1, len(curves), sharey=True), curves, strict=True):
        low, high = curve.dead_zone
        ax.axvspan(low, high, color=STYLE.GRID, label="dead zone: it does not turn")
        for edge, start in zip(curve.dead_zone, curve.breakaway, strict=True):
            ax.axvspan(
                min(edge, start),
                max(edge, start),
                color=STYLE.ORANGE,
                alpha=0.25,
                linewidth=0,
                label="breakaway band" if edge > 0 else None,
            )
        ax.axhline(0.0, color=STYLE.LIGHT, linewidth=0.8)
        ax.plot(curve.duty, curve.speed, color=STYLE.BLUE, linewidth=1.6, label="speed, turning")
        for side, start in zip((-1, 1), curve.breakaway, strict=True):
            speed, _ = curve.wheel.truth.speed(start, turning=False)
            ax.plot(
                [0.0, start, start],
                [0.0, 0.0, speed],
                color=STYLE.ORANGE,
                linewidth=1.4,
                linestyle="--",
                zorder=3,
                label="from rest: still until the breakaway" if side > 0 else None,
            )
            ax.plot([start], [speed], "o", color=STYLE.ORANGE, markersize=5)
        ax.set_xlabel("duty written")
        direction = "inverted: backward for a positive duty" if curve.wheel.truth.inverted else ""
        title = f"{curve.wheel.name} wheel (channel {curve.wheel.channel})"
        STYLE.style(ax, f"{title}, {direction}" if direction else title)
    fig.axes[0].set_ylabel("wheel speed, forward + (m/s)")
    STYLE.legend(fig.axes[0], loc="upper left")


def _draw_calibration(fig: Figure, data: Rehearsal) -> None:
    speeds, zones = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    colours = {"left": STYLE.BLUE, "right": STYLE.ORANGE}
    for wheel in DEFAULT_WHEELS:
        colour = colours[wheel.name]
        spins = [r for r in data.rows if r.kind == "spin" and r.wheel == wheel.name]
        duty = np.array([r.duty for r in spins])
        speed = np.array([r.revolutions * math.pi * DEFAULT_DIAMETER_M / r.seconds for r in spins])
        speeds.scatter(
            duty, speed, s=22, color=colour, linewidths=0, label=f"{wheel.name}: counted spins"
        )
        fitted = data.fit.wheels[wheel.name]
        flip = -1.0 if fitted.inverted else 1.0
        for direction in fitted.directions:
            line = direction.line
            ends = np.array([max(direction.dead_zone.value, 0.0), 1.0])
            speeds.plot(
                direction.sign * ends,
                flip * direction.sign * (line.slope.value * ends + line.intercept.value),
                color=colour,
                linewidth=1.0,  # thicker blends blue into shades that cost it its palette slot
            )
            model = wheel.truth.positive if direction.sign > 0 else wheel.truth.negative
            grid = np.linspace(model.dead_zone, 1.0, 50) * direction.sign
            truth = [wheel.truth.speed(float(d), turning=True)[0] for d in grid]
            speeds.plot(grid, truth, color=STYLE.MUTED, linewidth=0.9, linestyle=":")
    speeds.plot([], [], color=STYLE.MUTED, linewidth=0.9, linestyle=":", label="truth")
    speeds.axhline(0.0, color=STYLE.LIGHT, linewidth=0.8)
    speeds.set_xlabel("duty written")
    speeds.set_ylabel("wheel speed, forward + (m/s)")
    STYLE.style(speeds, "Counted spins, the fitted lines and the truth")
    STYLE.legend(speeds, loc="upper left")

    labels, row = [], 0
    for wheel in DEFAULT_WHEELS:
        for direction in data.fit.wheels[wheel.name].directions:
            model = wheel.truth.positive if direction.sign > 0 else wheel.truth.negative
            zone = direction.dead_zone
            low = zone.value - zone.low if zone.low is not None else 0.0
            high = zone.high - zone.value if zone.high is not None else 0.0
            zones.errorbar(
                [zone.value],
                [row],
                xerr=[[low], [high]],
                fmt="o",
                color=colours[wheel.name],
                markersize=6,
                capsize=3,
                linewidth=1.6,
            )
            zones.plot([model.dead_zone], [row], "|", color=STYLE.INK, markersize=12)
            labels.append(f"{wheel.name}, {'+' if direction.sign > 0 else '−'} duties")
            row += 1
    zones.plot([], [], "|", color=STYLE.INK, markersize=10, label="truth")
    zones.set_yticks(range(row), labels)
    zones.invert_yaxis()
    zones.set_xlabel("dead zone (duty)")
    STYLE.style(zones, "Fitted dead zones, 95 % intervals")
    STYLE.legend(zones, loc="center right")


_FIGURES: dict[
    str, tuple[tuple[float, float], Callable[[int], Any], Callable[[Figure, Any], None]]
] = {
    "model": ((10.0, 3.6), lambda seed: model_data(), _draw_model),
    "calibration": ((11.0, 4.0), calibration_data, _draw_calibration),
}


def render(figure: str, seed: int) -> Image.Image:
    """Draw ``figure`` (one of :data:`FIGURES`) and return it as an RGB image.

    Raises:
        ImportError: matplotlib is not installed.
    """
    size, data, draw = _FIGURES[figure]
    return STYLE.render(size, lambda fig: draw(fig, data(seed)))
