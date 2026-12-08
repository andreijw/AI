"""The robot's drive settings, from a TOML file the maintainer keeps outside the repository.

The file has one section per owner (all three are required for now)::

    [drive]          # DriveParams: max_wheel_speed, max_accel, watchdog_ms, period_ms (required);
                     # dead_zone, left_dead_zone, right_dead_zone, left_inverted, right_inverted,
                     # left_gain, right_gain (optional)
    [odometry]       # WheelOdometry: wheel_base (required), noise_per_metre (optional)
    [motorplate]     # left_channel, right_channel (required), address (optional, 0)

Times are in milliseconds and become whole nanoseconds; a watchdog no longer than the period is
refused (it would stop the motors every tick). The two wheels must be on one pair of the plate's
outputs, channels 0 and 1 or 2 and 3: the board sends five eighths of the duty on the first pair, so
wheels on different pairs answer the same duty differently. A missing, unknown or wrongly typed key
is refused by name, and the values are then checked by :class:`~rl_hardware.drive.DriveParams` and
:class:`~rl_navigation.sim.odometry.WheelOdometry`. ``python -m rl_hardware.drive_calibration``
prints the ``[drive]`` lines it fits; it never edits the file.

Standard library (``tomllib``) and :mod:`rl_hardware.drive`.
"""

import math
import tomllib
from pathlib import Path
from typing import Any, NamedTuple

from rl_hardware.drive import DriveParams
from rl_navigation.sim.odometry import WheelOdometry

NS_PER_MS = 1_000_000
CHANNELS = 4
MAX_ADDRESS = 7

_FLOATS = {
    "drive": (
        "max_wheel_speed",
        "max_accel",
        "dead_zone",
        "left_dead_zone",
        "right_dead_zone",
        "left_gain",
        "right_gain",
    ),
    "odometry": ("wheel_base", "noise_per_metre"),
}
_MILLISECONDS = ("watchdog_ms", "period_ms")
_BOOLS = ("left_inverted", "right_inverted")
_INTS = ("left_channel", "right_channel", "address")
_REQUIRED = {
    "drive": ("max_wheel_speed", "max_accel", "watchdog_ms", "period_ms"),
    "odometry": ("wheel_base",),
    "motorplate": ("left_channel", "right_channel"),
}
_KEYS = {
    "drive": (*_FLOATS["drive"], *_MILLISECONDS, *_BOOLS),
    "odometry": _FLOATS["odometry"],
    "motorplate": _INTS,
}


class DriveConfig(NamedTuple):
    """The drive's parameters and where its wheels are on the plate."""

    params: DriveParams
    address: int
    left_channel: int
    right_channel: int


def _number(section: str, key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"[{section}] {key} must be a number, got {value!r}.")
    return float(value)


def _nanoseconds(key: str, value: object) -> int:
    milliseconds = _number("drive", key, value)
    nanoseconds = milliseconds * NS_PER_MS
    # 16.6 ms is 16_599_999.999999998 ns in binary: allow float noise, not a fraction of a ns
    if not math.isfinite(nanoseconds) or abs(nanoseconds - round(nanoseconds)) > 1e-6:
        raise ValueError(f"[drive] {key} must be a whole number of nanoseconds, got {value!r} ms.")
    return round(nanoseconds)


def _check_keys(table: dict[str, Any]) -> None:
    for section in table:
        if section not in _KEYS:
            raise ValueError(
                f"The drive settings have no section [{section}] (only {list(_KEYS)})."
            )
    for section, keys in _KEYS.items():
        values = table.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"[{section}] must be a section.")
        for key in values:
            if key not in keys:
                raise ValueError(f"[{section}] has no key {key} (it has {', '.join(keys)}).")
        for key in _REQUIRED[section]:
            if key not in values:
                raise ValueError(f"[{section}] {key} is missing.")


def _plate(values: dict[str, Any]) -> tuple[int, int, int]:
    settings = {}
    for key in _INTS:
        value = values.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"[motorplate] {key} must be a whole number, got {value!r}.")
        settings[key] = value
    for key in ("left_channel", "right_channel"):
        if not 0 <= settings[key] < CHANNELS:
            raise ValueError(f"[motorplate] {key} must be 0-{CHANNELS - 1}, got {settings[key]}.")
    if not 0 <= settings["address"] <= MAX_ADDRESS:
        raise ValueError(
            f"[motorplate] address must be 0-{MAX_ADDRESS}, got {settings['address']}."
        )
    left, right = settings["left_channel"], settings["right_channel"]
    if left == right:
        raise ValueError(f"[motorplate] left and right are on the same channel, {left}.")
    if left // 2 != right // 2:
        raise ValueError(
            f"[motorplate] the wheels must be on one pair of outputs (channels 0 and 1, or 2 and 3), "
            f"not {left} and {right}: the plate scales the first pair's duty by 5/8, so a wheel there "
            "would top out at 5/8 of the other's speed and cap the drive."
        )
    return settings["address"], left, right


def parse_drive_config(text: str) -> DriveConfig:
    """The drive settings in ``text``; see the module docstring.

    Raises:
        ValueError: The text is not TOML, or a key is missing, unknown, wrongly typed or out of range.
    """
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"The drive settings are not TOML: {error}.") from error
    _check_keys(table)
    drive, odometry = table["drive"], table["odometry"]
    numbers: dict[str, Any] = {
        key: _number("drive", key, drive[key]) for key in _FLOATS["drive"] if key in drive
    }
    for key in _BOOLS:
        if key in drive:
            if not isinstance(drive[key], bool):
                raise ValueError(f"[drive] {key} must be true or false, got {drive[key]!r}.")
            numbers[key] = drive[key]
    watchdog_ns = _nanoseconds("watchdog_ms", drive["watchdog_ms"])
    period_ns = _nanoseconds("period_ms", drive["period_ms"])
    if watchdog_ns <= period_ns:
        raise ValueError(
            f"[drive] watchdog_ms ({drive['watchdog_ms']}) must be longer than period_ms "
            f"({drive['period_ms']}): it would stop the motors every tick."
        )
    wheels = {
        key: _number("odometry", key, odometry[key])
        for key in _FLOATS["odometry"]
        if key in odometry
    }
    params = DriveParams(
        watchdog_ns=watchdog_ns,
        period_ns=period_ns,
        odometry=WheelOdometry(**wheels),
        **numbers,
    )
    address, left, right = _plate(table["motorplate"])
    return DriveConfig(params, address, left, right)


def load_drive_config(path: str | Path) -> DriveConfig:
    """The drive settings in the file at ``path``.

    Raises:
        ValueError: As :func:`parse_drive_config`, with the path named; OSError: the file cannot be read.
    """
    path = Path(path)
    try:
        return parse_drive_config(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
