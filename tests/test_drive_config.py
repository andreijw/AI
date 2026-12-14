"""rl_hardware.drive_config: the robot's drive settings, from a TOML file the maintainer keeps."""

import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.drive_config import (
    DriveConfig,
    WheelSettings,
    drive_settings,
    load_drive_config,
    parse_drive_config,
    wheel_settings,
)
from tests.helpers import documented_drive_settings

FULL = """
[drive]
max_wheel_speed = 0.45
max_accel = 1.5
watchdog_ms = 250
period_ms = 20
dead_zone = 0.12
left_dead_zone = 0.10
right_dead_zone = 0.14
left_inverted = true
right_inverted = false
left_gain = 0.95
right_gain = 1.0

[odometry]
wheel_base = 0.21
noise_per_metre = 3e-4

[motorplate]
address = 1
left_channel = 2
right_channel = 3
"""

MINIMAL = """
[drive]
max_wheel_speed = 0.4
max_accel = 1.0
watchdog_ms = 200
period_ms = 20

[odometry]
wheel_base = 0.2

[motorplate]
left_channel = 0
right_channel = 1
"""


def test_every_key_reaches_the_drive_params_and_the_plate_settings():
    config = parse_drive_config(FULL)
    assert isinstance(config, DriveConfig)
    p = config.params
    assert isinstance(p, DriveParams)
    assert (p.max_wheel_speed, p.max_accel) == (0.45, 1.5)
    assert (p.watchdog_ns, p.period_ns) == (250_000_000, 20_000_000)
    assert p.dead_zone == 0.12 and p.dead_zones == (0.10, 0.14)
    assert (p.left_inverted, p.right_inverted, p.left_gain, p.right_gain) == (
        True,
        False,
        0.95,
        1.0,
    )
    assert (p.odometry.wheel_base, p.odometry.noise_per_metre) == (0.21, 3e-4)
    assert (config.address, config.left_channel, config.right_channel) == (1, 2, 3)


def test_optional_keys_take_the_defaults():
    config = parse_drive_config(MINIMAL)
    assert config.params.dead_zones == (0.0, 0.0)
    assert config.params.left_gain == 1.0 and not config.params.right_inverted
    assert (
        config.params.odometry.noise_per_metre == DriveParams(1, 1, 1, 1).odometry.noise_per_metre
    )
    assert config.address == 0


@pytest.mark.parametrize(
    ("milliseconds", "nanoseconds"), [("16.6", 16_600_000), ("4.1", 4_100_000)]
)
def test_a_period_in_tenths_of_a_millisecond_loads_despite_its_binary_rounding(
    milliseconds, nanoseconds
):
    config = parse_drive_config(MINIMAL.replace("period_ms = 20", f"period_ms = {milliseconds}"))
    assert config.params.period_ns == nanoseconds


def test_a_file_is_read_and_its_path_named_in_an_error(tmp_path):
    good = tmp_path / "robot.toml"
    good.write_text(MINIMAL, encoding="utf-8")
    assert load_drive_config(good).left_channel == 0
    bad = tmp_path / "bad.toml"
    bad.write_text("[drive\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.toml"):
        load_drive_config(bad)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("max_accel = 1.0\n", "", r"\[drive\] max_accel is missing"),
        ("wheel_base = 0.2\n", "", r"\[odometry\] wheel_base is missing"),
        ("left_channel = 0\n", "", r"\[motorplate\] left_channel is missing"),
        ("period_ms = 20\n", "period_ms = 20\nspeed = 1\n", r"\[drive\] has no key speed"),
        ("[odometry]", "[wheels]\nx = 1\n[odometry]", r"no section \[wheels\]"),
        ("max_accel = 1.0", "max_accel = true", r"max_accel must be a number"),
        ("max_accel = 1.0", 'max_accel = "1"', r"max_accel must be a number"),
        (
            "period_ms = 20",
            "period_ms = 20\nleft_inverted = 1",
            r"left_inverted must be true or false",
        ),
        ("left_channel = 0", "left_channel = 0.0", r"left_channel must be a whole number"),
        ("watchdog_ms = 200", "watchdog_ms = 20", r"watchdog_ms .* longer than period_ms"),
        ("watchdog_ms = 200", "watchdog_ms = 0.0000001", r"whole number of nanoseconds"),
        ("period_ms = 20", "period_ms = 0", r"\[drive\] period_ms must be positive"),
        ("period_ms = 20", "period_ms = -20", r"\[drive\] period_ms must be positive"),
        ("period_ms = 20", "period_ms = 1e-13", r"\[drive\] period_ms must be positive"),
        ("watchdog_ms = 200", "watchdog_ms = 0", r"\[drive\] watchdog_ms must be positive"),
        ("max_accel = 1.0", "max_accel = -1.0", r"max_accel"),  # DriveParams' own check
        ("right_channel = 1", "right_channel = 0", r"left and right .* the same channel"),
        ("right_channel = 1", "right_channel = 4", r"right_channel must be 0-3"),
        ("left_channel = 0", "left_channel = 0\naddress = 8", r"address must be 0-7"),
    ],
)
def test_a_wrong_file_is_refused_naming_what_is_wrong(old, new, message):
    assert old in MINIMAL
    with pytest.raises(ValueError, match=message):
        parse_drive_config(MINIMAL.replace(old, new, 1))


def test_the_example_in_the_usage_docs_loads():
    parse_drive_config(documented_drive_settings())


def test_the_wheels_may_be_on_any_two_channels():
    config = parse_drive_config(MINIMAL.replace("right_channel = 1", "right_channel = 2"))
    assert (config.left_channel, config.right_channel) == (0, 2)


def test_a_wheel_s_settings_take_the_cautious_direction():
    assert wheel_settings([(0.1, 0.5), (0.2, 0.4)], inverted=True) == WheelSettings(0.2, 0.4, True)
    assert wheel_settings([(-0.02, 0.5), (-0.01, 0.6)], inverted=False).dead_zone == 0.0


def test_the_slower_wheel_sets_the_top_speed_and_the_settings_load():
    settings = drive_settings(WheelSettings(0.1, 0.5, False), WheelSettings(0.15, 0.45, True))
    assert settings.max_wheel_speed == 0.45
    assert settings.gains == (pytest.approx(0.9), 1.0)
    config = parse_drive_config(
        "[drive]\nmax_accel = 1.0\nwatchdog_ms = 200\nperiod_ms = 20\n"
        + settings.toml()
        + "\n[odometry]\nwheel_base = 0.2\n[motorplate]\nleft_channel = 2\nright_channel = 3\n"
    )
    assert config.params.dead_zones == (0.1, 0.15)
    assert (config.params.left_inverted, config.params.right_inverted) == (False, True)
