"""rl_hardware.drive_calibration: each wheel's speed against duty, from revolutions counted with the
wheels lifted, inverted into the drive's settings."""

import math
import re

import numpy as np
import pytest

from rl_hardware.drive_calibration import (
    SPIN_FIELDS,
    SpinRow,
    fit_spins,
    main,
    read_spins,
    render_report,
    write_spins,
)
from rl_hardware.drive_config import parse_drive_config
from rl_hardware.motorplate_sim import DEFAULT_WHEELS

DIAMETER = 0.065
SECONDS = 10.0
DUTIES = (0.05, 0.3, 0.5, 0.7, 0.9, 1.0)
# Every tenth above both simulated wheels' breakaways, each way (TESTING.md MOT-0)
REHEARSED_DUTIES = (
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
    -0.4,
    -0.5,
    -0.6,
    -0.7,
    -0.8,
    -0.9,
    -1.0,
)


def wheel_speed(duty, max_speed, dead_zone):
    """The drive's model, forward: a wheel's speed for a duty, 0 inside the dead zone."""
    size = abs(duty)
    if size <= dead_zone:
        return 0.0
    return math.copysign(max_speed * (size - dead_zone) / (1 - dead_zone), duty)


def spins(wheel, max_speed, dead_zone, *, inverted=False, back=None, noise=0.0, rng=None, repeat=1):
    """Spin rows for one wheel; ``back`` is the (max, dead zone) of negative duties if it differs."""
    rows = []
    for sign in (1, -1):
        top, zone = (max_speed, dead_zone) if sign > 0 or back is None else back
        for duty in DUTIES:
            for _ in range(repeat):
                speed = wheel_speed(sign * duty, top, zone) * (-1 if inverted else 1)
                if speed and noise:
                    speed += rng.normal(0.0, noise)
                revolutions = speed * SECONDS / (math.pi * DIAMETER)
                rows.append(SpinRow("spin", wheel, sign * duty, SECONDS, revolutions))
    return rows


def test_each_wheel_s_dead_zone_top_speed_and_inversion_are_recovered_from_clean_counts():
    rows = spins("left", 0.5, 0.1) + spins("right", 0.45, 0.15, inverted=True)
    fit = fit_spins(rows, DIAMETER)
    assert fit.wheels["left"].dead_zone == pytest.approx(0.1)
    assert fit.wheels["left"].max_speed == pytest.approx(0.5)
    assert fit.wheels["right"].dead_zone == pytest.approx(0.15)
    assert fit.wheels["right"].max_speed == pytest.approx(0.45)
    assert fit.inverted == (False, True)
    assert fit.dead_zones == (pytest.approx(0.1), pytest.approx(0.15))


def test_the_slower_wheel_sets_the_top_speed_and_the_faster_one_is_trimmed():
    fit = fit_spins(spins("left", 0.5, 0.1) + spins("right", 0.45, 0.1), DIAMETER)
    assert fit.max_wheel_speed == pytest.approx(0.45)
    assert fit.gains == (pytest.approx(0.9), pytest.approx(1.0))


def test_the_dead_zone_survives_forward_and_backward_counts_together():
    """One line through signed counts would put the two intercepts on top of each other: dead zone 0."""
    fit = fit_spins(spins("left", 0.5, 0.2) + spins("right", 0.5, 0.2), DIAMETER)
    assert fit.dead_zones == (pytest.approx(0.2), pytest.approx(0.2))


def test_directions_that_differ_are_reported_and_the_cautious_value_kept():
    rows = spins("left", 0.5, 0.1, back=(0.4, 0.2)) + spins("right", 0.5, 0.1)
    fit = fit_spins(rows, DIAMETER)
    left = fit.wheels["left"]
    assert left.dead_zone == pytest.approx(0.2)  # the larger
    assert left.max_speed == pytest.approx(0.4)  # the smaller
    assert {d.sign: round(d.dead_zone.value, 6) for d in left.directions} == {1: 0.1, -1: 0.2}
    assert "differ" in render_report(fit)


def test_the_largest_duty_that_did_not_turn_the_wheel_is_kept_beside_the_fit():
    rows = spins("left", 0.5, 0.1) + spins("right", 0.5, 0.1)
    rows += [SpinRow("spin", "left", d, SECONDS, 0.0) for d in (0.02, -0.03)]
    fit = fit_spins(rows, DIAMETER)
    assert {d.sign: d.still_at for d in fit.wheels["left"].directions} == {1: 0.05, -1: -0.05}


def test_a_breakaway_duty_is_reported_beside_the_fitted_dead_zone():
    rows = spins("left", 0.5, 0.1) + spins("right", 0.5, 0.1)
    rows.append(SpinRow("breakaway", "left", 0.18, None, None))
    rows.append(SpinRow("breakaway", "left", -0.21, None, None))
    fit = fit_spins(rows, DIAMETER)
    assert {d.sign: d.breakaway for d in fit.wheels["left"].directions} == {1: 0.18, -1: -0.21}
    assert {d.sign: d.breakaway for d in fit.wheels["right"].directions} == {1: None, -1: None}
    assert "0.18" in render_report(fit)


def test_a_wheel_that_turned_both_ways_for_one_sign_of_duty_is_refused():
    rows = spins("left", 0.5, 0.1) + spins("right", 0.5, 0.1)
    kind, wheel, duty, seconds, revolutions = rows[3]
    rows[3] = SpinRow(kind, wheel, duty, seconds, -revolutions)
    with pytest.raises(ValueError, match=r"left.*both ways"):
        fit_spins(rows, DIAMETER)


def test_a_direction_with_fewer_than_two_turning_duties_is_refused():
    rows = [r for r in spins("left", 0.5, 0.1) if not (r.duty < 0 and abs(r.duty) < 0.95)]
    rows += spins("right", 0.5, 0.1)
    with pytest.raises(ValueError, match=r"left.*negative.*two"):
        fit_spins(rows, DIAMETER)


@pytest.mark.parametrize("counts", [(5.0, 4.0), (5.0, 5.0)], ids=["falling", "flat"])
def test_a_direction_whose_speed_does_not_rise_with_the_duty_is_refused_by_name(counts):
    rows = [r for r in spins("left", 0.5, 0.1) if r.duty < 0] + spins("right", 0.5, 0.1)
    rows += [
        SpinRow("spin", "left", d, SECONDS, n) for d, n in zip((0.3, 0.5), counts, strict=True)
    ]
    with pytest.raises(ValueError, match=r"left wheel's positive duties.*rise"):
        fit_spins(rows, DIAMETER)


def test_both_wheels_are_needed():
    with pytest.raises(ValueError, match="right"):
        fit_spins(spins("left", 0.5, 0.1), DIAMETER)


def test_the_printed_settings_load_and_drive_the_fitted_wheels():
    fit = fit_spins(spins("left", 0.5, 0.1) + spins("right", 0.45, 0.15, inverted=True), DIAMETER)
    text = fit.drive_settings()
    config = parse_drive_config(
        "[drive]\nmax_accel = 1.0\nwatchdog_ms = 200\nperiod_ms = 20\n"
        + text
        + "\n[odometry]\nwheel_base = 0.2\n[motorplate]\nleft_channel = 2\nright_channel = 3\n"
    )
    p = config.params
    assert p.max_wheel_speed == pytest.approx(0.45, abs=1e-6)
    assert p.dead_zones == (pytest.approx(0.1, abs=1e-6), pytest.approx(0.15, abs=1e-6))
    assert (p.left_inverted, p.right_inverted) == (False, True)
    assert (p.left_gain, p.right_gain) == (pytest.approx(0.9, abs=1e-6), pytest.approx(1.0))


@pytest.mark.parametrize("quantity", ["dead_zone", "max_speed"])
def test_the_intervals_cover_the_true_values_about_95_percent_of_the_time(quantity):
    truth = {"dead_zone": 0.12, "max_speed": 0.5}[quantity]
    covered = 0
    logs = 200
    for seed in range(logs):
        rng = np.random.default_rng(seed)
        rows = spins("left", 0.5, 0.12, noise=0.01, rng=rng) + spins("right", 0.5, 0.12)
        (forward,) = [d for d in fit_spins(rows, DIAMETER).wheels["left"].directions if d.sign > 0]
        interval = forward.dead_zone if quantity == "dead_zone" else forward.max_speed
        covered += interval.low <= truth <= interval.high
    assert 0.90 <= covered / logs <= 0.99


def test_a_log_round_trips_and_main_prints_the_report(tmp_path, capsys):
    rows = spins("left", 0.5, 0.1) + spins("right", 0.45, 0.15, inverted=True)
    rows.append(SpinRow("breakaway", "right", 0.2, None, None))
    path = tmp_path / "spins.csv"
    write_spins(rows, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(SPIN_FIELDS)
    back = read_spins(path)
    assert [r.kind for r in back] == [r.kind for r in rows]
    assert back[-1].seconds is None
    assert back[0].revolutions == pytest.approx(rows[0].revolutions)
    assert main(["--spins", str(path), "--wheel-diameter", str(DIAMETER)]) == 0
    out = capsys.readouterr().out
    assert "max_wheel_speed = 0.45" in out and "right_inverted = true" in out


def test_main_reports_a_bad_log_and_exits_2(tmp_path, capsys):
    path = tmp_path / "spins.csv"
    path.write_text("kind,wheel,duty\nspin,left,0.5\n", encoding="utf-8")
    assert main(["--spins", str(path), "--wheel-diameter", "0.065"]) == 2
    assert "seconds" in capsys.readouterr().err


def test_a_breakaway_row_typed_without_its_trailing_commas_is_read(tmp_path):
    path = tmp_path / "spins.csv"
    path.write_text(",".join(SPIN_FIELDS) + "\nbreakaway,left,0.3\n", encoding="utf-8")
    assert read_spins(path) == [SpinRow("breakaway", "left", 0.3, None, None)]


def test_a_row_without_its_duty_is_refused_naming_the_line(tmp_path, capsys):
    path = tmp_path / "spins.csv"
    path.write_text(",".join(SPIN_FIELDS) + "\nspin,left,0.5,10,3\nspin,left\n", encoding="utf-8")
    assert main(["--spins", str(path), "--wheel-diameter", "0.065"]) == 2
    assert re.search(r"Line 3 .*no duty", capsys.readouterr().err)


def test_compare_simulated_puts_each_fitted_value_beside_the_simulated_truth(tmp_path, capsys):
    rows = []
    for wheel in DEFAULT_WHEELS:
        for duty in REHEARSED_DUTIES:
            speed, _ = wheel.truth.speed(duty, turning=True)
            rows.append(
                SpinRow("spin", wheel.name, duty, SECONDS, speed * SECONDS / (math.pi * DIAMETER))
            )
    path = tmp_path / "spins.csv"
    write_spins(rows, path)
    argv = ["--spins", str(path), "--wheel-diameter", str(DIAMETER), "--compare-simulated"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert out.count("within its interval") == 8  # a dead zone and a top speed, each wheel and way
    assert "outside" not in out
    # By hand: left takes 0.17 and 0.44 m/s, right 0.21 and 0.42 m/s (the cautious directions); the
    # right is slower, so it sets the top speed and the left is trimmed by 0.42 / 0.44.
    perfect = out[out.index("A perfect fit would give:") :]
    for line in (
        "max_wheel_speed = 0.42",
        "left_dead_zone = 0.17",
        "right_dead_zone = 0.21",
        "right_inverted = true",
        "left_gain = 0.954545",
        "right_gain = 1",
    ):
        assert line in perfect


def test_compare_simulated_needs_the_simulated_wheels_diameter(tmp_path, capsys):
    rows = spins("left", 0.5, 0.1) + spins("right", 0.5, 0.1)
    path = tmp_path / "spins.csv"
    write_spins(rows, path)
    argv = ["--spins", str(path), "--wheel-diameter", "0.1", "--compare-simulated"]
    assert main(argv) == 2
    assert "0.065" in capsys.readouterr().err


def test_compare_simulated_says_when_the_truth_is_outside_a_fitted_interval(tmp_path, capsys):
    rows = []
    for wheel in DEFAULT_WHEELS:
        for duty in REHEARSED_DUTIES:
            speed, _ = wheel.truth.speed(duty, turning=True)
            wobble = 1.0 + 0.01 * (duty * 10 % 2)  # some scatter, so the intervals have a width
            revolutions = 1.2 * wobble * speed * SECONDS / (math.pi * DIAMETER)  # 20 % too fast
            rows.append(SpinRow("spin", wheel.name, duty, SECONDS, revolutions))
    path = tmp_path / "spins.csv"
    write_spins(rows, path)
    argv = ["--spins", str(path), "--wheel-diameter", str(DIAMETER), "--compare-simulated"]
    assert main(argv) == 0
    assert "outside its interval" in capsys.readouterr().out
