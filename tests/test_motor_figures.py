"""scripts/motor_figures.py: the data behind the motor figures in docs/learn/navigation/motors.md.

Each test pins a claim a caption or the page makes, so the picture and the page cannot drift apart. The
pictures themselves are tested in tests/test_make_doc_media.py.
"""

import numpy as np
import pytest

from rl_hardware.drive_config import parse_drive_config
from tests.helpers import load_script

motor_figures = load_script("motor_figures")


@pytest.fixture(scope="module")
def rehearsal():
    """The calibration figure's rehearsal (seed 1, as in scripts/doc_media.json): run once."""
    return motor_figures.calibration_data(1)


def test_a_wheel_does_not_turn_inside_its_dead_zone_and_starts_from_rest_only_past_it():
    for curve in motor_figures.model_data():
        low, high = curve.dead_zone
        inside = (curve.duty > low) & (curve.duty < high)
        assert np.all(curve.speed[inside] == 0.0), f"{curve.wheel.name} turns in its dead zone"
        start_low, start_high = curve.breakaway
        assert start_low < low < 0.0 < high < start_high, "the breakaway is beyond the dead zone"
        speed, turning = curve.wheel.truth.speed((high + start_high) / 2, turning=False)
        assert (speed, turning) == (0.0, False), "inside the band a wheel at rest stays at rest"


def test_the_right_wheel_turns_backward_for_a_positive_duty_as_its_panel_says():
    curves = {c.wheel.name: c for c in motor_figures.model_data()}
    assert curves["right"].speed[-1] < 0.0 < curves["left"].speed[-1]


def test_the_rehearsal_follows_mot_2_and_finds_the_truth(rehearsal):
    """The whole of MOT-2 through the tool with --simulate (TESTING.md MOT-0): the figure's data and
    the end-to-end check of the rehearsal at once, so the two cannot drift apart."""
    spins = [r for r in rehearsal.rows if r.kind == "spin"]
    assert len([r for r in rehearsal.rows if r.kind == "breakaway"]) == 4, "each wheel, each way"
    assert all(r.seconds == 10.0 for r in spins)
    for wheel in motor_figures.DEFAULT_WHEELS:
        fitted = rehearsal.fit.wheels[wheel.name]
        assert fitted.inverted == wheel.truth.inverted
        for direction in fitted.directions:
            model = wheel.truth.positive if direction.sign > 0 else wheel.truth.negative
            zone = direction.dead_zone
            assert zone.low is not None, "five or more turning duties: the interval is drawn"
            assert zone.low <= model.dead_zone <= zone.high, (
                f"the page says the truth lies in each 95 % interval; {wheel.name} "
                f"{direction.sign:+d}: {model.dead_zone} not in [{zone.low:.3f}, {zone.high:.3f}]"
            )
            assert direction.max_speed.value == pytest.approx(model.max_wheel_speed, rel=0.05)


def test_the_rehearsal_s_settings_load_as_the_robot_s_would(rehearsal):
    config = parse_drive_config(
        "[drive]\nmax_accel = 1.0\nwatchdog_ms = 200\nperiod_ms = 20\n"
        + rehearsal.fit.drive_settings()
        + "\n[odometry]\nwheel_base = 0.2\n[motorplate]\nleft_channel = 2\nright_channel = 3\n"
    )
    assert (config.params.left_inverted, config.params.right_inverted) == (False, True)
