"""rl_hardware.wheel_model: a wheel's speed for a duty, with a dead zone, a breakaway and inversion."""

import pytest

from rl_hardware.wheel_model import MotorModel, WheelTruth

TRUTH = WheelTruth(
    positive=MotorModel(max_wheel_speed=0.5, dead_zone=0.1),
    negative=MotorModel(max_wheel_speed=0.4, dead_zone=0.2),
    inverted=False,
    breakaway_margin=0.05,
)


def test_each_sign_of_duty_follows_its_own_line():
    assert TRUTH.speed(1.0, turning=True) == (pytest.approx(0.5), True)
    assert TRUTH.speed(-1.0, turning=True) == (pytest.approx(-0.4), True)
    assert TRUTH.speed(0.55, turning=True)[0] == pytest.approx(0.25)  # halfway up the line


def test_a_wheel_at_rest_starts_only_at_its_breakaway():
    assert TRUTH.speed(0.14, turning=False) == (0.0, False)  # above the dead zone, below breakaway
    speed, turning = TRUTH.speed(0.15, turning=False)
    assert turning and speed > 0.0


def test_a_turning_wheel_keeps_turning_down_to_its_dead_zone():
    speed, turning = TRUTH.speed(0.12, turning=True)
    assert turning and speed == pytest.approx(0.5 * 0.02 / 0.9)
    assert TRUTH.speed(0.1, turning=True) == (0.0, False)
    assert TRUTH.speed(0.0, turning=True) == (0.0, False)


def test_an_inverted_wheel_turns_backward_for_a_positive_duty():
    inverted = WheelTruth(TRUTH.positive, TRUTH.negative, inverted=True, breakaway_margin=0.05)
    assert inverted.speed(1.0, turning=True) == (pytest.approx(-0.5), True)
    assert inverted.speed(-1.0, turning=True) == (pytest.approx(0.4), True)


@pytest.mark.parametrize("margin", [-0.01, 0.8, float("nan")])
def test_a_breakaway_that_is_negative_or_reaches_full_duty_is_refused(margin):
    with pytest.raises(ValueError, match="breakaway_margin"):
        WheelTruth(TRUTH.positive, TRUTH.negative, inverted=False, breakaway_margin=margin)


def test_the_virtual_robot_uses_the_same_motor_model():
    from rl_hardware import virtual

    assert virtual.MotorModel is MotorModel
