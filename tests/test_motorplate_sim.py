"""rl_hardware.motorplate_sim: the MOTORplate simulated with wheels on it, for rehearsing the
wheels-lifted calibration (TESTING.md ``MOT-0``) with the real driver."""

import math

import numpy as np
import pytest

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.motorplate import MotorPlate
from rl_hardware.motorplate_sim import (
    DEFAULT_DIAMETER_M,
    DEFAULT_WHEELS,
    SimulatedPlate,
    SimWheel,
    human_count,
)
from rl_hardware.motors import MotorError
from rl_hardware.wheel_model import MotorModel, WheelTruth

S = 1_000_000_000
TRUTH = WheelTruth(
    positive=MotorModel(max_wheel_speed=0.5, dead_zone=0.1),
    negative=MotorModel(max_wheel_speed=0.4, dead_zone=0.2),
    inverted=False,
    breakaway_margin=0.05,
)


def revolutions(speed, seconds):
    return speed * seconds / (math.pi * DEFAULT_DIAMETER_M)


def plate_with(wheels=DEFAULT_WHEELS):
    clock = VirtualClock()
    sim = SimulatedPlate(clock, wheels=wheels)
    plate = MotorPlate.on_chip(sim.chip, sim.spi, clock, sim.frame_offset)
    return clock, sim, plate


def hold(clock, channel, duty, seconds):
    """Write ``duty`` every 20 ms for ``seconds``, as the drive and the spin tool do."""
    for _ in range(round(seconds * 50)):
        channel.set_duty(duty)
        clock.sleep_ns(20_000_000)


def test_a_wheel_turns_as_its_truth_says_counted_forward_positive():
    clock, sim, plate = plate_with()
    left, right = DEFAULT_WHEELS
    with plate:
        for wheel in DEFAULT_WHEELS:
            channel = plate.request_channel(wheel.channel, "test")
            hold(clock, channel, 0.3, 0.1)  # from rest: past the breakaway first
            start = sim.wheels.revolutions(wheel.channel)
            hold(clock, channel, 0.8, 2.0)
            turned = sim.wheels.revolutions(wheel.channel) - start
            speed, _ = wheel.truth.speed(0.8, turning=True)
            assert turned == pytest.approx(revolutions(speed, 2.0), rel=0.03)
            channel.set_duty(0.0)
    assert left.truth.inverted is False and right.truth.inverted is True
    assert sim.wheels.revolutions(right.channel) < 0 < sim.wheels.revolutions(left.channel)


def test_a_wheel_ramped_up_to_a_duty_under_its_breakaway_never_starts():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with plate:
        channel = plate.request_channel(2, "test")
        for step in range(1, 15):
            hold(clock, channel, 0.14 * step / 14, 0.02)  # 0.14: past the dead zone, short of 0.15
        hold(clock, channel, 0.14, 1.0)
        assert sim.wheels.revolutions(2) == 0.0
        hold(clock, channel, 0.2, 0.1)
        started = sim.wheels.revolutions(2)
        hold(clock, channel, 0.12, 1.0)  # turning now: it keeps going down to the dead zone
        assert sim.wheels.revolutions(2) > started


def test_a_wheel_on_the_first_pair_reaches_the_same_speed_at_full_duty():
    wheels = (SimWheel("left", 0, TRUTH), SimWheel("right", 2, TRUTH))
    clock, sim, plate = plate_with(wheels)
    with plate:
        first, second = plate.request_channel(0, "test"), plate.request_channel(2, "test")
        for _ in range(100):
            first.set_duty(1.0)
            second.set_duty(1.0)
            clock.sleep_ns(20_000_000)
    # the same within the few ms the second starts later; five eighths of the power would be 37 % short
    assert sim.wheels.revolutions(0) == pytest.approx(sim.wheels.revolutions(2), rel=5e-3)


def test_a_channel_with_no_wheel_counts_nothing():
    clock, sim, plate = plate_with()
    with plate:
        hold(clock, plate.request_channel(0, "test"), 0.5, 0.5)
    assert sim.wheels.revolutions(0) is None


def test_the_count_window_counts_only_between_its_start_and_stop():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with plate:
        channel = plate.request_channel(2, "test")
        hold(clock, channel, 1.0, 1.0)
        window = sim.count_window(2, np.random.default_rng(0), error_sd=0.0)
        window.start()
        hold(clock, channel, 1.0, 2.0)
        text = window.stop()
        hold(clock, channel, 1.0, 1.0)
    expected = round(revolutions(0.5, 2.0) * 4) / 4
    assert text == f"Simulated count: {expected:g} revolutions (forward positive)."


def test_a_person_counts_to_the_nearest_quarter_turn_give_or_take():
    rng = np.random.default_rng(1)
    counts = [human_count(10.0, rng, error_sd=0.15) for _ in range(400)]
    assert all(c * 4 == round(c * 4) for c in counts)
    assert min(counts) >= 9.0 and max(counts) <= 11.0
    assert sum(counts) / len(counts) == pytest.approx(10.0, abs=0.05)
    assert len(set(counts)) > 1


def test_the_simulated_ctrl_c_comes_a_reaction_after_the_wheel_starts_and_only_while_armed():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with plate:
        channel = plate.request_channel(2, "test")
        hold(clock, channel, 0.3, 0.5)  # starts unarmed: nothing presses Ctrl-C
        channel.set_duty(0.0)
        clock.sleep_ns(S)
        started = clock.now_ns()
        with pytest.raises(KeyboardInterrupt), sim.pressing_ctrl_c(2, reaction_s=0.2):
            hold(clock, channel, 0.3, 1.0)
        reaction = clock.now_ns() - started
        channel.set_duty(0.0)
        with sim.pressing_ctrl_c(2, reaction_s=0.2):
            hold(clock, channel, 0.3, 0.02)  # starts on the last write: the window closes first
        channel.set_duty(0.0)
        clock.sleep_ns(S)  # the press it scheduled comes after, disarmed
    assert 0.2 * S <= reaction < 0.25 * S  # the first write starts it; the press 0.2 s on


def test_a_ramped_motor_is_refused_since_its_duty_would_change_between_commands():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with pytest.raises(MotorError, match="acceleration"), plate:  # closing hits it again
        sim.device.run(3, clockwise=True, speed=512, increment=10)
        with pytest.raises(RuntimeError, match="acceleration"):
            hold(clock, plate.request_channel(2, "test"), 0.5, 0.1)


def test_turns_are_counted_at_the_speed_the_wheel_had_even_when_read_after_it_stopped():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with plate:
        channel = plate.request_channel(2, "test")
        hold(clock, channel, 1.0, 0.04)
        before = sim.wheels.revolutions(2)  # the last read until it has stopped
        start = clock.now_ns()
        hold(clock, channel, 1.0, 2.0)
        channel.set_duty(0.0)
        stopped = clock.now_ns()
        clock.sleep_ns(S)
    turned = sim.wheels.revolutions(2) - before
    assert turned == pytest.approx(revolutions(0.5, (stopped - start) / S), rel=1e-3)


def test_a_wheel_reports_its_start_once_per_start_from_rest():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    starts = []
    sim.wheels.on_start = starts.append
    with plate:
        channel = plate.request_channel(2, "test")
        hold(clock, channel, 0.5, 0.5)  # 25 writes, one start
        channel.set_duty(0.0)
        hold(clock, channel, 0.5, 0.1)
    assert starts == [2, 2]


def test_a_wheel_reversed_while_turning_must_break_away_again():
    clock, sim, plate = plate_with((SimWheel("left", 2, TRUTH),))
    with plate:
        sim.device.run(3, clockwise=True, speed=512, increment=0)
        plate.info()  # any command: the wheels read the plate's duties after it
        clock.sleep_ns(S)
        turning = sim.wheels.revolutions(2)
        assert turning > 0.0
        # Reversed with no stop between, to a duty inside the negative side's breakaway band
        sim.device.run(3, clockwise=False, speed=round(0.22 * 1023), increment=0)
        plate.info()
        clock.sleep_ns(S)
        assert sim.wheels.revolutions(2) == turning
