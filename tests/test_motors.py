"""rl_hardware.motors and rl_hardware.fake_motors: the motor board interface and its fake.

The fake board is what the drive's tests and the virtual robot run on, so it guards what a real
board would refuse: a channel held twice, a duty outside [-1, 1] or not a number, and use after a
release or a close.
"""

import math

import pytest

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import DutyWrite, FakeMotorBoard
from rl_hardware.motors import ChannelBusyError, MotorBoard, MotorChannel, MotorError


def board(channels=4):
    clock = VirtualClock()
    return clock, FakeMotorBoard(clock, channels=channels)


def test_the_fake_board_and_its_channels_implement_the_protocols():
    _, fake = board()
    assert isinstance(fake, MotorBoard)
    assert isinstance(fake.request_channel(0, "test"), MotorChannel)


def test_every_duty_written_is_recorded_with_its_time_and_channel():
    clock, fake = board()
    left = fake.request_channel(0, "left")
    right = fake.request_channel(1, "right")
    left.set_duty(0.25)
    clock.sleep_ns(1_000)
    right.set_duty(-0.5)
    assert fake.writes == [DutyWrite(0, 0, 0.25), DutyWrite(1_000, 1, -0.5)]
    assert fake.duty(0) == 0.25 and fake.duty(1) == -0.5 and fake.duty(2) == 0.0


def test_a_channel_starts_stopped_and_reports_its_index():
    _, fake = board()
    channel = fake.request_channel(2, "test")
    assert channel.index == 2
    assert fake.duty(2) == 0.0
    assert fake.writes == []


def test_a_held_channel_is_refused_and_names_its_holder():
    _, fake = board()
    fake.request_channel(1, "left wheel")
    with pytest.raises(ChannelBusyError, match="left wheel"):
        fake.request_channel(1, "another")


def test_a_busy_channel_is_a_motor_error():
    assert issubclass(ChannelBusyError, MotorError)


@pytest.mark.parametrize("index", [-1, 4])
def test_a_channel_the_board_does_not_have_is_refused(index):
    _, fake = board(channels=4)
    with pytest.raises(ValueError, match="channel"):
        fake.request_channel(index, "test")


@pytest.mark.parametrize("duty", [1.0001, -1.0001, math.nan, math.inf, -math.inf])
def test_a_duty_outside_minus_one_to_one_or_not_a_number_is_refused_and_not_written(duty):
    _, fake = board()
    channel = fake.request_channel(0, "test")
    with pytest.raises(ValueError, match="duty"):
        channel.set_duty(duty)
    assert fake.writes == [] and fake.duty(0) == 0.0


@pytest.mark.parametrize("duty", [1.0, -1.0, 0.0])
def test_the_limits_themselves_are_accepted(duty):
    _, fake = board()
    channel = fake.request_channel(0, "test")
    channel.set_duty(duty)
    assert fake.duty(0) == duty


def test_releasing_a_channel_stops_its_motor_and_frees_it():
    _, fake = board()
    channel = fake.request_channel(0, "test")
    channel.set_duty(0.7)
    channel.release()
    assert fake.duty(0) == 0.0
    assert fake.writes[-1].duty == 0.0
    assert 0 not in fake.held
    fake.request_channel(0, "again")  # free again


def test_a_released_channel_refuses_writes():
    _, fake = board()
    channel = fake.request_channel(0, "test")
    channel.release()
    with pytest.raises(MotorError, match="released"):
        channel.set_duty(0.1)


def test_releasing_twice_is_harmless():
    _, fake = board()
    channel = fake.request_channel(0, "test")
    channel.release()
    channel.release()


def test_closing_the_board_stops_and_releases_every_channel_and_refuses_new_requests():
    _, fake = board()
    left = fake.request_channel(0, "left")
    right = fake.request_channel(1, "right")
    left.set_duty(0.4)
    right.set_duty(-0.4)
    fake.close()
    assert fake.duty(0) == 0.0 and fake.duty(1) == 0.0
    assert fake.held == frozenset()
    with pytest.raises(MotorError, match="closed"):
        fake.request_channel(2, "late")
    with pytest.raises(MotorError):
        left.set_duty(0.1)


def test_the_board_is_a_context_manager_that_closes():
    _, fake = board()
    with fake as entered:
        assert entered is fake
        entered.request_channel(0, "test").set_duty(0.3)
    assert fake.duty(0) == 0.0 and fake.held == frozenset()
