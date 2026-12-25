"""rl_hardware.drive: a differential-drive base on two motor channels.

``tick`` is the tested unit, on a VirtualClock in one thread (VirtualClock and FakeMotorBoard are not
thread-safe). The control thread has a few tests on the monotonic clock with short periods, a join
timeout and ``wait_until``, as tests/test_led.py does for the LED's pattern thread.
"""

import contextlib
import gc
import math
import threading
import time
import weakref

import numpy as np
import pytest

from rl_hardware import drive as drive_module
from rl_hardware.drive import DifferentialDrive, DriveParams, speed_to_duty, wheel_speeds
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard, FakeMotorChannel
from rl_hardware.linux_gpio import MonotonicClock
from rl_hardware.motors import ChannelBusyError, MotorError
from rl_navigation.sim.kinematics import unicycle_step
from rl_navigation.sim.odometry import WheelOdometry
from tests.interrupted_locks import interrupted_rlocks

PERIOD_NS = 20_000_000  # 50 Hz
DT = PERIOD_NS / 1e9
LONG_NS = 100_000_000_000  # a watchdog that never fires within a test


def params(**overrides):
    values = {
        "max_wheel_speed": 0.5,
        "max_accel": 1000.0,  # effectively no ramp unless a test sets one
        "watchdog_ns": 500_000_000,
        "period_ns": PERIOD_NS,
    }
    values.update(overrides)
    return DriveParams(**values)


def make_drive(**overrides):
    clock = VirtualClock()
    board = FakeMotorBoard(clock, channels=2)
    drive = DifferentialDrive.on_board(board, 0, 1, clock, params(**overrides))
    return clock, board, drive


def step(clock, drive, periods=1):
    for _ in range(periods):
        clock.sleep_ns(PERIOD_NS)
        drive.tick()


def duties(board):
    return board.duty(0), board.duty(1)


# --- Parameters ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_wheel_speed", 0.0),
        ("max_wheel_speed", -1.0),
        ("max_wheel_speed", math.nan),
        ("max_wheel_speed", math.inf),
        ("max_wheel_speed", True),
        ("dead_zone", -0.1),
        ("dead_zone", 1.0),
        ("dead_zone", math.nan),
        ("left_dead_zone", 1.0),
        ("right_dead_zone", -0.01),
        ("right_dead_zone", math.nan),
        ("max_accel", 0.0),
        ("max_accel", math.nan),
        ("watchdog_ns", 0),
        ("watchdog_ns", 1.5e8),
        ("watchdog_ns", True),
        ("period_ns", 0),
        ("period_ns", 2.0e7),
        ("left_gain", 0.0),
        ("right_gain", -1.0),
        ("right_gain", math.inf),
    ],
)
def test_parameters_out_of_range_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        params(**{field: value})


def test_the_wheel_base_comes_from_the_odometry_model_the_estimators_use():
    assert params().odometry == WheelOdometry()
    custom = WheelOdometry(wheel_base=0.31)
    assert params(odometry=custom).odometry.wheel_base == 0.31


# --- Kinematics ---------------------------------------------------------------------------------


def test_wheel_speeds_reproduce_the_simulators_unicycle_motion():
    rng = np.random.default_rng(7)
    p = params(max_wheel_speed=10.0)  # no clamping here
    pose = np.array([0.3, -0.2, 0.4])
    for v, omega in rng.uniform([-1.0, -3.0], [1.0, 3.0], size=(50, 2)):
        left, right = wheel_speeds(v, omega, p)
        distance, turn = p.odometry.increments([left * DT, right * DT])
        assert distance == pytest.approx(v * DT, abs=1e-12)
        assert turn == pytest.approx(omega * DT, abs=1e-12)
        np.testing.assert_allclose(
            unicycle_step(pose, distance / DT, turn / DT, DT),
            unicycle_step(pose, v, omega, DT),
            atol=1e-12,
        )


def test_a_command_beyond_the_wheels_speed_is_scaled_down_whole_keeping_the_curvature():
    p = params(max_wheel_speed=0.5)
    v, omega = 0.8, 2.0
    left, right = wheel_speeds(v, omega, p)
    assert max(abs(left), abs(right)) == pytest.approx(0.5)
    distance, turn = p.odometry.increments([left, right])
    assert turn / distance == pytest.approx(omega / v)


def test_a_command_within_the_limits_is_not_scaled():
    p = params(max_wheel_speed=0.5)
    left, right = wheel_speeds(0.2, 0.5, p)
    expected = p.odometry.wheel_travel(0.2, 0.5, 1.0)
    assert (left, right) == pytest.approx(tuple(expected))


# --- Speed to duty ------------------------------------------------------------------------------


def test_zero_speed_is_zero_duty_even_with_a_dead_zone():
    assert speed_to_duty(0.0, params(dead_zone=0.2)) == 0.0


def test_the_dead_zone_lifts_every_nonzero_speed_above_it_with_its_sign():
    p = params(max_wheel_speed=0.5, dead_zone=0.2)
    assert speed_to_duty(0.25, p) == pytest.approx(0.2 + 0.8 * 0.5)
    assert speed_to_duty(-0.25, p) == pytest.approx(-(0.2 + 0.8 * 0.5))
    assert speed_to_duty(1e-9, p) > 0.2
    assert speed_to_duty(0.5, p) == pytest.approx(1.0)


def test_a_side_s_own_dead_zone_overrides_the_shared_one():
    p = params(max_wheel_speed=0.5, dead_zone=0.2, right_dead_zone=0.3)
    assert p.dead_zones == (0.2, 0.3)
    assert speed_to_duty(0.25, p, dead_zone=0.3) == pytest.approx(0.3 + 0.7 * 0.5)
    assert speed_to_duty(0.25, p) == pytest.approx(0.2 + 0.8 * 0.5)


def test_without_per_side_dead_zones_both_sides_use_the_shared_one():
    assert params(dead_zone=0.15).dead_zones == (0.15, 0.15)


def test_each_wheel_is_driven_with_its_own_dead_zone():
    clock, board, drive = make_drive(max_wheel_speed=0.5, left_dead_zone=0.1, right_dead_zone=0.25)
    drive.command(0.25, 0.0)
    step(clock, drive)
    assert duties(board) == (
        pytest.approx(0.1 + 0.9 * 0.5),
        pytest.approx(0.25 + 0.75 * 0.5),
    )


def test_a_speed_past_full_is_clamped_to_full_duty():
    p = params(max_wheel_speed=0.5)
    assert speed_to_duty(0.9, p) == 1.0
    assert speed_to_duty(-0.9, p) == -1.0


def test_a_gain_above_one_at_full_speed_still_writes_at_most_full_duty():
    clock, board, drive = make_drive(left_gain=1.3, right_gain=1.3)
    drive.command(0.5, 0.0)  # both wheels at max_wheel_speed
    step(clock, drive)
    assert duties(board) == (1.0, 1.0)


def test_each_sides_gain_trims_its_wheel():
    clock, board, drive = make_drive(max_wheel_speed=1.0, left_gain=0.9, right_gain=1.1)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert duties(board) == pytest.approx((0.45, 0.55))


def test_an_inverted_side_writes_the_opposite_sign():
    clock, board, drive = make_drive(max_wheel_speed=1.0, right_inverted=True)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert duties(board) == pytest.approx((0.5, -0.5))


def test_duties_are_the_ones_last_written_and_a_stopped_inverted_side_reads_plain_zero():
    clock, board, drive = make_drive(max_wheel_speed=1.0, right_inverted=True)
    assert drive.duties == (0.0, 0.0)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert drive.duties == duties(board) == pytest.approx((0.5, -0.5))
    drive.command(0.0, 0.0)
    step(clock, drive)
    assert [f"{duty:+.2f}" for duty in drive.duties] == ["+0.00", "+0.00"], "no -0.00"


def test_a_write_that_fails_leaves_the_duties_before_it(monkeypatch):
    clock, board, drive = make_drive(max_wheel_speed=1.0)
    drive.command(0.5, 0.0)
    step(clock, drive)
    before = drive.duties

    def fail(self, duty):
        raise RuntimeError("the write failed")

    monkeypatch.setattr(FakeMotorChannel, "set_duty", fail)
    drive.command(0.2, 0.0)
    with pytest.raises(RuntimeError, match="the write failed"):
        step(clock, drive)
    assert drive.duties == before
    monkeypatch.undo()  # the drive's close writes zeros


# --- Commands -----------------------------------------------------------------------------------


@pytest.mark.parametrize("v, omega", [(math.nan, 0.0), (0.0, math.inf), (-math.inf, 1.0)])
def test_a_command_that_is_not_a_number_is_refused_and_changes_nothing(v, omega):
    clock, board, drive = make_drive()
    drive.command(0.2, 0.0)
    step(clock, drive)
    before = duties(board)
    with pytest.raises(ValueError):
        drive.command(v, omega)
    step(clock, drive)
    assert duties(board) == before


def test_ticks_before_the_first_command_write_zero():
    clock, board, drive = make_drive()
    step(clock, drive, periods=3)
    assert duties(board) == (0.0, 0.0)
    assert len(board.writes) == 6  # each tick writes both, so the board hears the robot is alive


# --- Ramping ------------------------------------------------------------------------------------


def test_a_wheels_speed_changes_by_at_most_max_accel_per_second():
    clock, _, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=LONG_NS)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert drive.speeds == pytest.approx((0.02, 0.02))  # 1 m/s^2 over 20 ms
    step(clock, drive, periods=24)
    assert drive.speeds == pytest.approx((0.5, 0.5))


def test_the_ramp_keeps_the_wheels_speed_ratio_so_both_arrive_on_the_same_tick():
    clock, _, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=LONG_NS)
    drive.command(0.3, 1.0)  # left 0.2, right 0.4 with the 0.2 m wheel base
    arrived = []
    for _ in range(40):
        step(clock, drive)
        left, right = drive.speeds
        if left or right:
            assert right / left == pytest.approx(2.0)
        arrived.append((left == pytest.approx(0.2), right == pytest.approx(0.4)))
    first_left = next(i for i, (left, _) in enumerate(arrived) if left)
    first_right = next(i for i, (_, right) in enumerate(arrived) if right)
    assert first_left == first_right


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_reversal_passes_through_exactly_zero(sign):
    clock, board, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, dead_zone=0.1)
    drive.command(sign * 0.05, 0.0)
    step(clock, drive, periods=10)
    drive.command(-sign * 0.05, 0.0)
    seen = []
    for _ in range(10):
        step(clock, drive)
        seen.append(sign * drive.speeds[0])
    assert 0.0 in seen
    zero_at = seen.index(0.0)
    assert all(s > 0 for s in seen[:zero_at]) and all(s <= 0 for s in seen[zero_at:])
    left_duties = [w.duty for w in board.writes if w.channel == 0]
    assert 0.0 in left_duties[-10:]


def test_a_tick_after_a_stall_moves_at_most_two_periods_worth():
    clock, _, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=LONG_NS)
    drive.command(0.5, 0.0)
    clock.sleep_ns(5 * PERIOD_NS * 100)  # a long stall
    drive.tick()
    assert drive.speeds == pytest.approx((0.04, 0.04))


# --- Watchdog -----------------------------------------------------------------------------------


def test_the_watchdog_stops_the_wheels_at_once_by_the_first_tick_after_its_timeout():
    clock, board, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=100_000_000)
    drive.command(0.5, 0.0)
    step(clock, drive, periods=4)  # 80 ms: still commanded
    assert duties(board) != (0.0, 0.0)
    step(clock, drive)  # 100 ms after the command
    assert duties(board) == (0.0, 0.0)
    assert drive.speeds == (0.0, 0.0)  # not ramped down


def test_a_fresh_command_resets_the_watchdog():
    clock, board, drive = make_drive(max_wheel_speed=1.0, watchdog_ns=100_000_000)
    for _ in range(10):
        drive.command(0.5, 0.0)
        step(clock, drive, periods=4)
        assert duties(board) == (0.5, 0.5)


def test_the_watchdog_does_not_latch_a_new_command_drives_again():
    clock, board, drive = make_drive(max_wheel_speed=1.0, watchdog_ns=100_000_000)
    drive.command(0.5, 0.0)
    step(clock, drive, periods=6)
    assert duties(board) == (0.0, 0.0)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert duties(board) == (0.5, 0.5)


# --- Halt ---------------------------------------------------------------------------------------


def test_halt_stops_both_wheels_at_once_without_a_ramp():
    clock, board, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=LONG_NS)
    drive.command(0.5, 0.0)
    step(clock, drive, periods=30)
    drive.halt()
    assert duties(board) == (0.0, 0.0)  # written by halt itself, not the next tick
    assert drive.speeds == (0.0, 0.0)
    assert drive.halted


def test_halt_returns_whether_it_set_the_latch():
    clock, board, drive = make_drive()
    assert drive.halt() is True, "the first halt sets the latch"
    assert drive.halt() is False, "a halt while halted sets nothing"
    assert duties(board) == (0.0, 0.0), "and still writes zeros"
    drive.resume()
    assert drive.halt() is True, "after a resume, a halt sets the latch again"
    drive.resume()
    drive.close()
    assert drive.halt() is True and drive.halted, "closed: the latch is still set, nothing written"
    assert drive.halt() is False


def test_a_halt_wins_over_every_command_until_resume():
    clock, board, drive = make_drive(max_wheel_speed=1.0)
    drive.halt()
    for _ in range(5):
        drive.command(0.5, 0.0)
        step(clock, drive)
        assert duties(board) == (0.0, 0.0)
    drive.command(0.5, 0.0)  # the last one, with no tick after it before the resume
    drive.resume()
    assert not drive.halted
    step(clock, drive)
    assert duties(board) == (0.0, 0.0)  # resume alone does not drive: commands were ignored
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert duties(board) == (0.5, 0.5)


# --- Closing ------------------------------------------------------------------------------------


def test_close_stops_and_releases_both_channels_and_twice_is_harmless():
    clock, board, drive = make_drive(max_wheel_speed=1.0)
    drive.command(0.5, 0.0)
    step(clock, drive)
    drive.close()
    assert duties(board) == (0.0, 0.0) and board.held == frozenset()
    drive.close()


def test_command_and_tick_after_close_raise_and_halt_is_a_no_op():
    clock, _, drive = make_drive()
    drive.close()
    with pytest.raises(MotorError, match="closed"):
        drive.command(0.1, 0.0)
    with pytest.raises(MotorError, match="closed"):
        drive.tick()
    drive.halt()  # an emergency path never raises


def test_an_exception_in_a_with_block_leaves_the_motors_stopped_and_released():
    clock = VirtualClock()
    board = FakeMotorBoard(clock, channels=2)
    drive = DifferentialDrive.on_board(board, 0, 1, clock, params(max_wheel_speed=1.0))
    with pytest.raises(KeyError), drive:
        drive.command(0.5, 0.0)
        clock.sleep_ns(PERIOD_NS)
        drive.tick()
        raise KeyError("planner crashed")
    assert duties(board) == (0.0, 0.0) and board.held == frozenset()


def test_a_busy_right_channel_gives_the_left_one_back():
    clock = VirtualClock()
    board = FakeMotorBoard(clock, channels=2)
    board.request_channel(1, "someone else")
    with pytest.raises(ChannelBusyError, match="someone else"):
        DifferentialDrive.on_board(board, 0, 1, clock, params())
    assert board.held == frozenset({1})


@pytest.fixture
def exit_hooks(monkeypatch):
    registered: list = []
    unregistered: list = []
    monkeypatch.setattr(drive_module.atexit, "register", lambda fn, *a: registered.append(fn) or fn)
    monkeypatch.setattr(drive_module.atexit, "unregister", lambda fn: unregistered.append(fn))
    return registered, unregistered


def test_a_drive_registers_an_exit_hook_and_takes_it_back_on_close(exit_hooks):
    registered, unregistered = exit_hooks
    _, _, drive = make_drive()
    assert len(registered) == 1 and unregistered == []
    drive.close()
    assert unregistered == registered


def test_the_exit_hook_stops_and_releases_a_drive_nobody_closed(exit_hooks):
    registered, _ = exit_hooks
    clock, board, drive = make_drive(max_wheel_speed=1.0)
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert duties(board) == (0.5, 0.5)
    registered[0]()
    assert duties(board) == (0.0, 0.0) and board.held == frozenset()


def test_the_exit_hook_does_not_keep_the_drive_alive(exit_hooks):
    registered, _ = exit_hooks
    _, _, drive = make_drive()
    alive = weakref.ref(drive)
    del drive
    gc.collect()
    assert alive() is None  # the hook held no strong reference
    registered[0]()  # nothing to close, and no error


class RecordingChannel:
    """A motor channel that records duties, and can fail or be slow on a write."""

    def __init__(self, index, fail=False, delay_s=0.0):
        self.index = index
        self.duties = []
        self.released = False
        self.fail = fail
        self.delay_s = delay_s
        self.lock = threading.Lock()

    def set_duty(self, duty):
        if self.fail:
            raise OSError("the board stopped answering")
        if self.delay_s:
            time.sleep(self.delay_s)
        with self.lock:
            self.duties.append(duty)

    def release(self):
        self.released = True


def test_a_failing_write_on_close_still_releases_both_channels_and_raises():
    left, right = RecordingChannel(0, fail=True), RecordingChannel(1)
    drive = DifferentialDrive(left, right, VirtualClock(), params())
    with pytest.raises(OSError, match="stopped answering"):
        drive.close()
    assert left.released and right.released
    assert right.duties[-1] == 0.0


def test_a_failed_close_rides_on_the_exception_already_leaving_a_with_block():
    left, right = RecordingChannel(0, fail=True), RecordingChannel(1)
    with (
        pytest.raises(KeyError) as raised,
        DifferentialDrive(left, right, VirtualClock(), params()),
    ):
        raise KeyError("planner crashed")
    assert isinstance(raised.value.__cause__, OSError)
    assert left.released and right.released


class GatedChannel(RecordingChannel):
    """Holds its first nonzero write until ``proceed`` is set, so a tick can be paused mid-write."""

    def __init__(self, index):
        super().__init__(index)
        self.entered = threading.Event()
        self.proceed = threading.Event()

    def set_duty(self, duty):
        if duty != 0.0 and not self.entered.is_set():
            self.entered.set()
            assert self.proceed.wait(5), "never released"
        super().set_duty(duty)


def test_a_halt_during_a_tick_lands_after_it_so_the_motors_end_stopped():
    left, right = GatedChannel(0), RecordingChannel(1)
    clock = VirtualClock()
    drive = DifferentialDrive(left, right, clock, params(max_wheel_speed=1.0))
    drive.command(0.5, 0.0)
    clock.sleep_ns(PERIOD_NS)
    ticker = threading.Thread(target=drive.tick)
    ticker.start()
    assert left.entered.wait(5)  # the tick is inside its write of 0.5
    halter = threading.Thread(target=drive.halt)
    halter.start()
    halter.join(0.05)  # the halt must wait for the tick, not write under it
    left.proceed.set()
    ticker.join(5)
    halter.join(5)
    assert left.duties[-1] == 0.0 and right.duties[-1] == 0.0


# --- The control thread (monotonic clock) -------------------------------------------------------

FAST = {"period_ns": 2_000_000, "watchdog_ns": 60_000_000, "max_wheel_speed": 1.0}


def wait_until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def threaded(**overrides):
    left, right = RecordingChannel(0), RecordingChannel(1)
    drive = DifferentialDrive(left, right, MonotonicClock(), params(**{**FAST, **overrides}))
    return left, right, drive


def test_the_control_thread_stops_the_wheels_when_commands_stop_arriving():
    left, right, drive = threaded()
    drive.start()
    try:
        assert drive.running
        drive.command(0.5, 0.0)
        wait_until(lambda: left.duties and left.duties[-1] == 0.5)
        # No more commands and no tick from the test: the thread's watchdog stops the wheels.
        wait_until(lambda: left.duties[-1] == 0.0 and right.duties[-1] == 0.0)
    finally:
        drive.close()
    assert not drive.running


def test_no_nonzero_write_follows_a_halt_while_the_thread_ticks():
    left, right, drive = threaded()
    left.delay_s = right.delay_s = 0.001  # slow writes widen the window a tick could race in
    drive.start()
    try:
        for _ in range(20):
            drive.resume()
            drive.command(0.5, 0.0)
            wait_until(lambda: left.duties and left.duties[-1] == 0.5)
            drive.halt()
            with left.lock, right.lock:
                marks = len(left.duties), len(right.duties)
            time.sleep(0.01)
            assert all(d == 0.0 for d in left.duties[marks[0] - 1 :])
            assert all(d == 0.0 for d in right.duties[marks[1] - 1 :])
    finally:
        drive.close()


def test_closing_while_the_thread_runs_stops_it_and_leaves_the_motors_stopped():
    left, right, drive = threaded()
    drive.start()
    drive.command(0.5, 0.0)
    wait_until(lambda: left.duties and left.duties[-1] == 0.5)
    drive.close()
    assert not drive.running
    count = len(left.duties)
    time.sleep(0.02)
    assert len(left.duties) == count  # nothing writes after close
    assert left.duties[-1] == 0.0 and right.duties[-1] == 0.0
    assert left.released and right.released


def test_a_write_that_fails_in_the_thread_is_raised_by_close_after_releasing():
    left, right, drive = threaded()
    drive.start()
    drive.command(0.5, 0.0)
    wait_until(lambda: left.duties)
    left.fail = True
    wait_until(lambda: not drive.running)
    with pytest.raises(OSError, match="stopped answering"):
        drive.close()
    assert left.released and right.released
    assert right.duties[-1] == 0.0


def test_a_second_start_is_refused():
    _, _, drive = threaded()
    drive.start()
    try:
        with pytest.raises(RuntimeError, match="already"):
            drive.start()
    finally:
        drive.close()


# --- Interrupts and hung writes -----------------------------------------------------------------


class InterruptedChannel(RecordingChannel):
    """Raises KeyboardInterrupt, as Ctrl-C would, in its first zero write and its first release."""

    def __init__(self, index):
        super().__init__(index)
        self.presses = {"zero", "release"}

    def _press(self, where):
        if where in self.presses:
            self.presses.remove(where)
            raise KeyboardInterrupt

    def set_duty(self, duty):
        if duty == 0.0:
            self._press("zero")
        super().set_duty(duty)

    def release(self):
        self._press("release")
        super().release()


def interrupted_drive():
    left, right, clock = InterruptedChannel(0), RecordingChannel(1), VirtualClock()
    drive = DifferentialDrive(left, right, clock, params(max_wheel_speed=1.0))
    drive.command(0.5, 0.0)
    step(clock, drive)
    assert left.duties[-1] == right.duties[-1] == 0.5
    return left, right, drive


def test_interrupts_during_a_close_still_zero_and_release_both_channels():
    left, right, drive = interrupted_drive()
    with pytest.raises(KeyboardInterrupt):
        drive.close()
    assert left.duties[-1] == right.duties[-1] == 0.0
    assert left.released and right.released


def test_an_interrupt_during_a_halt_still_zeroes_both_wheels():
    left, right, drive = interrupted_drive()
    with pytest.raises(KeyboardInterrupt):
        drive.halt()
    assert drive.halted
    assert left.duties[-1] == right.duties[-1] == 0.0


def test_an_interrupt_during_a_close_wins_over_an_error_already_leaving_the_block():
    """A caller that handles the error and carries on must still see the Ctrl-C."""
    left, right, drive = interrupted_drive()
    with pytest.raises(KeyboardInterrupt) as raised, drive:
        raise KeyError("planner crashed")
    assert isinstance(raised.value.__context__, KeyError)
    assert left.released and right.released


def test_a_resume_with_no_halt_in_force_changes_nothing():
    clock, board, drive = make_drive(max_wheel_speed=1.0, max_accel=1.0, watchdog_ns=LONG_NS)
    drive.command(0.5, 0.0)
    step(clock, drive, periods=30)
    assert duties(board) == (0.5, 0.5)
    drive.resume()
    step(clock, drive)
    assert duties(board) == (0.5, 0.5)


@pytest.fixture
def hung(monkeypatch):
    """A drive whose control thread hangs in its first nonzero write, holding the drive's lock."""
    monkeypatch.setattr(drive_module, "LOCK_WAIT_S", 0.05)
    left, right = GatedChannel(0), RecordingChannel(1)
    # A watchdog that never fires, so that only the halt or the close can stop the wheels.
    settings = params(max_wheel_speed=1.0, period_ns=2_000_000, watchdog_ns=LONG_NS)
    drive = DifferentialDrive(left, right, MonotonicClock(), settings)
    drive.start()
    drive.command(0.5, 0.0)
    assert left.entered.wait(5)
    yield left, right, drive
    left.proceed.set()
    wait_until(lambda: left.duties)
    with contextlib.suppress(MotorError):  # a close that gave up has been reported already
        drive.close()
    wait_until(lambda: not drive.running)


CALLS = {
    "halt": lambda drive: drive.halt(),
    "command": lambda drive: drive.command(0.5, 0.0),
    "resume": lambda drive: drive.resume(),
    "close": lambda drive: drive.close(),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_a_hung_write_is_reported_instead_of_waited_for(hung, call):
    _, _, drive = hung
    started = time.monotonic()
    with pytest.raises(MotorError, match="has not returned"):
        call(drive)
    assert time.monotonic() - started < 1.5  # not the control thread's STOP_JOIN_S on top


def test_once_a_write_is_known_to_hang_the_next_calls_do_not_wait_again(hung, monkeypatch):
    """Each wait is time the motors run on before the board's own close."""
    _, _, drive = hung
    with pytest.raises(MotorError):
        drive.halt()
    monkeypatch.setattr(drive_module, "LOCK_WAIT_S", 60.0)
    for call in (drive.halt, drive.close):
        with pytest.raises(MotorError, match="has not returned"):
            call()


def test_once_the_hung_write_returned_a_tick_under_way_is_waited_for_again(hung, monkeypatch):
    left, right, drive = hung
    with pytest.raises(MotorError):
        drive.halt()
    monkeypatch.setattr(drive_module, "LOCK_WAIT_S", 5.0)
    right.delay_s = 0.1  # each tick holds the lock for most of its time
    written = len(right.duties)  # ticks before the command may have written a 0 already
    left.proceed.set()
    wait_until(lambda: len(right.duties) > written)  # the hung tick's own write
    time.sleep(0.03)  # into the next tick
    drive.resume()
    drive.command(0.5, 0.0)
    wait_until(lambda: left.duties[-1] == right.duties[-1] == 0.5)


def test_a_close_does_not_wait_for_the_threads_next_tick():
    _, _, drive = threaded(period_ns=1_500_000_000, watchdog_ns=LONG_NS)
    drive.start()
    started = time.monotonic()
    drive.close()
    assert time.monotonic() - started < 0.75
    assert not drive.running


def test_a_resume_after_a_halt_that_gave_up_does_not_drive_the_old_command_again(monkeypatch):
    """The timed-out halt could not clear the target, and the resume may come before the tick that
    would have: here no tick runs between them."""
    monkeypatch.setattr(drive_module, "LOCK_WAIT_S", 0.05)
    left, right, clock = GatedChannel(0), RecordingChannel(1), VirtualClock()
    drive = DifferentialDrive(left, right, clock, params(max_wheel_speed=1.0, watchdog_ns=LONG_NS))
    drive.command(0.5, 0.0)
    clock.sleep_ns(PERIOD_NS)
    ticker = threading.Thread(target=drive.tick)
    ticker.start()
    assert left.entered.wait(5)
    with pytest.raises(MotorError):
        drive.halt()
    left.proceed.set()
    ticker.join(5)
    drive.resume()
    step(clock, drive, periods=3)
    assert left.duties[-1] == right.duties[-1] == 0.0


@pytest.mark.parametrize("call", [CALLS["halt"], CALLS["command"], CALLS["resume"]])
def test_an_interrupt_as_a_call_takes_the_lock_does_not_freeze_the_watchdog(monkeypatch, call):
    with monkeypatch.context() as patch:
        presses = interrupted_rlocks(patch, drive_module, taken=True)
        left, right, drive = threaded()
    drive.start()
    try:
        drive.command(0.5, 0.0)
        wait_until(lambda: left.duties and left.duties[-1] == 0.5)
        presses.append(KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            call(drive)
        wait_until(lambda: left.duties[-1] == right.duties[-1] == 0.0)  # by the thread's watchdog
    finally:
        drive.close()


def test_a_halt_that_gave_up_on_a_hung_write_holds_once_the_write_returns(hung):
    left, right, drive = hung
    with pytest.raises(MotorError):
        drive.halt()
    assert drive.halted
    written = len(right.duties)  # ticks before the command may have written a 0 already
    left.proceed.set()
    # The hung tick's own write, then a halted tick's 0: a 0 from before the command would let the
    # command in while the hung tick still holds the lock, and a known hang is not waited for.
    wait_until(lambda: len(right.duties) > written + 1 and right.duties[-1] == 0.0)
    assert left.duties[-1] == 0.0
    drive.command(0.5, 0.0)  # ignored
    marks = len(left.duties), len(right.duties)
    wait_until(lambda: len(right.duties) >= marks[1] + 3)
    assert set(left.duties[marks[0] :]) == set(right.duties[marks[1] :]) == {0.0}


def test_a_close_that_gave_up_on_a_hung_write_is_finished_by_the_thread_when_it_returns(hung):
    left, right, drive = hung
    with pytest.raises(MotorError):
        drive.close()
    left.proceed.set()
    wait_until(lambda: not drive.running)
    with pytest.raises(MotorError, match="closed"):
        drive.command(0.5, 0.0)
    assert left.duties[-1] == right.duties[-1] == 0.0
    assert left.released and right.released


def test_a_release_that_fails_in_the_threads_own_shutdown_is_raised_by_the_next_close(hung):
    left, right, drive = hung

    def fail():
        raise OSError("the release failed")

    right.release = fail
    with pytest.raises(MotorError):
        drive.close()
    left.proceed.set()
    wait_until(lambda: not drive.running)
    with pytest.raises(OSError, match="the release failed"):
        drive.close()
