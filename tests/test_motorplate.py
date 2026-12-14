"""rl_hardware.motorplate: the Pi-Plates MOTORplate backend, run against the board simulated at its pins
(rl_hardware.motorplate_device) on a virtual clock.

The byte values are those of the pi-plates library 11.0 (MOTORplate.py 3.0, CMD.py), the board's only
specification: address byte 16 + address, then a command and two parameters.
"""

import gc
import sys
import threading
import time

import pytest

from rl_hardware import drive as drive_module
from rl_hardware import motorplate
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.linux_gpio import MonotonicClock
from rl_hardware.motorplate import MotorPlate, PlateInfo
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.motors import ChannelBusyError, MotorBoard, MotorChannel, MotorError
from rl_hardware.spi import SpiError
from tests.interrupted_locks import interrupted_rlocks

FRAME = 7  # the FRAME line's offset on the fake chip
CONFIG, START, STOP, SPEED, RESET, ADDR, ID = 0x30, 0x31, 0x32, 0x33, 0x0F, 0x00, 0x01
US = 1_000
MS = 1_000_000


class Rig:
    """A fake chip, a fake SPI device and a MOTORplate on them, on one virtual clock."""

    def __init__(self, address=0):
        self.clock = VirtualClock()
        self.chip = FakeChip(self.clock)
        self.spi = FakeSpiDevice(self.clock)
        self.device = MotorPlateDevice(self.spi, self.clock, address=address)
        self.device.attach(self.chip, FRAME)

    def open(self, address=0):
        return MotorPlate.on_chip(self.chip, self.spi, self.clock, FRAME, address=address)

    def commands(self, since=0):
        return [frame.command for frame in self.device.frames[since:]]


@pytest.fixture
def rig():
    return Rig()


# --- encoding ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "duty", "raw"),
    [
        (2, 1.0, 1023),  # motors 3 and 4: int(100 * 1023 / 100 + 0.5)
        (3, 0.5, 512),  # int(511.5 + 0.5)
        (2, -0.25, 256),  # int(255.75 + 0.5); the sign is the direction, not the speed
        (0, 1.0, 639),  # motors 1 and 2: (1023 * 5) >> 3
        (1, 0.5, 320),  # (512 * 5) >> 3
        (2, 0.0004, 0),  # below one step: nothing to drive
        (0, 0.0012, 0),  # one step on motors 3-4, but (1 * 5) >> 3 == 0 on motors 1-2
    ],
)
def test_raw_speed_is_the_librarys_ten_bit_scale_and_five_eighths_of_it_on_motors_1_and_2(
    channel, duty, raw
):
    assert motorplate.raw_speed(channel, duty) == raw


def test_every_command_is_the_address_byte_the_code_and_two_parameters():
    assert motorplate.command(3, 0x02) == bytes([19, 0x02, 0, 0])
    assert motorplate.command(0, 0x33, 1, 2) == bytes([16, 0x33, 1, 2])


@pytest.mark.parametrize(
    ("channel", "clockwise", "speed", "expected"),
    [
        (0, True, 639, bytes([16, CONFIG, 0x00 | 0x10 | 2, 0x7F])),
        (3, False, 1023, bytes([16, CONFIG, 0xC0 | 3, 0xFF])),
        (1, False, 0, bytes([16, CONFIG, 0x40, 0x00])),
        (2, True, 256, bytes([16, CONFIG, 0x80 | 0x10 | 1, 0x00])),
    ],
)
def test_config_puts_the_motor_in_the_top_bits_then_direction_then_the_speeds_high_bits(
    channel, clockwise, speed, expected
):
    assert motorplate.config_command(0, channel, clockwise, speed) == expected


def test_speed_has_the_motor_bits_and_no_direction_bit():
    assert motorplate.speed_command(1, 3, 1023) == bytes([17, SPEED, 0xC0 | 3, 0xFF])


def test_start_stop_and_acceleration_name_the_motor_from_zero():
    assert motorplate.start_command(0, 2) == bytes([16, START, 2, 0])
    assert motorplate.stop_command(0, 1) == bytes([16, STOP, 1, 0])
    assert motorplate.acceleration_command(0, 3, 0) == bytes([16, 0x3A + 3, 0, 0])
    assert motorplate.acceleration_command(0, 0, 0x1234) == bytes([16, 0x3A, 0x12, 0x34])


@pytest.mark.parametrize(
    "call",
    [
        lambda: motorplate.command(8, 0x00),
        lambda: motorplate.command(-1, 0x00),
        lambda: motorplate.config_command(0, 4, True, 0),
        lambda: motorplate.config_command(0, 0, True, 1024),
        lambda: motorplate.speed_command(0, 0, -1),
        lambda: motorplate.acceleration_command(0, 0, 1 << 15),
    ],
)
def test_an_encoder_refuses_what_does_not_fit_its_bits(call):
    with pytest.raises(ValueError):
        call()


# --- framing ----------------------------------------------------------------------------------------


def test_a_command_is_one_transfer_inside_frame_high_then_frame_low_and_a_gap(rig):
    with rig.open() as plate:
        start = len(rig.spi.transfers)
        writes = len(rig.chip.writes)
        plate.request_channel(2, "test").set_duty(0.0)
        stop = rig.spi.transfers[start]
        assert stop.tx == bytes([16, STOP, 2, 0])
        assert (stop.speed_hz, stop.delay_us) == (300_000, 40)
        high, low = rig.chip.writes[writes : writes + 2]
        assert (high.offset, high.value, low.offset, low.value) == (FRAME, True, FRAME, False)
        assert high.time_ns <= stop.time_ns < low.time_ns


def test_a_reply_is_read_after_100_us_one_byte_a_transfer_at_500_khz(rig):
    rig.open()
    addr = next(i for i, t in enumerate(rig.spi.transfers) if t.tx[1:2] == bytes([ADDR]))
    command, reply = rig.spi.transfers[addr], rig.spi.transfers[addr + 1]
    assert reply.tx == b"\x00"
    assert (reply.speed_hz, reply.delay_us) == (500_000, 20)
    assert reply.time_ns - command.end_ns >= 100 * US


def test_frames_are_never_closer_than_300_us(rig):
    with rig.open() as plate:
        a, b = plate.request_channel(0, "a"), plate.request_channel(1, "b")
        for duty in (0.5, 0.6, -0.4, 0.0):
            a.set_duty(duty)
            b.set_duty(duty)
    assert rig.device.gap_violations == []
    assert rig.device.stray_bytes == 0


def test_the_id_is_read_until_a_zero_byte_at_its_own_rate(rig):
    with rig.open() as plate:
        start = len(rig.spi.transfers)
        info = plate.info()
    assert info == PlateInfo(ident=rig.device.ident, hardware="1.0", firmware="1.3", address=0)
    ident = next(t for t in rig.spi.transfers[start:] if t.tx[1:2] == bytes([ID]))
    assert (ident.speed_hz, ident.delay_us) == (300_000, 60)
    reads = [t for t in rig.spi.transfers[start:] if t.tx == b"\x00" and t.speed_hz == 300_000]
    assert len(reads) == len(rig.device.ident) + 1  # every character, then the zero


def test_an_id_with_no_end_is_cut_at_20_characters(rig):
    rig.device.ident = "M" * 40
    with rig.open() as plate:
        assert plate.info().ident == "M" * 20


def test_frame_goes_low_when_a_transfer_fails_mid_frame(rig):
    with rig.open() as plate:
        channel = plate.request_channel(0, "test")
        rig.spi.fail_next(SpiError("the bus broke"))
        with pytest.raises(SpiError, match="the bus broke"):
            channel.set_duty(0.5)
        assert rig.chip.level(FRAME) is False


def test_two_threads_never_interleave_their_frames(rig):
    with rig.open() as plate:
        channels = [plate.request_channel(i, f"t{i}") for i in range(2)]
        barrier = threading.Barrier(2)

        def spin(channel):
            barrier.wait()
            for step in range(50):
                channel.set_duty(0.3 if step % 2 else 0.6)

        threads = [threading.Thread(target=spin, args=(c,)) for c in channels]
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # switch threads often enough to split an unguarded frame
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(interval)
    assert rig.device.torn_frames == 0
    assert rig.device.stray_bytes == 0


# --- opening ----------------------------------------------------------------------------------------


def test_opening_checks_the_address_then_resets_the_board(rig):
    rig.open()
    assert rig.commands() == [ADDR, RESET]


def test_opening_waits_100_ms_after_the_reset(rig):
    rig.open()
    reset = rig.device.frames[-1]
    assert rig.clock.now_ns() - reset.time_ns >= 100 * MS


def test_opening_stops_at_once_a_motor_an_old_program_left_ramping(rig):
    rig.device.run(
        motor=3, clockwise=True, speed=1023, increment=105
    )  # a 5 s ramp, as dcCONFIG sets
    rig.open()
    assert rig.device.duty(3) == 0.0
    assert rig.device.motor(3).increment == 0


@pytest.mark.parametrize("address", [1, 7])
def test_a_board_at_another_address_is_found_only_at_its_own(address):
    rig = Rig(address=address)
    plate = rig.open(address=address)
    assert plate.address == address
    with pytest.raises(MotorError, match=r"No MOTORplate answers at address 0"):
        Rig(address=address).open(address=0)


def test_no_board_on_the_bus_is_refused_with_what_was_read():
    clock = VirtualClock()
    chip = FakeChip(clock)
    spi = FakeSpiDevice(clock)  # nothing answers: the line floats high
    with pytest.raises(MotorError, match=r"read 0xFF.*expected 0x10") as refused:
        MotorPlate.on_chip(chip, spi, clock, FRAME)
    assert "SPI1" in str(refused.value)  # muxed in, it takes pin 22 and FRAME never rises


def test_without_the_address_check_a_plate_that_answers_wrongly_is_reset_and_stopped(rig):
    rig.device.run(motor=3, clockwise=True, speed=512, increment=0)
    answer = rig.spi.peer
    rig.spi.connect(lambda tx: (answer(tx), b"\x5a" * len(tx))[1])
    with MotorPlate.on_chip(rig.chip, rig.spi, rig.clock, FRAME, check_address=False):
        assert rig.device.duty(3) == 0.0


def test_a_refused_open_gives_back_the_frame_line_and_closes_the_spi_device():
    clock = VirtualClock()
    chip = FakeChip(clock)
    spi = FakeSpiDevice(clock)
    with pytest.raises(MotorError):
        MotorPlate.on_chip(chip, spi, clock, FRAME)
    assert FRAME not in chip.held
    assert spi.closed


def test_a_frame_line_something_holds_is_refused_before_any_byte_is_sent(rig):
    rig.chip.request_output(FRAME, False, "someone")
    with pytest.raises(Exception, match="already held"):
        rig.open()
    assert rig.spi.transfers == []
    assert rig.spi.closed  # the plate took it over, and gives it back


def test_an_address_beyond_the_jumpers_is_refused(rig):
    with pytest.raises(ValueError, match="address"):
        rig.open(address=8)


# --- the interface ----------------------------------------------------------------------------------


def test_the_plate_and_its_channels_implement_the_motor_interface(rig):
    with rig.open() as plate:
        assert isinstance(plate, MotorBoard)
        assert isinstance(plate.request_channel(0, "test"), MotorChannel)


@pytest.mark.parametrize("index", [-1, 4])
def test_the_plate_has_four_channels(rig, index):
    with rig.open() as plate, pytest.raises(ValueError, match="channel"):
        plate.request_channel(index, "test")


def test_a_held_channel_is_refused_naming_its_holder(rig):
    with rig.open() as plate:
        plate.request_channel(1, "the left wheel")
        with pytest.raises(ChannelBusyError, match="the left wheel"):
            plate.request_channel(1, "another")


def test_a_released_channel_can_be_requested_again(rig):
    with rig.open() as plate:
        plate.request_channel(1, "first").release()
        plate.request_channel(1, "second")


# --- duty to commands -------------------------------------------------------------------------------


def test_from_rest_a_duty_configures_with_no_acceleration_then_starts(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        start = len(rig.device.frames)
        channel.set_duty(0.5)
        assert rig.commands(start) == [CONFIG, 0x3A + 2, START]
        assert rig.device.motor(3).increment == 0
        assert rig.device.duty(3) == pytest.approx(512 / 1023)


def test_the_board_waits_1_ms_after_each_half_of_the_configuration(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        start = len(rig.device.frames)
        channel.set_duty(0.5)
        config, accel, start_frame = rig.device.frames[start:]
        assert accel.time_ns - config.time_ns >= 1 * MS
        assert start_frame.time_ns - accel.time_ns >= 1 * MS


def test_a_positive_duty_is_clockwise_and_a_negative_one_counter_clockwise(rig):
    with rig.open() as plate:
        channel = plate.request_channel(3, "test")
        channel.set_duty(0.5)
        assert rig.device.motor(4).clockwise is True
        channel.set_duty(0.0)
        channel.set_duty(-0.5)
        assert rig.device.motor(4).clockwise is False
        assert rig.device.duty(4) == pytest.approx(-512 / 1023)


def test_a_running_motor_takes_each_new_duty_as_one_speed_command(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        start = len(rig.device.frames)
        channel.set_duty(0.75)
        channel.set_duty(0.75)  # sent again: the board says nothing back, so every write is sent
        assert rig.commands(start) == [SPEED, SPEED]
        assert rig.device.duty(3) == pytest.approx(767 / 1023)  # int(767.25 + 0.5)


def test_a_reversal_stops_then_configures_the_new_direction_then_starts(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        start = len(rig.device.frames)
        channel.set_duty(-0.5)
        assert rig.commands(start) == [STOP, CONFIG, 0x3A + 2, START]
        assert rig.device.duty(3) == pytest.approx(-512 / 1023)


def test_zero_stops_the_motor_and_is_sent_on_every_write(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        start = len(rig.device.frames)
        channel.set_duty(0.0)
        channel.set_duty(0.0)
        assert rig.commands(start) == [STOP, STOP]
        assert rig.device.duty(3) == 0.0


def test_a_duty_too_small_to_encode_is_a_stop(rig):
    with rig.open() as plate:
        channel = plate.request_channel(0, "test")
        channel.set_duty(0.5)
        start = len(rig.device.frames)
        channel.set_duty(0.0012)  # raw 1, then (1 * 5) >> 3 == 0 on motor 1
        assert rig.commands(start) == [STOP]
        start = len(rig.device.frames)
        channel.set_duty(0.5)
        assert rig.commands(start) == [CONFIG, 0x3A, START]


def test_a_lost_stop_is_sent_again_on_the_next_write(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        rig.device.drop(STOP)
        channel.set_duty(0.0)
        assert rig.device.duty(3) != 0.0  # the board never heard it
        channel.set_duty(0.0)
        assert rig.device.duty(3) == 0.0


def test_a_lost_speed_is_corrected_by_the_next_write(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        rig.device.drop(SPEED)
        channel.set_duty(0.25)
        assert rig.device.duty(3) == pytest.approx(512 / 1023)
        channel.set_duty(0.25)
        assert rig.device.duty(3) == pytest.approx(256 / 1023)


def test_a_lost_configuration_is_not_healed_while_the_direction_holds(rig):
    """A limit, pinned so that a change to it is deliberate: the direction is only in CONFIG, and a
    running motor is sent SPEED alone, so a CONFIG lost at a reversal keeps the old direction until the
    next one (MOT-2 checks whether the board takes a CONFIG while running)."""
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        channel.set_duty(0.0)
        rig.device.drop(CONFIG)
        for _ in range(3):
            channel.set_duty(-0.3)
        assert rig.device.duty(3) > 0


class PausingDuty(float):
    """A duty that stops the writing thread the first time its sign is asked for, until let go: it holds
    a write between checking its arguments and taking the plate's lock."""

    def __new__(cls, value):
        duty = super().__new__(cls, value)
        duty.paused, duty.go_on = threading.Event(), threading.Event()
        return duty

    def __gt__(self, other):
        self.paused.set()
        self.go_on.wait(5)
        return float(self) > other


def test_a_channel_released_while_a_write_is_on_its_way_is_not_driven(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        duty = PausingDuty(0.5)
        refused = []

        def write():
            try:
                channel.set_duty(duty)
            except MotorError as error:
                refused.append(error)

        writer = threading.Thread(target=write)
        writer.start()
        duty.paused.wait(5)
        channel.release()  # another thread gives the channel back meanwhile
        duty.go_on.set()
        writer.join(5)
        assert rig.device.duty(3) == 0.0
        assert len(refused) == 1 and "released" in str(refused[0])


def test_a_close_while_a_write_hangs_mid_frame_still_stops_every_motor(rig, monkeypatch):
    monkeypatch.setattr(motorplate, "CLOSE_WAIT_S", 0.05)
    plate = rig.open()
    channels = [plate.request_channel(i, f"m{i}") for i in range(4)]
    for channel in channels:
        channel.set_duty(0.5)
    inside, go_on = threading.Event(), threading.Event()
    peer = rig.spi.peer

    def hang(tx):
        if tx[1:2] == bytes([SPEED]):
            inside.set()
            go_on.wait(5)
        return peer(tx)

    rig.spi.connect(hang)
    outcome = []

    def write():
        try:
            channels[0].set_duty(0.6)
        except Exception as error:  # noqa: BLE001 - the test reports what it got
            outcome.append(error)

    writer = threading.Thread(target=write)
    writer.start()
    inside.wait(5)
    start = len(rig.device.frames)
    plate.close()  # gives up waiting for the hung write after CLOSE_WAIT_S
    stops = sorted(f.p1 for f in rig.device.frames[start:] if f.command == STOP)
    go_on.set()
    writer.join(5)
    assert stops == [0, 1, 2, 3]
    assert all(rig.device.duty(m) == 0.0 for m in range(1, 5))
    assert len(outcome) == 1 and isinstance(outcome[0], MotorError)
    assert "closed" in str(outcome[0])


def test_a_hung_write_that_wakes_while_the_close_stops_the_motors_sends_nothing_more(
    rig, monkeypatch
):
    """The write hangs in its CONFIG, the close takes over, and the write wakes while the close is
    still stopping the motors: its acceleration and START must not reach the board."""
    monkeypatch.setattr(motorplate, "CLOSE_WAIT_S", 0.05)
    plate = rig.open()
    channel = plate.request_channel(0, "test")
    configuring, wake, writer_done = threading.Event(), threading.Event(), threading.Event()
    peer = rig.spi.peer

    def scripted(tx):
        if tx[1:2] == bytes([CONFIG]) and not configuring.is_set():
            configuring.set()
            wake.wait(5)
        elif tx[1:3] == bytes([STOP, 3]):  # the close's last STOP: let the write finish first
            wake.set()
            writer_done.wait(5)
        return peer(tx)

    rig.spi.connect(scripted)
    outcome = []

    def write():
        try:
            channel.set_duty(0.5)
        except Exception as error:  # noqa: BLE001 - the test reports what it got
            outcome.append(error)
        writer_done.set()

    writer = threading.Thread(target=write)
    writer.start()
    configuring.wait(5)
    plate.close()
    writer.join(5)
    assert [f.command for f in rig.device.frames if f.command in (START, 0x3A)] == []
    assert rig.device.duty(1) == 0.0
    assert len(outcome) == 1 and isinstance(outcome[0], MotorError)


def running_plate(rig):
    """A plate whose four motors run."""
    plate = rig.open()
    for index in range(4):
        plate.request_channel(index, f"m{index}").set_duty(0.5)
    assert all(rig.device.duty(motor) > 0.0 for motor in range(1, 5))
    return plate


def interrupt_stops(rig, at):
    """Press Ctrl-C in the STOPs numbered in ``at`` (from 0, the repeats counted), before the byte."""
    peer, seen = rig.spi.peer, []

    def interrupted(tx):
        if tx[1:2] == bytes([STOP]):
            seen.append(tx)
            if len(seen) - 1 in at:
                raise KeyboardInterrupt
        return peer(tx)

    rig.spi.connect(interrupted)


@pytest.mark.parametrize("at", [{0}, {3}, {0, 1}, {0, 2, 4}])
def test_interrupts_during_a_close_still_stop_every_motor_and_give_everything_back(rig, at):
    """A second Ctrl-C lands in the close of the first: no STOP may be skipped, the interrupted one
    included, as the board has no failsafe."""
    plate = running_plate(rig)
    interrupt_stops(rig, at)
    with pytest.raises(KeyboardInterrupt):
        plate.close()
    assert [rig.device.duty(motor) for motor in range(1, 5)] == [0.0] * 4
    assert FRAME not in rig.chip.held and rig.spi.closed


@pytest.mark.parametrize("taken", [True, False])  # as the close gets the bus, or while it waits
def test_an_interrupt_as_the_close_takes_the_bus_still_stops_every_motor(rig, monkeypatch, taken):
    with monkeypatch.context() as patch:
        presses = interrupted_rlocks(patch, motorplate, taken=taken)
        plate = rig.open()
    channels = [plate.request_channel(index, f"m{index}") for index in range(4)]
    for channel in channels:
        channel.set_duty(0.5)
    assert all(rig.device.duty(motor) > 0.0 for motor in range(1, 5))
    presses.append(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        plate.close()
    assert presses == []
    assert [rig.device.duty(motor) for motor in range(1, 5)] == [0.0] * 4
    assert rig.spi.closed
    release = threading.Thread(target=channels[0].release, daemon=True)
    release.start()
    release.join(2)
    assert not release.is_alive(), "the interrupted close left the plate's lock held"


def test_an_interrupt_while_the_close_prepares_its_stops_still_stops_every_motor(rig, monkeypatch):
    plate = running_plate(rig)
    build, presses = motorplate.stop_command, [KeyboardInterrupt()]

    def interrupted(address, channel):
        if presses:
            raise presses.pop()
        return build(address, channel)

    monkeypatch.setattr(motorplate, "stop_command", interrupted)
    with pytest.raises(KeyboardInterrupt):
        plate.close()
    assert [rig.device.duty(motor) for motor in range(1, 5)] == [0.0] * 4
    assert rig.spi.closed


def test_an_interrupt_while_the_plate_opens_gives_back_the_line_and_the_device(rig):
    peer = rig.spi.peer

    def interrupted(tx):
        if tx[1:2] == bytes([RESET]):
            raise KeyboardInterrupt
        return peer(tx)

    rig.spi.connect(interrupted)
    with pytest.raises(KeyboardInterrupt):
        rig.open()
    assert FRAME not in rig.chip.held and rig.spi.closed


def test_a_configuration_that_failed_is_redone_on_the_next_write(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        rig.spi.fail_next(SpiError("noise"))
        with pytest.raises(SpiError):
            channel.set_duty(0.5)
        start = len(rig.device.frames)
        channel.set_duty(0.5)
        assert rig.commands(start) == [CONFIG, 0x3A + 2, START]
        assert rig.device.duty(3) == pytest.approx(512 / 1023)


@pytest.mark.parametrize("duty", [1.5, -1.01, float("nan"), float("inf")])
def test_a_duty_outside_minus_one_to_one_is_refused_and_nothing_is_sent(rig, duty):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        start = len(rig.spi.transfers)
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            channel.set_duty(duty)
        assert rig.spi.transfers[start:] == []


# --- releasing and closing --------------------------------------------------------------------------


def test_releasing_a_channel_stops_its_motor(rig):
    with rig.open() as plate:
        channel = plate.request_channel(2, "test")
        channel.set_duty(0.5)
        channel.release()
        assert rig.device.duty(3) == 0.0
        with pytest.raises(MotorError, match="released"):
            channel.set_duty(0.5)
        channel.release()  # harmless


def test_closing_stops_all_four_motors_then_gives_back_frame_and_spi(rig):
    plate = rig.open()
    for index in range(4):
        plate.request_channel(index, f"m{index}").set_duty(0.5)
    start = len(rig.device.frames)
    plate.close()
    assert sorted(f.p1 for f in rig.device.frames[start:] if f.command == STOP) == [0, 1, 2, 3]
    assert all(rig.device.duty(m) == 0.0 for m in range(1, 5))
    assert FRAME not in rig.chip.held
    assert rig.spi.closed


def test_closing_sends_every_stop_even_when_one_fails_and_then_reports_it(rig):
    plate = rig.open()
    for index in range(4):
        plate.request_channel(index, f"m{index}").set_duty(0.5)
    rig.spi.fail_next(SpiError("noise"))
    with pytest.raises(MotorError, match="noise"):
        plate.close()
    assert [rig.device.duty(m) == 0.0 for m in range(1, 5)] == [False, True, True, True]
    assert rig.spi.closed
    assert FRAME not in rig.chip.held


def test_a_closed_plate_refuses_requests_and_writes(rig):
    plate = rig.open()
    channel = plate.request_channel(0, "test")
    plate.close()
    plate.close()  # harmless
    with pytest.raises(MotorError, match="closed"):
        plate.request_channel(1, "test")
    with pytest.raises(MotorError):
        channel.set_duty(0.5)


@pytest.fixture
def exit_hooks(monkeypatch):
    registered: list = []
    unregistered: list = []
    monkeypatch.setattr(motorplate.atexit, "register", lambda fn, *a: registered.append(fn) or fn)
    monkeypatch.setattr(motorplate.atexit, "unregister", lambda fn: unregistered.append(fn))
    return registered, unregistered


def test_a_plate_registers_an_exit_hook_and_takes_it_back_on_close(rig, exit_hooks):
    registered, unregistered = exit_hooks
    plate = rig.open()
    assert len(registered) == 1 and unregistered == []
    plate.close()
    assert unregistered == registered


def test_the_exit_hook_stops_the_motors_of_a_plate_nobody_closed(rig, exit_hooks):
    registered, _ = exit_hooks
    plate = rig.open()
    plate.request_channel(2, "test").set_duty(0.5)
    registered[0]()
    assert rig.device.duty(3) == 0.0
    assert rig.spi.closed


def test_a_plate_dropped_without_closing_is_still_stopped_at_exit(rig, exit_hooks):
    """The board has no failsafe: a plate a script let go of must not leave its motors running."""
    registered, _ = exit_hooks
    plate = rig.open()
    plate.request_channel(2, "test").set_duty(0.5)
    del plate
    gc.collect()
    registered[0]()
    assert rig.device.duty(3) == 0.0
    assert rig.spi.closed


# --- the drive on the plate -------------------------------------------------------------------------


def drive_params(**overrides):
    values = {
        "max_wheel_speed": 0.5,
        "max_accel": 100.0,
        "watchdog_ns": 200 * MS,
        "period_ns": 20 * MS,
    }
    values.update(overrides)
    return DriveParams(**values)


def tick(rig, drive):
    rig.clock.sleep_ns(20 * MS)  # one period: the ramp's time step
    drive.tick()


def test_the_drive_runs_on_the_plate_and_its_watchdog_stops_the_motors_on_the_wire(rig):
    with (
        rig.open() as plate,
        DifferentialDrive.on_board(plate, 2, 3, rig.clock, drive_params()) as drive,
    ):
        drive.command(0.25, 0.0)
        tick(rig, drive)
        assert rig.device.duty(3) > 0 and rig.device.duty(4) > 0
        rig.clock.sleep_ns(200 * MS)
        drive.tick()
        assert rig.device.duty(3) == 0.0 and rig.device.duty(4) == 0.0


def test_a_reversing_tick_fits_in_the_drive_period(rig):
    with (
        rig.open() as plate,
        DifferentialDrive.on_board(plate, 2, 3, rig.clock, drive_params()) as drive,
    ):
        drive.command(0.25, 0.0)
        tick(rig, drive)
        drive.command(0.0, 0.0)
        tick(rig, drive)  # a wheel stops at 0 for a tick before it reverses
        drive.command(-0.25, 0.0)
        rig.clock.sleep_ns(20 * MS)
        before = rig.clock.now_ns()
        drive.tick()  # both motors configure and start: the most frames a tick sends
        assert rig.clock.now_ns() - before < 20 * MS
        assert rig.device.duty(3) < 0 and rig.device.duty(4) < 0


@pytest.mark.parametrize("at", [{0, 1}, {0, 5}])  # 5: a STOP of the plate's own close
def test_interrupts_in_the_drives_close_and_the_plates_leave_the_motors_stopped(rig, at):
    plate = rig.open()
    drive = DifferentialDrive.on_board(plate, 2, 3, rig.clock, drive_params())
    drive.command(0.2, 0.0)
    tick(rig, drive)
    assert rig.device.duty(3) > 0.0 and rig.device.duty(4) > 0.0
    interrupt_stops(rig, at)
    with pytest.raises(KeyboardInterrupt), plate, drive:
        pass
    assert rig.device.duty(3) == rig.device.duty(4) == 0.0
    assert rig.spi.closed


def test_leaving_the_blocks_stops_the_motors_although_the_drives_write_hangs(rig, monkeypatch):
    """The drive's close gives up on the hung write, so the plate's close is reached and takes over."""
    monkeypatch.setattr(motorplate, "CLOSE_WAIT_S", 0.05)
    monkeypatch.setattr(drive_module, "LOCK_WAIT_S", 0.05)
    plate = rig.open()
    clock = MonotonicClock()  # the control thread's; the plate's own clock is the rig's
    drive = DifferentialDrive.on_board(plate, 2, 3, clock, drive_params(period_ns=2 * MS))
    inside, go_on, left = threading.Event(), threading.Event(), threading.Event()
    peer, outcome = rig.spi.peer, []

    def hang(tx):
        if tx[1:2] == bytes([SPEED]):
            inside.set()
            go_on.wait(10)
        return peer(tx)

    rig.spi.connect(hang)
    drive.start()
    drive.command(0.2, 0.0)
    assert inside.wait(5)
    assert rig.device.duty(3) > 0.0

    def leave():
        try:
            with plate, drive:
                pass
        except MotorError as error:
            outcome.append(error)
        left.set()

    thread = threading.Thread(target=leave, daemon=True)
    thread.start()
    try:
        assert left.wait(5), "the close waits for the hung write"
        assert rig.device.duty(3) == rig.device.duty(4) == 0.0
        assert "has not returned" in str(outcome[0])
    finally:
        go_on.set()
        thread.join(5)
    deadline = time.monotonic() + 5
    while drive.running and time.monotonic() < deadline:
        time.sleep(0.002)
    assert not drive.running
    assert rig.device.duty(3) == rig.device.duty(4) == 0.0  # the write that woke changed nothing
