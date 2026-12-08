"""rl_hardware.motorplate_device and rl_hardware.fake_spi: the simulated MOTORplate the backend's tests
run against must behave as the board does where the backend depends on it."""

import pytest

from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.spi import SpiDevice, SpiError

FRAME = 3
MS = 1_000_000


@pytest.fixture
def bus():
    clock = VirtualClock()
    chip = FakeChip(clock)
    spi = FakeSpiDevice(clock)
    device = MotorPlateDevice(spi, clock, address=2)
    device.attach(chip, FRAME)
    frame = chip.request_output(FRAME, False, "test")
    return clock, spi, device, frame


def send(bus, *data, reply=0):
    clock, spi, _, frame = bus
    frame.set(True)
    spi.transfer(bytes(data), speed_hz=300_000, delay_us=40)
    replies = [spi.transfer(b"\x00", speed_hz=500_000, delay_us=20)[0] for _ in range(reply)]
    frame.set(False)
    clock.sleep_ns(300_000)
    return replies


def test_the_fake_spi_device_implements_the_interface_and_records_each_transfer():
    clock = VirtualClock()
    spi = FakeSpiDevice(clock)
    assert isinstance(spi, SpiDevice)
    assert (
        spi.transfer(b"\x01\x02", speed_hz=1_000_000, delay_us=5) == b"\xff\xff"
    )  # nobody answers
    (record,) = spi.transfers
    assert (record.tx, record.speed_hz, record.delay_us, record.time_ns) == (
        b"\x01\x02",
        1_000_000,
        5,
        0,
    )
    assert record.end_ns == clock.now_ns() == 16_000 + 5_000  # 16 bits at 1 MHz, then the delay


def test_the_fake_spi_device_fails_once_when_told_and_refuses_after_close():
    spi = FakeSpiDevice(VirtualClock())
    spi.fail_next(SpiError("noise"))
    with pytest.raises(SpiError, match="noise"):
        spi.transfer(b"\x00", speed_hz=500_000, delay_us=0)
    spi.transfer(b"\x00", speed_hz=500_000, delay_us=0)
    spi.close()
    with pytest.raises(SpiError, match="closed"):
        spi.transfer(b"\x00", speed_hz=500_000, delay_us=0)


def test_the_board_answers_its_address_and_ignores_frames_for_another(bus):
    _, _, device, _ = bus
    assert send(bus, 18, 0x00, 0, 0, reply=1) == [18]
    assert send(bus, 16, 0x00, 0, 0, reply=1) == [0xFF]  # another board's address: nobody drives
    assert [f.address for f in device.frames] == [18, 16]


def test_bytes_sent_with_frame_low_are_counted_and_ignored(bus):
    _, spi, device, _ = bus
    spi.transfer(bytes([18, 0x31, 0, 0]), speed_hz=300_000, delay_us=40)
    assert device.stray_bytes == 4
    assert device.frames == []


def test_a_frame_that_starts_too_soon_after_the_last_is_recorded(bus):
    clock, spi, device, frame = bus
    frame.set(True)
    spi.transfer(bytes([18, 0x32, 0, 0]), speed_hz=300_000, delay_us=40)
    frame.set(False)
    clock.sleep_ns(100_000)
    frame.set(True)
    assert len(device.gap_violations) == 1


def test_a_motor_with_an_acceleration_ignores_speed_until_its_ramp_ends(bus):
    clock, _, device, _ = bus
    send(bus, 18, 0x30, 0x80 | 0x10 | 3, 0xFF)  # motor 3, cw, 1023
    send(bus, 18, 0x3A + 2, 0, 105)  # about 5 s from 0 to full
    send(bus, 18, 0x31, 2, 0)
    send(bus, 18, 0x33, 0x80 | 1, 0)  # 256, while ramping: ignored
    assert device.motor(3).speed == 1023
    clock.sleep_ns(5_000 * MS)
    send(bus, 18, 0x33, 0x80 | 1, 0)
    assert device.motor(3).speed == 256


def test_a_stop_with_an_acceleration_coasts_and_reset_stops_at_once(bus):
    clock, _, device, _ = bus
    device.run(motor=1, clockwise=False, speed=639, increment=65)
    send(bus, 18, 0x32, 0, 0)
    clock.sleep_ns(100 * MS)
    assert device.duty(1) == pytest.approx(-1.0)  # still turning down its ramp
    send(bus, 18, 0x0F, 0, 0)
    assert device.duty(1) == 0.0
    assert device.motor(1).increment == 0


def test_a_dropped_frame_never_reaches_the_motor(bus):
    _, _, device, _ = bus
    device.run(motor=2, clockwise=True, speed=320, increment=0)
    device.drop(0x32)
    send(bus, 18, 0x32, 1, 0)
    assert device.duty(2) == pytest.approx(320 / 639)
    send(bus, 18, 0x32, 1, 0)
    assert device.duty(2) == 0.0


def test_the_id_is_its_characters_then_zero(bus):
    _, _, device, _ = bus
    replies = send(bus, 18, 0x01, 0, 0, reply=len(device.ident) + 1)
    assert bytes(replies) == device.ident.encode("ascii") + b"\x00"


def test_a_frame_ended_mid_command_or_raised_twice_is_torn(bus):
    clock, spi, device, frame = bus
    frame.set(True)
    spi.transfer(bytes([18, 0x32]), speed_hz=300_000, delay_us=40)  # half a command
    frame.set(False)
    assert device.torn_frames == 1
    clock.sleep_ns(300_000)
    frame.set(True)
    frame.set(True)  # a second frame starts inside the first
    assert device.torn_frames == 2
    assert device.frames == []
