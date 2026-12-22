"""rl_hardware.orin_nano_motorplate: opening the MOTORplate on the Jetson's header, here the fake
kernel of tests/gpiod_stub.py and the plate simulated at its pins."""

import pytest

from rl_hardware import linux_gpio, orin_nano_motorplate
from rl_hardware.gpio import GpioError, LineBusyError
from rl_hardware.orin_nano_motorplate import open_motorplate
from rl_hardware.orin_nano_pins import check_board
from rl_hardware.spi import SpiError
from tests.helpers import needs_linux_guardian
from tests.orin_nano_robot import FRAME, make_robot


@pytest.fixture
def robot(monkeypatch, tmp_path):
    return make_robot(monkeypatch, tmp_path)


def options(robot):
    return {key: value for key, value in robot.args.items() if key != "clock"}


def test_the_plate_opens_on_spi_0_chip_select_1_and_gives_everything_back(robot):
    with open_motorplate(robot.args["clock"], consumer="test", **options(robot)) as plate:
        plate.request_channel(2, "test").set_duty(0.5)
        assert robot.device.duty(3) > 0.0
        assert robot.kernel.lines[robot.path][FRAME].request is not None
    assert robot.opened == [(0, 1)]
    assert robot.device.duty(3) == 0.0
    assert robot.spi.closed and robot.kernel.lines[robot.path][FRAME].request is None


def test_the_address_reaches_the_plate(robot):
    with (
        pytest.raises(RuntimeError, match="No MOTORplate answers at address 5"),
        open_motorplate(robot.args["clock"], address=5, **options(robot)),
    ):
        pass
    assert robot.spi.closed


def test_the_address_check_can_be_left_out(robot):
    with open_motorplate(
        robot.args["clock"], address=5, check_address=False, **options(robot)
    ) as plate:
        assert plate.address == 5


def test_the_motor_guardians_plate_is_this_one_under_its_own_name(
    robot, monkeypatch, no_real_motor_guardian
):
    def on_the_fake_header(clock, **asked):
        return open_motorplate(robot.args["clock"], **asked, **options(robot))

    monkeypatch.setattr(orin_nano_motorplate, "open_motorplate", on_the_fake_header)
    robot.device.run(motor=3, clockwise=True, speed=512, increment=0)
    with no_real_motor_guardian.open_header_plate(0, True):
        holder = robot.kernel.lines[robot.path][FRAME].request
        assert holder is not None and robot.device.duty(3) == 0.0
        with (
            pytest.raises(LineBusyError, match="rl-hardware-motor-guardian"),
            open_motorplate(robot.args["clock"], **options(robot)),
        ):
            pass
    robot.spi.closed = False  # each open is a new one
    with (
        pytest.raises(RuntimeError, match="address 5"),
        no_real_motor_guardian.open_header_plate(5, True),
    ):
        pass
    robot.spi.closed = False
    with no_real_motor_guardian.open_header_plate(5, False):
        pass


@needs_linux_guardian  # prepare_header loads fcntl
def test_the_motor_guardian_checks_the_board_and_the_chip_and_sends_nothing(
    robot, monkeypatch, no_real_motor_guardian
):
    monkeypatch.setattr(
        orin_nano_motorplate, "check_board", lambda: check_board(robot.args["compatible_path"])
    )
    monkeypatch.setattr(
        linux_gpio,
        "open_chip",
        lambda label, opened=linux_gpio.open_chip: opened(label, robot.args["dev_dir"]),
    )
    no_real_motor_guardian.prepare_header()
    assert robot.opened == [] and robot.spi.transfers == []
    assert robot.kernel.opened and robot.kernel.lines[robot.path][FRAME].request is None
    robot.args["compatible_path"].write_bytes(b"raspberrypi,5\0")
    with pytest.raises(ValueError, match="raspberrypi"):
        no_real_motor_guardian.prepare_header()


def test_a_held_frame_line_is_refused_before_the_spi_device_opens(robot):
    robot.kernel.hold_in_kernel(robot.path, FRAME)
    with (
        pytest.raises(LineBusyError, match="another process has the plate"),
        open_motorplate(robot.args["clock"], **options(robot)),
    ):
        pass
    assert robot.opened == []


def test_another_board_is_refused_before_anything_opens(robot):
    robot.args["compatible_path"].write_bytes(b"raspberrypi,5\0")
    with (
        pytest.raises((GpioError, ValueError)),
        open_motorplate(robot.args["clock"], **options(robot)),
    ):
        pass
    assert robot.opened == [] and robot.kernel.opened == []


def test_an_spi_device_that_cannot_be_opened_gives_the_chip_back(robot):
    def no_spi(bus, cs):
        raise SpiError("no such device")

    with (
        pytest.raises(SpiError, match="no such device"),
        open_motorplate(robot.args["clock"], **{**options(robot), "open_spi": no_spi}),
    ):
        pass
    assert robot.kernel.lines[robot.path][FRAME].request is None
