"""rl_hardware.motorplate_cli: `probe` and `stop` on a simulated Orin Nano with a simulated MOTORplate."""

import pytest

from rl_hardware import motorplate_cli
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from rl_hardware.spi import SpiError
from tests import gpiod_stub
from tests.gpiod_stub import Kernel, tegra234_line_names

COMPATIBLE = b"nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"
FRAME = ORIN_NANO_HEADER.by_header(22).offset
MOTOR_COMMANDS = {0x30, 0x31, 0x33, 0x3A, 0x3B, 0x3C, 0x3D}


@pytest.fixture
def robot(monkeypatch, tmp_path):
    """An Orin Nano whose header has a MOTORplate at address 0 on SPI 0, chip select 1."""
    (tmp_path / "gpiochip0").touch()
    compatible = tmp_path / "compatible"
    compatible.write_bytes(COMPATIBLE)
    clock = VirtualClock()
    kernel = Kernel({str(tmp_path / "gpiochip0"): (CHIP_LABEL, tegra234_line_names())})
    gpiod_stub.install(kernel, monkeypatch)
    spi = FakeSpiDevice(clock)
    device = MotorPlateDevice(spi, clock)
    kernel.on_set = lambda offset, value: (
        device.frame_changed(value, clock.now_ns()) if offset == FRAME else None
    )
    opened = []

    def open_spi(bus, cs):
        opened.append((bus, cs))
        return spi

    robot = type("Robot", (), {})()
    robot.kernel, robot.path, robot.spi, robot.device, robot.opened = (
        kernel,
        str(tmp_path / "gpiochip0"),
        spi,
        device,
        opened,
    )
    robot.args = {
        "dev_dir": str(tmp_path),
        "compatible_path": compatible,
        "clock": clock,
        "open_spi": open_spi,
    }
    return robot


def run(robot, capsys, *argv):
    code = motorplate_cli.main(list(argv), **robot.args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_probe_reports_the_boards_address_id_and_revisions(robot, capsys):
    code, out, _ = run(robot, capsys, "probe")
    assert code == 0
    assert "address 0" in out
    assert robot.device.ident in out
    assert "hardware 1.0" in out and "firmware 1.3" in out
    assert "/dev/spidev0.1" in out and "pin 22" in out


def test_probe_opens_spi_0_chip_select_1_by_default_and_another_when_asked(robot, capsys):
    run(robot, capsys, "probe")
    run(robot, capsys, "probe", "--bus", "1", "--cs", "0")
    assert robot.opened == [(0, 1), (1, 0)]


def test_probe_starts_no_motor(robot, capsys):
    run(robot, capsys, "probe")
    assert {f.command for f in robot.device.frames} & MOTOR_COMMANDS == set()


def test_probe_gives_back_the_frame_line_and_the_spi_device(robot, capsys):
    run(robot, capsys, "probe")
    assert robot.kernel.lines[robot.path][FRAME].request is None
    assert robot.spi.closed


def test_stop_resets_the_board_and_stops_all_four_motors(robot, capsys):
    robot.device.run(motor=2, clockwise=True, speed=639, increment=65)
    code, out, _ = run(robot, capsys, "stop")
    assert code == 0
    assert robot.device.duty(2) == 0.0
    assert sorted(f.p1 for f in robot.device.frames if f.command == 0x32) == [0, 1, 2, 3]
    assert "stopped" in out


def test_a_board_that_does_not_answer_is_reported_with_what_to_check(robot, capsys):
    code, _, err = run(robot, capsys, "probe", "--address", "3")
    assert code == 2
    assert "No MOTORplate answers at address 3" in err


def test_a_frame_line_another_process_holds_says_to_stop_that_process_first(robot, capsys):
    robot.kernel.hold_in_kernel(robot.path, FRAME)
    code, _, err = run(robot, capsys, "stop")
    assert code == 2
    assert "pin 22" in err and "another process" in err
    assert robot.spi.transfers == []


def test_on_another_board_it_refuses_before_opening_anything(robot, capsys, tmp_path):
    other = tmp_path / "other"
    other.write_bytes(b"raspberrypi,5-model-b\0brcm,bcm2712\0")
    robot.args["compatible_path"] = other
    code, _, err = run(robot, capsys, "probe")
    assert code == 2
    assert robot.opened == []


def test_an_spi_device_that_cannot_be_opened_is_reported(robot, capsys):
    def no_spi(bus, cs):
        raise SpiError("/dev/spidev0.1 does not exist: enable SPI0 with jetson-io")

    robot.args["open_spi"] = no_spi
    code, _, err = run(robot, capsys, "probe")
    assert code == 2
    assert "jetson-io" in err
    assert robot.kernel.lines[robot.path][FRAME].request is None


@pytest.mark.parametrize(
    "argv",
    [
        ["probe", "--address", "8"],
        ["spin"],
        [],
        ["probe", "--cs", "x"],
        ["probe", "--cs", "2"],
        ["stop", "--bus", "2"],
    ],
)
def test_a_bad_command_line_is_a_usage_error(robot, capsys, argv):
    with pytest.raises(SystemExit) as raised:
        motorplate_cli.main(argv, **robot.args)
    assert raised.value.code == 2
