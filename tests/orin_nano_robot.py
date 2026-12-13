"""An Orin Nano with a MOTORplate on its header, for tests: the fake kernel of tests/gpiod_stub.py and
the plate simulated at its pins, on one virtual clock."""

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from tests import gpiod_stub
from tests.gpiod_stub import Kernel, tegra234_line_names

COMPATIBLE = b"nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"
FRAME = ORIN_NANO_HEADER.by_header(22).offset


def make_robot(monkeypatch, tmp_path):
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
