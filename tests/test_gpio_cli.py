"""rl_hardware.gpio_cli: the read-only `list` of the header's pins and what holds them."""

import pytest

from rl_hardware import gpio_cli
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from tests import gpiod_stub
from tests.gpiod_stub import Kernel, tegra234_line_names

COMPATIBLE = b"nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"


@pytest.fixture
def robot(monkeypatch, tmp_path):
    """A /dev with the Orin Nano's two chips, a board file that says Orin Nano, and a kernel."""
    (tmp_path / "gpiochip0").touch()
    (tmp_path / "gpiochip1").touch()
    compatible = tmp_path / "compatible"
    compatible.write_bytes(COMPATIBLE)
    kernel = Kernel(
        {
            str(tmp_path / "gpiochip0"): (CHIP_LABEL, tegra234_line_names()),
            str(tmp_path / "gpiochip1"): ("tegra234-gpio-aon", [f"PAA.{i:02d}" for i in range(8)]),
        }
    )
    gpiod_stub.install(kernel, monkeypatch)
    kernel.path = str(tmp_path / "gpiochip0")
    kernel.args = {"dev_dir": str(tmp_path), "compatible_path": compatible}
    return kernel


def run(robot, capsys, argv=("list",)):
    code = gpio_cli.main(list(argv), **robot.args)
    out = capsys.readouterr()
    return code, out.out, out.err


def row(text, header_pin):
    return next(line for line in text.splitlines() if line.split()[:1] == [str(header_pin)])


def test_list_prints_every_pin_of_the_header_once_in_order(robot, capsys):
    code, out, err = run(robot, capsys)
    assert code == 0 and err == ""
    pins = [int(line.split()[0]) for line in out.splitlines() if line.split()[:1][0].isdigit()]
    assert pins == list(range(1, 41))


def test_a_gpio_pin_shows_its_line_names_pwm_channel_and_that_it_is_free(robot, capsys):
    _, out, _ = run(robot, capsys)
    text = row(out, 15)
    for part in ("85", "PN.01", "GPIO12", "3280000.pwm", "free"):
        assert part in text
    assert "pwm" not in row(out, 29).replace("free", "")


def test_a_pin_that_is_not_a_gpio_says_what_it_is(robot, capsys):
    _, out, _ = run(robot, capsys)
    assert "I2C" in row(out, 3) and "ground" in row(out, 6) and "5 V" in row(out, 2)


def test_a_held_line_shows_who_holds_it(robot, capsys):
    robot.hold_in_kernel(robot.path, ORIN_NANO_HEADER.by_header(12).offset)
    holder = robot.module().Chip(robot.path)
    request = holder.request_lines({85: None}, consumer="my-robot")
    try:
        _, out, _ = run(robot, capsys)
    finally:
        request.release()
    assert "used by kernel" in row(out, 12)
    assert "used by my-robot" in row(out, 15)


def test_a_line_whose_name_is_not_the_one_in_the_table_is_flagged(robot, capsys):
    robot.lines[robot.path][144].name = "PXX.99"
    _, out, _ = run(robot, capsys)
    assert "MISMATCH" in row(out, 7) and "PXX.99" in row(out, 7)
    assert "MISMATCH" not in row(out, 15)


def test_list_requests_no_line_at_all(robot, capsys):
    """The listing only reads: no line is ever requested, as an input or an output."""
    run(robot, capsys)
    assert [e for e in robot.events if e[0] != "release"] == []


def test_on_another_board_it_refuses_before_opening_the_chip(robot, capsys):
    robot.args["compatible_path"].write_bytes(b"raspberrypi,4-model-b\0")
    code, out, err = run(robot, capsys)
    assert code == 2 and out == "" and "not a Jetson Orin" in err


def test_without_gpiod_it_says_which_extra_to_install(robot, capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "gpiod", None)
    code, _, err = run(robot, capsys)
    assert code == 2 and "rl-hardware[gpio]" in err


def test_a_chip_nobody_may_open_says_to_join_the_gpio_group(robot, capsys):
    robot.denied.add(robot.path)
    code, _, err = run(robot, capsys)
    assert code == 2 and "gpio group" in err


def test_a_command_it_does_not_have_is_a_usage_error(robot, capsys):
    with pytest.raises(SystemExit) as raised:
        gpio_cli.main(["blink", "--pin", "29"], **robot.args)
    assert raised.value.code == 2
