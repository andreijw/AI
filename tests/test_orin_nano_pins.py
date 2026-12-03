"""rl_hardware.orin_nano_pins: the Jetson Orin Nano's 40-pin header as data, and the board guard."""

import pytest

from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER, check_board
from rl_hardware.pin_map import PinError
from tests.gpiod_stub import PORT_SIZES


def offset_of(kernel_name: str) -> int:
    port, index = kernel_name.removeprefix("P").split(".")
    before = 0
    for name, size in PORT_SIZES.items():
        if name == port:
            return before + int(index)
        before += size
    raise AssertionError(f"unknown port in {kernel_name}")


def test_the_port_sizes_add_up_to_the_chips_164_lines():
    assert sum(PORT_SIZES.values()) == 164


def test_every_pins_offset_follows_from_its_kernel_name():
    for pin in ORIN_NANO_HEADER.pins:
        assert pin.offset == offset_of(pin.kernel_name), pin


def test_the_header_has_22_gpios_and_18_pins_that_are_not():
    gpio = {pin.header_pin for pin in ORIN_NANO_HEADER.pins}
    assert len(gpio) == 22
    assert set(range(1, 41)) - gpio == set(ORIN_NANO_HEADER.non_gpio)
    assert len(ORIN_NANO_HEADER.non_gpio) == 18


@pytest.mark.parametrize(
    ("header", "offset", "kernel", "board"),
    [
        (7, 144, "PAC.06", "GPIO09"),
        (12, 50, "PH.07", "I2S0_SCLK"),
        (15, 85, "PN.01", "GPIO12"),
        (29, 105, "PQ.05", "GPIO01"),
        (31, 106, "PQ.06", "GPIO11"),
        (32, 41, "PG.06", "GPIO07"),
        (33, 43, "PH.00", "GPIO13"),
        (40, 51, "PI.00", "I2S0_SDOUT"),
    ],
)
def test_the_pins_probed_on_the_robot_are_where_the_probe_found_them(header, offset, kernel, board):
    pin = ORIN_NANO_HEADER.by_header(header)
    assert (pin.chip_label, pin.offset, pin.kernel_name, pin.board_name) == (
        CHIP_LABEL,
        offset,
        kernel,
        board,
    )
    assert ORIN_NANO_HEADER.by_board_name(board) is pin
    assert ORIN_NANO_HEADER.by_kernel_name(kernel) is pin


def test_exactly_pins_15_32_and_33_have_a_pwm_channel():
    pwm = {p.header_pin: (p.pwm_chip, p.pwm_channel) for p in ORIN_NANO_HEADER.pins if p.pwm_chip}
    assert pwm == {
        15: ("3280000.pwm", 0),
        32: ("32e0000.pwm", 0),
        33: ("32c0000.pwm", 0),
    }


@pytest.mark.parametrize(
    ("header", "what"),
    [(1, "3.3 V"), (2, "5 V"), (3, "I2C"), (8, "UART"), (6, "ground"), (28, "I2C")],
)
def test_the_pins_that_are_not_gpios_say_why(header, what):
    with pytest.raises(PinError, match=what):
        ORIN_NANO_HEADER.by_header(header)


def write_compatible(tmp_path, *strings):
    path = tmp_path / "compatible"
    path.write_bytes(b"".join(s.encode() + b"\0" for s in strings))
    return path


def test_the_board_guard_accepts_the_probed_orin_nano(tmp_path):
    path = write_compatible(
        tmp_path, "nvidia,p3768-0000+p3767-0005-super", "nvidia,p3767-0005", "nvidia,tegra234"
    )
    assert check_board(path) == "nvidia,p3768-0000+p3767-0005-super"


@pytest.mark.parametrize(
    "compatible", ["nvidia,p3768-0000+p3767-0003", "nvidia,p3509-0000+p3767-0001"]
)
def test_the_board_guard_accepts_the_other_modules_this_table_serves(tmp_path, compatible):
    assert check_board(write_compatible(tmp_path, compatible, "nvidia,tegra234")) == compatible


@pytest.mark.parametrize(
    "compatible",
    [
        "raspberrypi,4-model-b",  # another board
        "nvidia,p3737-0000+p3701-0000",  # a Jetson AGX Orin: another header
        "nvidia,p3768-0000+p3767-0009",  # an unlisted module
        "xnvidia,p3768-0000+p3767-0005",  # a prefix is not a match
        "nvidia,p3768-0000+p3767-0005-evil",
    ],
)
def test_the_board_guard_refuses_any_other_board(tmp_path, compatible):
    with pytest.raises(PinError, match="not a Jetson Orin"):
        check_board(write_compatible(tmp_path, compatible, "nvidia,tegra234"))


def test_the_board_guard_refuses_when_the_board_cannot_be_read(tmp_path):
    with pytest.raises(PinError, match="Cannot read"):
        check_board(tmp_path / "missing")
