"""rl_hardware.pin_map: a header's pins by number, board name and kernel name, as data."""

import pytest

from rl_hardware.pin_map import Pin, PinError, PinMap


def pin(header, offset, kernel, board, pwm_chip=None, pwm_channel=None):
    return Pin(header, "chip-a", offset, kernel, board, pwm_chip, pwm_channel)


@pytest.fixture
def pins():
    return PinMap(
        [pin(7, 144, "PAC.06", "GPIO09"), pin(15, 85, "PN.01", "GPIO12", "3280000.pwm", 0)],
        non_gpio={3: "I2C data", 1: "3.3 V power"},
    )


def test_a_pin_is_found_by_its_header_number_board_name_and_kernel_name(pins):
    by_header, by_board, by_kernel = (
        pins.by_header(15),
        pins.by_board_name("GPIO12"),
        pins.by_kernel_name("PN.01"),
    )
    assert by_header == by_board == by_kernel
    assert (by_header.offset, by_header.pwm_chip, by_header.pwm_channel) == (85, "3280000.pwm", 0)


def test_the_three_numberings_are_not_mixed_up(pins):
    """Header pin 7 is line 144, and 144 is not a header pin: each lookup reads its own column."""
    assert pins.by_header(7).offset == 144
    with pytest.raises(PinError):
        pins.by_header(144)
    with pytest.raises(PinError):
        pins.by_board_name("PAC.06")
    with pytest.raises(PinError):
        pins.by_kernel_name("GPIO09")


def test_names_are_matched_exactly_not_by_case(pins):
    with pytest.raises(PinError, match="gpio12"):
        pins.by_board_name("gpio12")
    with pytest.raises(PinError, match="gpio09"):
        pins.by_kernel_name("gpio09")


def test_a_pin_that_is_not_a_gpio_says_what_it_is(pins):
    with pytest.raises(PinError, match="I2C data"):
        pins.by_header(3)


def test_a_header_pin_the_map_does_not_know_is_refused(pins):
    with pytest.raises(PinError, match="41"):
        pins.by_header(41)


def test_the_pins_are_listed_in_header_order():
    unordered = PinMap([pin(15, 85, "PN.01", "GPIO12"), pin(7, 144, "PAC.06", "GPIO09")])
    assert [p.header_pin for p in unordered.pins] == [7, 15]


@pytest.mark.parametrize(
    "duplicate",
    [
        pin(7, 1, "X.01", "GPIOX"),  # the header pin
        pin(8, 144, "X.02", "GPIOY"),  # the line offset
        pin(9, 2, "PAC.06", "GPIOZ"),  # the kernel name
        pin(10, 3, "X.04", "GPIO09"),  # the board name
    ],
    ids=["header pin", "offset", "kernel name", "board name"],
)
def test_two_pins_never_share_a_number_or_a_name(duplicate):
    with pytest.raises(ValueError, match="twice"):
        PinMap([pin(7, 144, "PAC.06", "GPIO09"), duplicate])


def test_a_header_pin_is_not_both_a_gpio_and_not_a_gpio():
    with pytest.raises(ValueError, match="both"):
        PinMap([pin(7, 144, "PAC.06", "GPIO09")], non_gpio={7: "power"})


def test_a_pin_names_a_pwm_channel_with_its_chip_or_neither():
    with pytest.raises(ValueError, match="pwm"):
        pin(15, 85, "PN.01", "GPIO12", "3280000.pwm", None)
    with pytest.raises(ValueError, match="pwm"):
        pin(15, 85, "PN.01", "GPIO12", None, 0)


def test_the_pwm_pins_are_those_with_a_pwm_chip(pins):
    assert [p.header_pin for p in pins.pins if p.pwm_chip] == [15]
