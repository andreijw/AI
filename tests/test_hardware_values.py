"""rl_hardware.values: the setting checks the hardware modules share."""

import math

import pytest

from rl_hardware.values import (
    check_non_negative,
    check_positive,
    check_positive_int,
    is_number,
    is_whole,
)


@pytest.mark.parametrize(
    "value, number, whole",
    [(1, True, True), (0, True, True), (1.5, True, False), (math.nan, True, False),
     (True, False, False), (False, False, False), ("1", False, False), (None, False, False)],
)  # fmt: skip
def test_a_bool_is_neither_a_number_nor_a_whole_number(value, number, whole):
    assert is_number(value) is number, f"is_number({value!r}) should be {number}"
    assert is_whole(value) is whole, f"is_whole({value!r}) should be {whole}"


@pytest.mark.parametrize("value", [0, -1, 0.0, math.nan, math.inf, -math.inf, True, "2", None])
def test_check_positive_refuses_what_is_not_a_positive_finite_number(value):
    with pytest.raises(ValueError, match=r"^Owner speed must be a positive finite number, got "):
        check_positive("Owner", "speed", value)


@pytest.mark.parametrize("value", [1, 0.25, 1e9])
def test_check_positive_accepts_a_positive_finite_number(value):
    check_positive("Owner", "speed", value)


@pytest.mark.parametrize("value", [0, -3, 1.0, True, math.inf, "4"])
def test_check_positive_int_refuses_what_is_not_a_positive_whole_number(value):
    with pytest.raises(ValueError, match=r"^Owner period_ns must be a positive whole number, got "):
        check_positive_int("Owner", "period_ns", value)


def test_check_positive_int_accepts_a_positive_whole_number():
    check_positive_int("Owner", "period_ns", 1)


@pytest.mark.parametrize("value", [-1, -1e-9, math.nan, math.inf, True, "0", None])
def test_check_non_negative_refuses_what_is_not_a_finite_number_of_at_least_zero(value):
    with pytest.raises(ValueError, match=r"^Owner rms must be a finite number of at least 0, got "):
        check_non_negative("Owner", "rms", value)


@pytest.mark.parametrize("value", [0, 0.0, 0.25, 3])
def test_check_non_negative_accepts_zero_and_more(value):
    check_non_negative("Owner", "rms", value)
