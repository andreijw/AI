"""rl_hardware.cli_args: the argparse types the hardware tools share."""

import argparse
import math

import pytest

from rl_hardware.cli_args import POSITIVE, bounded


@pytest.mark.parametrize("text", ["0", "-1", "nan", "inf", "x"])
def test_positive_refuses_what_is_not_a_positive_finite_number(text):
    with pytest.raises((argparse.ArgumentTypeError, ValueError)):
        POSITIVE(text)


def test_positive_takes_a_positive_number():
    assert POSITIVE("2.5") == 2.5


def test_bounded_is_open_unless_told_to_include_its_ends():
    strict = bounded(-1.0, 1.0, "in (-1, 1)")
    closed = bounded(-1.0, 1.0, "in [-1, 1]", inclusive=True)
    with pytest.raises(argparse.ArgumentTypeError, match=r"in \(-1, 1\), got '1'"):
        strict("1")
    assert closed("1") == 1.0
    assert closed("-1") == -1.0
    with pytest.raises(argparse.ArgumentTypeError):
        closed("1.0001")
    with pytest.raises(argparse.ArgumentTypeError):
        closed("nan")
    assert math.isclose(strict("0.5"), 0.5)
