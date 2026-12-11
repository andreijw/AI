"""Checks of setting values that the hardware modules share.

A bool is not a number here, though Python counts ``True`` as 1: a setting given ``True`` is a
mistake, not a one. The ``check_*`` functions raise a ``ValueError`` that names the settings' owner
and the setting, as ``DriveParams max_accel must be a positive finite number, got nan.``

Standard library only.
"""

import math
from typing import TypeGuard


def is_number(value: object) -> TypeGuard[int | float]:
    """Whether ``value`` is an int or a float, and not a bool."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def is_whole(value: object) -> TypeGuard[int]:
    """Whether ``value`` is an int, and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def check_positive(owner: str, name: str, value: object) -> None:
    """Refuse a ``value`` that is not a positive finite number.

    Raises:
        ValueError: ``value`` is not a number, is a bool, NaN, infinite, zero or negative.
    """
    if not (is_number(value) and math.isfinite(value) and value > 0):
        raise ValueError(f"{owner} {name} must be a positive finite number, got {value!r}.")


def check_non_negative(owner: str, name: str, value: object) -> None:
    """Refuse a ``value`` that is not a finite number of at least zero.

    Raises:
        ValueError: ``value`` is not a number, is a bool, NaN, infinite or negative.
    """
    if not (is_number(value) and math.isfinite(value) and value >= 0):
        raise ValueError(f"{owner} {name} must be a finite number of at least 0, got {value!r}.")


def check_positive_int(owner: str, name: str, value: object) -> None:
    """Refuse a ``value`` that is not a positive whole number.

    Raises:
        ValueError: ``value`` is not an int, is a bool, zero or negative.
    """
    if not (is_whole(value) and value > 0):
        raise ValueError(f"{owner} {name} must be a positive whole number, got {value!r}.")
