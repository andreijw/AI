"""A weight as the float32 value an exported file holds."""

from __future__ import annotations

import numpy as np


def finite_float32(value: float) -> np.float32:
    """``value`` rounded to float32; a value that is not finite there raises ``ValueError``."""
    with np.errstate(over="ignore"):
        number = np.float32(value)
    if not np.isfinite(number):
        raise ValueError(f"cannot export {value}: it is not a finite float32")
    return number
