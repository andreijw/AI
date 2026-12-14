"""Values as the float32 numbers an exported file holds."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def finite_float32(value: float) -> np.float32:
    """``value`` rounded to float32; a value that is not finite there raises ``ValueError``."""
    with np.errstate(over="ignore"):
        number = np.float32(value)
    if not np.isfinite(number):
        raise ValueError(f"cannot export {value}: it is not a finite float32")
    return number


def split_float32(
    values: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """
    ``values`` as two float32 arrays: each value rounded, and what the rounding lost.

    ``(x - high) - low`` in float32 keeps ``x - value`` accurate to float32's relative precision, even
    where the two are so close that ``x - high`` alone is mostly rounding error.
    """
    high = np.array([finite_float32(v) for v in values], dtype=np.float32)
    low = np.array([finite_float32(v) for v in values - high.astype(np.float64)], dtype=np.float32)
    return high, low
