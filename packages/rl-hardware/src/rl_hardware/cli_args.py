"""The argparse types the hardware tools share: a number within bounds.

Standard library only.
"""

import argparse
import math
from collections.abc import Callable

#: The exit status after Ctrl-C, the shell's (128 + SIGINT).
INTERRUPTED = 130


def bounded(
    low: float, high: float, what: str, *, inclusive: bool = False
) -> Callable[[str], float]:
    """An argparse type: a number between ``low`` and ``high``, the ends excluded unless ``inclusive``
    (NaN is never within). ``what`` completes the error: "must be <what>"."""

    def parse(text: str) -> float:
        value = float(text)
        within = low <= value <= high if inclusive else low < value < high
        if not within:
            raise argparse.ArgumentTypeError(f"must be {what}, got {text!r}")
        return value

    return parse


POSITIVE = bounded(0, math.inf, "a positive finite number")
