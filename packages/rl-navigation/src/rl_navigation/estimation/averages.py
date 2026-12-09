"""Figures the evaluation desk tools share: a mean and a median that are NaN, without a warning,
when there is no element, the exact one-sided sign test of a paired comparison and the exact
two-sided McNemar test built on it, and the sliding means of a run's step times.

The evaluation desk tools (``estimation.evaluation``, ``mapping.evaluation``, ``slam.evaluation``,
``slam.feature_evaluation`` and ``slam.scan_evaluation``) report a figure over no sample as NaN.
A leaf: NumPy and ``math`` only. The planning and exploration comparisons take
:func:`mcnemar_p` and :func:`sliding_means` from here.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike


def mean_or_nan(values: ArrayLike) -> float:
    """The mean of every element of ``values``; NaN when it has none."""
    array = np.asarray(values)
    return float(array.mean()) if array.size else float("nan")


def median_or_nan(values: ArrayLike) -> float:
    """The median of every element of ``values``; NaN when it has none."""
    array = np.asarray(values)
    return float(np.median(array)) if array.size else float("nan")


def sign_test_p(b: int, c: int) -> float:
    """The exact one-sided sign test that the first kind of discordant pair is the more common.

    ``P(X >= b)`` for ``X ~ Binomial(b + c, 1/2)``: of ``b + c`` pairs where exactly one side
    failed, ``b`` are failures of the baseline only and ``c`` of the candidate only. 1.0 with no
    discordant pair.

    Raises:
        ValueError: A negative count.
    """
    if b < 0 or c < 0:
        raise ValueError(f"sign_test_p needs counts of at least 0, got b={b}, c={c}.")
    n = b + c
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2**n


def mcnemar_p(b: int, c: int) -> float:
    """The exact two-sided McNemar test of ``b`` pairs where only the first side succeeded against
    ``c`` where only the second did: twice the smaller sign-test tail, at most 1.

    Raises:
        ValueError: A negative count.
    """
    return min(1.0, 2.0 * sign_test_p(max(b, c), min(b, c)))


def sliding_means(step_ms: Sequence[float], period: int) -> list[float]:
    """The mean of every window of ``period`` consecutive steps (one, of all, if shorter)."""
    if len(step_ms) <= period:
        return [float(np.mean(step_ms))]
    window = np.convolve(step_ms, np.ones(period) / period, mode="valid")
    return [float(v) for v in window]
