"""Figures the evaluation desk tools share: a mean and a median that are NaN, without a warning,
when there is no element, and the exact one-sided sign test of a paired comparison.

The evaluation desk tools (``estimation.evaluation``, ``mapping.evaluation``, ``slam.evaluation``,
``slam.feature_evaluation`` and ``slam.scan_evaluation``) report a figure over no sample as NaN.
A leaf: NumPy and ``math`` only. ``planning_comparison.metrics.mcnemar`` computes the same binomial
tail (two-sided) inline, because its import footprint is pinned without ``estimation``: a known
duplicate.
"""

import math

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
