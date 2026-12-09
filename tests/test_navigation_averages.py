"""The desk tools' shared figures (rl_navigation.estimation.averages): the mean and median that give
NaN, without a warning, when there is nothing to average, and the exact one-sided sign test."""

import math
import warnings

import numpy as np
import pytest

from rl_navigation.estimation.averages import mean_or_nan, median_or_nan, sign_test_p


@pytest.mark.parametrize(
    "values, mean, median",
    [
        ([1.0, 2.0, 6.0], 3.0, 2.0),
        (np.array([4.0, 1.0, 2.0, 3.0]), 2.5, 2.5),
        (np.array([[True, False], [True, True]]), 0.75, 1.0),
    ],
)
def test_the_mean_and_median_of_every_element(values, mean, median):
    assert mean_or_nan(values) == mean
    assert median_or_nan(values) == median
    assert type(mean_or_nan(values)) is float and type(median_or_nan(values)) is float


@pytest.mark.parametrize(
    "values", [[], np.zeros(0), np.zeros((0, 3), dtype=bool), np.zeros((4, 0), dtype=bool)]
)
def test_nothing_to_average_is_nan_without_a_warning(values):
    """A ``(4, 0)`` grid has rows but no element: it counts as empty too."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(mean_or_nan(values))
        assert math.isnan(median_or_nan(values))


@pytest.mark.parametrize(
    "b, c, p",
    [
        (5, 0, 1 / 32),  # P(X >= 5) for X ~ Binomial(5, 1/2)
        (4, 0, 1 / 16),
        (7, 1, 9 / 256),  # (C(8, 7) + C(8, 8)) / 2^8
        (6, 1, 8 / 128),  # (C(7, 6) + C(7, 7)) / 2^7
        (20, 1, 22 / 2**21),  # one-sided; the two-sided value is twice this
        (0, 0, 1.0),
        (0, 3, 1.0),
    ],
)
def test_the_sign_test_is_the_exact_one_sided_binomial_tail(b, c, p):
    assert sign_test_p(b, c) == pytest.approx(p, rel=1e-12)


def test_the_sign_test_thresholds_the_gates_quote():
    """At 5 %, c = 0 needs b >= 5 and c = 1 needs b >= 7."""
    assert sign_test_p(5, 0) <= 0.05 < sign_test_p(4, 0)
    assert sign_test_p(7, 1) <= 0.05 < sign_test_p(6, 1)


@pytest.mark.parametrize("b, c", [(-1, 0), (0, -2)])
def test_the_sign_test_refuses_a_negative_count(b, c):
    with pytest.raises(ValueError, match="count"):
        sign_test_p(b, c)


def test_sliding_means_average_every_window_and_the_comparison_reexports_them():
    from rl_navigation.estimation.averages import sliding_means
    from rl_navigation.planning_comparison import sliding_means as reexported

    np.testing.assert_allclose(sliding_means([1.0, 2.0, 3.0, 4.0, 8.0], 3), [2.0, 3.0, 5.0])
    np.testing.assert_allclose(sliding_means([1.0, 2.0], 3), [1.5])
    assert reexported is sliding_means


@pytest.mark.parametrize(
    "b, c, p",
    [(0, 0, 1.0), (3, 0, 0.25), (0, 3, 0.25), (5, 1, 0.21875), (1, 5, 0.21875), (10, 10, 1.0)],
)
def test_mcnemar_is_the_exact_two_sided_sign_test(b, c, p):
    from rl_navigation.estimation.averages import mcnemar_p

    assert mcnemar_p(b, c) == pytest.approx(p)
    assert mcnemar_p(b, c) == pytest.approx(min(1.0, 2.0 * sign_test_p(max(b, c), min(b, c))))
