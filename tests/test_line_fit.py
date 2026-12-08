"""rl_hardware.line_fit: the least-squares line with t intervals the calibration tools share."""

import math

import numpy as np
import pytest

from rl_hardware.line_fit import Interval, fit_line, sd_interval, varies
from rl_navigation.stats import chi2_quantile, t_quantile


def test_a_noiseless_line_is_recovered_exactly_with_zero_width_intervals():
    fit = fit_line([(x, 2.0 * x - 1.0) for x in (0.2, 0.4, 0.6, 0.8, 1.0)])
    assert fit.slope.value == pytest.approx(2.0)
    assert fit.intercept.value == pytest.approx(-1.0)
    assert fit.slope.low == pytest.approx(2.0) and fit.slope.high == pytest.approx(2.0)
    assert fit.residual_sd == pytest.approx(0.0, abs=1e-12)
    assert (fit.n, fit.dof) == (5, 3)


def test_the_intervals_are_the_textbook_t_intervals():
    points = [(1.0, 1.1), (2.0, 1.9), (3.0, 3.2), (4.0, 3.9), (5.0, 5.1), (6.0, 5.8)]
    fit = fit_line(points)
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    slope, intercept = np.polyfit(x, y, 1)
    sd = math.sqrt(float(np.sum((y - intercept - slope * x) ** 2)) / 4)
    sxx = float(np.sum((x - x.mean()) ** 2))
    t = t_quantile(0.975, 4)
    assert fit.slope.value == pytest.approx(slope)
    assert fit.slope.high - fit.slope.value == pytest.approx(t * sd / math.sqrt(sxx))
    assert fit.intercept.high - fit.intercept.value == pytest.approx(
        t * sd * math.sqrt(1 / 6 + x.mean() ** 2 / sxx)
    )
    at = fit.at(1.0)
    assert at.value == pytest.approx(intercept + slope)
    assert at.high - at.value == pytest.approx(
        t * sd * math.sqrt(1 / 6 + (1 - x.mean()) ** 2 / sxx)
    )


def test_the_root_is_where_the_line_crosses_zero_with_a_delta_method_interval():
    points = [(0.3, 0.21), (0.5, 0.39), (0.7, 0.62), (0.9, 0.79), (1.0, 0.91)]
    fit = fit_line(points)
    root = fit.root()
    a, c = fit.slope.value, fit.intercept.value
    assert root.value == pytest.approx(-c / a)
    x_mean = sum(p[0] for p in points) / 5
    sxx = sum((p[0] - x_mean) ** 2 for p in points)
    half = (
        t_quantile(0.975, 3)
        * fit.residual_sd
        / abs(a)
        * math.sqrt(1 / 5 + (root.value - x_mean) ** 2 / sxx)
    )
    assert root.high - root.value == pytest.approx(half)


def test_with_too_few_points_the_values_come_without_intervals():
    fit = fit_line([(0.2, 0.1), (0.5, 0.4), (0.9, 0.8)])  # one degree of freedom
    assert fit.slope.low is None and fit.at(1.0).low is None and fit.root().low is None


def test_one_distinct_x_cannot_give_a_line():
    with pytest.raises(ValueError, match="two or more"):
        fit_line([(0.5, 1.0), (0.5, 1.1)])


def test_a_flat_line_has_no_root():
    with pytest.raises(ValueError, match="no root"):
        fit_line([(0.2, 1.0), (0.4, 1.0), (0.6, 1.0)]).root()


def test_sd_interval_is_chi_square_from_ten_degrees_of_freedom():
    assert sd_interval(0.5, 9, 10) == Interval(0.5, None, None, 10)
    interval = sd_interval(0.5, 10, 12)
    assert interval.low == pytest.approx(math.sqrt(0.25 * 10 / chi2_quantile(0.975, 10)))
    assert interval.high == pytest.approx(math.sqrt(0.25 * 10 / chi2_quantile(0.025, 10)))


def test_varies_when_two_bounded_intervals_do_not_overlap():
    a, b, c = Interval(1, 0.9, 1.1, 5), Interval(1.05, 1.0, 1.2, 5), Interval(2, 1.9, 2.1, 5)
    assert varies([a, b]) is False
    assert varies([a, b, c]) is True
    assert varies([a, Interval(3, None, None, 2), None]) is None
