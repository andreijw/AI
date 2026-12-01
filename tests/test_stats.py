"""rl_navigation.stats: the statistics the navigation packages share (chi-square and t quantiles, the
Wilson interval), with their tabulated values and their ranges of validity."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rl_navigation.stats import Z95, chi2_quantile, t_quantile, wilson_interval
from tests.helpers import package_of, resolved_imports

REPO_ROOT = Path(__file__).resolve().parent.parent
NAVIGATION_SRC = REPO_ROOT / "packages" / "rl-navigation" / "src" / "rl_navigation"

# --- chi-square (Wilson and Hilferty) ------------------------------------------------------------


@pytest.mark.parametrize(
    ("dof", "exact"),
    [(1, 10.828), (2, 13.816), (3, 16.266), (5, 20.515), (12, 32.909), (40, 73.402)],
)
def test_chi2_quantile_is_within_3_5_percent_of_the_table(dof, exact):
    """Wilson-Hilferty against the exact 0.999 quantiles (worst at 1 degree of freedom, +3.0 %)."""
    assert chi2_quantile(0.999, dof) == pytest.approx(exact, rel=0.035)


# Tabulated chi-square quantiles, and how close Wilson-Hilferty comes: upper quantiles hold from one
# degree of freedom, lower ones only from about ten (at 1 dof the 0.025 quantile comes out negative).
@pytest.mark.parametrize(
    ("q", "dof", "exact", "rel"),
    [
        (0.975, 1, 5.02389, 0.02),
        (0.975, 2, 7.37776, 0.01),
        (0.975, 5, 12.8325, 0.002),
        (0.975, 10, 20.4832, 0.001),
        (0.975, 30, 46.9792, 0.001),
        (0.025, 2, 0.0506356, 0.5),
        (0.025, 5, 0.831212, 0.05),
        (0.025, 10, 3.24697, 0.01),
        (0.025, 30, 16.7908, 0.002),
    ],
)
def test_chi2_quantile_against_the_table_within_its_stated_range(q, dof, exact, rel):
    assert chi2_quantile(q, dof) == pytest.approx(exact, rel=rel)


def test_chi2_quantiles_lower_tail_fails_at_one_degree_of_freedom_as_documented():
    # The exact 0.025 quantile at 1 dof is 0.000982; Wilson-Hilferty gives -0.0031.
    assert chi2_quantile(0.025, 1) < 0.0


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5])
def test_chi2_quantile_refuses_a_probability_outside_0_1(q):
    with pytest.raises(ValueError, match="quantile"):
        chi2_quantile(q, 3)


def test_chi2_quantile_refuses_no_degrees_of_freedom():
    with pytest.raises(ValueError, match="degree"):
        chi2_quantile(0.5, 0)


# --- Student's t (Cornish-Fisher) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "dof", "exact", "rel"),
    [
        (0.975, 3, 3.18245, 0.008),  # -0.74 %
        (0.995, 3, 5.84091, 0.035),  # -3.3 %: the tail at few degrees of freedom, as documented
        (0.975, 5, 2.57058, 0.002),
        (0.975, 10, 2.22814, 1e-4),
        (0.975, 30, 2.04227, 1e-4),
        (0.975, 100, 1.98397, 1e-4),
        (0.995, 10, 3.16927, 0.002),
        (0.95, 20, 1.72472, 1e-4),
    ],
)
def test_t_quantile_against_the_table(q, dof, exact, rel):
    assert t_quantile(q, dof) == pytest.approx(exact, rel=rel)


@pytest.mark.parametrize(
    ("q", "dof", "value"),
    [
        (0.975, 3, 3.158993117851668),
        (0.975, 5, 2.567764972665412),
        (0.995, 3, 5.6461074660358985),
        (0.995, 10, 3.1679759799155214),
    ],
)
def test_t_quantile_is_the_three_term_cornish_fisher_expansion(q, dof, value):
    # Golden values of the formula itself, so a changed coefficient fails even where the table's
    # tolerance would hide it (the 1/dof^3 term moves the 0.975 quantile at 3 dof by under 1 %).
    assert t_quantile(q, dof) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("dof", [3, 7, 50])
def test_t_quantile_is_odd_about_one_half(dof):
    assert t_quantile(0.5, dof) == 0.0, "The median of t is 0."
    assert t_quantile(0.1, dof) == pytest.approx(-t_quantile(0.9, dof), abs=1e-12), (
        "t is symmetric, so its quantiles are odd about one half."
    )


def test_t_quantile_approaches_the_normal_quantile():
    assert t_quantile(0.975, 10**6) == pytest.approx(Z95, abs=1e-5)


@pytest.mark.parametrize(("q", "dof", "message"), [(0.975, 2, "degrees"), (1.0, 10, "quantile")])
def test_t_quantile_refuses_what_it_cannot_approximate(q, dof, message):
    with pytest.raises(ValueError, match=message):
        t_quantile(q, dof)


# --- Wilson score interval -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "n", "expected"),
    [
        # Published Wilson 95% intervals: 9 of 10 is 0.5958 to 0.9821; 0 of 10 is 0 to 0.2775,
        # whose upper end is z^2 / (n + z^2) = 3.8415 / 13.8415.
        (9, 10, (0.59584, 0.98212)),
        (0, 10, (0.0, 0.27753)),
        (10, 10, (0.72247, 1.0)),
    ],
)
def test_wilson_intervals_match_their_published_values(successes, n, expected):
    np.testing.assert_allclose(wilson_interval(successes, n), expected, atol=1e-5)


@pytest.mark.parametrize(("successes", "n"), [(0, 0), (-1, 5), (6, 5)])
def test_wilson_refuses_counts_that_are_not_a_share(successes, n):
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(successes, n)


# --- One home -----------------------------------------------------------------------------------

SHARED = {"chi2_quantile", "t_quantile", "wilson_interval", "Z95"}


def test_every_user_imports_the_shared_statistics_from_rl_navigation_stats():
    files = [
        *sorted(NAVIGATION_SRC.glob("**/*.py")),
        *sorted((REPO_ROOT / "tests").glob("*.py")),
        *sorted((REPO_ROOT / "scripts").glob("**/*.py")),
        *sorted(REPO_ROOT.glob("*.py")),
    ]
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.rpartition(".")[2] in SHARED
        and module.rpartition(".")[0] != "rl_navigation.stats"
    ]
    assert offenders == [], f"One import path for the shared statistics: {offenders}"


def test_the_statistics_module_imports_only_the_standard_library():
    """A fresh process: importing rl_navigation.stats loads nothing outside the standard library but
    the ``rl_navigation`` package itself."""
    code = (
        "import sys; before = set(sys.modules); import rl_navigation.stats; "
        "print(sorted(m for m in set(sys.modules) - before "
        "if m.split('.')[0] not in sys.stdlib_module_names "
        "and m not in ('rl_navigation', 'rl_navigation.stats')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"rl_navigation.stats loaded {result.stdout.strip()}"
