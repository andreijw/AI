"""Statistics the navigation packages share: chi-square and Student's t quantiles, and the Wilson
score interval of a success rate.

Standard library only (no SciPy, no NumPy), so the estimators, SLAM, the planner comparison and the
sensor calibration use one copy. The quantiles are closed-form approximations; each docstring gives
its accuracy against tables and the range where it holds.
"""

import math
import statistics

#: The two-sided 95 % normal quantile, the 0.975 quantile of the standard normal.
Z95 = 1.959963984540054


def chi2_quantile(q: float, dof: int) -> float:
    """The ``q`` quantile of chi-square with ``dof`` degrees of freedom, by Wilson and Hilferty's
    cube-root normal approximation: ``k (1 - 2/(9k) + z sqrt(2/(9k)))^3`` with ``z`` the normal
    quantile.

    Upper quantiles hold from one degree of freedom: at 0.999 it is 3.0 % above the exact value for
    one (11.16 against 10.83) and closer for more (16.55 against 16.27 for three, 33.07 against 32.91
    for twelve); at 0.975 within 2 % for one and 0.2 % from five. Lower quantiles hold only from
    about ten: at 0.025 it is within 1 % from ten degrees of freedom, 4 % low at five, 48 % low at two,
    and negative at one (-0.0031 against 0.000982).

    Raises:
        ValueError: ``q`` not strictly between 0 and 1, or ``dof`` below 1.
    """
    if not 0.0 < q < 1.0:
        raise ValueError(f"chi2_quantile needs a quantile strictly between 0 and 1, got {q}.")
    if dof < 1:
        raise ValueError(f"chi2_quantile needs at least 1 degree of freedom, got {dof}.")
    z = statistics.NormalDist().inv_cdf(q)
    spread = 2.0 / (9.0 * dof)
    return float(dof * (1.0 - spread + z * spread**0.5) ** 3)


def t_quantile(q: float, dof: int) -> float:
    """The ``q`` quantile of Student's t with ``dof`` degrees of freedom, by the Cornish-Fisher
    expansion around the normal quantile ``z`` (Abramowitz and Stegun 26.7.5, terms to ``1/dof^3``).

    At 0.975 it is 0.74 % low at three degrees of freedom (3.159 against 3.182), 0.11 % at five and
    within 0.01 % from ten. Further into the tail it is worse at few degrees of freedom: at 0.995 it is
    3.3 % low at three (5.646 against 5.841) and 1.2 % at four, within 0.05 % from ten. It is exact at
    ``q = 0.5`` and odd about it.

    Raises:
        ValueError: ``q`` not strictly between 0 and 1, or ``dof`` below 3, where the expansion is
            not accurate enough to use.
    """
    if not 0.0 < q < 1.0:
        raise ValueError(f"t_quantile needs a quantile strictly between 0 and 1, got {q}.")
    if dof < 3:
        raise ValueError(f"t_quantile needs at least 3 degrees of freedom, got {dof}.")
    z = statistics.NormalDist().inv_cdf(q)
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    return float(z + g1 / dof + g2 / dof**2 + g3 / dof**3)


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval of ``successes`` out of ``n``.

    Raises:
        ValueError: If ``n`` is not positive or ``successes`` is not in ``[0, n]``.
    """
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n] with n > 0, got {successes} of {n}")
    p, z2 = successes / n, z * z
    denominator = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)
