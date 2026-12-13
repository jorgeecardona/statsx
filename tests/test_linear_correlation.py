"""Pearson, Spearman, sign agreement and the least squares line of ``statsx.correlation`` (ES-7).

References: the example of ``?cor.test`` in R (Pearson r = 0.5711816, 95% interval -0.1497426 to
0.8955795; Spearman rho = 0.6), Fraction arithmetic for the least squares line, and simulations
for the standard error of Spearman's rho (Bonett and Wright 2000) and for coverage.
"""

import math
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pytest

from statsx.correlation import LineFit, fit_line, pearson, sign_agreement, spearman
from statsx.errors import UnfittableInput
from statsx.proportion import proportion_interval

# The example of ?cor.test in R.
X = [44.4, 45.9, 41.9, 53.3, 44.7, 44.1, 50.7, 45.2, 60.1]
Y = [2.6, 3.1, 2.5, 5.0, 3.6, 4.0, 5.2, 2.8, 3.8]


def test_pearson_matches_the_r_example_of_cor_test() -> None:
    result = pearson(X, Y)
    assert result.estimate == pytest.approx(0.5711816, abs=5e-8)
    assert result.interval.lower == pytest.approx(-0.1497426, abs=5e-8)
    assert result.interval.upper == pytest.approx(0.8955795, abs=5e-8)
    assert result.interval.level == 0.95
    assert result.n == 9
    assert "Fisher" in result.assumption


def _fraction_pearson(x: list[Fraction], y: list[Fraction]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return float(sxy) / math.sqrt(float(sxx) * float(syy))


def test_pearson_equals_the_exact_fraction_computation_and_is_symmetric() -> None:
    rng = np.random.default_rng(2)
    x = [round(v, 2) for v in rng.normal(0.0, 1.0, 25).tolist()]
    y = [round(v + 0.5 * u, 2) for v, u in zip(rng.normal(0.0, 1.0, 25), x, strict=True)]
    exact = _fraction_pearson([Fraction(v) for v in x], [Fraction(v) for v in y])
    assert pearson(x, y).estimate == pytest.approx(exact, rel=1e-13)
    assert pearson(y, x).interval == pearson(x, y).interval


def test_a_perfect_correlation_has_a_point_interval_and_a_constant_measure_is_refused() -> None:
    perfect = pearson([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
    assert (perfect.estimate, perfect.interval.lower, perfect.interval.upper) == (1.0, 1.0, 1.0)
    with pytest.raises(UnfittableInput, match="constant"):
        pearson([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(UnfittableInput, match="constant"):
        spearman([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])


def test_spearman_is_pearson_of_the_midranks_and_matches_the_r_example() -> None:
    result = spearman(X, Y)
    assert result.estimate == pytest.approx(0.6, abs=1e-12)
    ties_x = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 8.0]
    ties_y = [2.0, 1.0, 4.0, 4.0, 3.0, 7.0, 6.0, 9.0]
    # Midranks by hand: the tied 2, 2 take 2.5 each, the tied 5, 5, 5 take 6, the tied 4, 4 take 4.5.
    ranks_x = [1.0, 2.5, 2.5, 4.0, 6.0, 6.0, 6.0, 8.0]
    ranks_y = [2.0, 1.0, 4.5, 4.5, 3.0, 7.0, 6.0, 8.0]
    expected = _fraction_pearson([Fraction(v) for v in ranks_x], [Fraction(v) for v in ranks_y])
    assert spearman(ties_x, ties_y).estimate == pytest.approx(expected, rel=1e-13)


def test_the_spearman_interval_is_the_bonett_wright_interval() -> None:
    result = spearman(X, Y)
    rho, n = 0.6, 9
    half = NormalDist().inv_cdf(0.975) * math.sqrt((1.0 + rho**2 / 2.0) / (n - 3.0))
    assert result.interval.lower == pytest.approx(math.tanh(math.atanh(rho) - half), abs=1e-12)
    assert result.interval.upper == pytest.approx(math.tanh(math.atanh(rho) + half), abs=1e-12)
    assert "Bonett and Wright" in result.assumption


def _spearman_samples(rho: float, n: int, runs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the Spearman rho of ``runs`` samples of a bivariate normal pair, and the truth."""
    rng = np.random.default_rng(seed)
    first = rng.normal(size=(runs, n))
    second = rho * first + math.sqrt(1.0 - rho**2) * rng.normal(size=(runs, n))
    out = np.array([spearman(a, b).estimate for a, b in zip(first, second, strict=True)])
    # Spearman's rho of a bivariate normal with Pearson rho: (6 / pi) asin(rho / 2).
    return out, np.array(6.0 / math.pi * math.asin(rho / 2.0))


@pytest.mark.parametrize(("rho", "n"), [(0.3, 40), (0.7, 60)])
def test_the_variance_of_atanh_spearman_is_one_plus_half_rho_squared_over_n_minus_3(
    rho: float, n: int
) -> None:
    estimates, truth = _spearman_samples(rho, n, 3000, seed=11)
    observed = float(np.var(np.arctanh(estimates), ddof=1))
    formula = (1.0 + float(truth) ** 2 / 2.0) / (n - 3.0)
    older = 1.06 / (n - 3.0)
    assert observed == pytest.approx(formula, rel=0.07)
    assert abs(observed - formula) < abs(observed - older) or rho < 0.5


def test_the_spearman_interval_covers_the_true_value_at_the_stated_level() -> None:
    rho, n, runs = 0.5, 30, 2000
    rng = np.random.default_rng(5)
    truth = 6.0 / math.pi * math.asin(rho / 2.0)
    covered = 0
    for _ in range(runs):
        a = rng.normal(size=n)
        b = rho * a + math.sqrt(1.0 - rho**2) * rng.normal(size=n)
        covered += spearman(a, b).interval.contains(truth)
    assert covered / runs == pytest.approx(0.95, abs=0.02)


def test_the_bootstrap_interval_for_spearman_is_reproducible_and_holds_the_estimate() -> None:
    first = spearman(X, Y, interval="bootstrap", n_resamples=500, seed=3)
    again = spearman(X, Y, interval="bootstrap", n_resamples=500, seed=3)
    assert first == again
    assert first.interval.lower < first.estimate < first.interval.upper
    assert "bootstrap" in first.assumption


def test_sign_agreement_counts_the_matching_signs_and_uses_the_wilson_interval() -> None:
    x = [1.0, -2.0, 0.0, 3.0, 4.0, -1.0, 0.0, 2.0]
    y = [2.0, -1.0, 0.0, -1.0, 5.0, 1.0, 3.0, 9.0]
    result = sign_agreement(x, y, level=0.9)
    # Agree at items 0, 1, 2 (both 0), 4 and 7; the other three disagree.
    expected = proportion_interval(5, 8, method="wilson", level=0.9)
    assert result.estimate == pytest.approx(5 / 8)
    assert result.interval == expected.interval
    assert result.n == 8
    assert "Wilson" in result.assumption


@pytest.mark.parametrize(
    "call",
    [
        lambda: pearson([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        lambda: pearson([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0]),
        lambda: pearson([1.0, 2.0, 3.0, float("nan")], [1.0, 2.0, 3.0, 4.0]),
        lambda: pearson([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]),
        lambda: pearson(X, Y, level=1.0),
        lambda: spearman(X, Y, interval="exact"),  # pyright: ignore[reportArgumentType]
        lambda: sign_agreement([], []),
        lambda: fit_line([1.0, 2.0], [1.0, 2.0]),
        lambda: fit_line([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]),
        lambda: fit_line(X, Y, level=0.0),
    ],
)
def test_bad_input_is_refused(call: object) -> None:
    with pytest.raises(ValueError, match=r"."):
        call()  # type: ignore[operator]


def test_the_least_squares_line_equals_the_exact_fraction_solution() -> None:
    x = [Fraction(v) for v in (1, 2, 3, 4, 5)]
    y = [Fraction(v) for v in ("2.1", "3.9", "6.2", "7.8", "10.1")]
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    slope = sxy / sxx
    intercept = my - slope * mx
    sse = sum((b - intercept - slope * a) ** 2 for a, b in zip(x, y, strict=True))
    sd = math.sqrt(float(sse) / (n - 2))
    t = 3.182446305284263  # Student t, 3 degrees of freedom, 97.5th percentile (mpmath)
    line = fit_line([float(v) for v in x], [float(v) for v in y])
    assert isinstance(line, LineFit)
    assert line.slope.estimate == pytest.approx(float(slope), rel=1e-13)
    assert line.intercept.estimate == pytest.approx(float(intercept), rel=1e-13)
    half = t * sd / math.sqrt(float(sxx))
    assert line.slope.interval.lower == pytest.approx(float(slope) - half, rel=1e-10)
    assert line.slope.interval.upper == pytest.approx(float(slope) + half, rel=1e-10)
    half0 = t * sd * math.sqrt(1.0 / n + float(mx) ** 2 / float(sxx))
    assert line.intercept.interval.lower == pytest.approx(float(intercept) - half0, rel=1e-10)
    assert line.intercept.interval.upper == pytest.approx(float(intercept) + half0, rel=1e-10)
    assert line.df == 3
    assert line.residual_sd == pytest.approx(sd, rel=1e-13)
    assert line.r_squared == pytest.approx(_fraction_pearson(x, y) ** 2, rel=1e-12)
    assert line.predict([0.0, 6.0]).tolist() == pytest.approx(
        [float(intercept), float(intercept + 6 * slope)], rel=1e-13
    )


def test_the_slope_and_intercept_intervals_cover_the_truth_at_the_stated_level() -> None:
    rng = np.random.default_rng(8)
    runs, n = 2000, 25
    slope_hits = intercept_hits = 0
    for _ in range(runs):
        x = rng.normal(2.0, 1.0, n)
        y = 1.5 + 0.8 * x + rng.normal(0.0, 1.0, n)
        line = fit_line(x, y)
        slope_hits += line.slope.interval.contains(0.8)
        intercept_hits += line.intercept.interval.contains(1.5)
    assert slope_hits / runs == pytest.approx(0.95, abs=0.02)
    assert intercept_hits / runs == pytest.approx(0.95, abs=0.02)


def test_a_line_through_the_r_example_has_the_known_slope() -> None:
    # lm(y ~ x) on the ?cor.test data: slope = Sxy / Sxx.
    line = fit_line(X, Y)
    x, y = np.array(X), np.array(Y)
    assert line.slope.estimate == pytest.approx(
        float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)), rel=1e-13
    )
    assert line.r_squared == pytest.approx(pearson(X, Y).estimate ** 2, rel=1e-12)
