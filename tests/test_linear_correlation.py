"""Pearson, Spearman, sign agreement and the least squares line of ``statsx.correlation`` (ES-7).

References: the example of ``?cor.test`` in R (Pearson r = 0.5711816, 95% interval -0.1497426 to
0.8955795; Spearman rho = 0.6), Fraction arithmetic for the least squares line, and simulations
for the standard error of Spearman's rho (Bonett and Wright 2000) and for coverage.
"""

import itertools
import math
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pytest

import statsx.correlation as spearman_module
from statsx.correlation import (
    CorrelationEstimate,
    LineFit,
    fit_line,
    pearson,
    sign_agreement,
    spearman,
)
from statsx.errors import UnfittableInput
from statsx.proportion import proportion_interval
from statsx.special import t_ppf, t_sf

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


# --- p-values and the standard error of the slope, against scipy.stats (ES-9) -----------------
# Reference values from scipy.stats 1.x: pearsonr, spearmanr (t approximation) and linregress.
# The tuples are (r, p), (rho, p) and (slope, intercept, r, p, stderr, intercept_stderr).
R_X = [44.4, 45.9, 41.9, 53.3, 44.7, 44.1, 50.7, 45.2, 60.1]
R_Y = [2.6, 3.1, 2.5, 5.0, 3.6, 4.0, 5.2, 2.8, 3.8]
R_PEARSON = (0.5711815575638287, 0.108173054349494)
R_SPEARMAN = (0.6, 0.08762282904140249)
R_LINE = (
    0.09718095394872218,
    -1.0241071649039073,
    0.5711815575638288,
    0.10817305434949366,
    0.05278467785031282,
    2.5401998199519795,
)
MID_X = [
    14.08,
    4.89,
    10.84,
    8.86,
    9.09,
    9.57,
    5.96,
    9.54,
    8.27,
    16.65,
    10.45,
    9.29,
    9.44,
    8.66,
    7.89,
    9.22,
    10.96,
    9.52,
    11.92,
    9.6,
    10.05,
    13.09,
    11.09,
    8.99,
    9.63,
]
MID_Y = [
    7.94,
    6.36,
    5.43,
    4.68,
    6.64,
    4.0,
    3.45,
    6.64,
    5.68,
    8.3,
    6.69,
    0.97,
    6.81,
    3.52,
    2.15,
    5.6,
    6.93,
    4.64,
    4.65,
    5.38,
    5.44,
    8.84,
    7.06,
    5.39,
    7.02,
]
MID_PEARSON = (0.5410061699682306, 0.0052296260896846)
MID_SPEARMAN = (0.5935756986123417, 0.001760625794430928)
MID_LINE = (
    0.42375089142117156,
    1.4124186731475596,
    0.5410061699682306,
    0.005229626089684585,
    0.13735678000865217,
    1.3968031600763406,
)
TIES_X = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 8.0, 9.0, 11.0, 11.0, 14.0]
TIES_Y = [2.0, 1.0, 4.0, 4.0, 3.0, 7.0, 6.0, 9.0, 8.0, 12.0, 10.0, 9.0]
TIES_PEARSON = (0.8787705135915265, 0.0001676723497018821)
TIES_SPEARMAN = (0.8954125905097944, 8.24899697814922e-05)
TIES_LINE = (
    0.7243150684931505,
    1.662671232876714,
    0.8787705135915262,
    0.00016767234970188334,
    0.12439217013539351,
    0.9336320878657652,
)
STRONG_X = [
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    17.0,
    18.0,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
    25.0,
    26.0,
    27.0,
    28.0,
    29.0,
    30.0,
]
STRONG_Y = [
    0.479,
    1.86,
    4.331,
    4.527,
    3.687,
    5.996,
    6.501,
    8.119,
    7.713,
    10.193,
    11.188,
    13.261,
    13.253,
    14.408,
    13.806,
    17.802,
    15.467,
    18.881,
    18.736,
    19.295,
    20.475,
    21.462,
    23.304,
    23.912,
    26.186,
    24.536,
    26.998,
    27.286,
    29.621,
    28.306,
]
STRONG_PEARSON = (0.9946901160527614, 3.358057310908085e-29)
STRONG_SPEARMAN = (0.9955506117908787, 2.840363672665106e-30)
STRONG_LINE = (
    0.985735038932147,
    0.1074068965517192,
    0.9946901160527615,
    3.3580573109080914e-29,
    0.019274077838497352,
    0.3421714323522017,
)

DATASETS = {
    "R": (R_X, R_Y, R_PEARSON, R_SPEARMAN, R_LINE),
    "MID": (MID_X, MID_Y, MID_PEARSON, MID_SPEARMAN, MID_LINE),
    "TIES": (TIES_X, TIES_Y, TIES_PEARSON, TIES_SPEARMAN, TIES_LINE),
    "STRONG": (STRONG_X, STRONG_Y, STRONG_PEARSON, STRONG_SPEARMAN, STRONG_LINE),
}


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_the_p_values_and_the_slope_standard_error_match_scipy_stats(name: str) -> None:
    x, y, pearson_ref, spearman_ref, line_ref = DATASETS[name]
    r = pearson(x, y)
    assert isinstance(r, CorrelationEstimate)
    assert r.estimate == pytest.approx(pearson_ref[0], rel=1e-12)
    assert r.p_value == pytest.approx(pearson_ref[1], rel=1e-9, abs=0.0)
    rho = spearman(x, y)
    assert rho.estimate == pytest.approx(spearman_ref[0], rel=1e-12)
    assert rho.p_value == pytest.approx(spearman_ref[1], rel=1e-9, abs=0.0)
    line = fit_line(x, y)
    slope, intercept, _, slope_p, slope_se, _ = line_ref
    assert line.slope.estimate == pytest.approx(slope, rel=1e-12)
    assert line.intercept.estimate == pytest.approx(intercept, rel=1e-12)
    assert line.slope_p_value == pytest.approx(slope_p, rel=1e-9, abs=0.0)
    assert line.slope_se == pytest.approx(slope_se, rel=1e-11)
    # The test of the slope is the test of the correlation.
    assert line.slope_p_value == pytest.approx(r.p_value, rel=1e-9, abs=0.0)


def test_with_four_items_the_two_sided_p_value_of_r_is_one_minus_the_size_of_r() -> None:
    # With 2 degrees of freedom the t tail is closed form, and the p-value of r reduces to 1 - |r|.
    for x, y in (
        ([1.0, 2.0, 3.0, 4.0], [1.2, 2.9, 2.7, 5.1]),
        ([5.0, 1.0, 4.0, 2.0], [0.3, 2.2, 1.1, 1.0]),
    ):
        r = pearson(x, y)
        assert r.p_value == pytest.approx(1.0 - abs(r.estimate), rel=1e-12)


def test_the_slope_standard_error_is_the_half_width_over_the_t_quantile() -> None:
    line = fit_line(MID_X, MID_Y, level=0.9)
    quantile = float(t_ppf(0.95, 23.0)[()])
    half = (line.slope.interval.upper - line.slope.interval.lower) / 2.0
    assert half == pytest.approx(quantile * line.slope_se, rel=1e-12)


def test_a_perfect_or_a_flat_relation_has_the_extreme_p_values() -> None:
    perfect = pearson([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
    assert perfect.p_value == 0.0
    assert fit_line([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0]).slope_p_value == 0.0
    flat = fit_line([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])
    assert (flat.slope.estimate, flat.slope_se, flat.slope_p_value) == (0.0, 0.0, 1.0)


def _exact_spearman_p(x: list[float], y: list[float]) -> float:
    """Return the exact two-sided permutation p-value of Spearman's rho, no ties, n small."""
    n = len(x)
    ranks_x = [sorted(x).index(v) + 1 for v in x]
    ranks_y = [sorted(y).index(v) + 1 for v in y]
    observed = sum((a - b) ** 2 for a, b in zip(ranks_x, ranks_y, strict=True))
    center = n * (n * n - 1) / 6.0
    as_extreme = total = 0
    for permutation in itertools.permutations(ranks_y):
        total += 1
        statistic = sum((a - b) ** 2 for a, b in zip(ranks_x, permutation, strict=True))
        as_extreme += abs(statistic - center) >= abs(observed - center) - 1e-9
    return as_extreme / total


def test_the_spearman_p_value_is_the_t_approximation_and_differs_from_the_exact_one_for_small_n() -> (
    None
):
    x = [1.2, 3.4, 2.2, 5.1, 4.4, 6.0, 7.3]
    y = [2.0, 1.1, 3.9, 3.0, 6.2, 5.5, 7.0]
    approximate = spearman(x, y).p_value
    exact = _exact_spearman_p(x, y)
    rho = spearman(x, y).estimate
    t = rho * math.sqrt(5.0 / (1.0 - rho * rho))
    assert approximate == pytest.approx(2.0 * float(t_sf(t, 5.0)[()]), rel=1e-12)
    assert abs(approximate - exact) < 0.04
    assert approximate != pytest.approx(exact, rel=1e-3)
    # The documented case: 9 pairs, rho = 0.6, the exact p-value of R's cor.test is 0.0968.
    assert spearman(X, Y).p_value == pytest.approx(0.0876, abs=5e-5)


def test_the_vectorized_spearman_bootstrap_statistic_equals_the_loop_with_and_without_ties() -> (
    None
):
    by_resample = spearman_module._spearman_by_resample  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    one = spearman_module._spearman_of  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    rng = np.random.default_rng(6)
    for scale in (1000.0, 1.3):  # fine values have no ties; rounded values have many
        stack = np.round(rng.normal(size=(300, 12, 2)) * scale) / scale
        loop = np.array([one(s) for s in stack])
        np.testing.assert_allclose(by_resample(stack), loop, rtol=0, atol=1e-13, equal_nan=True)
    assert np.isnan(by_resample(np.zeros((1, 5, 2)))[0])
