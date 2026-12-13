"""``statsx.special`` against mpmath at 40 digits, and the properties a user relies on.

The reference values were computed with ``mpmath.betainc`` and ``mpmath.gammainc`` (regularized)
at 40 digits, then rounded to the nearest float. A quantile reference is the root of the cdf by
bisection at 40 digits. The inputs are exact floats, so no input rounding is in the comparison.
"""

import math

import numpy as np
import pytest

from statsx import special
from statsx.proportion import poisson_interval

BETA_CDF = [
    (0.5, 0.5, 0.3, 0.36901011956554536, 0.6309898804344546),
    (2.0, 5.0, 0.4, 0.7667200000000001, 0.23327999999999996),
    (10.0, 3.0, 0.85, 0.7358180862234509, 0.26418191377654915),
    (0.5, 10.5, 0.05, 0.6949379969425897, 0.30506200305741027),
    (100.5, 50.5, 0.66, 0.4351395754437908, 0.5648604245562092),
    (1000.5, 2000.5, 0.33, 0.34821703729292847, 0.6517829627070716),
    (3.5, 0.5, 0.99, 0.7979716952348509, 0.20202830476514907),
    (5.0, 5.0, 0.001, 1.2558053968507003e-13, 0.9999999999998744),
    (5.0, 5.0, 0.999, 0.9999999999998744, 1.2558053968507056e-13),
    (30.0, 2.0, 0.1, 2.8000000000000047e-29, 1.0),
    (2.0, 30.0, 0.9, 1.0, 2.7999999999999823e-29),
]  # (a, b, x, cdf, sf)
BETA_PPF = [
    (0.5, 0.5, 0.025, 0.001541333133436012),
    (2.0, 5.0, 0.5, 0.26444998329565994),
    (10.0, 3.0, 0.975, 0.9451393554720072),
    (0.5, 10.5, 0.025, 4.7890433157581896e-05),
    (100.5, 50.5, 0.9, 0.7142161671319676),
    (1000.5, 2000.5, 0.975, 0.35035637740791864),
    (5.0, 5.0, 1e-10, 0.0038109291304125187),
    (5.0, 5.0, 0.9999999999, 0.9961890708063629),
    (11.0, 1.0, 0.025, 0.7150858470818455),
    (1.0, 11.0, 0.975, 0.2849141529181544),
]  # (a, b, p, quantile)
T_CDF = [
    (2.0, 5.0, 0.9490302605850708, 0.05096973941492918),
    (-1.3, 12.0, 0.10900858554175705, 0.8909914144582429),
    (0.4, 1.0, 0.6211189415908434, 0.3788810584091566),
    (10.0, 3.0, 0.9989358004707929, 0.0010641995292070751),
    (3.1, 100.5, 0.9987445786305318, 0.0012554213694682293),
    (-8.0, 4.0, 0.0006619484546085839, 0.9993380515453915),
    (8.0, 4.0, 0.9993380515453915, 0.0006619484546085839),
    (40.0, 10.0, 0.9999999999988596, 1.1404288715428774e-12),
    (-40.0, 10.0, 1.1404288715428774e-12, 0.9999999999988596),
    (1000.0, 1000.0, 1.0, 0.0),
]  # (t, df, cdf, sf)
T_PPF = [
    (0.975, 5.0, 2.5705818356363146),
    (0.95, 12.0, 1.7822875556493196),
    (0.6, 1.0, 0.32491969623290623),
    (0.999, 3.0, 10.214531852407383),
    (0.025, 100.5, -1.9838506553357997),
    (1e-10, 7.0, -53.83557948467373),
    (0.9999999999, 7.0, 53.83557884696852),
    (0.9, 1000.0, 1.2823987214609245),
]  # (p, df, quantile)
CHI2_CDF = [
    (0.5, 1.0, 0.5204998778130465, 0.4795001221869535),
    (3.0, 4.0, 0.4421745996289254, 0.5578254003710745),
    (30.0, 10.0, 0.9991433587892247, 0.0008566412107753004),
    (100.0, 3.0, 1.0, 1.554159431389605e-21),
    (0.001, 2.0, 0.0004998750208307294, 0.9995001249791693),
    (500.0, 50.0, 1.0, 1.689910000696118e-75),
    (1000.0, 1000.0, 0.5059471461707603, 0.49405285382923964),
    (2.5, 0.5, 0.9527532988560906, 0.04724670114390936),
    (200.0, 5.0, 1.0, 2.8406228986415315e-41),
    (1e-06, 3.0, 2.659614404791799e-10, 0.9999999997340385),
]  # (x, df, cdf, sf)
CHI2_PPF = [
    (0.025, 1.0, 0.000982069117175256),
    (0.5, 2.5, 1.8738477677808791),
    (0.975, 10.0, 20.483177350807395),
    (1e-10, 4.0, 2.8284404581659484e-05),
    (0.9999999999, 4.0, 52.66796303929708),
    (0.95, 100.0, 124.34211340400408),
    (0.975, 1000.0, 1089.5309127749135),
    (0.001, 0.5, 1.349939578623075e-12),
    (0.999, 50.0, 86.66081519040314),
    (0.05, 2.0, 0.10258658877510107),
]  # (p, df, quantile)
GARWOOD = [
    (0, 0.95, 0.0, 3.6888794541139354),
    (1, 0.95, 0.025317807984289897, 5.571643390938897),
    (10, 0.95, 4.795388696132434, 18.39035604201778),
    (100, 0.9, 84.13927721831419, 118.07927278209706),
    (3, 0.99, 0.3378633887277334, 10.977477495329765),
]  # (count, level, lower, upper)


def _close(got: float, want: float) -> None:
    assert got == pytest.approx(want, rel=special.RELATIVE_ERROR, abs=0.0), (got, want)


@pytest.mark.parametrize(("a", "b", "x", "cdf", "sf"), BETA_CDF)
def test_beta_cdf_and_sf_match_mpmath(a: float, b: float, x: float, cdf: float, sf: float) -> None:
    _close(float(special.beta_cdf(x, a, b)), cdf)
    _close(float(special.beta_sf(x, a, b)), sf)


@pytest.mark.parametrize(("a", "b", "p", "quantile"), BETA_PPF)
def test_beta_ppf_matches_mpmath(a: float, b: float, p: float, quantile: float) -> None:
    _close(float(special.beta_ppf(p, a, b)), quantile)


@pytest.mark.parametrize(("t", "df", "cdf", "sf"), T_CDF)
def test_t_cdf_and_sf_match_mpmath(t: float, df: float, cdf: float, sf: float) -> None:
    _close(float(special.t_cdf(t, df)), cdf)
    _close(float(special.t_sf(t, df)), sf)


@pytest.mark.parametrize(("p", "df", "quantile"), T_PPF)
def test_t_ppf_matches_mpmath(p: float, df: float, quantile: float) -> None:
    _close(float(special.t_ppf(p, df)), quantile)


@pytest.mark.parametrize(("x", "df", "cdf", "sf"), CHI2_CDF)
def test_chi2_cdf_and_sf_match_mpmath(x: float, df: float, cdf: float, sf: float) -> None:
    _close(float(special.chi2_cdf(x, df)), cdf)
    _close(float(special.chi2_sf(x, df)), sf)


@pytest.mark.parametrize(("p", "df", "quantile"), CHI2_PPF)
def test_chi2_ppf_matches_mpmath(p: float, df: float, quantile: float) -> None:
    _close(float(special.chi2_ppf(p, df)), quantile)


@pytest.mark.parametrize(("count", "level", "lower", "upper"), GARWOOD)
def test_the_garwood_interval_matches_mpmath(
    count: int, level: float, lower: float, upper: float
) -> None:
    result = poisson_interval(count, level=level)
    if lower > 0.0:
        _close(result.interval.lower, lower)
    else:
        assert result.interval.lower == 0.0
    _close(result.interval.upper, upper)
    assert result.estimate == count
    assert result.interval.level == level


def test_the_garwood_interval_scales_with_the_exposure() -> None:
    one = poisson_interval(10)
    four = poisson_interval(10, exposure=4.0)
    assert four.estimate == pytest.approx(2.5)
    assert four.interval.lower == pytest.approx(one.interval.lower / 4.0, rel=1e-15)
    assert four.interval.upper == pytest.approx(one.interval.upper / 4.0, rel=1e-15)
    assert "Garwood" in four.assumption


@pytest.mark.parametrize("bad", [-1, 2.5, float("nan")])
def test_the_garwood_interval_refuses_a_count_that_is_not_a_whole_number(bad: float) -> None:
    with pytest.raises(ValueError, match="count"):
        poisson_interval(bad)


def test_arrays_keep_their_shape_and_nan_stays_nan() -> None:
    x = np.array([[0.1, 0.5], [0.9, np.nan]])
    for out in (special.beta_cdf(x, 2.0, 3.0), special.beta_sf(x, 2.0, 3.0)):
        assert out.shape == (2, 2)
        assert np.isnan(out[1, 1])
    p = np.array([[0.1, 0.5], [0.9, np.nan]])
    for ppf in (special.beta_ppf(p, 2.0, 3.0), special.t_ppf(p, 4.0), special.chi2_ppf(p, 3.0)):
        assert ppf.shape == (2, 2)
        assert np.isnan(ppf[1, 1])
    assert special.t_cdf(np.array([]), 3.0).shape == (0,)
    assert special.chi2_ppf(np.array([]), 3.0).shape == (0,)


def test_the_ends_of_the_probability_range_give_the_ends_of_the_support() -> None:
    ends = np.array([0.0, 1.0])
    assert special.beta_ppf(ends, 2.0, 3.0).tolist() == [0.0, 1.0]
    assert special.t_ppf(ends, 4.0).tolist() == [-math.inf, math.inf]
    assert special.chi2_ppf(ends, 4.0).tolist() == [0.0, math.inf]


def test_the_survival_function_keeps_digits_where_one_minus_cdf_has_none() -> None:
    # mpmath at 40 digits: erfc(sqrt(200)) and the t_4 tail at 1e6.
    _close(float(special.chi2_sf(400.0, 1.0)), 5.507248237212467e-89)
    _close(float(special.t_sf(1e6, 4.0)), 2.99999999998e-24)
    assert 1.0 - float(special.t_cdf(1e6, 4.0)) == 0.0


@pytest.mark.parametrize("df", [0.5, 1.0, 7.0, 100.0, 1000.0])
def test_chi2_ppf_inverts_chi2_cdf_and_chi2_sf(df: float) -> None:
    p = np.array([1e-12, 1e-6, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-6])
    x = special.chi2_ppf(p, df)
    assert np.all(np.diff(x) > 0.0)
    low = p <= 0.5
    np.testing.assert_allclose(special.chi2_cdf(x[low], df), p[low], rtol=1e-10)
    np.testing.assert_allclose(special.chi2_sf(x[~low], df), 1.0 - p[~low], rtol=1e-8)


@pytest.mark.parametrize(
    "call",
    [
        lambda: special.beta_cdf(0.5, 0.0, 1.0),
        lambda: special.beta_sf(0.5, 1.0, -1.0),
        lambda: special.beta_ppf(0.5, float("nan"), 1.0),
        lambda: special.t_cdf(0.5, 0.0),
        lambda: special.t_ppf(0.5, -2.0),
        lambda: special.chi2_cdf(0.5, float("inf")),
        lambda: special.chi2_ppf(0.5, 0.0),
        lambda: special.beta_ppf(1.5, 1.0, 1.0),
        lambda: special.t_ppf(-0.1, 3.0),
        lambda: special.chi2_ppf([0.5, 2.0], 3.0),
    ],
)
def test_a_shape_that_is_not_positive_or_a_probability_outside_0_1_is_refused(
    call: object,
) -> None:
    with pytest.raises(ValueError, match=r"."):
        call()  # type: ignore[operator]
