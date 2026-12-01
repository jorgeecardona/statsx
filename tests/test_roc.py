import math
import warnings
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

from statsx.accuracy import TwoByTwo, diagnostic_accuracy
from statsx.errors import UnfittableInput
from statsx.result import Estimate
from statsx.roc import (
    AucComparison,
    RocCurve,
    SmallGroupWarning,
    auc,
    compare_auc,
    roc_curve,
)
from statsx.scorebands import ScoreBands, band_likelihood_ratios

Z95 = NormalDist().inv_cdf(0.975)
Floats = npt.NDArray[np.float64]


def _sample(seed: int, m: int = 25, n: int = 40) -> tuple[Floats, Floats, npt.NDArray[np.bool_]]:
    """Two rounded scores on the same people, so that there are many ties."""
    rng = np.random.default_rng(seed)
    condition = np.arange(m + n) < m
    shared = rng.normal(size=m + n)
    a = np.round(shared + rng.normal(size=m + n) + 1.2 * condition, 0)
    b = np.round(shared + rng.normal(size=m + n) + 0.6 * condition, 0)
    order = rng.permutation(m + n)
    return a[order], b[order], condition[order]


def _psi(x: Floats, y: Floats) -> Floats:
    """The kernel of DeLong et al. (1988) for every pair: 1, 1/2 or 0."""
    return (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])


def _brute(scores: Floats, condition: npt.NDArray[np.bool_]) -> tuple[float, Floats, Floats]:
    """Area, V10 and V01 from all m * n pairs."""
    psi = _psi(scores[condition], scores[~condition])
    return float(psi.mean()), psi.mean(axis=1), psi.mean(axis=0)


def test_the_area_is_the_share_of_pairs_in_the_right_order_with_ties_as_a_half() -> None:
    # 3 with the condition (1, 2, 2) and 3 without (0, 1, 2): by hand, the 9 pairs give
    # 1 + 1/2 + 0, 1 + 1 + 1/2, 1 + 1 + 1/2 = 6.5, so the area is 6.5 / 9.
    scores, condition = [1, 2, 2, 0, 1, 2], [1, 1, 1, 0, 0, 0]
    with pytest.warns(SmallGroupWarning):
        result = auc(scores, condition)
    assert result.estimate == pytest.approx(6.5 / 9)
    assert roc_curve(scores, condition).area == pytest.approx(6.5 / 9)
    assert result.n == 6


@pytest.mark.parametrize("seed", range(6))
def test_the_area_and_its_variance_match_the_formulas_of_delong_on_all_pairs(seed: int) -> None:
    a, _, condition = _sample(seed)
    area, v10, v01 = _brute(a, condition)
    m, n = int(condition.sum()), int((~condition).sum())
    s10 = float(np.sum((v10 - area) ** 2)) / (m - 1)
    s01 = float(np.sum((v01 - area) ** 2)) / (n - 1)
    se = math.sqrt(s10 / m + s01 / n)
    wald = auc(a, condition, method="wald")
    assert wald.estimate == pytest.approx(area)
    assert roc_curve(a, condition).area == pytest.approx(area)
    assert wald.interval.lower == pytest.approx(max(0.0, area - Z95 * se))
    assert wald.interval.upper == pytest.approx(min(1.0, area + Z95 * se))
    logit = auc(a, condition, level=0.9)
    z90 = NormalDist().inv_cdf(0.95)
    center, half = math.log(area / (1 - area)), z90 * se / (area * (1 - area))
    assert logit.interval.lower == pytest.approx(1 / (1 + math.exp(-(center - half))))
    assert logit.interval.upper == pytest.approx(1 / (1 + math.exp(-(center + half))))
    assert logit.interval.level == 0.9
    assert 0.0 < logit.interval.lower < area < logit.interval.upper < 1.0


@pytest.mark.parametrize("seed", range(6))
def test_the_paired_test_matches_the_covariance_of_delong_on_all_pairs(seed: int) -> None:
    a, b, condition = _sample(seed)
    area_a, v10_a, v01_a = _brute(a, condition)
    area_b, v10_b, v01_b = _brute(b, condition)
    m, n = int(condition.sum()), int((~condition).sum())

    def s(u: Floats, mean_u: float, v: Floats, mean_v: float, size: int) -> float:
        return float(np.sum((u - mean_u) * (v - mean_v))) / (size - 1)

    var_a = s(v10_a, area_a, v10_a, area_a, m) / m + s(v01_a, area_a, v01_a, area_a, n) / n
    var_b = s(v10_b, area_b, v10_b, area_b, m) / m + s(v01_b, area_b, v01_b, area_b, n) / n
    cov = s(v10_a, area_a, v10_b, area_b, m) / m + s(v01_a, area_a, v01_b, area_b, n) / n
    se = math.sqrt(var_a + var_b - 2 * cov)
    z = (area_a - area_b) / se
    result = compare_auc(a, b, condition)
    assert isinstance(result, AucComparison)
    assert (result.area_a, result.area_b) == pytest.approx((area_a, area_b))
    assert result.difference.estimate == pytest.approx(area_a - area_b)
    assert result.statistic == pytest.approx(z)
    assert result.p_value == pytest.approx(2 * (1 - NormalDist().cdf(abs(z))))
    assert result.difference.interval.lower == pytest.approx(area_a - area_b - Z95 * se)
    assert result.difference.interval.upper == pytest.approx(area_a - area_b + Z95 * se)
    assert result.difference.n == m + n
    assert "same people" in result.difference.assumption
    swapped = compare_auc(b, a, condition)
    assert swapped.statistic == pytest.approx(-z)
    assert swapped.p_value == pytest.approx(result.p_value)


def test_the_paired_test_keeps_its_level_when_the_two_areas_are_equal() -> None:
    # Two scores with the same true area on the same people: about 5% of p-values under 0.05.
    rng = np.random.default_rng(21)
    condition = np.arange(80) < 40
    rejected = 0
    for _ in range(1000):
        shared = rng.normal(size=80)
        a = shared + rng.normal(size=80) + condition
        b = shared + rng.normal(size=80) + condition
        rejected += compare_auc(a, b, condition).p_value < 0.05
    assert rejected / 1000 == pytest.approx(0.05, abs=0.02)


def test_the_roc_points_count_the_people_at_or_above_each_distinct_score() -> None:
    scores, condition = [1, 2, 2, 0, 1, 2, 3], [1, 1, 1, 0, 0, 0, 1]
    curve = roc_curve(scores, condition)
    assert isinstance(curve, RocCurve)
    assert curve.thresholds.tolist() == [math.inf, 3.0, 2.0, 1.0, 0.0]
    assert curve.true_positives.tolist() == [0, 1, 3, 4, 4]
    assert curve.false_positives.tolist() == [0, 0, 1, 2, 3]
    assert (curve.with_condition, curve.without_condition) == (4, 3)
    assert curve.sensitivity.tolist() == [0.0, 0.25, 0.75, 1.0, 1.0]
    assert curve.specificity == pytest.approx([1.0, 1.0, 2 / 3, 1 / 3, 0.0])


def test_the_table_at_a_threshold_is_the_2x2_table_of_that_cut() -> None:
    a, _, condition = _sample(3)
    curve = roc_curve(a, condition)
    for threshold in (-10.0, 0.0, 0.5, 1.0, 2.0, 10.0, math.inf):
        positive = a >= threshold
        expected = TwoByTwo(
            int(np.sum(positive & condition)),
            int(np.sum(positive & ~condition)),
            int(np.sum(~positive & condition)),
            int(np.sum(~positive & ~condition)),
        )
        assert curve.table(threshold) == expected
    result = diagnostic_accuracy(curve.table(1.0))
    k = curve.thresholds.tolist().index(1.0)
    assert result.sensitivity.estimate == pytest.approx(curve.sensitivity[k])
    assert result.specificity.estimate == pytest.approx(curve.specificity[k])
    with pytest.raises(ValueError, match="NaN"):
        curve.table(math.nan)


def test_the_slope_of_each_roc_segment_is_the_likelihood_ratio_of_that_band() -> None:
    a, _, condition = _sample(4, m=60, n=90)
    cuts = [0.0, 1.0, 2.0]
    curve = roc_curve(a, condition)
    ratios = band_likelihood_ratios(ScoreBands.from_scores(a, condition, cuts)).ratios
    points = [curve.table(c) for c in (-math.inf, *cuts, math.inf)]
    for ratio, low, high in zip(ratios, points[:-1], points[1:], strict=True):
        rise = (low.true_positives - high.true_positives) / curve.with_condition
        run = (low.false_positives - high.false_positives) / curve.without_condition
        assert ratio.estimate == pytest.approx(rise / run)


def test_a_score_that_goes_the_other_way_has_an_area_under_a_half() -> None:
    a, _, condition = _sample(5)
    assert auc(-a, condition).estimate == pytest.approx(1 - auc(a, condition).estimate)
    assert auc(a, condition.astype(int)).estimate == auc(a, condition).estimate


def test_groups_that_do_not_overlap_have_no_interval() -> None:
    scores = np.arange(30.0)
    condition = scores >= 15
    assert roc_curve(scores, condition).area == 1.0
    assert roc_curve(-scores, condition).area == 0.0
    for method in ("logit", "wald"):
        with pytest.raises(UnfittableInput, match="do not overlap"):
            auc(scores, condition, method=method)
        with pytest.raises(UnfittableInput, match="do not overlap"):
            auc(-scores, condition, method=method)
    with pytest.raises(UnfittableInput, match="variance of the difference"):
        compare_auc(scores, 2 * scores, condition)


def test_two_scores_with_the_same_order_have_no_test() -> None:
    a, _, condition = _sample(6)
    with pytest.raises(UnfittableInput, match="variance of the difference"):
        compare_auc(a, 3 * a + 1, condition)


def test_one_score_without_overlap_can_still_be_compared_with_another() -> None:
    rng = np.random.default_rng(7)
    condition = np.arange(40) < 20
    perfect = np.where(condition, 2.0, 0.0) + rng.uniform(size=40)
    other = rng.normal(size=40) + condition
    result = compare_auc(perfect, other, condition)
    assert result.area_a == 1.0
    assert result.difference.estimate > 0
    assert result.difference.interval.upper <= 1.0


def test_a_small_group_warns_and_a_group_of_one_is_refused() -> None:
    a, b, condition = _sample(8, m=9, n=30)
    with pytest.warns(SmallGroupWarning, match="group under 10"):
        auc(a, condition)
    with pytest.warns(SmallGroupWarning, match="group under 10"):
        compare_auc(a, b, condition)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        big_a, _, big_condition = _sample(8, m=10, n=10)
        assert isinstance(auc(big_a, big_condition), Estimate)
    with pytest.raises(UnfittableInput, match="at least 2 people"):
        auc([1, 2, 3, 4], [1, 0, 0, 0])
    with pytest.raises(UnfittableInput, match="at least 2 people"):
        compare_auc([1, 2, 3, 4], [2, 1, 4, 3], [1, 1, 1, 0])


def test_a_missing_class_and_bad_arrays_are_refused() -> None:
    for function in (roc_curve, auc):
        with pytest.raises(UnfittableInput, match="at least one person"):
            function([1, 2, 3], [1, 1, 1])
        with pytest.raises(UnfittableInput, match="at least one person"):
            function([1, 2, 3], [0, 0, 0])
        with pytest.raises(ValueError, match="same length"):
            function([1, 2, 3], [0, 1])
        with pytest.raises(ValueError, match="same length"):
            function([], [])
        with pytest.raises(ValueError, match="finite"):
            function([1, math.nan, 3], [0, 1, 1])
        with pytest.raises(ValueError, match="0 and 1"):
            function([1, 2, 3], [0, 1, 2])
    with pytest.raises(ValueError, match="same length"):
        compare_auc([1, 2, 3, 4], [1, 2, 3], [0, 0, 1, 1])
    with pytest.raises(ValueError, match="level"):
        auc([1, 2, 3, 4], [0, 0, 1, 1], level=1.0)
    with pytest.raises(ValueError, match="level"):
        compare_auc([1, 2, 3, 4], [1, 2, 4, 3], [0, 0, 1, 1], level=0.0)
    with pytest.raises(ValueError, match="method"):
        auc([1, 2, 3, 4], [0, 0, 1, 1], method="exact")  # pyright: ignore[reportArgumentType]


def test_the_assumption_names_the_method_and_the_people() -> None:
    a, _, condition = _sample(9)
    for method in ("logit", "wald"):
        assumption = auc(a, condition, method=method).assumption
        assert f"{method} interval" in assumption
        assert "holds only for people like those of the study" in assumption


def coverage(m: int, n: int, area: float, samples: int = 4000) -> tuple[float, float, float]:
    """Coverage in percent of the logit and the Wald interval, and the share with no interval.

    Scores are normal with equal spread, so the true area is ``Phi(shift / sqrt(2))``.
    """
    shift = math.sqrt(2.0) * NormalDist().inv_cdf(area)
    rng = np.random.default_rng(2114)
    condition = np.arange(m + n) < m
    covered, none = [0, 0], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SmallGroupWarning)
        for _ in range(samples):
            scores = rng.normal(size=m + n) + shift * condition
            try:
                covered[0] += auc(scores, condition).interval.contains(area)
                covered[1] += auc(scores, condition, method="wald").interval.contains(area)
            except UnfittableInput:
                none += 1
    with_interval = samples - none
    return (
        100.0 * covered[0] / with_interval,
        100.0 * covered[1] / with_interval,
        100.0 * none / samples,
    )


@pytest.mark.parametrize(
    ("design", "stated"),
    [
        ((50, 50, 0.80), (95.3, 94.0, 0.0)),
        ((20, 20, 0.80), (95.8, 92.4, 0.0)),
        ((20, 20, 0.95), (96.4, 85.8, 1.8)),
        ((10, 10, 0.90), (97.7, 86.2, 5.0)),
    ],
)
def test_the_coverage_stated_in_the_docs_is_the_simulated_coverage(
    design: tuple[int, int, float], stated: tuple[float, float, float]
) -> None:
    assert coverage(*design) == pytest.approx(stated, abs=0.06)
