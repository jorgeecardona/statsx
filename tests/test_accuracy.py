import math
import warnings
from statistics import NormalDist

import numpy as np
import pytest

from statsx.accuracy import (
    DiagnosticAccuracy,
    PostTestCurve,
    SmallCellWarning,
    TwoByTwo,
    WeightedCountWarning,
    diagnostic_accuracy,
    post_test_probability,
)
from statsx.errors import UnfittableInput
from statsx.proportion import proportion_interval
from statsx.result import Estimate, Interval

# Counts rebuilt from Spitzer et al. (2006): sensitivity 65/73, specificity 731/892.
SPITZER = TwoByTwo(true_positives=65, false_positives=161, false_negatives=8, true_negatives=731)
Z95 = NormalDist().inv_cdf(0.975)


def test_the_worked_example_gives_the_published_likelihood_ratios() -> None:
    result = diagnostic_accuracy(SPITZER)
    assert result.sensitivity.estimate == pytest.approx(65 / 73)
    assert result.specificity.estimate == pytest.approx(731 / 892)
    assert result.lr_positive.estimate == pytest.approx(4.9, abs=0.05)
    assert result.lr_negative.estimate == pytest.approx(0.13, abs=0.005)
    assert result.diagnostic_odds_ratio.estimate == pytest.approx(65 * 731 / (161 * 8))
    assert (result.sensitivity.n, result.specificity.n, result.lr_positive.n) == (73, 892, 965)
    assert result.cautions == ()
    assert result.added_to_cells == 0.0
    assert (result.prevalence, result.ppv, result.npv) == (None, None, None)


def test_the_likelihood_ratio_intervals_match_values_computed_by_hand() -> None:
    # SE(ln LR+) = sqrt(1/65 - 1/73 + 1/161 - 1/892) = 0.082317, exp(1.959964 * SE) = 1.17508.
    # SE(ln LR-) = sqrt(1/8 - 1/73 + 1/731 - 1/892) = 0.333982, exp(1.959964 * SE) = 1.92441.
    # SE(ln DOR) = sqrt(1/65 + 1/161 + 1/8 + 1/731) = 0.384654, exp(1.959964 * SE) = 2.12532.
    result = diagnostic_accuracy(SPITZER)
    assert result.lr_positive.interval.lower == pytest.approx(4.93321 / 1.17508, rel=1e-4)
    assert result.lr_positive.interval.upper == pytest.approx(4.93321 * 1.17508, rel=1e-4)
    assert result.lr_negative.interval.lower == pytest.approx(0.133726 / 1.92441, rel=1e-4)
    assert result.lr_negative.interval.upper == pytest.approx(0.133726 * 1.92441, rel=1e-4)
    assert result.diagnostic_odds_ratio.interval.lower == pytest.approx(36.8905 / 2.12532, rel=1e-4)
    assert result.diagnostic_odds_ratio.interval.upper == pytest.approx(36.8905 * 2.12532, rel=1e-4)


def test_sensitivity_and_specificity_use_proportion_interval() -> None:
    result = diagnostic_accuracy(SPITZER, method="clopper_pearson", level=0.9)
    assert result.sensitivity.interval == (
        proportion_interval(65, 73, method="clopper_pearson", level=0.9).interval
    )
    assert result.specificity.interval == (
        proportion_interval(731, 892, method="clopper_pearson", level=0.9).interval
    )
    assert "clopper_pearson" in result.sensitivity.assumption
    assert result.lr_positive.interval.level == 0.9


def test_the_odds_ratio_is_the_ratio_of_the_two_likelihood_ratios() -> None:
    result = diagnostic_accuracy(SPITZER)
    assert result.diagnostic_odds_ratio.estimate == pytest.approx(
        result.lr_positive.estimate / result.lr_negative.estimate
    )


def test_the_predictive_values_follow_bayes_rule_at_the_given_prevalence() -> None:
    sensitivity, specificity, prevalence = 65 / 73, 731 / 892, 0.1
    result = diagnostic_accuracy(SPITZER, prevalence=prevalence)
    assert result.ppv is not None
    assert result.npv is not None
    assert result.prevalence == prevalence
    assert result.ppv.estimate == pytest.approx(
        sensitivity * prevalence / (sensitivity * prevalence + (1 - specificity) * (1 - prevalence))
    )
    assert result.npv.estimate == pytest.approx(
        specificity
        * (1 - prevalence)
        / (specificity * (1 - prevalence) + (1 - sensitivity) * prevalence)
    )
    assert "prevalence 0.1 taken as known" in result.ppv.assumption


def test_the_predictive_value_intervals_are_the_logit_intervals_of_mercaldo() -> None:
    # Mercaldo, Lau and Zhou (2007), standard logit method, as coded in the R package bdpv:
    # var(logit PPV) = (1 - Se) / (Se n1) + Sp / ((1 - Sp) n0)
    # var(logit NPV) = Se / ((1 - Se) n1) + (1 - Sp) / (Sp n0)
    se, sp, n1, n0, p = 65 / 73, 731 / 892, 73, 892, 0.25
    result = diagnostic_accuracy(SPITZER, prevalence=p)
    assert result.ppv is not None
    assert result.npv is not None

    def expit(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    logit_ppv = math.log(se * p / ((1 - sp) * (1 - p)))
    sd_ppv = math.sqrt((1 - se) / (se * n1) + sp / ((1 - sp) * n0))
    logit_npv = math.log(sp * (1 - p) / ((1 - se) * p))
    sd_npv = math.sqrt(se / ((1 - se) * n1) + (1 - sp) / (sp * n0))
    assert result.ppv.interval.lower == pytest.approx(expit(logit_ppv - Z95 * sd_ppv))
    assert result.ppv.interval.upper == pytest.approx(expit(logit_ppv + Z95 * sd_ppv))
    assert result.npv.interval.lower == pytest.approx(expit(logit_npv - Z95 * sd_npv))
    assert result.npv.interval.upper == pytest.approx(expit(logit_npv + Z95 * sd_npv))


def test_every_estimate_says_it_holds_only_for_people_like_those_of_the_study() -> None:
    result = diagnostic_accuracy(SPITZER, prevalence=0.2)
    assert isinstance(result, DiagnosticAccuracy)
    for estimate in (
        result.sensitivity,
        result.specificity,
        result.lr_positive,
        result.lr_negative,
        result.diagnostic_odds_ratio,
        result.ppv,
        result.npv,
    ):
        assert isinstance(estimate, Estimate)
        assert "holds only for people like those of the study" in estimate.assumption


def test_a_zero_cell_adds_a_half_to_every_cell_and_says_so() -> None:
    table = TwoByTwo(true_positives=20, false_positives=0, false_negatives=10, true_negatives=40)
    with pytest.warns(SmallCellWarning) as caught:
        result = diagnostic_accuracy(table, prevalence=0.3)
    assert ["zero cell" in str(w.message) for w in caught] == [True, False]
    assert result.added_to_cells == 0.5
    assert result.specificity.estimate == 1.0
    assert result.sensitivity.estimate == pytest.approx(20 / 30)
    expected = (20.5 / 31) / (0.5 / 41)
    assert result.lr_positive.estimate == pytest.approx(expected)
    se = math.sqrt(1 / 20.5 - 1 / 31 + 1 / 0.5 - 1 / 41)
    assert result.lr_positive.interval.lower == pytest.approx(expected * math.exp(-Z95 * se))
    assert result.lr_positive.interval.upper == pytest.approx(expected * math.exp(Z95 * se))
    assert result.diagnostic_odds_ratio.estimate == pytest.approx(20.5 * 40.5 / (0.5 * 10.5))
    assert result.ppv is not None
    assert result.ppv.estimate < 1.0
    assert "0.5 added to every cell" in result.lr_positive.assumption
    assert any("zero cell (false_positives)" in line for line in result.cautions)
    for estimate in (result.lr_positive, result.lr_negative, result.diagnostic_odds_ratio):
        assert math.isfinite(estimate.interval.lower)
        assert math.isfinite(estimate.interval.upper)
        assert estimate.interval.contains(estimate.estimate)


def test_a_cell_under_five_warns_and_is_listed_in_the_cautions() -> None:
    table = TwoByTwo(true_positives=30, false_positives=12, false_negatives=4, true_negatives=50)
    with pytest.warns(SmallCellWarning, match="cell under 5"):
        result = diagnostic_accuracy(table)
    assert result.added_to_cells == 0.0
    assert len(result.cautions) == 1
    assert "false_negatives" in result.cautions[0]


def test_small_cells_refuse_raises_for_a_small_or_zero_cell_and_not_for_large_cells() -> None:
    small = TwoByTwo(true_positives=30, false_positives=12, false_negatives=4, true_negatives=50)
    zero = TwoByTwo(true_positives=30, false_positives=12, false_negatives=0, true_negatives=50)
    for table in (small, zero):
        with pytest.raises(UnfittableInput, match="cell under 5"):
            diagnostic_accuracy(table, small_cells="refuse")
    assert diagnostic_accuracy(SPITZER, small_cells="refuse").cautions == ()


def test_no_warning_when_every_cell_is_at_least_five_and_whole() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diagnostic_accuracy(
            TwoByTwo(true_positives=5, false_positives=5, false_negatives=5, true_negatives=5)
        )


def test_weighted_counts_give_the_weighted_estimates_and_a_warning() -> None:
    table = TwoByTwo(
        true_positives=48.75, false_positives=120.75, false_negatives=6.0, true_negatives=548.25
    )
    assert table.is_weighted
    assert not SPITZER.is_weighted
    with pytest.warns(WeightedCountWarning, match="effective sample size"):
        result = diagnostic_accuracy(table)
    assert result.sensitivity.estimate == pytest.approx(48.75 / 54.75)
    assert result.lr_positive.estimate == pytest.approx((48.75 / 54.75) / (120.75 / 669.0))
    assert "weighted counts used as counts" in result.sensitivity.assumption
    assert "weighted counts used as counts" in result.lr_positive.assumption
    assert any("weighted counts" in line for line in result.cautions)
    assert result.sensitivity.interval.contains(result.sensitivity.estimate)


def test_smaller_weighted_counts_with_the_same_shares_widen_every_interval() -> None:
    # Three quarters of each Spitzer count: the same estimates from fewer people.
    fewer = TwoByTwo(
        true_positives=48.75, false_positives=120.75, false_negatives=6.0, true_negatives=548.25
    )
    full = diagnostic_accuracy(SPITZER)
    with pytest.warns(WeightedCountWarning, match="weighted counts"):
        weighted = diagnostic_accuracy(fewer)

    def width(estimate: Estimate) -> float:
        return estimate.interval.upper - estimate.interval.lower

    assert weighted.lr_positive.estimate == pytest.approx(full.lr_positive.estimate)
    assert width(weighted.sensitivity) > width(full.sensitivity)
    assert width(weighted.lr_positive) > width(full.lr_positive)
    assert width(weighted.lr_negative) > width(full.lr_negative)
    assert width(weighted.diagnostic_odds_ratio) > width(full.diagnostic_odds_ratio)


def test_a_table_with_an_empty_reference_group_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="at least one person"):
        diagnostic_accuracy(
            TwoByTwo(true_positives=0, false_positives=3, false_negatives=0, true_negatives=9)
        )
    with pytest.raises(UnfittableInput, match="at least one person"):
        diagnostic_accuracy(
            TwoByTwo(true_positives=4, false_positives=0, false_negatives=2, true_negatives=0)
        )


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
def test_a_negative_or_non_finite_cell_is_refused(value: float) -> None:
    with pytest.raises(UnfittableInput, match="false_negatives"):
        TwoByTwo(true_positives=5, false_positives=5, false_negatives=value, true_negatives=5)


def test_bad_arguments_are_value_errors() -> None:
    with pytest.raises(ValueError, match="level"):
        diagnostic_accuracy(SPITZER, level=1.0)
    with pytest.raises(ValueError, match="prevalence"):
        diagnostic_accuracy(SPITZER, prevalence=0.0)
    with pytest.raises(ValueError, match="prevalence"):
        diagnostic_accuracy(SPITZER, prevalence=1.0)
    with pytest.raises(ValueError, match="method"):
        diagnostic_accuracy(SPITZER, method="wald")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="small_cells"):
        diagnostic_accuracy(SPITZER, small_cells="ignore")  # pyright: ignore[reportArgumentType]


def test_the_table_totals() -> None:
    assert (SPITZER.with_condition, SPITZER.without_condition, SPITZER.total) == (73, 892, 965)


def _binomial_pmf(n: int, p: float) -> np.ndarray:
    k = np.arange(n + 1)
    log_choose = np.array(
        [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k]
    )
    return np.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))


def _coverage(n1: int, n0: int, sensitivity: float, specificity: float) -> tuple[float, ...]:
    """Exact coverage of the 95% intervals of LR+, LR- and the odds ratio, in percent."""
    with_condition, without = _binomial_pmf(n1, sensitivity), _binomial_pmf(n0, specificity)
    truth = (sensitivity / (1 - specificity), (1 - sensitivity) / specificity)
    covered = [0.0, 0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tp in np.flatnonzero(with_condition > 1e-9):
            for tn in np.flatnonzero(without > 1e-9):
                result = diagnostic_accuracy(TwoByTwo(int(tp), n0 - int(tn), n1 - int(tp), int(tn)))
                weight = float(with_condition[tp] * without[tn])
                covered[0] += weight * result.lr_positive.interval.contains(truth[0])
                covered[1] += weight * result.lr_negative.interval.contains(truth[1])
                covered[2] += weight * result.diagnostic_odds_ratio.interval.contains(
                    truth[0] / truth[1]
                )
    return tuple(100.0 * c for c in covered)


@pytest.mark.parametrize(
    ("design", "stated"),
    [
        ((73, 892, 0.90, 0.80), (95.0, 96.5, 96.2)),
        ((20, 20, 0.90, 0.80), (96.1, 95.6, 97.9)),
        ((20, 200, 0.95, 0.99), (94.8, 92.5, 98.3)),
        ((10, 10, 0.95, 0.95), (91.4, 91.4, 98.5)),
    ],
)
def test_the_coverage_stated_in_the_docs_is_the_exact_coverage(
    design: tuple[int, int, float, float], stated: tuple[float, float, float]
) -> None:
    assert _coverage(*design) == pytest.approx(stated, abs=0.06)


def test_the_post_test_probability_follows_bayes_rule_from_the_four_shares() -> None:
    # Bayes' rule written without a likelihood ratio: P(D | +) = Se p / (Se p + (1 - Sp)(1 - p)),
    # P(D | -) = (1 - Se) p / ((1 - Se) p + Sp (1 - p)).
    sensitivity, specificity = 65 / 73, 731 / 892
    grid = np.array([0.01, 0.05, 0.2, 0.5, 0.9])
    result = diagnostic_accuracy(SPITZER)
    positive = post_test_probability(result.lr_positive, grid)
    negative = post_test_probability(result.lr_negative, grid)
    assert isinstance(positive, PostTestCurve)
    assert positive.post_test == pytest.approx(
        sensitivity * grid / (sensitivity * grid + (1 - specificity) * (1 - grid))
    )
    assert negative.post_test == pytest.approx(
        (1 - sensitivity) * grid / ((1 - sensitivity) * grid + specificity * (1 - grid))
    )
    assert positive.post_test[1] == pytest.approx(0.2061, abs=5e-5)  # by hand at p = 0.05
    assert np.array_equal(positive.pre_test, grid)
    assert positive.likelihood_ratio is result.lr_positive
    assert np.all(positive.post_test > grid)
    assert np.all(negative.post_test < grid)


def test_the_post_test_band_is_the_predictive_value_interval_at_each_pre_test() -> None:
    grid = [0.02, 0.1, 0.25, 0.6]
    result = diagnostic_accuracy(SPITZER, level=0.9)
    positive = post_test_probability(result.lr_positive, grid)
    negative = post_test_probability(result.lr_negative, grid)
    assert positive.level == 0.9
    for i, p in enumerate(grid):
        at = diagnostic_accuracy(SPITZER, prevalence=p, level=0.9)
        assert at.ppv is not None
        assert at.npv is not None
        assert positive.post_test[i] == pytest.approx(at.ppv.estimate)
        assert positive.lower[i] == pytest.approx(at.ppv.interval.lower)
        assert positive.upper[i] == pytest.approx(at.ppv.interval.upper)
        assert negative.post_test[i] == pytest.approx(1 - at.npv.estimate)
        assert negative.lower[i] == pytest.approx(1 - at.npv.interval.upper)
        assert negative.upper[i] == pytest.approx(1 - at.npv.interval.lower)


def test_the_band_holds_the_true_curve_exactly_when_the_interval_holds_the_true_ratio() -> None:
    # So the coverage of the whole band is the coverage of the likelihood ratio interval.
    sensitivity, specificity, n1, n0 = 0.9, 0.8, 30, 60
    truth = sensitivity / (1 - specificity)
    grid = np.linspace(0.001, 0.999, 201)
    true_curve = truth * grid / (truth * grid + 1 - grid)
    rng = np.random.default_rng(19)
    inside: list[bool] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(300):
            tp, tn = int(rng.binomial(n1, sensitivity)), int(rng.binomial(n0, specificity))
            ratio = diagnostic_accuracy(TwoByTwo(tp, n0 - tn, n1 - tp, tn)).lr_positive
            band = post_test_probability(ratio, grid)
            held = bool(np.all((band.lower <= true_curve) & (true_curve <= band.upper)))
            assert held == ratio.interval.contains(truth)
            inside.append(held)
    assert 0 < sum(inside) < len(inside)


def test_the_post_test_assumption_says_what_the_band_leaves_out() -> None:
    curve = post_test_probability(diagnostic_accuracy(SPITZER).lr_positive, 0.3)
    assert curve.post_test.shape == (1,)
    assert "pre-test probability taken as known" in curve.assumption
    assert "holds only for people like those of the study" in curve.assumption


def test_a_ratio_of_zero_or_infinity_gives_a_probability_of_zero_or_one() -> None:
    ratio = Estimate(2.0, Interval(0.0, math.inf, 0.95), 10, "made up")
    curve = post_test_probability(ratio, [0.1, 0.5])
    assert curve.lower.tolist() == [0.0, 0.0]
    assert curve.upper.tolist() == [1.0, 1.0]
    assert curve.post_test == pytest.approx([2 / 11, 2 / 3])


def test_post_test_probability_has_no_default_and_refuses_bad_input() -> None:
    ratio = diagnostic_accuracy(SPITZER).lr_positive
    with pytest.raises(TypeError):
        post_test_probability(ratio)  # pyright: ignore[reportCallIssue]
    for bad in ([], [0.0, 0.5], [0.5, 1.0], [math.nan], [[0.2, 0.3]]):
        with pytest.raises(ValueError, match="pre_test"):
            post_test_probability(ratio, bad)
    for estimate, lower in ((-1.0, -2.0), (math.nan, 0.0), (1.0, -0.5)):
        with pytest.raises(UnfittableInput, match="at least 0"):
            post_test_probability(Estimate(estimate, Interval(lower, 3.0, 0.95), 5, "x"), 0.5)
