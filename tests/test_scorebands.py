import math
import warnings
from statistics import NormalDist

import numpy as np
import pytest

from statsx.accuracy import (
    SmallCellWarning,
    TwoByTwo,
    WeightedCountWarning,
    diagnostic_accuracy,
    post_test_probability,
)
from statsx.calibration import fit_isotonic
from statsx.errors import UnfittableInput
from statsx.scorebands import BandLikelihoodRatios, ScoreBands, band_likelihood_ratios

# Made-up counts of a questionnaire in five bands; band 3 goes the wrong way.
WITH = (6.0, 12.0, 5.0, 30.0, 45.0)
WITHOUT = (400.0, 250.0, 120.0, 80.0, 50.0)
BANDS = ScoreBands(WITH, WITHOUT)
Z95 = NormalDist().inv_cdf(0.975)


def test_each_ratio_is_the_share_of_the_band_with_the_condition_over_the_share_without() -> None:
    result = band_likelihood_ratios(BANDS)
    assert isinstance(result, BandLikelihoodRatios)
    n1, n0 = 98.0, 900.0
    assert (BANDS.total_with_condition, BANDS.total_without_condition) == (n1, n0)
    for estimate, a, b in zip(result.ratios, WITH, WITHOUT, strict=True):
        assert estimate.estimate == pytest.approx((a / n1) / (b / n0))
        assert estimate.n == 998
    # By hand for band 4: (30/98) / (80/900) = 3.44388, SE = sqrt(1/30 - 1/98 + 1/80 - 1/900)
    # = sqrt(0.0345181) = 0.185790, exp(1.959964 * SE) = 1.43928.
    fourth = result.ratios[3]
    assert fourth.estimate == pytest.approx(3.44388, rel=1e-5)
    assert fourth.interval.lower == pytest.approx(3.44388 / 1.43928, rel=1e-4)
    assert fourth.interval.upper == pytest.approx(3.44388 * 1.43928, rel=1e-4)
    assert result.added_to_cells == (0.0,) * 5
    assert result.cautions == ()
    assert (result.monotone, result.monotone_ratios, result.pooled) == (None, None, None)
    assert BANDS.labels == ("band 1", "band 2", "band 3", "band 4", "band 5")


def test_a_band_ratio_is_the_positive_ratio_of_the_table_band_against_the_rest() -> None:
    result = band_likelihood_ratios(BANDS, level=0.9)
    for estimate, a, b in zip(result.ratios, WITH, WITHOUT, strict=True):
        table = TwoByTwo(a, b, 98.0 - a, 900.0 - b)
        expected = diagnostic_accuracy(table, level=0.9).lr_positive
        assert estimate.estimate == pytest.approx(expected.estimate)
        assert estimate.interval.lower == pytest.approx(expected.interval.lower)
        assert estimate.interval.upper == pytest.approx(expected.interval.upper)
        assert estimate.interval.level == 0.9


def test_two_bands_give_the_two_likelihood_ratios_of_the_2x2_table() -> None:
    table = TwoByTwo(true_positives=65, false_positives=161, false_negatives=8, true_negatives=731)
    result = band_likelihood_ratios(ScoreBands((8.0, 65.0), (731.0, 161.0)))
    whole = diagnostic_accuracy(table)
    for got, expected in zip(result.ratios, (whole.lr_negative, whole.lr_positive), strict=True):
        assert got.estimate == pytest.approx(expected.estimate)
        assert got.interval.lower == pytest.approx(expected.interval.lower)
        assert got.interval.upper == pytest.approx(expected.interval.upper)


def test_the_assumption_says_one_band_and_people_like_those_of_the_study() -> None:
    for estimate in band_likelihood_ratios(BANDS).ratios:
        assert "interval for this band alone" in estimate.assumption
        assert "holds only for people like those of the study" in estimate.assumption


def test_a_zero_count_adds_a_half_to_the_four_cells_of_that_band_only() -> None:
    bands = ScoreBands((0.0, 10.0, 20.0), (40.0, 30.0, 10.0))
    with pytest.warns(SmallCellWarning) as caught:
        result = band_likelihood_ratios(bands)
    assert ["zero count" in str(w.message) for w in caught] == [True, False]
    assert result.added_to_cells == (0.5, 0.0, 0.0)
    expected = (0.5 / 31.0) / (40.5 / 81.0)
    se = math.sqrt(1 / 0.5 - 1 / 31.0 + 1 / 40.5 - 1 / 81.0)
    first = result.ratios[0]
    assert first.estimate == pytest.approx(expected)
    assert first.interval.lower == pytest.approx(expected * math.exp(-Z95 * se))
    assert first.interval.upper == pytest.approx(expected * math.exp(Z95 * se))
    assert "0.5 added to the four cells of this band" in first.assumption
    assert "0.5 added" not in result.ratios[1].assumption
    assert result.ratios[1].estimate == pytest.approx((10 / 30) / (30 / 80))
    assert any("zero count (band 1)" in line for line in result.cautions)


def test_a_count_under_five_warns_or_is_refused() -> None:
    bands = ScoreBands((3.0, 10.0, 20.0), (40.0, 30.0, 10.0))
    with pytest.warns(SmallCellWarning, match="count under 5"):
        result = band_likelihood_ratios(bands)
    assert result.added_to_cells == (0.0, 0.0, 0.0)
    assert len(result.cautions) == 1
    assert "band 1" in result.cautions[0]
    with pytest.raises(UnfittableInput, match="count under 5"):
        band_likelihood_ratios(bands, small_cells="refuse")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert band_likelihood_ratios(BANDS, small_cells="refuse").cautions == ()


def test_weighted_counts_warn() -> None:
    bands = ScoreBands((7.5, 10.0), (40.0, 30.25))
    assert bands.is_weighted
    assert not BANDS.is_weighted
    with pytest.warns(WeightedCountWarning, match="effective sample size"):
        result = band_likelihood_ratios(bands)
    assert result.ratios[0].estimate == pytest.approx((7.5 / 17.5) / (40.0 / 70.25))
    assert "weighted counts used as counts" in result.ratios[0].assumption


def test_an_empty_band_or_a_missing_class_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="nobody is in band 2"):
        band_likelihood_ratios(ScoreBands((5.0, 0.0, 9.0), (20.0, 0.0, 6.0)))
    with pytest.raises(UnfittableInput, match="at least one person"):
        band_likelihood_ratios(ScoreBands((0.0, 0.0), (20.0, 6.0)))
    with pytest.raises(UnfittableInput, match="at least one person"):
        band_likelihood_ratios(ScoreBands((5.0, 9.0), (0.0, 0.0)))


def _expand(bands: ScoreBands) -> tuple[list[float], list[int]]:
    """One row per person: the band position as the score, and the condition."""
    scores: list[float] = []
    outcome: list[int] = []
    for j, (a, b) in enumerate(zip(bands.with_condition, bands.without_condition, strict=True)):
        scores += [float(j)] * int(a + b)
        outcome += [1] * int(a) + [0] * int(b)
    return scores, outcome


def test_the_monotone_ratios_pool_the_band_that_goes_the_wrong_way() -> None:
    plain = band_likelihood_ratios(BANDS)
    assert plain.ratios[2].estimate < plain.ratios[1].estimate
    result = band_likelihood_ratios(BANDS, monotone="increasing")
    assert result.pooled == ((0,), (1, 2), (3,), (4,))
    assert result.monotone_ratios is not None
    pooled = (17 / 98) / (370 / 900)
    assert result.monotone_ratios == pytest.approx(
        (
            plain.ratios[0].estimate,
            pooled,
            pooled,
            plain.ratios[3].estimate,
            plain.ratios[4].estimate,
        )
    )
    assert list(result.monotone_ratios) == sorted(result.monotone_ratios)
    assert [e.estimate for e in result.ratios] == [e.estimate for e in plain.ratios]


@pytest.mark.parametrize("seed", range(8))
def test_the_monotone_ratios_match_isotonic_regression_of_the_condition_on_the_band(
    seed: int,
) -> None:
    # fit_isotonic is another implementation (Rust) of pool adjacent violators. With theta the
    # fitted share with the condition, LR = theta / (1 - theta) * n0 / n1.
    rng = np.random.default_rng(seed)
    bands = ScoreBands(
        tuple(float(c) for c in rng.integers(1, 30, size=7)),
        tuple(float(c) for c in rng.integers(1, 30, size=7)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = band_likelihood_ratios(bands, monotone="increasing")
    assert result.monotone_ratios is not None
    assert result.pooled is not None
    theta = fit_isotonic(*_expand(bands)).values
    n1, n0 = bands.total_with_condition, bands.total_without_condition
    assert result.monotone_ratios == pytest.approx(theta / (1 - theta) * n0 / n1)
    assert [j for group in result.pooled for j in group] == list(range(7))


def test_decreasing_is_increasing_on_the_bands_in_reverse_order() -> None:
    mirrored = ScoreBands(WITH[::-1], WITHOUT[::-1])
    up = band_likelihood_ratios(BANDS, monotone="increasing")
    down = band_likelihood_ratios(mirrored, monotone="decreasing")
    assert up.monotone_ratios is not None
    assert down.monotone_ratios is not None
    assert down.monotone_ratios == up.monotone_ratios[::-1]
    assert down.pooled == ((0,), (1,), (2, 3), (4,))
    assert down.monotone == "decreasing"


def test_a_monotone_ratio_can_be_zero_or_infinite_and_gets_no_half() -> None:
    bands = ScoreBands((0.0, 10.0, 20.0), (40.0, 30.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = band_likelihood_ratios(bands, monotone="increasing")
    assert result.monotone_ratios == (0.0, pytest.approx((10 / 30) / (30 / 70)), math.inf)
    assert all(math.isfinite(e.estimate) and e.estimate > 0 for e in result.ratios)


def test_from_scores_puts_a_score_equal_to_a_cut_in_the_band_above() -> None:
    scores = [0, 4, 5, 5, 9, 10, 15, 3, 5, 10, 21]
    condition = [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1]
    bands = ScoreBands.from_scores(scores, condition, [5, 10])
    assert bands.labels == ("< 5", "5 to < 10", ">= 10")
    assert bands.with_condition == (0.0, 2.0, 3.0)
    assert bands.without_condition == (3.0, 2.0, 1.0)
    as_bool = ScoreBands.from_scores(scores, [bool(c) for c in condition], [5, 10])
    assert as_bool == bands


def test_a_band_ratio_goes_into_post_test_probability() -> None:
    ratio = band_likelihood_ratios(BANDS).ratios[4]
    curve = post_test_probability(ratio, [0.1])
    odds = 0.1 / 0.9 * ratio.estimate
    assert curve.post_test[0] == pytest.approx(odds / (1 + odds))


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 bands"):
        ScoreBands((5.0,), (6.0,))
    with pytest.raises(ValueError, match="one count per band"):
        ScoreBands((5.0, 2.0), (6.0,))
    with pytest.raises(ValueError, match="one label per band"):
        ScoreBands((5.0, 2.0), (6.0, 3.0), ("low",))
    for value in (-1.0, math.nan, math.inf):
        with pytest.raises(UnfittableInput, match="with_condition"):
            ScoreBands((5.0, value), (6.0, 3.0))
    with pytest.raises(ValueError, match="level"):
        band_likelihood_ratios(BANDS, level=0.0)
    with pytest.raises(ValueError, match="monotone"):
        band_likelihood_ratios(BANDS, monotone="up")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="small_cells"):
        band_likelihood_ratios(BANDS, small_cells="no")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="strictly increasing"):
        ScoreBands.from_scores([1, 2], [0, 1], [5, 5])
    with pytest.raises(ValueError, match="cuts"):
        ScoreBands.from_scores([1, 2], [0, 1], [])
    with pytest.raises(ValueError, match="same length"):
        ScoreBands.from_scores([1, 2, 3], [0, 1], [2])
    with pytest.raises(ValueError, match="finite"):
        ScoreBands.from_scores([1, math.nan], [0, 1], [2])
    with pytest.raises(ValueError, match="0 and 1"):
        ScoreBands.from_scores([1, 2], [0, 2], [2])
