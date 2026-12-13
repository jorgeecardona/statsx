"""``paired_t_test`` (CO-19): scipy.stats references, exact closed forms, and the swap rule.

The scipy values are from ``scipy.stats.ttest_1samp`` on the differences (``ttest_rel`` agrees) with
its confidence interval. With 1 or 2 degrees of freedom the t tail has a closed form, which is
the exact reference: ``2 / pi * atan(1 / |t|)`` for 1, and ``2 / (s (s + |t|))`` with
``s = sqrt(t^2 + 2)`` for 2.
"""

import math
import warnings

import numpy as np
import pytest

from statsx.errors import UnfittableInput
from statsx.paired import PairedTest, PairedTTest, paired_t_test

TTEST_A = [0.293, 1.346, 1.042, 1.024, 1.919, -0.906, -0.327, -1.021, 0.192, 1.299, 0.278, 0.796, -1.611, 0.447, -0.607, 2.075, 1.187, 1.249, 0.242, 0.913, 0.958, -0.044]  # fmt: skip
TTEST_B = [-0.497, -0.115, -0.605, -0.594, -0.283, -0.728, 0.766, -1.596, 0.824, -0.626, -0.546, -1.351, -0.144, -0.248, 0.191, -0.534, 0.094, 1.82, 0.409, -0.574, 0.953, -0.129]  # fmt: skip
# (t, df, p, interval lower, interval upper) at 95%
SCIPY = {
    "two-sided": (2.6094013582354454, 21.0, 0.01637517029376396, 0.13157285632587157, 1.1645180527650378),
    "greater": (2.6094013582354454, 21.0, 0.00818758514688198, 0.22069854101327752, math.inf),
    "less": (2.6094013582354454, 21.0, 0.991812414853118, -math.inf, 1.0753923680776318),
}  # fmt: skip
FAR_A = [10.0 + 0.01 * i for i in range(30)]
FAR_B = [0.011 * ((i * 7) % 5) for i in range(30)]
FAR = (628.9009831510853, 1.6309329325712464e-61)


@pytest.mark.parametrize("alternative", sorted(SCIPY))
def test_the_statistic_p_value_and_interval_match_scipy_stats(alternative: str) -> None:
    t, df, p, lower, upper = SCIPY[alternative]
    result = paired_t_test(TTEST_A, TTEST_B, alternative=alternative)  # type: ignore[arg-type]
    assert isinstance(result, PairedTTest)
    assert isinstance(result, PairedTest)
    assert result.statistic == pytest.approx(t, rel=1e-12)
    assert result.df == df
    assert result.p_value == pytest.approx(p, rel=1e-10, abs=0.0)
    assert result.n == 22
    assert result.alternative == alternative
    assert result.test == "paired t test"
    interval = result.difference.interval
    assert (
        interval.lower == pytest.approx(lower, rel=1e-10, abs=0.0)
        if math.isfinite(lower)
        else interval.lower == lower
    )
    assert (
        interval.upper == pytest.approx(upper, rel=1e-10, abs=0.0)
        if math.isfinite(upper)
        else interval.upper == upper
    )
    assert interval.level == 0.95
    assert result.difference.estimate == pytest.approx(
        np.mean(np.array(TTEST_A) - np.array(TTEST_B))
    )


def test_a_far_tail_p_value_keeps_its_digits() -> None:
    result = paired_t_test(FAR_A, FAR_B)
    assert result.statistic == pytest.approx(FAR[0], rel=1e-12)
    assert result.p_value == pytest.approx(FAR[1], rel=1e-9, abs=0.0)
    assert 0.0 < result.p_value < 1e-60


def test_with_two_pairs_the_p_value_is_the_cauchy_tail() -> None:
    result = paired_t_test([3.0, 9.0], [1.0, 2.0])  # d = (2, 7): mean 4.5, sd = 5 / sqrt(2)
    t = 4.5 / (5.0 / math.sqrt(2.0) / math.sqrt(2.0))
    assert result.df == 1.0
    assert result.statistic == pytest.approx(t, rel=1e-13)
    assert result.p_value == pytest.approx(2.0 / math.pi * math.atan(1.0 / t), rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, 40.0, 3000.0])
def test_with_three_pairs_the_p_value_is_the_closed_form_of_two_degrees_of_freedom(
    scale: float,
) -> None:
    a = [scale * 1.0 + 0.5, scale * 1.0 - 0.25, scale * 1.0 + 0.1]
    result = paired_t_test(a, [0.0, 0.0, 0.0])
    t = abs(result.statistic)
    root = math.sqrt(t * t + 2.0)
    assert result.df == 2.0
    assert result.p_value == pytest.approx(2.0 / (root * (root + t)), rel=1e-12)


def test_swapping_a_and_b_gives_the_same_two_sided_p_value_and_swaps_the_one_sided_ones() -> None:
    forward = paired_t_test(FAR_A, FAR_B)
    backward = paired_t_test(FAR_B, FAR_A)
    assert backward.p_value == pytest.approx(forward.p_value, rel=1e-12, abs=0.0)
    assert backward.statistic == pytest.approx(-forward.statistic, rel=1e-13)
    for ours, theirs in (("greater", "less"), ("less", "greater")):
        one = paired_t_test(TTEST_A, TTEST_B, alternative=ours)  # type: ignore[arg-type]
        other = paired_t_test(TTEST_B, TTEST_A, alternative=theirs)  # type: ignore[arg-type]
        assert one.p_value == pytest.approx(other.p_value, rel=1e-12, abs=0.0)
    far_one = paired_t_test(FAR_A, FAR_B, alternative="greater")
    assert far_one.p_value == pytest.approx(FAR[1] / 2.0, rel=1e-9, abs=0.0)


def test_the_interval_level_and_the_one_sided_intervals_follow_the_alternative() -> None:
    wide = paired_t_test(TTEST_A, TTEST_B, level=0.99).difference.interval
    narrow = paired_t_test(TTEST_A, TTEST_B, level=0.9).difference.interval
    assert wide.lower < narrow.lower < narrow.upper < wide.upper
    assert (
        paired_t_test(TTEST_A, TTEST_B, alternative="greater").difference.interval.upper == math.inf
    )
    assert (
        paired_t_test(TTEST_A, TTEST_B, alternative="less").difference.interval.lower == -math.inf
    )


def test_a_p_value_is_never_above_one_and_no_warning_is_raised() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centred = paired_t_test([1.0, -1.0, 2.0, -2.0], [0.0, 0.0, 0.0, 0.0])
    assert 0.9 < centred.p_value <= 1.0
    assert centred.statistic == 0.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: paired_t_test([1.0], [2.0]),
        lambda: paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0]),
        lambda: paired_t_test([], []),
        lambda: paired_t_test([1.0, float("nan")], [1.0, 2.0]),
        lambda: paired_t_test([1.0, 2.0], [0.0, 1.0], alternative="both"),  # pyright: ignore[reportArgumentType]
        lambda: paired_t_test([1.0, 2.0], [0.0, 5.0], level=1.0),
    ],
)
def test_bad_input_is_refused(call: object) -> None:
    with pytest.raises(ValueError, match=r"."):
        call()  # type: ignore[operator]


def test_equal_differences_have_no_spread_and_are_refused() -> None:
    with pytest.raises(UnfittableInput, match="all equal"):
        paired_t_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
