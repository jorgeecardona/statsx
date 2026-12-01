"""ROC points and the area under the ROC curve of a score, against a reference.

``roc_curve(scores, condition)`` returns the ROC points: for each cut, the people at or above
it, with and without the condition. ``auc(scores, condition)`` returns the area under the curve
as an ``Estimate`` with an interval. ``compare_auc(scores_a, scores_b, condition)`` tests the
difference of the areas of two scores measured on the same people.

A higher score must mean that the condition is more likely. If your score goes the other way,
pass ``-scores``.

The area. With ``X_i`` the scores of the ``m`` people with the condition and ``Y_j`` the scores
of the ``n`` people without it, the area is the mean of ``psi(X_i, Y_j)`` over all pairs, where
``psi`` is 1 when ``X > Y``, 1/2 when ``X = Y`` and 0 when ``X < Y``. It estimates the chance
that a person with the condition has the higher score, with a tie counted as a half. It is the
Mann-Whitney statistic divided by ``m * n``, and the area under the ROC points joined by
straight lines.

The variance (DeLong et al. 1988). ``V10(X_i)`` is the mean of ``psi(X_i, Y_j)`` over ``j``,
and ``V01(Y_j)`` the mean over ``i``. With ``S10`` the sample variance of the ``V10`` (divisor
``m - 1``) and ``S01`` that of the ``V01`` (divisor ``n - 1``), the variance of the area is
``S10 / m + S01 / n``. For two scores on the same people, ``S10`` and ``S01`` are 2x2
covariance matrices, and ``S = S10 / m + S01 / n`` is the covariance matrix of the two areas.

The ``V10`` and ``V01`` come from midranks (Sun and Xu 2014), in ``O(N log N)``:
``V10(X_i) = (T_Z(X_i) - T_X(X_i)) / n`` and ``V01(Y_j) = 1 - (T_Z(Y_j) - T_Y(Y_j)) / m``, with
``T_Z`` the midrank among all people, ``T_X`` among those with the condition and ``T_Y`` among
those without.

The interval of the area, with ``se`` the square root of the variance:

- ``"logit"`` (default): ``logit(area) -/+ z * se / (area * (1 - area))``, transformed back. It
  stays inside (0, 1).
- ``"wald"``: ``area -/+ z * se``, cut to [0, 1]. This is the interval of DeLong et al. (1988).

Qin and Hotilovac (2008) compare such intervals by simulation. Coverage in 4,000 simulated
samples from two normal distributions with equal spread, at 95% (a test checks each number).
"No interval" is the share of samples where the two groups did not overlap. The coverage is
among the other samples:

| With | Without | True area | logit | wald | No interval |
|---|---|---|---|---|---|
| 50 | 50 | 0.80 | 95.3% | 94.0% | 0.0% |
| 20 | 20 | 0.80 | 95.8% | 92.4% | 0.0% |
| 20 | 20 | 0.95 | 96.4% | 85.8% | 1.8% |
| 10 | 10 | 0.90 | 97.7% | 86.2% | 5.0% |

Where the interval is poor or missing:

- No overlap. When every person with the condition scores above every person without it (or
  below), the area is 1 (or 0) and the variance estimate is 0. Neither method has an interval
  then. ``auc`` raises ``UnfittableInput`` and never returns an interval of zero width.
  ``roc_curve(...).area`` still gives the area.
- Small groups. The variance is a large-sample estimate. A group under ``SMALL_GROUP`` people
  gives a ``SmallGroupWarning``. 10 is a convention and not a proven limit.
- Area near 1. The Wald interval holds the true area too rarely (86% in the table above),
  and the logit interval is wider than it needs to be.

The paired comparison (DeLong et al. 1988). ``z = (area_a - area_b) / sqrt(S_aa + S_bb -
2 S_ab)``, with a two-sided p-value from the normal distribution. The interval of the
difference is ``difference -/+ z * se``. When the variance of the difference is 0, for example
when both scores put everyone in the same order, there is no test and ``compare_auc`` raises
``UnfittableInput``.

References:
    DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under
    two or more correlated receiver operating characteristic curves: a nonparametric approach.
    *Biometrics* 44(3):837-845. https://doi.org/10.2307/2531595.

    Sun, X., & Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas
    under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*
    21(11):1389-1393. https://doi.org/10.1109/LSP.2014.2337313.

    Qin, G., & Hotilovac, L. (2008). Comparison of non-parametric confidence intervals for the
    area under the ROC curve of a continuous-scale diagnostic test. *Statistical Methods in
    Medical Research* 17(2):207-221. https://doi.org/10.1177/0962280207087173.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx._arrays import as_scores_and_condition
from statsx._ranks import mann_whitney_u, midranks
from statsx.accuracy import TwoByTwo
from statsx.errors import UnfittableInput
from statsx.result import Estimate, Interval

AucMethod = Literal["logit", "wald"]

SMALL_GROUP = 10
"""A group under this many people gives a ``SmallGroupWarning``. A convention."""

_MIN_GROUP = 2
_SAME_PEOPLE = "holds only for people like those of the study"


class SmallGroupWarning(UserWarning):
    """A group has fewer than ``SMALL_GROUP`` people; the interval of the area is approximate."""


@dataclass(frozen=True, slots=True)
class RocCurve:
    """The ROC points of a score: one per cut, highest cut first.

    Point ``k`` is the yes/no test "positive when the score is at least ``thresholds[k]``". The
    first point has an infinite threshold and nobody positive.

    Args:
        thresholds: Infinity, then each distinct score from the highest to the lowest.
        true_positives: People with the condition whose score is at least the threshold.
        false_positives: People without the condition whose score is at least the threshold.
        with_condition: The number of people with the condition.
        without_condition: The number of people without the condition.
    """

    thresholds: npt.NDArray[np.float64]
    true_positives: npt.NDArray[np.int64]
    false_positives: npt.NDArray[np.int64]
    with_condition: int
    without_condition: int

    @property
    def sensitivity(self) -> npt.NDArray[np.float64]:
        """Return the share of people with the condition who are positive, per point."""
        return self.true_positives / self.with_condition

    @property
    def specificity(self) -> npt.NDArray[np.float64]:
        """Return the share of people without the condition who are negative, per point."""
        return 1.0 - self.false_positives / self.without_condition

    @property
    def area(self) -> float:
        """Return the area under the points joined by straight lines."""
        height = (self.true_positives[1:] + self.true_positives[:-1]) / 2.0
        width = np.diff(self.false_positives)
        return float(np.sum(height * width)) / (self.with_condition * self.without_condition)

    def table(self, threshold: float) -> TwoByTwo:
        """Return the 2x2 table of "positive when the score is at least ``threshold``".

        Pass it to ``statsx.accuracy.diagnostic_accuracy`` for sensitivity, specificity and
        likelihood ratios at that cut, with intervals. A cut chosen from the same data because
        it gives the best numbers gives numbers that are too good.
        """
        if math.isnan(threshold):
            raise ValueError("threshold must not be NaN")
        at_or_above = int(np.count_nonzero(self.thresholds[1:] >= threshold))
        tp = int(self.true_positives[at_or_above])
        fp = int(self.false_positives[at_or_above])
        return TwoByTwo(tp, fp, self.with_condition - tp, self.without_condition - fp)


@dataclass(frozen=True, slots=True)
class AucComparison:
    """The areas of two scores on the same people, and the test of their difference.

    Args:
        area_a: Area under the ROC curve of the first score.
        area_b: Area of the second score.
        difference: ``area_a - area_b`` with its interval.
        statistic: The z statistic, ``difference`` over its standard error.
        p_value: Two-sided p-value of "the two areas are equal".
    """

    area_a: float
    area_b: float
    difference: Estimate
    statistic: float
    p_value: float


def _groups(
    scores: npt.ArrayLike, condition: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the scores of the people with the condition and of the people without it."""
    values, present = as_scores_and_condition(scores, condition)
    with_condition, without = values[present], values[~present]
    if with_condition.size == 0 or without.size == 0:
        raise UnfittableInput(
            "need at least one person with the condition and one without, got "
            f"{with_condition.size} and {without.size}"
        )
    return with_condition, without


def _placements(
    with_condition: npt.NDArray[np.float64], without: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return ``V10`` and ``V01`` of DeLong et al. (1988), by the midranks of Sun and Xu (2014)."""
    m, n = with_condition.size, without.size
    pooled = midranks(np.concatenate([with_condition, without]))
    v10 = (pooled[:m] - midranks(with_condition)) / n
    v01 = 1.0 - (pooled[m:] - midranks(without)) / m
    return v10, v01


def _check_groups(m: int, n: int) -> None:
    """Raise when a group is under 2 people; warn when one is under ``SMALL_GROUP``."""
    if min(m, n) < _MIN_GROUP:
        raise UnfittableInput(
            f"the variance of the area needs at least 2 people in each group, got {m} with the "
            f"condition and {n} without"
        )
    if min(m, n) < SMALL_GROUP:
        warnings.warn(
            f"group under {SMALL_GROUP} people ({m} with the condition, {n} without): the "
            "variance of the area is a large-sample estimate and the interval can miss its level",
            SmallGroupWarning,
            stacklevel=3,
        )


def roc_curve(scores: npt.ArrayLike, condition: npt.ArrayLike) -> RocCurve:
    """Return the ROC points of a score, one per distinct score.

    People with the same score are on one point, so ties need no rule.

    Args:
        scores: One finite score per person. A higher score means the condition is more likely.
        condition: True or 1 for a person with the condition, False or 0 without.

    Raises:
        UnfittableInput: If nobody has the condition, or nobody is without it.
        ValueError: If the arrays are not 1-D, differ in length or are empty, a score is not
            finite, or ``condition`` has a value other than 0 and 1.
    """
    with_condition, without = _groups(scores, condition)
    distinct = np.unique(np.concatenate([with_condition, without]))[::-1]
    ascending = distinct[::-1]
    true_positives = with_condition.size - np.searchsorted(np.sort(with_condition), ascending)
    false_positives = without.size - np.searchsorted(np.sort(without), ascending)
    return RocCurve(
        thresholds=np.concatenate([[math.inf], distinct]),
        true_positives=np.concatenate([[0], true_positives[::-1]]).astype(np.int64),
        false_positives=np.concatenate([[0], false_positives[::-1]]).astype(np.int64),
        with_condition=int(with_condition.size),
        without_condition=int(without.size),
    )


def auc(
    scores: npt.ArrayLike,
    condition: npt.ArrayLike,
    *,
    level: float = 0.95,
    method: AucMethod = "logit",
) -> Estimate:
    """Return the area under the ROC curve with an interval.

    The area is the chance that a person with the condition has a higher score than a person
    without it, with a tie counted as a half. The variance is that of DeLong et al. (1988). See
    the module notes for the coverage of the two intervals.

    Args:
        scores: One finite score per person. A higher score means the condition is more likely.
        condition: True or 1 for a person with the condition, False or 0 without.
        level: Interval coverage in (0, 1).
        method: ``"logit"`` (default) or ``"wald"``.

    Raises:
        UnfittableInput: If a group has fewer than 2 people, or the two groups do not overlap
            (the area is 0 or 1 and the variance estimate is 0, so there is no interval).
        ValueError: If ``level`` is not in (0, 1), ``method`` is unknown, or the arrays are not
            as ``roc_curve`` needs them.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if method not in get_args(AucMethod):
        raise ValueError(f"method must be 'logit' or 'wald', got {method!r}")
    with_condition, without = _groups(scores, condition)
    m, n = int(with_condition.size), int(without.size)
    _check_groups(m, n)
    area = mann_whitney_u(without, with_condition) / (m * n)
    if area in (0.0, 1.0):
        raise UnfittableInput(
            f"the two groups do not overlap: the area is {area:g} and the variance estimate is "
            "0, so there is no interval; roc_curve(...).area gives the area"
        )
    v10, v01 = _placements(with_condition, without)
    se = math.sqrt(float(np.var(v10, ddof=1)) / m + float(np.var(v01, ddof=1)) / n)
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    if method == "logit":
        center, half = math.log(area / (1.0 - area)), z * se / (area * (1.0 - area))
        lower = 1.0 / (1.0 + math.exp(-(center - half)))
        upper = 1.0 / (1.0 + math.exp(-(center + half)))
    else:
        lower, upper = max(0.0, area - z * se), min(1.0, area + z * se)
    assumption = (
        "people are independent; a higher score means the condition is more likely; DeLong "
        f"variance, large samples; {method} interval; {_SAME_PEOPLE}"
    )
    return Estimate(area, Interval(lower, upper, level), m + n, assumption)


def compare_auc(
    scores_a: npt.ArrayLike,
    scores_b: npt.ArrayLike,
    condition: npt.ArrayLike,
    *,
    level: float = 0.95,
) -> AucComparison:
    """Return the test of the difference of the areas of two scores on the same people.

    Row ``i`` of ``scores_a``, ``scores_b`` and ``condition`` is one person. The test is that
    of DeLong et al. (1988): it uses the covariance of the two areas, so it is not valid for
    two scores measured on different people.

    Args:
        scores_a: The first score of each person. A higher score means the condition is more
            likely.
        scores_b: The second score of each person, in the same direction.
        condition: True or 1 for a person with the condition, False or 0 without.
        level: Coverage of the interval of the difference, in (0, 1).

    Raises:
        UnfittableInput: If a group has fewer than 2 people, or the variance of the difference
            is 0 (for example both scores put everyone in the same order).
        ValueError: If ``level`` is not in (0, 1), or the arrays are not as ``roc_curve`` needs
            them.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    values_b, present = as_scores_and_condition(scores_b, condition)
    with_a, without_a = _groups(scores_a, condition)
    with_b, without_b = values_b[present], values_b[~present]
    m, n = int(with_a.size), int(without_a.size)
    _check_groups(m, n)
    v10_a, v01_a = _placements(with_a, without_a)
    v10_b, v01_b = _placements(with_b, without_b)
    covariance = np.cov(v10_a, v10_b, ddof=1) / m + np.cov(v01_a, v01_b, ddof=1) / n
    variance = float(covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1])
    area_a = mann_whitney_u(without_a, with_a) / (m * n)
    area_b = mann_whitney_u(without_b, with_b) / (m * n)
    difference = area_a - area_b
    if variance <= 1e-12 * max(float(covariance[0, 0]), float(covariance[1, 1]), 1e-300):
        raise UnfittableInput(
            "the variance of the difference of the two areas is 0, so there is no test: the two "
            f"scores order the people the same way, or neither group overlaps (areas {area_a:g} "
            f"and {area_b:g})"
        )
    se = math.sqrt(variance)
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    statistic = difference / se
    interval = Interval(max(-1.0, difference - z * se), min(1.0, difference + z * se), level)
    assumption = (
        "people are independent; both scores are from the same people; DeLong covariance, large "
        f"samples; Wald interval; {_SAME_PEOPLE}"
    )
    return AucComparison(
        area_a=area_a,
        area_b=area_b,
        difference=Estimate(difference, interval, m + n, assumption),
        statistic=statistic,
        p_value=math.erfc(abs(statistic) / math.sqrt(2.0)),
    )
