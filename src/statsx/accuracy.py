"""Accuracy of a yes/no test against a reference, from a 2x2 table.

``diagnostic_accuracy(TwoByTwo(...))`` returns sensitivity, specificity, both likelihood ratios
and the diagnostic odds ratio, each an ``Estimate`` with an interval. With ``prevalence=...`` it
also returns the positive and negative predictive value at that prevalence.
``post_test_probability(likelihood_ratio, pre_test)`` returns the probability of the condition
after one test result, over the pre-test probabilities you give, with a band.

The formulas, with TP, FP, FN, TN the four cells, ``n1 = TP + FN`` the people with the condition
and ``n0 = FP + TN`` the people without it:

- Sensitivity ``TP / n1`` and specificity ``TN / n0``: intervals from
  ``statsx.proportion.proportion_interval`` (Wilson by default).
- ``LR+ = sensitivity / (1 - specificity)`` and ``LR- = (1 - sensitivity) / specificity``. The
  interval is the log method: ``exp(ln LR -/+ z * SE)``, with
  ``SE(ln LR+) = sqrt(1/TP - 1/n1 + 1/FP - 1/n0)`` and
  ``SE(ln LR-) = sqrt(1/FN - 1/n1 + 1/TN - 1/n0)`` (Simel et al. 1991, formula 10).
- Diagnostic odds ratio ``(TP * TN) / (FP * FN)``, with
  ``SE(ln DOR) = sqrt(1/TP + 1/FP + 1/FN + 1/TN)`` (Glas et al. 2003, formulas 4 and 5).
- Predictive values at a prevalence ``p``, by Bayes' rule in odds form:
  ``odds(PPV) = p / (1 - p) * LR+`` and ``odds(1 - NPV) = p / (1 - p) * LR-``. The interval is
  the interval of the likelihood ratio put through the same formula. This is the standard logit
  interval of Mercaldo et al. (2007): their variance of ``logit(PPV)`` is ``SE(ln LR+)`` squared.
  The prevalence is taken as known, so the interval has no part for its uncertainty.

Post-test probability. ``post_test_probability`` uses the same rule for any likelihood ratio
``LR`` and each pre-test probability ``p``: ``odds(post) = p / (1 - p) * LR``. The band at ``p``
is the interval of ``LR`` put through that formula. The formula rises with ``LR`` at every
``p``, so the band holds the whole true curve exactly when the interval holds the true ``LR``:
the band has the coverage of that interval, for all ``p`` at once. The band has no part for an
error in ``p`` and no part for a likelihood ratio that differs between the people of the study
and the people you test. When either is in doubt the band is too narrow.

Zero cells. With a zero cell a likelihood ratio or the odds ratio is 0 or not defined, and the
log method has no standard error. The function then adds 0.5 to all four cells and computes the
likelihood ratios, the odds ratio and the predictive values (estimate and interval) from that
table (Glas et al. 2003 call this a commonly used method). Sensitivity and specificity keep the
counts as given. The result says so in ``added_to_cells`` and ``cautions``.

Small cells. The log method is a large-sample approximation. A cell under 5 gives a
``SmallCellWarning`` and a line in ``cautions``, or ``UnfittableInput`` with
``small_cells="refuse"``. 5 is a convention and not a proven limit. Coverage computed exactly
from the two binomial distributions, at 95% (a test checks each number):

| With the condition | Without | Sensitivity | Specificity | LR+ | LR- | Odds ratio |
|---|---|---|---|---|---|---|
| 73 | 892 | 0.90 | 0.80 | 95.0% | 96.5% | 96.2% |
| 20 | 20 | 0.90 | 0.80 | 96.1% | 95.6% | 97.9% |
| 20 | 200 | 0.95 | 0.99 | 94.8% | 92.5% | 98.3% |
| 10 | 10 | 0.95 | 0.95 | 91.4% | 91.4% | 98.5% |

The smallest expected cell is 7.3 in the first row, 2 in the second, 1 in the third and 0.5 in
the last, where most samples have a zero cell. With small or zero cells the interval of a
likelihood ratio can hold the true value less often than its level says.

Weighted counts. A cell that is not a whole number is taken as a weighted count. The estimates
are the weighted estimates. The intervals use the same formulas with the weighted counts in
place of the counts. That is correct only when each weighted total is the effective sample size
of its group, and it is an approximation even then. In any other case the interval is wrong: too
narrow when the weights sum to more than the effective sample size. The function gives a
``WeightedCountWarning``, because it cannot tell which case it is.

A likelihood ratio holds only for people like those of the study. Sensitivity, specificity, the
likelihood ratios and the odds ratio change with the spectrum of the condition and with the
tests done before this one (Glas et al. 2003). Every ``Estimate`` says this in its
``assumption``.

References:
    Simel, D. L., Samsa, G. P., & Matchar, D. B. (1991). Likelihood ratios with confidence:
    sample size estimation for diagnostic test studies. *Journal of Clinical Epidemiology*
    44(8):763-770. https://doi.org/10.1016/0895-4356(91)90128-V.

    Glas, A. S., Lijmer, J. G., Prins, M. H., Bonsel, G. J., & Bossuyt, P. M. M. (2003). The
    diagnostic odds ratio: a single indicator of test performance. *Journal of Clinical
    Epidemiology* 56(11):1129-1135. https://doi.org/10.1016/S0895-4356(03)00177-X.

    Mercaldo, N. D., Lau, K. F., & Zhou, X. H. (2007). Confidence intervals for predictive
    values with an emphasis to case-control studies. *Statistics in Medicine* 26(10):2170-2183.
    https://doi.org/10.1002/sim.2677.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.errors import UnfittableInput
from statsx.proportion import Method, interval_ends, proportion_interval
from statsx.result import Estimate, Interval

SmallCells = Literal["warn", "refuse"]

SMALL_CELL = 5.0
"""A cell under this count gives a ``SmallCellWarning``. A convention, not a proven limit."""

_SAME_PEOPLE = "holds only for people like those of the study"
_TWO_SAMPLES = (
    "people are independent; one chance of a positive test with the condition and one without"
)


class SmallCellWarning(UserWarning):
    """A cell of the 2x2 table is zero or under ``SMALL_CELL``; the intervals are approximate."""


class WeightedCountWarning(UserWarning):
    """A cell is not a whole number; the intervals hold only for effective sample sizes."""


@dataclass(frozen=True, slots=True)
class TwoByTwo:
    """Counts of a yes/no test against a reference standard.

    Args:
        true_positives: Test positive, condition present.
        false_positives: Test positive, condition absent.
        false_negatives: Test negative, condition present.
        true_negatives: Test negative, condition absent.

    Raises:
        UnfittableInput: If a cell is negative or not finite.
    """

    true_positives: float
    false_positives: float
    false_negatives: float
    true_negatives: float

    def __post_init__(self) -> None:
        for name, value in self.cells().items():
            if not math.isfinite(value) or value < 0.0:
                raise UnfittableInput(f"{name} must be finite and at least 0, got {value}")

    def cells(self) -> dict[str, float]:
        """Return the four cells by name."""
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_negatives": self.true_negatives,
        }

    @property
    def with_condition(self) -> float:
        """Return the number of people with the condition by the reference."""
        return self.true_positives + self.false_negatives

    @property
    def without_condition(self) -> float:
        """Return the number of people without the condition by the reference."""
        return self.false_positives + self.true_negatives

    @property
    def total(self) -> float:
        """Return the sum of the four cells."""
        return self.with_condition + self.without_condition

    @property
    def is_weighted(self) -> bool:
        """Return True when a cell is not a whole number."""
        return any(value != math.floor(value) for value in self.cells().values())


@dataclass(frozen=True, slots=True)
class DiagnosticAccuracy:
    """Accuracy of a yes/no test, with an interval for each measure.

    A likelihood ratio holds only for people like those of the study: it changes with the
    spectrum of the condition and with the tests done before this one.

    Args:
        table: The counts as given.
        sensitivity: Share of people with the condition who test positive. ``n`` is the
            number of people with the condition.
        specificity: Share of people without the condition who test negative. ``n`` is the
            number of people without the condition.
        lr_positive: Likelihood ratio of a positive result.
        lr_negative: Likelihood ratio of a negative result.
        diagnostic_odds_ratio: ``lr_positive / lr_negative``.
        prevalence: The prevalence the predictive values are for, or None.
        ppv: Positive predictive value at ``prevalence``. None when no prevalence was given.
        npv: Negative predictive value at ``prevalence``. None when no prevalence was given.
        added_to_cells: 0.5 when the table had a zero cell, else 0. The amount added to every
            cell before computing the likelihood ratios, the odds ratio and the predictive
            values. Sensitivity and specificity never use it.
        cautions: One line per reason an interval can be off: a zero cell, a small cell,
            weighted counts. Empty when there is none.
    """

    table: TwoByTwo
    sensitivity: Estimate
    specificity: Estimate
    lr_positive: Estimate
    lr_negative: Estimate
    diagnostic_odds_ratio: Estimate
    prevalence: float | None
    ppv: Estimate | None
    npv: Estimate | None
    added_to_cells: float
    cautions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PostTestCurve:
    """Probability of the condition after one test result, over pre-test probabilities.

    The band has the coverage of the interval of ``likelihood_ratio``, for the whole curve at
    once. It takes each pre-test probability as known.

    Args:
        pre_test: The pre-test probabilities as given.
        post_test: Probability of the condition after the result, one per pre-test probability.
        lower: Lower end of the band, one per pre-test probability.
        upper: Upper end of the band.
        level: Coverage of the band: the level of the interval of ``likelihood_ratio``.
        likelihood_ratio: The likelihood ratio of the result, as given.
        assumption: The assumption behind the band, in words.
    """

    pre_test: npt.NDArray[np.float64]
    post_test: npt.NDArray[np.float64]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    level: float
    likelihood_ratio: Estimate
    assumption: str


def _proportion(
    successes: float, trials: float, group: str, *, level: float, method: Method
) -> Estimate:
    """Return a proportion of one reference group; weighted counts skip the integer check."""
    weighted = successes != math.floor(successes) or trials != math.floor(trials)
    if weighted:
        lower, upper = interval_ends(successes, trials, level, method)
        interval = Interval(lower, upper, level)
    else:
        interval = proportion_interval(
            int(successes), int(trials), method=method, level=level
        ).interval
    assumption = (
        f"people {group} are independent and share one chance of a positive test; "
        f"{method} interval; {_SAME_PEOPLE}"
    )
    if weighted:
        assumption += "; weighted counts used as counts"
    return Estimate(successes / trials, interval, round(trials), assumption)


def _log_ratio(ratio: float, se: float, z: float, level: float) -> Interval:
    """Return the interval ``exp(ln ratio -/+ z * se)``."""
    return Interval(ratio * math.exp(-z * se), ratio * math.exp(z * se), level)


def _post_test(pre_test: float, likelihood_ratio: float) -> float:
    """Return the probability after the test: post-test odds = pre-test odds x LR."""
    odds = pre_test / (1.0 - pre_test) * likelihood_ratio
    return odds / (1.0 + odds)


def _post_test_curve(
    pre_test: npt.NDArray[np.float64], likelihood_ratio: float
) -> npt.NDArray[np.float64]:
    """Return ``_post_test`` for each pre-test probability; an infinite ratio gives 1."""
    if math.isinf(likelihood_ratio):
        return np.ones_like(pre_test)
    weighted = pre_test * likelihood_ratio
    return weighted / (weighted + (1.0 - pre_test))


def post_test_probability(likelihood_ratio: Estimate, pre_test: npt.ArrayLike) -> PostTestCurve:
    """Return the probability of the condition after a test result, with a band.

    Post-test odds are pre-test odds times the likelihood ratio. Pass ``lr_positive`` of
    ``diagnostic_accuracy`` for a positive result and ``lr_negative`` for a negative one. Both
    curves give the probability that the condition is present. There is no default pre-test
    probability.

    The band is the interval of the likelihood ratio put through the same formula. It has no
    part for an error in the pre-test probability, and it holds only where the likelihood ratio
    of the study holds.

    Args:
        likelihood_ratio: The likelihood ratio of the result, with its interval. The estimate
            and both ends must be at least 0; an end can be infinite.
        pre_test: One probability or a 1-D array of them, each in (0, 1): the probability of
            the condition before the test. Taken as known.

    Raises:
        UnfittableInput: If the likelihood ratio or an end of its interval is negative or NaN.
        ValueError: If ``pre_test`` is empty, has more than one dimension, or has a value that
            is not in (0, 1).
    """
    ratio, interval = likelihood_ratio.estimate, likelihood_ratio.interval
    for name, value in (("estimate", ratio), ("lower", interval.lower), ("upper", interval.upper)):
        if math.isnan(value) or value < 0.0:
            raise UnfittableInput(f"a likelihood ratio is at least 0, got {name} {value}")
    grid = np.atleast_1d(np.asarray(pre_test, dtype=np.float64))
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError(f"pre_test must be one value or a 1-D array, got shape {grid.shape}")
    if not bool(np.all((grid > 0.0) & (grid < 1.0))):
        raise ValueError("every pre_test probability must be in (0, 1)")
    return PostTestCurve(
        pre_test=grid,
        post_test=_post_test_curve(grid, ratio),
        lower=_post_test_curve(grid, interval.lower),
        upper=_post_test_curve(grid, interval.upper),
        level=interval.level,
        likelihood_ratio=likelihood_ratio,
        assumption=(
            "pre-test probability taken as known; band from the interval of the likelihood "
            f"ratio only; {likelihood_ratio.assumption}"
        ),
    )


def _cautions(table: TwoByTwo) -> tuple[list[str], list[str]]:
    """Return the cautions for small or zero cells, and the ones for weighted counts."""
    small: list[str] = []
    zero = [name for name, value in table.cells().items() if value == 0.0]
    low = [name for name, value in table.cells().items() if 0.0 < value < SMALL_CELL]
    if zero:
        small.append(
            f"zero cell ({', '.join(zero)}): 0.5 was added to all four cells for the likelihood "
            "ratios, the odds ratio and the predictive values"
        )
    if zero or low:
        small.append(
            f"cell under {SMALL_CELL:g} ({', '.join(zero + low)}): the log-method intervals are "
            "large-sample approximations and can miss their level"
        )
    weighted = (
        [
            (
                "weighted counts: the intervals are correct only when each weighted total is "
                "the effective sample size of its group"
            )
        ]
        if table.is_weighted
        else []
    )
    return small, weighted


def diagnostic_accuracy(
    table: TwoByTwo,
    *,
    prevalence: float | None = None,
    level: float = 0.95,
    method: Method = "wilson",
    small_cells: SmallCells = "warn",
) -> DiagnosticAccuracy:
    """Return sensitivity, specificity, likelihood ratios and odds ratio of a 2x2 table.

    A zero cell adds 0.5 to all four cells for the likelihood ratios, the odds ratio and the
    predictive values. See the module notes for zero cells, small cells and weighted counts.

    Args:
        table: The four counts.
        prevalence: Share of people with the condition among those the test will be used on,
            in (0, 1). Taken as known. There is no default: without it ``ppv`` and ``npv`` are
            None. The share in the table is a prevalence only when the study sampled people
            without looking at the reference.
        level: Interval coverage in (0, 1).
        method: The interval for sensitivity and specificity, as in ``proportion_interval``.
        small_cells: ``"warn"`` (default) gives a ``SmallCellWarning`` when a cell is under
            ``SMALL_CELL``. ``"refuse"`` raises instead.

    Raises:
        UnfittableInput: If nobody has the condition, or nobody is without it, or a cell is
            under ``SMALL_CELL`` and ``small_cells="refuse"``.
        ValueError: If ``level`` or ``prevalence`` is not in (0, 1), or ``method`` or
            ``small_cells`` is unknown.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if method not in get_args(Method):
        raise ValueError(f"method must be one of {sorted(get_args(Method))}, got {method!r}")
    if small_cells not in get_args(SmallCells):
        raise ValueError(f"small_cells must be 'warn' or 'refuse', got {small_cells!r}")
    if prevalence is not None and not 0.0 < prevalence < 1.0:
        raise ValueError(f"prevalence must be in (0, 1), got {prevalence}")
    if table.with_condition == 0.0 or table.without_condition == 0.0:
        raise UnfittableInput(
            "need at least one person with the condition and one without, got "
            f"{table.with_condition:g} and {table.without_condition:g}"
        )

    small, weighted = _cautions(table)
    if small and small_cells == "refuse":
        raise UnfittableInput("; ".join(small))
    for message in small:
        warnings.warn(message, SmallCellWarning, stacklevel=2)
    for message in weighted:
        warnings.warn(message, WeightedCountWarning, stacklevel=2)

    is_weighted = table.is_weighted
    sensitivity = _proportion(
        table.true_positives,
        table.with_condition,
        "with the condition",
        level=level,
        method=method,
    )
    specificity = _proportion(
        table.true_negatives,
        table.without_condition,
        "without the condition",
        level=level,
        method=method,
    )

    added = 0.5 if 0.0 in table.cells().values() else 0.0
    tp, fp = table.true_positives + added, table.false_positives + added
    fn, tn = table.false_negatives + added, table.true_negatives + added
    n1, n0 = tp + fn, fp + tn
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    n = round(table.total)
    note = (
        ("; 0.5 added to every cell" if added else "")
        + ("; weighted counts used as counts" if is_weighted else "")
        + f"; {_SAME_PEOPLE}"
    )
    log_method = f"{_TWO_SAMPLES}; log method, large samples{note}"

    lr_positive = (tp / n1) / (fp / n0)
    lr_negative = (fn / n1) / (tn / n0)
    positive_interval = _log_ratio(
        lr_positive, math.sqrt(1.0 / tp - 1.0 / n1 + 1.0 / fp - 1.0 / n0), z, level
    )
    negative_interval = _log_ratio(
        lr_negative, math.sqrt(1.0 / fn - 1.0 / n1 + 1.0 / tn - 1.0 / n0), z, level
    )
    odds_ratio = (tp * tn) / (fp * fn)
    odds_interval = _log_ratio(
        odds_ratio, math.sqrt(1.0 / tp + 1.0 / fp + 1.0 / fn + 1.0 / tn), z, level
    )

    ppv = npv = None
    if prevalence is not None:
        at_prevalence = (
            f"{_TWO_SAMPLES}; prevalence {prevalence:g} taken as known; logit method{note}"
        )
        ppv = Estimate(
            _post_test(prevalence, lr_positive),
            Interval(
                _post_test(prevalence, positive_interval.lower),
                _post_test(prevalence, positive_interval.upper),
                level,
            ),
            n,
            at_prevalence,
        )
        npv = Estimate(
            1.0 - _post_test(prevalence, lr_negative),
            Interval(
                1.0 - _post_test(prevalence, negative_interval.upper),
                1.0 - _post_test(prevalence, negative_interval.lower),
                level,
            ),
            n,
            at_prevalence,
        )

    return DiagnosticAccuracy(
        table=table,
        sensitivity=sensitivity,
        specificity=specificity,
        lr_positive=Estimate(lr_positive, positive_interval, n, log_method),
        lr_negative=Estimate(lr_negative, negative_interval, n, log_method),
        diagnostic_odds_ratio=Estimate(odds_ratio, odds_interval, n, log_method),
        prevalence=prevalence,
        ppv=ppv,
        npv=npv,
        added_to_cells=added,
        cautions=tuple(small + weighted),
    )
