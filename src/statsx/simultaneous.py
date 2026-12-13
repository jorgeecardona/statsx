"""Simultaneous intervals for many comparisons measured on the same items (max-t bootstrap).

Give ``simultaneous_differences`` an items x K matrix of differences, for example each candidate
minus one reference, one column per comparison. It returns one interval per column that hold
together with the stated level, and adjusted p-values. Reading each interval alone holds each with
the level but not all together. For an estimate that is not a mean over items, such as a ratio of
sums, use ``simultaneous_intervals`` with the estimates and the per-item influences, and
``ratio_of_sums`` to get them.

References:
    Romano, J. P., & Wolf, M. (2005). Exact and approximate stepdown methods for multiple
    hypothesis testing. *Journal of the American Statistical Association* 100(469):94-108.
    https://doi.org/10.1198/016214504000000539. The max-t statistic over studentised
    bootstrap deviations, with the single-step critical value.

    Westfall, P. H., & Young, S. S. (1993). *Resampling-Based Multiple Testing*. Wiley.
    Adjusted p-values from the distribution of the maximum.

    Mogstad, M., Romano, J. P., Shaikh, A. M., & Wilhelm, D. (2024). Inference for ranks with
    applications to mobility across neighbourhoods and academic achievement across countries.
    *Review of Economic Studies* 91(1):476-518. https://doi.org/10.1093/restud/rdad006.
    Simultaneous intervals of differences used to build confidence sets for ranks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from statsx.bootstrap import IID, ResampleUnit, resample_indices


@dataclass(frozen=True, slots=True)
class Influence:
    """An estimate and the influence of each item on it.

    The influence of item ``i`` is how much the estimate moves, to first order, when item ``i``
    is added to the sample: a resample of the items moves the estimate by the mean of the
    influences of the items drawn. The influences have mean 0.

    Attributes:
        estimate: The value of the statistic on the whole sample.
        values: The influence of each item, shape (items,).
    """

    estimate: float
    values: npt.NDArray[np.float64] = field(repr=False)


def ratio_of_sums(numerator: npt.ArrayLike, denominator: npt.ArrayLike) -> Influence:
    """Return the ratio ``sum(numerator) / sum(denominator)`` and the influence of each item.

    The influence of item ``i`` is ``(a_i - R * b_i) / mean(b)``, the linearised residual. Use it
    for a rate that is a ratio of totals over items, for example codes missed over codes expected.
    The difference of two ratios on the same items is the difference of their estimates and of
    their influences.

    Raises:
        ValueError: If the arrays differ in length, hold fewer than 2 items or a value that is not
            finite, or the denominator sums to 0.
    """
    a = np.asarray(numerator, dtype=np.float64)
    b = np.asarray(denominator, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:  # noqa: PLR2004
        raise ValueError("numerator and denominator must be 1-D, of one length, at least 2 items")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("numerator and denominator must be finite")
    if b.sum() == 0.0:
        raise ValueError("the denominator sums to 0")
    ratio = float(a.sum() / b.sum())
    return Influence(ratio, (a - ratio * b) / b.mean())


@dataclass(frozen=True, slots=True)
class SimultaneousDifferences:
    """One simultaneous interval and adjusted p-values for each of K comparisons.

    Attributes:
        estimate: The estimate of each comparison, shape (K,).
        se: The bootstrap standard deviation of each estimate. It only scales the columns; any
            positive scale gives the same joint coverage. 0 for a column with no variation.
        lower: Lower end of the interval of each comparison, ``estimate - critical_value * se``.
        upper: Upper end, ``estimate + critical_value * se``.
        p_adjusted: The two-sided single-step adjusted p-value of "the difference is 0".
        p_greater: The one-sided adjusted p-value of "the difference is not above 0": small when
            the estimate is above 0 by more than the K comparisons explain.
        p_less: The one-sided adjusted p-value of "the difference is not below 0".
        critical_value: The multiplier ``c``, the same for every column.
        level: The probability that all intervals hold together.
        n_resamples: The number of bootstrap resamples.
        unit: What was resampled.
        n: The number of items.
        assumption: What the result takes for granted, in words.
    """

    estimate: npt.NDArray[np.float64] = field(repr=False)
    se: npt.NDArray[np.float64] = field(repr=False)
    lower: npt.NDArray[np.float64] = field(repr=False)
    upper: npt.NDArray[np.float64] = field(repr=False)
    p_adjusted: npt.NDArray[np.float64] = field(repr=False)
    p_greater: npt.NDArray[np.float64] = field(repr=False)
    p_less: npt.NDArray[np.float64] = field(repr=False)
    critical_value: float
    level: float
    n_resamples: int
    unit: ResampleUnit
    n: int
    assumption: str


def simultaneous_differences(
    differences: npt.ArrayLike,
    *,
    unit: ResampleUnit | None = None,
    level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> SimultaneousDifferences:
    """Return simultaneous intervals and adjusted p-values for the mean of each column.

    This is ``simultaneous_intervals`` for estimates that are means over items: the estimate is
    the column mean and the influence of an item is its value minus that mean. To compare
    candidates with a reference, pass ``scores[:, 1:] - scores[:, [0]]``. To compare several
    measures, put every candidate-minus-reference column of every measure in one matrix.

    The function uses complete cases: restrict the items to those that every candidate and the
    reference share before you call it.

    Args:
        differences: Items along the first axis, one comparison per column.
        unit: What is resampled, ``IID()`` by default. Use ``Clustered(labels)`` when several
            rows come from one item or person.
        level: Probability that all K intervals hold together.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the Rust generator; the same seed gives the same result.

    Raises:
        ValueError: As ``simultaneous_intervals``, and if ``differences`` is not 2-D.
    """
    x = np.asarray(differences, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:  # noqa: PLR2004
        raise ValueError("differences must be an items x K array with at least 2 items")
    return simultaneous_intervals(
        x.mean(axis=0),
        x - x.mean(axis=0),
        unit=unit,
        level=level,
        n_resamples=n_resamples,
        seed=seed,
    )


def simultaneous_intervals(  # noqa: PLR0913 (the two inputs, then keyword-only settings)
    estimates: npt.ArrayLike,
    influences: npt.ArrayLike,
    *,
    unit: ResampleUnit | None = None,
    level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> SimultaneousDifferences:
    """Return simultaneous intervals and adjusted p-values for K estimates measured on the items.

    Each resample draws the items once for all columns, so the covariance between the columns is
    kept. A resample moves estimate ``k`` by the mean of the influences of the items it drew.
    The statistic of a resample is the largest of ``|shift| / se`` over the columns.
    ``critical_value`` is its ``ceil(level * (n_resamples + 1))``-th smallest value, and the
    adjusted p-value of a column is ``(1 + #{max >= |estimate| / se}) / (1 + n_resamples)``. So an
    interval that excludes 0 has an adjusted p-value of at most ``1 - level``.

    The one-sided p-values use the largest of the signed ``shift / se`` (``p_greater``) or of
    ``-shift / se`` (``p_less``) in the same way. They are adjusted p-values, not the probability
    that the difference lies on one side.

    The scale ``se`` is fixed, so this is first-order correct and not a bootstrap-t. With one
    column it gives the symmetric percentile interval ``estimate +/- q(|shift|)``.

    A column whose influences do not vary is left out of the maximum: its interval is the single
    point, and its p-values are 1.0 on the side of the estimate and ``1 / (1 + n_resamples)`` on
    the other (both 1.0 when the estimate is 0).

    The function uses complete cases: restrict the items to those that every candidate and the
    reference share before you call it.

    Args:
        estimates: The estimate of each comparison, shape (K,).
        influences: The influence of each item on each estimate, shape (items, K). They are
            centred to mean 0 here. For a mean the influence is the value minus the mean; for a
            ratio of sums use ``ratio_of_sums``.
        unit: What is resampled, ``IID()`` by default. Use ``Clustered(labels)`` when several
            rows come from one item or person.
        level: Probability that all K intervals hold together.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the Rust generator; the same seed gives the same result.

    Raises:
        ValueError: If ``influences`` is not an items x K array with at least 2 items and 1
            column, ``estimates`` does not have K values, a value is not finite, every column is
            constant, ``level`` is not in (0, 1), or ``n_resamples`` is too small for the level
            (``level * (n_resamples + 1)`` must be at most ``n_resamples``).
    """
    estimate = np.asarray(estimates, dtype=np.float64)
    x = np.asarray(influences, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:  # noqa: PLR2004
        raise ValueError("influences must be an items x K array with at least 2 items")
    if estimate.shape != (x.shape[1],):
        raise ValueError(f"estimates must have {x.shape[1]} values, one per column")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(estimate))):
        raise ValueError("values must be finite: drop or fill missing items first")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    rank = math.ceil(level * (n_resamples + 1))
    if n_resamples < 1 or rank > n_resamples:
        raise ValueError(f"{n_resamples} resamples are too few for level {level}")
    live = np.ptp(x, axis=0) > 0.0
    if not live.any():
        raise ValueError("every column is constant: there is nothing to compare")
    resample = IID() if unit is None else unit
    n = x.shape[0]
    centred = x - x.mean(axis=0)
    indices, offsets = resample_indices(n, resample, n_resamples, seed)
    shift = np.empty((n_resamples, x.shape[1]), dtype=np.float64)
    for r in range(n_resamples):
        counts = np.bincount(indices[offsets[r] : offsets[r + 1]].astype(np.intp), minlength=n)
        shift[r] = counts @ centred / counts.sum()
    se = np.where(live, shift.std(axis=0, ddof=1), 0.0)
    flat = ~live | (se <= 0.0)
    scale = np.where(flat, np.inf, se)
    studentised = shift / scale
    largest = np.sort(np.abs(studentised).max(axis=1))
    critical = float(largest[rank - 1])
    observed = estimate / scale
    resamples = float(n_resamples)

    def adjusted(
        maxima: npt.NDArray[np.float64], value: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        ordered = np.sort(maxima)
        reached = resamples - np.searchsorted(ordered, value, side="left")
        return np.asarray((1.0 + reached) / (1.0 + resamples), dtype=np.float64)

    p_two = adjusted(largest, np.abs(observed))
    p_greater = adjusted(studentised.max(axis=1), observed)
    p_less = adjusted((-studentised).max(axis=1), -observed)
    floor = 1.0 / (1.0 + resamples)
    p_two = np.where(flat, np.where(estimate == 0.0, 1.0, floor), p_two)
    p_greater = np.where(flat, np.where(estimate > 0.0, floor, 1.0), p_greater)
    p_less = np.where(flat, np.where(estimate < 0.0, floor, 1.0), p_less)
    width = np.where(flat, 0.0, critical * se)
    return SimultaneousDifferences(
        estimate=estimate,
        se=se,
        lower=estimate - width,
        upper=estimate + width,
        p_adjusted=p_two,
        p_greater=p_greater,
        p_less=p_less,
        critical_value=critical,
        level=level,
        n_resamples=n_resamples,
        unit=resample,
        n=n,
        assumption=(
            f"{resample.describe()}; max-t over {x.shape[1]} comparisons with the bootstrap sd "
            "as scale, first-order"
        ),
    )
