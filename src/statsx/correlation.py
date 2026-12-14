"""Correlation of two measures: Pearson, Spearman, sign agreement, a line, and polychoric.

Two real-valued measures of the same items (the n items are the unit). For normal data the
intervals below hold their level from n = 10 (see ``docs/methods/correlation.md``):

- ``pearson(x, y)``: Pearson's r with a Fisher z interval, ``tanh(atanh(r) +- z / sqrt(n - 3))``.
  It assumes a bivariate normal pair. The result also has
  the two-sided p-value of the t test of a zero correlation (``p_value``).
- ``spearman(x, y)``: Spearman's rho, the Pearson correlation of the midranks (tied values get
  their mean rank). The default interval is the Fisher interval with the standard error of
  Bonett and Wright (2000): the variance of ``atanh(rho)`` is ``(1 + rho^2 / 2) / (n - 3)``,
  not ``1 / (n - 3)``. ``interval="bootstrap"`` resamples items instead. Its p-value is the
  t approximation of ``scipy.stats.spearmanr``, not the exact permutation p-value.
- ``sign_agreement(x, y)``: the share of items where ``x`` and ``y`` have the same sign (0 is
  its own sign), with a Wilson interval. It is not corrected for chance; for labels see
  ``statsx.agreement``.
- ``fit_line(x, y)``: the least squares line of ``y`` on ``x``, with the slope and the
  intercept as ``Estimate`` objects whose intervals use Student's t with ``n - 2`` degrees of
  freedom, and the standard error and the p-value of the slope. It assumes a linear mean,
  constant error variance and about normal errors.

The rest of the module is the polychoric correlation.

Polychoric correlation of ordinal items, with bootstrap intervals over people.

An ordinal item has a few ordered answers, such as 1 to 5. ``polychoric(x, y)`` returns the
polychoric correlation of two items from the answers of each person. ``polychoric_table``
does the same from a table of counts. ``polychoric_matrix(items)`` returns the matrix for an
array with one row per person and one column per item. Each interval is a bootstrap interval
that resamples people (rows).

The model. Each item is a continuous variable that is seen only in classes. Person ``p`` has
two hidden standard normal values with correlation ``rho``. Item ``x`` shows category ``i``
when the first value is between the thresholds ``a[i-1]`` and ``a[i]``, and item ``y`` shows
category ``j`` when the second is between ``b[j-1]`` and ``b[j]``. The polychoric
correlation is ``rho``. With two categories per item it is the tetrachoric correlation. It
is not the product-moment correlation of the category numbers, which is closer to 0.

The estimate is the two-step estimate of Olsson (1979):

1. Thresholds from the margins. With ``n`` people and ``c[i]`` of them at or below category
   ``i`` of an item, ``a[i]`` is the standard normal quantile of ``c[i] / n``.
2. ``rho`` by maximum likelihood with the thresholds held at those values. With ``n[i, j]``
   the count of a cell and ``P[i, j](rho)`` its probability under the model, the function
   maximises ``sum n[i, j] log P[i, j](rho)`` over ``rho``.

It is not the joint maximum likelihood estimate of ``rho`` and the thresholds, which Olsson
(1979) also gives. ``polychor`` of the R package polycor computes the same two steps by
default (``ML=FALSE``), and ``polychoric`` of the R package psych does with ``correct=0``
and ``global=FALSE``.

The cell probabilities. The probability that both hidden values are below ``(h, k)`` is::

    Phi2(h, k, rho) = Phi(h) Phi(k) + integral from 0 to rho of phi2(h, k, r) dr

with ``phi2`` the bivariate normal density (Genz 2004 reviews this form). With
``r = sin(t)`` the integral is that of ``exp(-(h^2 + k^2 - 2 h k sin t) / (2 cos^2 t)) /
(2 pi)`` from 0 to ``asin(rho)``. It is computed with 20 Gauss-Legendre points up to a
correlation of 0.9 in size and with 64 above. Measured against an adaptive rule, the error
of the integral is near ``1e-16`` up to 0.99 and below ``1e-10`` up to the bound. The
derivative of ``Phi2`` in ``rho`` is ``phi2``, with no integral.

The search. Newton's method on the derivative of the log-likelihood, inside a bracket that
holds a change of sign. A step that leaves the bracket is replaced by its middle. The search
ends at a point where the step is below ``1e-10`` and the second derivative is negative, or
at a bound. Only one maximum is searched for. The derivatives are used only where every
cell with a count has a probability of ``1e-9`` or more. A search that finds no maximum
there raises ``PolychoricFitError``.

The bound. ``rho`` is kept in ``[-MAX_CORRELATION, MAX_CORRELATION]`` (0.9999, the default
``maxcor`` of polycor). When the likelihood still rises at the bound, the estimate is the
bound, ``at_bound`` is True and the function gives a ``BoundaryWarning``. This happens when
the table has zero cells in a pattern that a correlation of 1 or -1 explains without error.
A 2x2 table with a zero cell is always such a table.

Zero cells. A cell with count 0 adds nothing to the likelihood, and no number is added to
it. ``psych::polychoric`` by default replaces a zero count by 0.5, so its numbers differ on
tables with zero cells. The result holds the number of zero cells.

Empty categories. The categories of an item are the distinct values seen, in ascending
order. A category that no person chose is not seen by the function. Its threshold cannot be
estimated, and the estimate of ``rho`` is the same with or without it.
``polychoric_table`` drops a row or column of zeros for the same reason.

What is refused, with ``UnfittableInput``:

- An item with one category only. It has no correlation.
- An item with more than ``max_categories`` distinct values (default 10). It is likely
  a continuous score and not an ordinal item.
- Fewer than 2 people.
- A bootstrap resample with no value: an item is constant in it. This happens with few
  people and a category that nearly everyone chose.

A missing value (NaN) raises ``ValueError`` unless ``missing="listwise"``, which drops every
person with a missing value. There is no pairwise option, so every correlation of a matrix
is from the same people.

What gives a warning:

- ``BoundaryWarning``: the estimate is at the bound (see above), or so many resamples are
  at the bound that an end of the interval is the bound.
- ``NotPositiveDefiniteWarning``: the matrix has an eigenvalue at or below 0. Each
  correlation is estimated from its own pair of items, so the matrix can fail to be a
  correlation matrix of any set of variables. The matrix is returned as estimated, with
  ``smallest_eigenvalue``. It is not smoothed. ``psych::polychoric`` smooths by default.
- ``SmallSampleWarning`` (of ``statsx.reliability``): fewer than ``SMALL_SAMPLE`` people.

Coverage of the percentile interval at 95%. 1000 simulated samples per row from the model,
500 resamples per sample (``coverage`` in ``tests/test_correlation.py``; the tests run a
smaller version). Both items have the same shares of answers per category. Each coverage
has a simulation error of about 0.7 points:

| People | Shares per category | rho | Mean estimate | Coverage | Refused |
|---|---|---|---|---|---|
| 30 | 10, 20, 40, 20, 10% | 0.5 | 0.495 | 92.6% | 0% |
| 50 | 10, 20, 40, 20, 10% | 0.5 | 0.498 | 93.8% | 0% |
| 100 | 10, 20, 40, 20, 10% | 0.5 | 0.500 | 95.5% | 0% |
| 500 | 10, 20, 40, 20, 10% | 0.5 | 0.502 | 95.0% | 0% |
| 50 | 85, 15% | 0.5 | 0.462 | 92.2% | 51.5% |
| 100 | 85, 15% | 0.5 | 0.489 | 95.4% | 2.3% |
| 200 | 85, 15% | 0.5 | 0.492 | 93.6% | 0% |

A sample is refused when an item is constant in one of its resamples. The mean and the
coverage are over the samples that are not refused. ``docs/methods/polychoric.md`` has all
16 rows and says where the interval is poor.

References:
    Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation
    coefficient. *Psychometrika* 44(4):443-460. https://doi.org/10.1007/BF02296207.
    The two-step estimate.

    Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal
    and t probabilities. *Statistics and Computing* 14(3):251-260.
    https://doi.org/10.1023/B:STCO.0000035304.20635.31. The integral over the correlation.

    Bonett, D. G., & Wright, T. A. (2000). Sample size requirements for estimating Pearson,
    Kendall and Spearman correlations. *Psychometrika* 65(1):23-28.
    https://doi.org/10.1007/BF02294183. The variance ``(1 + rho^2 / 2) / (n - 3)`` of
    ``atanh`` of Spearman's rho. Bonett's R package ``statpsych`` (``ci.spear``) computes the same.

    Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from
    a small sample. *Metron* 1:3-32. The z transformation of Pearson's r.

    Fieller, E. C., Hartley, H. O., & Pearson, E. S. (1957). Tests for rank correlation
    coefficients I. *Biometrika* 44(3-4):470-481. https://doi.org/10.1093/biomet/44.3-4.470.
    The older variance ``1.06 / (n - 3)`` that the Bonett and Wright variance replaces.

    Fox, J. (2022). polycor: Polychoric and Polyserial Correlations. R package.
    https://CRAN.R-project.org/package=polycor. The same two steps, and ``maxcor``.

    Revelle, W. psych: Procedures for Psychological, Psychometric, and Personality
    Research. R package. https://CRAN.R-project.org/package=psych. The correction of zero
    cells and the smoothing that this module does not apply.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx._ranks import midranks
from statsx.bootstrap import IID, IntervalMethod, bootstrap
from statsx.errors import StatsxError, UnfittableInput
from statsx.proportion import proportion_interval
from statsx.reliability import SmallSampleWarning
from statsx.result import Estimate, Interval
from statsx.special import t_ppf, t_sf

Missing = Literal["refuse", "listwise"]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

MAX_CORRELATION = 0.9999
"""Largest size of an estimate. The default ``maxcor`` of the R package polycor."""

SMALL_SAMPLE = 100
"""Fewer people than this gives a ``SmallSampleWarning``. A convention."""

_VECTOR = 1
_MATRIX = 2
_MIN_CATEGORIES = 2
_MIN_PEOPLE = 2
_MAX_ITERATIONS = 100
_STEP_TOLERANCE = 1e-10
_BRACKET_TOLERANCE = 1e-13
# Second derivative of the log-likelihood per person. Closer to 0 than this, it is flat.
_MIN_CURVATURE = 1e-8
_PATIENCE = 8
_POSITIVE_DEFINITE_TOLERANCE = 1e-10
# A threshold this far out has no normal density in float64. It stands for an infinite one.
_FAR = 40.0
# A cell probability has an error of up to 1e-10. Below this value it is not accurate enough.
_MIN_PROBABILITY = 1e-9
# Gauss-Legendre rules for the integral over the correlation. 20 points have an error near
# 1e-16 up to a correlation of 0.9. Above it 64 points keep the error below 1e-10.
_FEW = np.polynomial.legendre.leggauss(20)
_MANY = np.polynomial.legendre.leggauss(64)
_FEW_NODES_UP_TO = 0.9
_TWO_PI = 2.0 * math.pi


class BoundaryWarning(UserWarning):
    """The estimate, or an end of the interval, is at ``MAX_CORRELATION`` or its negative."""


class NotPositiveDefiniteWarning(UserWarning):
    """The matrix of polychoric correlations has an eigenvalue at or below 0."""


class PolychoricFitError(StatsxError, RuntimeError):
    """The search for the correlation did not end."""


@dataclass(frozen=True, slots=True)
class PolychoricResult:
    """The polychoric correlation of two ordinal items, and the table it comes from.

    Args:
        correlation: The two-step estimate, with its bootstrap interval over people.
        table: Counts. Row ``i`` is category ``i`` of the first item, column ``j`` is
            category ``j`` of the second, both ascending. No row or column is all zeros.
        row_categories: The value of each category of the first item, ascending. For a
            table, the positions of the rows that were kept.
        column_categories: The same for the second item.
        row_thresholds: Thresholds of the first item, one fewer than its categories.
        column_thresholds: Thresholds of the second item.
        zero_cells: Number of cells of ``table`` with count 0.
        at_bound: True when the estimate is ``MAX_CORRELATION`` or its negative and the
            likelihood still rises there.
        resamples_at_bound: Number of bootstrap resamples whose estimate is at the bound.
    """

    correlation: Estimate
    table: Ints = field(repr=False)
    row_categories: Floats = field(repr=False)
    column_categories: Floats = field(repr=False)
    row_thresholds: Floats = field(repr=False)
    column_thresholds: Floats = field(repr=False)
    zero_cells: int
    at_bound: bool
    resamples_at_bound: int


@dataclass(frozen=True, slots=True)
class PolychoricMatrix:
    """The polychoric correlations of every pair of items, with intervals.

    Every pair is estimated on its own, from the same people and the same resamples.

    Args:
        correlation: Shape (items, items). Symmetric, with 1 on the diagonal.
        lower: Lower ends of the intervals, same shape, with 1 on the diagonal.
        upper: Upper ends of the intervals, same shape, with 1 on the diagonal.
        level: Coverage of each interval. The intervals are not joint.
        n: Number of people used.
        categories: For each item, the value of each of its categories, ascending.
        thresholds: For each item, its thresholds, one fewer than its categories.
        zero_cells: Shape (items, items). The number of zero cells in the table of each pair.
        at_bound: The pairs ``(i, j)`` with ``i < j`` whose estimate is at the bound.
        smallest_eigenvalue: The smallest eigenvalue of ``correlation``.
        assumption: The model assumption in words.
    """

    correlation: Floats = field(repr=False)
    lower: Floats = field(repr=False)
    upper: Floats = field(repr=False)
    level: float
    n: int
    categories: tuple[Floats, ...] = field(repr=False)
    thresholds: tuple[Floats, ...] = field(repr=False)
    zero_cells: Ints = field(repr=False)
    at_bound: tuple[tuple[int, int], ...]
    smallest_eigenvalue: float
    assumption: str = field(repr=False)

    @property
    def positive_definite(self) -> bool:
        """Return True when every eigenvalue of ``correlation`` is above ``1e-10``."""
        return self.smallest_eigenvalue > _POSITIVE_DEFINITE_TOLERANCE

    def pair(self, i: int, j: int) -> Estimate:
        """Return the correlation of items ``i`` and ``j`` as an ``Estimate``.

        Raises:
            ValueError: If ``i`` equals ``j`` or a position is not an item.
        """
        k = self.correlation.shape[0]
        if not (0 <= i < k and 0 <= j < k) or i == j:
            raise ValueError(f"i and j must be two different items in 0..{k - 1}, got {i}, {j}")
        interval = Interval(float(self.lower[i, j]), float(self.upper[i, j]), self.level)
        return Estimate(float(self.correlation[i, j]), interval, self.n, self.assumption)


@dataclass(frozen=True, slots=True)
class _Fit:
    """The estimate of each table of a stack.

    ``rho`` is NaN where a table has a constant item (``ended`` is then True) or the search
    did not end at a point where the likelihood is accurate (``ended`` is False).
    """

    rho: Floats
    at_bound: Bools
    ended: Bools


def _quantiles(counts: Ints, n: Ints) -> Floats:
    """Return the standard normal quantile of ``counts / n``, ``-_FAR`` or ``_FAR`` at 0 and 1."""
    share = counts / n
    distinct, where = np.unique(share, return_inverse=True)
    inverse = NormalDist().inv_cdf
    values = np.array(
        [-_FAR if p <= 0.0 else _FAR if p >= 1.0 else inverse(float(p)) for p in distinct.tolist()],
        dtype=np.float64,
    )
    return np.clip(values[where].reshape(share.shape), -_FAR, _FAR)


def _differences(grid: Floats) -> Floats:
    """Return the cell values of a stack of grids of values at the corners of the cells."""
    return grid[:, 1:, 1:] - grid[:, :-1, 1:] - grid[:, 1:, :-1] + grid[:, :-1, :-1]


def _padded(inner: Floats) -> Floats:
    """Return a stack of grids with ``inner`` inside and a border of zeros."""
    return np.pad(inner, ((0, 0), (1, 1), (1, 1)))


def _integral(
    rho: Floats, squares: Floats, product: Floats, nodes: Floats, weights: Floats
) -> Floats:
    """Return the integral of the bivariate normal density over the correlation, from 0 to ``rho``.

    One value per threshold pair of each table: ``squares`` is ``h^2 + k^2`` and ``product``
    is ``h k``, both of shape (tables, r - 1, c - 1).
    """
    end = np.arcsin(rho)
    angle = end[:, None] * (nodes + 1.0) / 2.0
    sine = np.sin(angle)[:, None, None, :]
    cosine2 = (np.cos(angle) ** 2)[:, None, None, :]
    integrand = np.exp(-(squares[..., None] - 2.0 * product[..., None] * sine) / (2.0 * cosine2))
    return (integrand @ weights) * (end / (2.0 * _TWO_PI))[:, None, None]


def _cells(rho: Floats, a: Floats, b: Floats, independent: Floats) -> tuple[Floats, Floats, Floats]:
    """Return the cell probabilities of each table of a stack, and two derivatives in ``rho``.

    ``a`` and ``b`` are the thresholds, shapes (tables, r - 1) and (tables, c - 1).
    ``independent`` holds the cell probabilities at ``rho = 0``.
    """
    h, k = a[:, :, None], b[:, None, :]
    squares, product = h * h + k * k, h * k
    integral = np.empty_like(squares)
    wide = np.abs(rho) > _FEW_NODES_UP_TO
    for group, (nodes, weights) in ((~wide, _FEW), (wide, _MANY)):
        if bool(group.any()):
            integral[group] = _integral(rho[group], squares[group], product[group], nodes, weights)
    r = rho[:, None, None]
    rest = 1.0 - r * r
    quadratic = squares - 2.0 * r * product
    density = np.exp(-quadratic / (2.0 * rest)) / (_TWO_PI * np.sqrt(rest))
    slope = density * (r / rest + (product * rest - r * quadratic) / rest**2)
    probability = independent + _differences(_padded(integral))
    return probability, _differences(_padded(density)), _differences(_padded(slope))


def _score(tables: Floats, rho: Floats, a: Floats, b: Floats, independent: Floats) -> Floats:
    """Return three numbers per table of a stack, stacked on the first axis.

    The first and second derivatives of the log-likelihood in ``rho``, and the smallest
    probability of a cell that has a count.
    """
    probability, first, second = _cells(rho, a, b, independent)
    seen = tables > 0.0
    with np.errstate(all="ignore"):
        ratio = np.where(seen, first / probability, 0.0)
        curve = np.where(seen, second / probability, 0.0) - ratio**2
    return np.stack(
        [
            np.sum(tables * ratio, axis=(1, 2)),
            np.sum(tables * curve, axis=(1, 2)),
            np.min(np.where(seen, probability, 1.0), axis=(1, 2)),
        ]
    )


def _fit(tables: Floats, start: Floats) -> _Fit:
    """Return the two-step estimate of each table of a stack (tables, r, c).

    The search of each table starts at ``start``. It ends where Newton's step is below
    ``_STEP_TOLERANCE`` and the likelihood is curved, where a bracket with a change of sign
    is narrower than that, or at a bound where the likelihood still rises. The derivatives are
    used only where every cell with a count has a probability of ``_MIN_PROBABILITY`` or
    more. A table with a constant item gets NaN.
    """
    count = tables.shape[0]
    n = np.sum(tables, axis=(1, 2)).astype(np.int64)
    rows, columns = np.sum(tables, axis=2), np.sum(tables, axis=1)
    below_a = np.cumsum(rows, axis=1).astype(np.int64)[:, :-1]
    below_b = np.cumsum(columns, axis=1).astype(np.int64)[:, :-1]
    a, b = _quantiles(below_a, n[:, None]), _quantiles(below_b, n[:, None])
    independent = rows[:, :, None] * columns[:, None, :] / (n * n)[:, None, None].astype(np.float64)
    varies = (np.count_nonzero(rows, axis=1) > 1) & (np.count_nonzero(columns, axis=1) > 1)

    rho = np.clip(start.astype(np.float64), -MAX_CORRELATION, MAX_CORRELATION)
    # The bracket: the likelihood rises at ``low`` and falls at ``high``. Infinite: not known.
    low, high = np.full(count, -math.inf), np.full(count, math.inf)
    # Whether each end of the bracket comes from derivatives that were accurate.
    low_sure, high_sure = np.zeros(count, dtype=np.bool_), np.zeros(count, dtype=np.bool_)
    # The last point where the derivatives were accurate. At 0 the cells are independent.
    anchor = np.zeros(count)
    at_bound = np.zeros(count, dtype=np.bool_)
    ended = np.zeros(count, dtype=np.bool_)
    live = np.flatnonzero(varies)
    for iteration in range(_MAX_ITERATIONS):
        if live.size == 0:
            break
        at = rho[live]
        first, second, smallest = _score(tables[live], at, a[live], b[live], independent[live])
        accurate = smallest >= _MIN_PROBABILITY
        solid = accurate & (second < -_MIN_CURVATURE * n[live])
        # No slope and no curvature: the densities at the thresholds are 0 in float64, so the
        # cell probabilities stay as they are up to the nearest bound. Every cell with a count
        # keeps a probability there, and such a table is fitted exactly at a correlation of 1
        # or -1. The likelihood has its largest value at that bound.
        plateau = accurate & ~solid & (first == 0.0)
        # Where a cell with a count has almost no probability, the likelihood is far below
        # its value at the anchor, so the maximum is on the side of the anchor.
        rising = np.where(accurate, (first > 0.0) | (plateau & (at > 0.0)), at < anchor[live])
        falling = np.where(accurate, (first < 0.0) | (plateau & (at < 0.0)), at > anchor[live])
        anchor[live] = np.where(accurate, at, anchor[live])
        low[live] = np.where(rising, at, low[live])
        high[live] = np.where(falling, at, high[live])
        low_sure[live] = np.where(rising, accurate, low_sure[live])
        high_sure[live] = np.where(falling, accurate, high_sure[live])
        outward = accurate & (
            (rising & (at >= MAX_CORRELATION)) | (falling & (at <= -MAX_CORRELATION))
        )
        with np.errstate(all="ignore"):
            step = -first / second
            newton = np.clip(at + step, -MAX_CORRELATION, MAX_CORRELATION)
        floor = np.maximum(low[live], -MAX_CORRELATION)
        ceiling = np.minimum(high[live], MAX_CORRELATION)
        known = np.isfinite(low[live]) & np.isfinite(high[live])
        # Newton's step is taken only toward a maximum and strictly inside the bracket. After
        # a few steps with one end of the bracket not known, that end is looked for first: the
        # steps get shorter and shorter when the likelihood rises all the way to a bound.
        toward = solid & np.isfinite(step)
        inside = toward & (newton > low[live]) & (newton < high[live])
        inside &= known | (iteration < _PATIENCE)
        # With one end of the bracket not known, the next point is the bound on that side.
        other = np.where(
            np.isinf(high[live]),
            ceiling,
            np.where(np.isinf(low[live]), floor, (floor + ceiling) / 2.0),
        )
        collapsed = (ceiling - floor < _STEP_TOLERANCE) & low_sure[live] & high_sure[live]
        done = outward | (toward & (np.abs(step) < _STEP_TOLERANCE)) | collapsed
        at_bound[live] = outward
        ended[live] = done
        rho[live] = np.where(done, at, np.where(inside, newton, other))
        # A bracket with no width and no maximum in it: the search has failed.
        live = live[~done & (ceiling - floor > _BRACKET_TOLERANCE)]
    return _Fit(rho=np.where(ended, rho, math.nan), at_bound=at_bound, ended=ended | ~varies)


def _tables(samples: Floats, r: int, c: int) -> Floats:
    """Return the table of counts of each sample of a stack (samples, people, 2) of codes."""
    count = samples.shape[0]
    cell = (samples[:, :, 0] * c + samples[:, :, 1]).astype(np.intp)
    cell += np.arange(count, dtype=np.intp)[:, None] * (r * c)
    counts = np.bincount(cell.reshape(-1), minlength=count * r * c)
    return counts.reshape(count, r, c).astype(np.float64)


def _codes(values: Floats) -> tuple[Floats, Floats]:
    """Return the distinct values of an item, ascending, and the position of each answer."""
    categories, codes = np.unique(values, return_inverse=True)
    return categories.astype(np.float64), codes.astype(np.float64).reshape(values.shape)


def _check_settings(missing: str, max_categories: int, level: float, method: str) -> None:
    """Raise ``ValueError`` for a setting that is not valid."""
    if missing not in get_args(Missing):
        raise ValueError(f"missing must be 'refuse' or 'listwise', got {missing!r}")
    if max_categories < _MIN_CATEGORIES:
        raise ValueError(f"max_categories must be at least 2, got {max_categories}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if method not in get_args(IntervalMethod):
        raise ValueError(f"method must be 'percentile', 'basic' or 'bca', got {method!r}")


def _complete(values: Floats, missing: Missing) -> Floats:
    """Return the people (rows) of a 2-D array with no missing value, or raise."""
    if bool(np.any(np.isinf(values))):
        raise ValueError("answers must not hold infinite values")
    incomplete = np.isnan(values).any(axis=1)
    if bool(incomplete.any()):
        if missing == "refuse":
            raise ValueError(
                f"{int(incomplete.sum())} of {values.shape[0]} people have a missing value; "
                "pass missing='listwise' to drop them"
            )
        values = values[~incomplete]
    if values.shape[0] < _MIN_PEOPLE:
        raise UnfittableInput(
            f"a polychoric correlation needs at least 2 people with every answer, got "
            f"{values.shape[0]}"
        )
    return values


def _check_categories(categories: tuple[Floats, ...], max_categories: int) -> None:
    """Raise ``UnfittableInput`` for an item with one category or with too many."""
    constant = [i for i, values in enumerate(categories) if values.size < _MIN_CATEGORIES]
    if constant:
        raise UnfittableInput(
            f"items {constant} have one category only: they have no correlation; drop them"
        )
    many = [i for i, values in enumerate(categories) if values.size > max_categories]
    if many:
        raise UnfittableInput(
            f"items {many} have more than {max_categories} distinct values: a polychoric "
            "correlation is for ordinal items; group the values or raise max_categories"
        )


def _warn_small(n: int, stacklevel: int) -> None:
    """Warn when there are fewer than ``SMALL_SAMPLE`` people."""
    if n < SMALL_SAMPLE:
        warnings.warn(
            f"{n} people is under {SMALL_SAMPLE}: the bootstrap interval holds the true value "
            "less often than its level",
            SmallSampleWarning,
            stacklevel=stacklevel,
        )


@dataclass(frozen=True, slots=True)
class _Pair:
    """The estimate of one pair of items, before it is put in a public result."""

    estimate: float
    interval: Interval
    table: Ints
    at_bound: bool
    resamples_at_bound: int
    end_at_bound: bool


def _pair(  # noqa: PLR0913 (the settings of one bootstrap)
    codes: Floats,
    r: int,
    c: int,
    *,
    level: float,
    n_resamples: int,
    method: IntervalMethod,
    seed: int,
) -> _Pair:
    """Return the estimate and bootstrap interval of two items given as codes, shape (people, 2).

    Raises:
        PolychoricFitError: If the search on all people does not end.
        UnfittableInput: If a resample has no value.
    """
    table = _tables(codes[None], r, c)
    pearson = float(np.corrcoef(codes[:, 0], codes[:, 1])[0, 1])
    whole = _fit(table, np.array([pearson]))
    if not bool(whole.ended[0]):
        raise PolychoricFitError(
            "the search for the correlation found no maximum of the likelihood where every "
            f"cell with a count has a probability of {_MIN_PROBABILITY} or more"
        )
    start = float(whole.rho[0])

    def statistic(samples: Floats) -> Floats:
        return _fit(_tables(samples, r, c), np.full(samples.shape[0], start)).rho

    result = bootstrap(
        codes,
        statistic,
        IID(),
        n_resamples=n_resamples,
        level=level,
        method=method,
        seed=seed,
        vectorized=True,
    )
    interval = result.estimate.interval
    replicates = result.replicates
    failed = int(np.count_nonzero(~np.isfinite(replicates)))
    if failed or not (math.isfinite(interval.lower) and math.isfinite(interval.upper)):
        raise UnfittableInput(
            f"{failed} of {replicates.size} bootstrap resamples have no polychoric correlation "
            "(an item is constant in them): there are too few people for an interval"
        )
    at_bound = np.abs(replicates) >= MAX_CORRELATION
    return _Pair(
        estimate=start,
        interval=interval,
        table=table[0].astype(np.int64),
        at_bound=bool(whole.at_bound[0]),
        resamples_at_bound=int(np.count_nonzero(at_bound)),
        end_at_bound=max(abs(interval.lower), abs(interval.upper)) >= MAX_CORRELATION,
    )


def _assumption(method: str) -> str:
    """Return the model assumption in words."""
    return (
        "people are independent; each item cuts a hidden normal variable at fixed thresholds, "
        "and each pair of hidden variables is bivariate normal; two-step estimate (thresholds "
        "from the margins, then maximum likelihood for the correlation); bootstrap over "
        f"people; {method} interval"
    )


def _thresholds(table: Ints, axis: int) -> Floats:
    """Return the thresholds of the row item (``axis=1``) or the column item (``axis=0``)."""
    below = np.cumsum(np.sum(table, axis=axis), dtype=np.int64)[:-1]
    return _quantiles(below, np.full(below.shape, int(np.sum(table)), dtype=np.int64))


def _result(  # noqa: PLR0913 (the settings of one bootstrap)
    codes: Floats,
    row_categories: Floats,
    column_categories: Floats,
    *,
    level: float,
    n_resamples: int,
    method: IntervalMethod,
    seed: int,
) -> PolychoricResult:
    """Return the public result of two items given as codes, with its warnings."""
    n = int(codes.shape[0])
    pair = _pair(
        codes,
        row_categories.size,
        column_categories.size,
        level=level,
        n_resamples=n_resamples,
        method=method,
        seed=seed,
    )
    if pair.at_bound:
        warnings.warn(
            f"the estimate is at the bound {math.copysign(MAX_CORRELATION, pair.estimate)} and "
            "the likelihood still rises there: the table has zero cells that a correlation of "
            "1 or -1 explains",
            BoundaryWarning,
            stacklevel=3,
        )
    elif pair.end_at_bound:
        warnings.warn(
            f"{pair.resamples_at_bound} of {n_resamples} bootstrap resamples have an estimate "
            "at the bound, and an end of the interval is at or beyond the bound",
            BoundaryWarning,
            stacklevel=3,
        )
    _warn_small(n, stacklevel=4)
    return PolychoricResult(
        correlation=Estimate(pair.estimate, pair.interval, n, _assumption(method)),
        table=pair.table,
        row_categories=row_categories,
        column_categories=column_categories,
        row_thresholds=_thresholds(pair.table, axis=1),
        column_thresholds=_thresholds(pair.table, axis=0),
        zero_cells=int(np.count_nonzero(pair.table == 0)),
        at_bound=pair.at_bound,
        resamples_at_bound=pair.resamples_at_bound,
    )


def polychoric(  # noqa: PLR0913 (settings are keyword-only)
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    missing: Missing = "refuse",
    max_categories: int = 10,
    level: float = 0.95,
    n_resamples: int = 2000,
    method: IntervalMethod = "percentile",
    seed: int = 0,
) -> PolychoricResult:
    """Return the polychoric correlation of two ordinal items, with a bootstrap interval.

    The categories of each item are its distinct values, in ascending order. The estimate
    is the two-step estimate of Olsson (1979). See the module notes for the bound, zero
    cells and empty categories.

    Args:
        x: The answer of each person to the first item, as numbers.
        y: The answer of each person to the second item, same length.
        missing: ``"refuse"`` raises on a NaN. ``"listwise"`` drops every person with a NaN.
        max_categories: An item with more distinct values than this is refused.
        level: Coverage of the interval, in (0, 1).
        n_resamples: Number of bootstrap resamples of the people.
        method: ``"percentile"``, ``"basic"`` or ``"bca"``, as in ``statsx.bootstrap``.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If an item has one category or more than ``max_categories``, there
            are fewer than 2 people, or a bootstrap resample has no value.
        PolychoricFitError: If the search for the correlation does not end.
        ValueError: If ``x`` and ``y`` are not 1-D of the same length, a value is infinite, a
            value is missing and ``missing="refuse"``, or a setting is not valid.
    """
    _check_settings(missing, max_categories, level, method)
    first, second = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if first.ndim != _VECTOR or second.ndim != _VECTOR or first.size != second.size:
        raise ValueError(
            f"x and y must be 1-D of the same length, got shapes {first.shape} and {second.shape}"
        )
    values = _complete(np.column_stack([first, second]), missing)
    row_categories, row_codes = _codes(values[:, 0])
    column_categories, column_codes = _codes(values[:, 1])
    _check_categories((row_categories, column_categories), max_categories)
    return _result(
        np.column_stack([row_codes, column_codes]),
        row_categories,
        column_categories,
        level=level,
        n_resamples=n_resamples,
        method=method,
        seed=seed,
    )


def polychoric_table(  # noqa: PLR0913 (settings are keyword-only)
    table: npt.ArrayLike,
    *,
    max_categories: int = 10,
    level: float = 0.95,
    n_resamples: int = 2000,
    method: IntervalMethod = "percentile",
    seed: int = 0,
) -> PolychoricResult:
    """Return the polychoric correlation of a table of counts, with a bootstrap interval.

    Row ``i`` holds the people in category ``i`` of the first item, column ``j`` those in
    category ``j`` of the second, both in ascending order. A row or column of zeros is
    dropped: ``row_categories`` and ``column_categories`` hold the positions that were kept.
    The bootstrap resamples the people that the table counts.

    Args:
        table: Shape (rows, columns). Whole counts, none negative.
        max_categories: A table with more rows or columns than this, after zeros are
            dropped, is refused.
        level: Coverage of the interval, in (0, 1).
        n_resamples: Number of bootstrap resamples of the people.
        method: ``"percentile"``, ``"basic"`` or ``"bca"``, as in ``statsx.bootstrap``.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If fewer than 2 rows or 2 columns have a count, there are more
            than ``max_categories``, there are fewer than 2 people, or a bootstrap resample
            has no value.
        PolychoricFitError: If the search for the correlation does not end.
        ValueError: If the table is not 2-D, a count is negative, not whole or not finite, or
            a setting is not valid.
    """
    _check_settings("refuse", max_categories, level, method)
    counts = np.asarray(table, dtype=np.float64)
    if counts.ndim != _MATRIX:
        raise ValueError(f"table must have shape (rows, columns), got {counts.ndim} dimensions")
    if not bool(np.all(np.isfinite(counts))):
        raise ValueError("table must hold finite counts")
    if bool(np.any(counts < 0.0)) or bool(np.any(counts != np.round(counts))):
        raise ValueError("table must hold whole counts, none negative")
    whole = counts.astype(np.int64)
    row_categories = np.flatnonzero(whole.sum(axis=1) > 0).astype(np.float64)
    column_categories = np.flatnonzero(whole.sum(axis=0) > 0).astype(np.float64)
    _check_categories((row_categories, column_categories), max_categories)
    kept = whole[np.ix_(row_categories.astype(np.intp), column_categories.astype(np.intp))]
    if int(kept.sum()) < _MIN_PEOPLE:
        raise UnfittableInput(
            f"a polychoric correlation needs at least 2 people, got {int(kept.sum())}"
        )
    row, column = np.indices(kept.shape)
    codes = np.column_stack(
        [
            np.repeat(row.reshape(-1), kept.reshape(-1)),
            np.repeat(column.reshape(-1), kept.reshape(-1)),
        ]
    ).astype(np.float64)
    return _result(
        codes,
        row_categories,
        column_categories,
        level=level,
        n_resamples=n_resamples,
        method=method,
        seed=seed,
    )


def polychoric_matrix(  # noqa: PLR0913 (settings are keyword-only)
    items: npt.ArrayLike,
    *,
    missing: Missing = "refuse",
    max_categories: int = 10,
    level: float = 0.95,
    n_resamples: int = 2000,
    method: IntervalMethod = "percentile",
    seed: int = 0,
) -> PolychoricMatrix:
    """Return the polychoric correlation of every pair of items, each with a bootstrap interval.

    Each pair is estimated on its own with the two-step estimate, as ``polychoric`` does
    with the same ``seed``. All pairs use the same resamples of the people. The matrix is
    not smoothed: when it is not positive definite the function gives a
    ``NotPositiveDefiniteWarning`` and returns it as estimated.

    Args:
        items: Shape (people, items). One row per person, one column per item, as numbers.
        missing: ``"refuse"`` raises on a NaN. ``"listwise"`` drops every person with a NaN.
        max_categories: An item with more distinct values than this is refused.
        level: Coverage of each interval, in (0, 1). The intervals are not joint.
        n_resamples: Number of bootstrap resamples of the people.
        method: ``"percentile"``, ``"basic"`` or ``"bca"``, as in ``statsx.bootstrap``.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If there are fewer than 2 items or 2 people, an item has one
            category or more than ``max_categories``, or a bootstrap resample has no value.
        PolychoricFitError: If a search for a correlation does not end.
        ValueError: If the array is not 2-D, a value is infinite, a value is missing and
            ``missing="refuse"``, or a setting is not valid.
    """
    _check_settings(missing, max_categories, level, method)
    values = np.asarray(items, dtype=np.float64)
    if values.ndim != _MATRIX:
        raise ValueError(f"items must have shape (people, items), got {values.ndim} dimensions")
    if values.shape[1] < _MIN_CATEGORIES:
        raise UnfittableInput(f"a matrix needs at least 2 items, got {values.shape[1]}")
    values = _complete(values, missing)
    n, k = int(values.shape[0]), int(values.shape[1])
    coded = [_codes(values[:, i]) for i in range(k)]
    categories = tuple(item[0] for item in coded)
    _check_categories(categories, max_categories)
    codes = np.column_stack([item[1] for item in coded])

    correlation, lower, upper = np.eye(k), np.eye(k), np.eye(k)
    zero_cells = np.zeros((k, k), dtype=np.int64)
    thresholds: list[Floats] = [np.empty(0)] * k
    at_bound: list[tuple[int, int]] = []
    ends_at_bound: list[tuple[int, int]] = []
    for i in range(k):
        for j in range(i + 1, k):
            pair = _pair(
                codes[:, [i, j]],
                categories[i].size,
                categories[j].size,
                level=level,
                n_resamples=n_resamples,
                method=method,
                seed=seed,
            )
            correlation[i, j] = correlation[j, i] = pair.estimate
            lower[i, j] = lower[j, i] = pair.interval.lower
            upper[i, j] = upper[j, i] = pair.interval.upper
            zero_cells[i, j] = zero_cells[j, i] = int(np.count_nonzero(pair.table == 0))
            thresholds[i] = _thresholds(pair.table, axis=1)
            thresholds[j] = _thresholds(pair.table, axis=0)
            if pair.at_bound:
                at_bound.append((i, j))
            elif pair.end_at_bound:
                ends_at_bound.append((i, j))
    if at_bound:
        warnings.warn(
            f"the estimates of the pairs {at_bound} are at the bound {MAX_CORRELATION} or its "
            "negative, and the likelihood still rises there",
            BoundaryWarning,
            stacklevel=2,
        )
    if ends_at_bound:
        warnings.warn(
            f"an end of the interval of the pairs {ends_at_bound} is at or beyond the bound "
            f"{MAX_CORRELATION} or its negative",
            BoundaryWarning,
            stacklevel=2,
        )
    smallest = float(np.linalg.eigvalsh(correlation)[0])
    if smallest <= _POSITIVE_DEFINITE_TOLERANCE:
        warnings.warn(
            f"the matrix is not positive definite (smallest eigenvalue {smallest:.3g}): each "
            "pair is estimated on its own; the matrix is returned as estimated, not smoothed",
            NotPositiveDefiniteWarning,
            stacklevel=2,
        )
    _warn_small(n, stacklevel=3)
    return PolychoricMatrix(
        correlation=correlation,
        lower=lower,
        upper=upper,
        level=level,
        n=n,
        categories=categories,
        thresholds=tuple(thresholds),
        zero_cells=zero_cells,
        at_bound=tuple(at_bound),
        smallest_eigenvalue=smallest,
        assumption=_assumption(method),
    )


_MIN_ITEMS_LINEAR = 4
_MIN_ITEMS_LINE = 3
_PERFECT = 1.0


def _two_measures(x: npt.ArrayLike, y: npt.ArrayLike, minimum: int) -> tuple[Floats, Floats]:
    """Return ``x`` and ``y`` as float vectors of one length, at least ``minimum`` long."""
    first, second = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if first.ndim != _VECTOR or second.ndim != _VECTOR or first.size != second.size:
        raise ValueError(
            f"x and y must be 1-D of the same length, got shapes {first.shape} and {second.shape}"
        )
    if not (np.all(np.isfinite(first)) and np.all(np.isfinite(second))):
        raise ValueError("x and y must be finite: drop the items with a missing value first")
    if first.size < minimum:
        raise ValueError(f"need at least {minimum} items, got {first.size}")
    return first, second


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def _product_moment(x: Floats, y: Floats) -> float:
    """Return Pearson's r; the data must vary in both."""
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy = float(dx @ dx), float(dy @ dy)
    if sxx == 0.0 or syy == 0.0:
        raise UnfittableInput("a measure is constant: it has no correlation")
    return min(_PERFECT, max(-_PERFECT, float(dx @ dy) / math.sqrt(sxx * syy)))


def _fisher_interval(r: float, variance: float, level: float) -> Interval:
    """Return the interval of a correlation from the variance of ``atanh(r)``."""
    if abs(r) >= _PERFECT:
        return Interval(r, r, level)
    half = NormalDist().inv_cdf(0.5 + level / 2.0) * math.sqrt(variance)
    z = math.atanh(r)
    return Interval(math.tanh(z - half), math.tanh(z + half), level)


@dataclass(frozen=True, slots=True)
class CorrelationEstimate(Estimate):
    """A correlation with its interval, and the p-value of the test that it is 0.

    It is an ``Estimate``, so code that reads ``estimate``, ``interval``, ``n`` and
    ``assumption`` is unchanged.

    Args:
        p_value: The two-sided p-value of the t test of a zero correlation, on ``n - 2``
            degrees of freedom: ``t = r * sqrt((n - 2) / (1 - r^2))``. It is 0 for ``|r| = 1``.
    """

    p_value: float


def _t_test_p_value(r: float, n: int) -> float:
    """Return the two-sided p-value of ``t = r sqrt((n - 2) / (1 - r^2))`` on ``n - 2`` df.

    It uses the survival function, so a tiny p-value keeps its digits. It is 0 for ``|r| = 1``.
    """
    if abs(r) >= _PERFECT:
        return 0.0
    df = float(n - 2)
    t = abs(r) * math.sqrt(df / (1.0 - r * r))
    return min(1.0, 2.0 * float(t_sf(t, df)[()]))


def pearson(x: npt.ArrayLike, y: npt.ArrayLike, *, level: float = 0.95) -> CorrelationEstimate:
    """Return Pearson's correlation of two measures with a Fisher z interval.

    The interval is ``tanh(atanh(r) +- z / sqrt(n - 3))``. It assumes that the pair is
    bivariate normal and the items are independent. In simulation of normal data its coverage is
    94.3% to 95.8% for n from 10 to 20, with and without ties (``docs/methods/correlation.md``).
    A perfect correlation (``|r| = 1``) has the interval ``(r, r)``.

    The p-value is the two-sided t test of a zero correlation on ``n - 2`` degrees of freedom,
    the one of ``scipy.stats.pearsonr``. It assumes a bivariate normal pair.

    Args:
        x: One measure per item.
        y: The other measure of the same items.
        level: Coverage of the interval, in (0, 1).

    Raises:
        UnfittableInput: If ``x`` or ``y`` is constant.
        ValueError: If the vectors differ in length, have fewer than 4 items, hold a value that
            is not finite, or ``level`` is not in (0, 1).
    """
    _check_level(level)
    first, second = _two_measures(x, y, _MIN_ITEMS_LINEAR)
    r = _product_moment(first, second)
    n = first.size
    return CorrelationEstimate(
        estimate=r,
        interval=_fisher_interval(r, 1.0 / (n - 3.0), level),
        n=n,
        assumption=(
            "items are independent; the pair is bivariate normal; Pearson's r with a Fisher z "
            "interval and a t test of a zero correlation"
        ),
        p_value=_t_test_p_value(r, n),
    )


def _spearman_of(pairs: Floats) -> float:
    """Return Spearman's rho of the rows of ``pairs``, NaN when a column is constant."""
    ranks_x, ranks_y = midranks(pairs[:, 0]), midranks(pairs[:, 1])
    dx, dy = ranks_x - ranks_x.mean(), ranks_y - ranks_y.mean()
    sxx, syy = float(dx @ dx), float(dy @ dy)
    if sxx == 0.0 or syy == 0.0:
        return math.nan
    return float(dx @ dy) / math.sqrt(sxx * syy)


def _midranks_by_row(values: Floats) -> Floats:
    """Return the midranks, from 1, of each row of ``values`` (tied values share the mean rank)."""
    count = values.shape[1]
    order = np.argsort(values, axis=1, kind="stable")
    ordered = np.take_along_axis(values, order, axis=1)
    starts = np.ones(ordered.shape, dtype=np.bool_)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    ends = np.ones(ordered.shape, dtype=np.bool_)
    ends[:, :-1] = starts[:, 1:]
    position: Ints = np.arange(count, dtype=np.int64)
    first: Ints = np.maximum.accumulate(np.where(starts, position, 0), axis=1)
    last: Ints = np.minimum.accumulate(np.where(ends, position, count - 1)[:, ::-1], axis=1)[
        :, ::-1
    ]
    ranks = np.empty(ordered.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, 0.5 * (first + last) + 1.0, axis=1)
    return ranks


def _spearman_by_resample(stack: Floats) -> Floats:
    """Return Spearman's rho of each (n, 2) resample of a stack (resamples, n, 2).

    The value is NaN where a column of a resample is constant. It is the vectorized form of
    ``_spearman_of``, so the bootstrap runs without a Python loop over resamples.
    """
    rx, ry = _midranks_by_row(stack[:, :, 0]), _midranks_by_row(stack[:, :, 1])
    dx, dy = rx - rx.mean(axis=1, keepdims=True), ry - ry.mean(axis=1, keepdims=True)
    sxx, syy = np.sum(dx * dx, axis=1), np.sum(dy * dy, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.sum(dx * dy, axis=1) / np.sqrt(sxx * syy)
    return np.where((sxx == 0.0) | (syy == 0.0), np.nan, rho)


def spearman(  # noqa: PLR0913 (settings are keyword-only)
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    level: float = 0.95,
    interval: Literal["fisher", "bootstrap"] = "fisher",
    n_resamples: int = 2000,
    seed: int = 0,
) -> CorrelationEstimate:
    """Return Spearman's rank correlation of two measures with an interval and a p-value.

    Rho is Pearson's correlation of the midranks, so tied values share their mean rank. With
    ``interval="fisher"`` the interval is ``tanh(atanh(rho) +- z * sqrt((1 + rho^2 / 2) / (n - 3)))``
    (Bonett and Wright 2000). Their paper derives it for continuous data without ties; with ties
    it is an approximation. With ``interval="bootstrap"`` the items are resampled with their
    pairs and the interval is the percentile interval of rho. For 10 to 20 items of normal data the
    Fisher interval has a coverage of 94.8% to 96.6% and the bootstrap interval 92% to 99%, and
    under 95% when there are ties; use the default (``docs/methods/correlation.md``).

    The p-value is the t approximation of ``scipy.stats.spearmanr``: the two-sided p-value of
    ``t = rho * sqrt((n - 2) / (1 - rho^2))`` on ``n - 2`` degrees of freedom. It is not the exact
    permutation p-value, which R's ``cor.test`` gives for n below 1290 without ties. The two
    differ for small n: for the 9 pairs of the ``cor.test`` example (rho = 0.6) the exact p-value
    is 0.0968 and this one is 0.0876. Do not trust the approximation below about 10 items.

    Args:
        x: One measure per item.
        y: The other measure of the same items.
        level: Coverage of the interval, in (0, 1).
        interval: ``"fisher"`` (default) or ``"bootstrap"``.
        n_resamples: Number of bootstrap resamples; used by ``"bootstrap"`` only.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If ``x`` or ``y`` is constant.
        ValueError: If the vectors differ in length, have fewer than 4 items, hold a value that
            is not finite, ``level`` is not in (0, 1), or ``interval`` is unknown.
    """
    _check_level(level)
    if interval not in ("fisher", "bootstrap"):
        raise ValueError(f"interval must be 'fisher' or 'bootstrap', got {interval!r}")
    first, second = _two_measures(x, y, _MIN_ITEMS_LINEAR)
    pairs = np.column_stack([first, second])
    rho = _spearman_of(pairs)
    if math.isnan(rho):
        raise UnfittableInput("a measure is constant: it has no correlation")
    n = first.size
    if interval == "bootstrap":
        result = bootstrap(
            pairs,
            _spearman_by_resample,
            IID(),
            n_resamples=n_resamples,
            level=level,
            seed=seed,
            vectorized=True,
        )
        return CorrelationEstimate(
            estimate=rho,
            interval=result.estimate.interval,
            n=n,
            assumption=(
                "items are independent; Spearman's rho of the midranks; bootstrap over items, "
                f"percentile interval{result.dropped_note}; p-value by the t approximation"
            ),
            p_value=_t_test_p_value(rho, n),
        )
    return CorrelationEstimate(
        estimate=rho,
        interval=_fisher_interval(rho, (1.0 + rho * rho / 2.0) / (n - 3.0), level),
        n=n,
        assumption=(
            "items are independent; Spearman's rho of the midranks; Fisher z interval with the "
            "variance (1 + rho^2 / 2) / (n - 3) of Bonett and Wright (2000); p-value by the t "
            "approximation"
        ),
        p_value=_t_test_p_value(rho, n),
    )


def sign_agreement(x: npt.ArrayLike, y: npt.ArrayLike, *, level: float = 0.95) -> Estimate:
    """Return the share of items where ``x`` and ``y`` have the same sign, with a Wilson interval.

    The sign of 0 is 0, so an item with ``x = 0`` and ``y = 0`` agrees and an item with
    ``x = 0`` and ``y > 0`` does not. Use it on measures that are centred on a meaningful zero,
    such as differences of two systems on two metrics.

    The share is not corrected for chance: two independent measures with mostly positive values
    agree in sign most of the time. For a chance-corrected agreement of labels see
    ``statsx.agreement`` (Cohen's and Fleiss' kappa, Krippendorff's alpha).

    Args:
        x: One measure per item.
        y: The other measure of the same items.
        level: Coverage of the interval, in (0, 1).

    Raises:
        ValueError: If the vectors differ in length or are empty, hold a value that is not
            finite, or ``level`` is not in (0, 1).
    """
    _check_level(level)
    first, second = _two_measures(x, y, 1)
    agree = int(np.count_nonzero(np.sign(first) == np.sign(second)))
    share = proportion_interval(agree, first.size, method="wilson", level=level)
    return Estimate(
        estimate=share.estimate,
        interval=share.interval,
        n=first.size,
        assumption=(
            "items are independent; the share of items where the two signs agree (0 is its own "
            "sign); Wilson score interval"
        ),
    )


@dataclass(frozen=True, slots=True)
class LineFit:
    """The least squares line ``y = intercept + slope * x``.

    Args:
        slope: The slope with a Student t interval on ``n - 2`` degrees of freedom.
        intercept: The value of ``y`` at ``x = 0``, with its interval. It is far from the data
            when ``x = 0`` is, and then its interval is wide.
        r_squared: The share of the variance of ``y`` that the line explains.
        residual_sd: The standard deviation of the residuals, on ``n - 2`` degrees of freedom.
        df: The degrees of freedom, ``n - 2``.
        slope_se: The standard error of the slope, ``s / sqrt(Sxx)``.
        slope_p_value: The two-sided p-value of the t test that the slope is 0, on ``n - 2``
            degrees of freedom (the p-value of ``scipy.stats.linregress``). It equals the
            p-value of Pearson's correlation of the same data.
    """

    slope: Estimate
    intercept: Estimate
    r_squared: float
    residual_sd: float
    df: int
    slope_se: float
    slope_p_value: float

    def predict(self, x: npt.ArrayLike) -> Floats:
        """Return ``intercept + slope * x``."""
        return np.asarray(
            self.intercept.estimate + self.slope.estimate * np.asarray(x, dtype=np.float64),
            dtype=np.float64,
        )


def _slope_p_value(slope: float, se: float, df: float) -> float:
    """Return the two-sided p-value of the t test of ``slope = 0``; 1 if both are 0, 0 if ``se`` is 0."""
    if se == 0.0:
        return 1.0 if slope == 0.0 else 0.0
    return min(1.0, 2.0 * float(t_sf(abs(slope) / se, df)[()]))


def fit_line(x: npt.ArrayLike, y: npt.ArrayLike, *, level: float = 0.95) -> LineFit:
    """Return the ordinary least squares line of ``y`` on ``x`` with intervals.

    The intervals are ``estimate +- t * se`` with Student's t on ``n - 2`` degrees of freedom,
    ``se(slope) = s / sqrt(Sxx)`` and ``se(intercept) = s * sqrt(1 / n + mean(x)^2 / Sxx)``,
    where ``s`` is the residual standard deviation. It assumes independent items, a linear mean,
    a constant error variance and about normal errors.

    Args:
        x: The measure to regress on, one value per item.
        y: The measure to explain, same length.
        level: Coverage of the intervals, in (0, 1).

    Raises:
        UnfittableInput: If ``x`` is constant.
        ValueError: If the vectors differ in length, have fewer than 3 items, hold a value that
            is not finite, or ``level`` is not in (0, 1).
    """
    _check_level(level)
    first, second = _two_measures(x, y, _MIN_ITEMS_LINE)
    n = first.size
    dx, dy = first - first.mean(), second - second.mean()
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if sxx == 0.0:
        raise UnfittableInput("x is constant: the slope is undefined")
    slope = sxy / sxx
    intercept = float(second.mean()) - slope * float(first.mean())
    sse = max(syy - slope * sxy, 0.0)
    df = n - 2
    sd = math.sqrt(sse / df)
    quantile = float(t_ppf(0.5 + level / 2.0, float(df))[()])
    se_slope = sd / math.sqrt(sxx)
    se_intercept = sd * math.sqrt(1.0 / n + float(first.mean()) ** 2 / sxx)
    assumption = (
        "items are independent; the mean of y is linear in x with constant error variance and "
        "about normal errors; ordinary least squares with Student t intervals"
    )
    return LineFit(
        slope=Estimate(
            slope,
            Interval(slope - quantile * se_slope, slope + quantile * se_slope, level),
            n,
            assumption,
        ),
        intercept=Estimate(
            intercept,
            Interval(
                intercept - quantile * se_intercept, intercept + quantile * se_intercept, level
            ),
            n,
            assumption,
        ),
        r_squared=0.0 if syy == 0.0 else min(1.0, sxy * sxy / (sxx * syy)),
        residual_sd=sd,
        df=df,
        slope_se=se_slope,
        slope_p_value=_slope_p_value(slope, se_slope, float(df)),
    )
