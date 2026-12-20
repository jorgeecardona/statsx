"""Reliability of a sum score: Cronbach's alpha and McDonald's omega, with intervals.

The input is an array with one row per person and one column per item. The sum score of a
person is the sum of the row. Reliability is the share of the variance of the sum score that
is not measurement error. ``cronbach_alpha(items)`` returns alpha as an ``Estimate``.
``mcdonald_omega(items)`` returns omega with the one-factor model it comes from.
``fit_one_factor(covariance)`` fits that model to a covariance or correlation matrix. Each
interval is a bootstrap interval that resamples people (rows).

This is not agreement between raters. ``statsx.agreement.krippendorff_alpha`` is another
quantity with the same Greek letter. It is also not the reliability diagram of
``statsx.calibration``.

Alpha (Cronbach 1951). With ``k`` items, ``S`` their sample covariance matrix, ``tr(S)`` the
sum of the item variances and ``1'S1`` the variance of the sum score::

    alpha = k / (k - 1) * (1 - tr(S) / 1'S1)

Alpha equals the reliability of the sum score when the errors are uncorrelated and all items
have the same loading on one factor (essential tau-equivalence). With uncorrelated errors and
unequal loadings it is below the reliability. With correlated errors it can be above. For 0/1
items it is the formula 20 of Kuder and Richardson (1937).

Omega (McDonald 1999, p. 89). The one-factor model is ``Sigma = l l' + diag(u)``, with ``l``
the loadings and ``u`` the unique variances. This module computes omega total under one
factor. It is not omega hierarchical, which needs a model with group factors. Two forms:

- ``total_variance="model"`` (default): ``(sum l)^2 / ((sum l)^2 + sum u)``. The denominator
  is the variance of the sum score that the model implies. This is coefficient omega of
  McDonald (1999), equation 13 of Kelley and Pornprasertmanit (2016).
- ``total_variance="observed"``: ``(sum l)^2 / 1'S1``. The denominator is the observed
  variance of the sum score. Kelley and Pornprasertmanit (2016, equation 15) recommend this
  form when one factor does not fit exactly, and call it hierarchical omega. It can be above
  1 when the model fits badly.

The fit. The loadings are the maximum likelihood estimates under normal items (Joreskog
1967). The model is fitted to the correlation matrix, and the loadings are then multiplied by
the standard deviations of the items. Maximum likelihood gives the same omega on any scale
of the items. The discrepancy ``F = log det(Sigma) + tr(R Sigma^-1)`` is minimised by a
damped Newton method on the loadings and unique variances together. A step is taken only
when it lowers ``F``. The start is that of Joreskog (1967): unique variances from the
diagonal of the inverse correlation matrix.

Convergence is a check of the first-order conditions and not of the step size. The fit ends
when every derivative of ``F`` is below ``1e-8`` in size, for each loading and each unique
variance that is not at its lower bound. A unique variance at the bound must have a
derivative that points out of the allowed range. The second derivatives are checked at that
point: if ``F`` still goes down in one direction (a saddle point), the fit moves that way
and goes on. A fit that does not end in 200 iterations raises ``OneFactorFitError``. Only
one start is used, so another local minimum is not searched for.

Heywood cases. A standardized unique variance cannot go below ``HEYWOOD_FLOOR`` (0.005, the
default lower bound of ``factanal`` in R). When the fit ends with an item at the bound, the
item is listed in ``OneFactorFit.heywood`` and ``mcdonald_omega`` gives a
``HeywoodWarning``. Omega is then the estimate under that bound. Heywood cases are frequent
with 3 items, with few people and with one loading near 1.

What is refused, with ``UnfittableInput``:

- Fewer than 2 items for alpha, fewer than 3 for omega. With 2 items the one-factor model
  has more parameters than the covariance matrix has entries.
- For omega, no more people than items. The covariance matrix is then singular.
- A constant item. Its correlations do not exist. Drop it.
- A sum score with no variance.
- A bootstrap resample with no value. This happens with very few people.

A missing value (NaN) raises ``ValueError`` unless ``missing="listwise"``, which drops every
person with a missing value. There is no pairwise option.

What gives a warning:

- ``ItemDirectionWarning``: an item goes against the others. For alpha, its covariance with
  the sum of the other items is negative. For omega, its loading is negative. Such an item
  lowers both numbers, and alpha can be negative. If the item is negatively keyed, name it
  in ``reverse``. The functions never reverse an item on their own.
- ``SmallSampleWarning``: fewer than ``SMALL_SAMPLE`` people. 100 is a convention.
- ``HeywoodWarning``: see above.

In a resample, an item that is constant there has variance 0 and adds nothing to the sum
score. Alpha is computed as it is. Omega is fitted on the other items, and the constant item
gets loading 0.

Coverage of the percentile interval at 95%. 500 simulated samples per row from a one-factor
model with normal items and loadings spread evenly from 0.4 to 0.8, 400 resamples per sample
(``coverage`` in ``tests/test_reliability.py``; the tests run a smaller version). Each number
has a simulation error of about 1 point. No sample was refused:

| People | Items | alpha | omega, model | omega, observed |
|---|---|---|---|---|
| 30 | 6 | 90.6% | 92.0% | 95.0% |
| 50 | 6 | 92.6% | 94.0% | 95.4% |
| 100 | 6 | 93.0% | 94.2% | 94.2% |
| 200 | 6 | 91.6% | 92.8% | 92.6% |
| 50 | 3 | 92.8% | 91.2% | 90.0% |

Where the interval is poor:

- Every row. The interval holds the true value in 91% to 95% of the samples, not in 95%.
  It is lowest for alpha with 30 people.
- Three items. The model has no spare degrees of freedom and Heywood cases are frequent.
- A model that does not fit. Kelley and Pornprasertmanit (2016) report poor coverage of
  the intervals of omega with the model variance when one factor does not fit, most of all
  with few people and high reliability. The table above is for a model that fits.
- Items with few categories. The model is for continuous items. For 0/1 and short ordinal
  items the loadings on the product-moment correlations are too low.

References:
    Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests.
    *Psychometrika* 16(3):297-334. https://doi.org/10.1007/BF02310555.

    Kuder, G. F., & Richardson, M. W. (1937). The theory of the estimation of test
    reliability. *Psychometrika* 2(3):151-160. https://doi.org/10.1007/BF02288391.

    McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Lawrence Erlbaum Associates.
    Omega of a one-factor model (p. 89).

    Joreskog, K. G. (1967). Some contributions to maximum likelihood factor analysis.
    *Psychometrika* 32(4):443-482. https://doi.org/10.1007/BF02289658.

    Kelley, K., & Pornprasertmanit, S. (2016). Confidence intervals for population
    reliability coefficients: evaluation of methods, recommendations, and software for
    composite measures. *Psychological Methods* 21(1):69-92.
    https://doi.org/10.1037/a0040086. The two forms of omega, and bootstrap intervals.

    Dunn, T. J., Baguley, T., & Brunsden, V. (2014). From alpha to omega: a practical
    solution to the pervasive problem of internal consistency estimation. *British Journal
    of Psychology* 105(3):399-412. https://doi.org/10.1111/bjop.12046.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.bootstrap import IID, IntervalMethod, bootstrap
from statsx.errors import StatsxError, UnfittableInput
from statsx.result import Estimate

Missing = Literal["refuse", "listwise"]
TotalVariance = Literal["model", "observed"]
Floats = npt.NDArray[np.float64]

SMALL_SAMPLE = 100
"""Fewer people than this gives a ``SmallSampleWarning``. A convention."""

HEYWOOD_FLOOR = 0.005
"""Lower bound of a standardized unique variance. The default of ``factanal`` in R."""

_MATRIX = 2
_MIN_ITEMS_ALPHA = 2
_MIN_ITEMS_OMEGA = 3
_MAX_ITERATIONS = 200
_GRADIENT_TOLERANCE = 1e-8
_MAX_DAMPING = 1e12
_MIN_DAMPING = 1e-8
_CURVATURE_TOLERANCE = 1e-7


class ItemDirectionWarning(UserWarning):
    """An item goes against the other items; it may be negatively keyed."""


class SmallSampleWarning(UserWarning):
    """Fewer than ``SMALL_SAMPLE`` people; the interval holds the true value too rarely."""


class HeywoodWarning(UserWarning):
    """The fit ended with a unique variance at its lower bound (a Heywood case)."""


class OneFactorFitError(StatsxError, RuntimeError):
    """The one-factor fit did not reach its first-order conditions."""


@dataclass(frozen=True, slots=True)
class OneFactorFit:
    """The maximum likelihood fit of one factor to a covariance matrix.

    The model is ``Sigma = loadings loadings' + diag(uniquenesses)``, in the units of the
    covariance matrix that was fitted.

    Args:
        loadings: One loading per item. The sign is set so that their sum is not negative.
        uniquenesses: One unique variance per item.
        heywood: Positions of the items whose standardized unique variance is at
            ``HEYWOOD_FLOOR``. Empty for a regular fit.
        rmsr: Root mean square of the residual correlations off the diagonal: observed minus
            ``standardized_loadings[i] * standardized_loadings[j]``. A size of misfit.
        iterations: Steps of the Newton method taken.
    """

    loadings: Floats = field(repr=False)
    uniquenesses: Floats = field(repr=False)
    heywood: tuple[int, ...]
    rmsr: float
    iterations: int
    assumption: str = field(
        default=(
            "One common factor explains the covariance between the items; the rest is item noise "
            "that is independent between items."
        ),
        repr=False,
    )

    @property
    def standardized_loadings(self) -> Floats:
        """Return the loadings for items scaled to variance 1 under the model."""
        return self.loadings / np.sqrt(self.loadings**2 + self.uniquenesses)

    @property
    def omega(self) -> float:
        """Return omega total with the total variance of the model.

        ``(sum loadings)^2 / ((sum loadings)^2 + sum uniquenesses)``.
        """
        common = float(np.sum(self.loadings)) ** 2
        return common / (common + float(np.sum(self.uniquenesses)))


@dataclass(frozen=True, slots=True)
class OmegaResult:
    """McDonald's omega of a sum score, and the one-factor fit it comes from.

    Args:
        omega: Omega total under one factor, with its bootstrap interval over people.
        fit: The fit on all people, in the units of the items.
        total_variance: ``"model"`` or ``"observed"``: the denominator of ``omega``.
    """

    omega: Estimate
    fit: OneFactorFit
    total_variance: TotalVariance


def _row_sums(a: Floats) -> Floats:
    """Return the sum of each row."""
    return np.asarray(np.sum(a, axis=1), dtype=np.float64)


def _objective(r: Floats, lam: Floats, psi: Floats) -> Floats:
    """Return ``log det(Sigma) + tr(R Sigma^-1)`` for each correlation matrix of a stack."""
    w = lam / psi
    denominator = 1.0 + np.sum(lam * w, axis=1)
    trace = np.sum(1.0 / psi, axis=1) - np.einsum("bi,bij,bj->b", w, r, w) / denominator
    return np.sum(np.log(psi), axis=1) + np.log(denominator) + trace


def _start(r: Floats) -> tuple[Floats, Floats]:
    """Return the start of Joreskog (1967): unique variances from the inverse of each ``r``."""
    p = r.shape[1]
    with np.errstate(all="ignore"):
        try:
            inverse = np.diagonal(np.linalg.inv(r), axis1=1, axis2=2)
        except np.linalg.LinAlgError:
            inverse = np.diagonal(np.linalg.pinv(r, hermitian=True), axis1=1, axis2=2)
        psi = np.nan_to_num((1.0 - 0.5 / p) / inverse, nan=0.5, posinf=1.0, neginf=0.5)
    psi = np.clip(psi, HEYWOOD_FLOOR, 1.0)
    scale = 1.0 / np.sqrt(psi)
    values, vectors = np.linalg.eigh(r * scale[:, :, None] * scale[:, None, :])
    size = np.sqrt(np.maximum(values[:, -1] - 1.0, 1e-4))
    return np.sqrt(psi) * vectors[:, :, -1] * size[:, None], psi


def _derivatives(
    r: Floats, lam: Floats, psi: Floats
) -> tuple[Floats, npt.NDArray[np.bool_], Floats, Floats]:
    """Return the derivatives of the discrepancy of each matrix of a stack.

    The parameters are the loadings, then the unique variances. Returns the first
    derivatives, which parameters are free, the second derivatives and their expected value
    (the Fisher information). A unique variance at the bound whose derivative is positive is
    not free: its rows and columns are 0.
    """
    count, p = lam.shape
    corner = np.arange(p, dtype=np.intp)
    w = lam / psi
    inverse = -w[:, :, None] * w[:, None, :] / (1.0 + np.sum(lam * w, axis=1))[:, None, None]
    inverse[:, corner, corner] += 1.0 / psi
    slope = inverse - inverse @ r @ inverse
    v = np.einsum("bij,bj->bi", slope, lam)
    gradient = np.concatenate([2.0 * v, slope[:, corner, corner]], axis=1)
    held = (psi <= HEYWOOD_FLOOR) & (gradient[:, p:] > 0.0)
    free = np.concatenate([np.ones_like(held), ~held], axis=1)
    u = np.einsum("bij,bj->bi", inverse, lam)
    cu, cv = _row_sums(lam * u)[:, None, None], _row_sums(lam * v)[:, None, None]
    uv = u[:, :, None] * v[:, None, :]
    expected = np.empty((count, 2 * p, 2 * p))
    expected[:, :p, :p] = 2.0 * (cu * inverse + u[:, :, None] * u[:, None, :])
    expected[:, :p, p:] = 2.0 * inverse * u[:, None, :]
    expected[:, p:, p:] = inverse * inverse
    # What the misfit adds to the expected second derivatives. It is 0 when the model fits.
    misfit = np.empty_like(expected)
    misfit[:, :p, :p] = 2.0 * (slope - uv - np.swapaxes(uv, 1, 2) - cv * inverse - cu * slope)
    misfit[:, :p, p:] = -2.0 * (slope * u[:, None, :] + inverse * v[:, None, :])
    misfit[:, p:, p:] = -2.0 * inverse * slope
    for block in (expected, misfit):
        block[:, p:, :p] = np.swapaxes(block[:, :p, p:], 1, 2)
    both = free[:, :, None] & free[:, None, :]
    return np.where(free, gradient, 0.0), free, (expected + misfit) * both, expected * both


def _leave_saddle(  # noqa: PLR0913 (the state of the fits at a saddle point)
    r: Floats,
    lam: Floats,
    psi: Floats,
    value: Floats,
    *,
    hessian: Floats,
    free: npt.NDArray[np.bool_],
) -> tuple[Floats, Floats, Floats, npt.NDArray[np.bool_]]:
    """Move each fit along its direction of most negative curvature, when it has one.

    Returns the new loadings, unique variances and discrepancy, and which fits moved. A fit
    that did not move is at a local minimum.
    """
    p = lam.shape[1]
    system = hessian.copy()
    np.einsum("bii->bi", system)[...] += ~free
    moved = np.zeros(lam.shape[0], dtype=np.bool_)
    try:
        # The usual case: every matrix of second derivatives is positive definite.
        np.linalg.cholesky(system)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(system)
    else:
        return lam, psi, value, moved
    direction = vectors[:, :, 0]
    for size in (0.2, -0.2, 0.05, -0.05, 0.01, -0.01):
        trial_lam = lam + size * direction[:, :p]
        trial_psi = np.clip(psi + size * direction[:, p:], HEYWOOD_FLOOR, None)
        trial = _objective(r, trial_lam, trial_psi)
        better = (values[:, 0] < -_CURVATURE_TOLERANCE) & (trial < value - 1e-10)
        lam = np.where(better[:, None], trial_lam, lam)
        psi = np.where(better[:, None], trial_psi, psi)
        value = np.where(better, trial, value)
        moved |= better
    return lam, psi, value, moved


def _newton(
    r: Floats, lam: Floats, psi: Floats
) -> tuple[Floats, Floats, npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Minimise the discrepancy of each matrix of a stack by a damped Newton method.

    Returns the loadings, the unique variances, the steps taken and whether each fit reached
    its first-order conditions at a point that is not a saddle point.
    """
    count, p = lam.shape
    lam, psi = lam.copy(), psi.copy()
    value = _objective(r, lam, psi)
    damping = np.zeros(count)
    steps = np.zeros(count, dtype=np.int64)
    converged = np.zeros(count, dtype=np.bool_)
    live = np.arange(count, dtype=np.intp)
    for _ in range(_MAX_ITERATIONS + 1):
        gradient, free, hessian, expected = _derivatives(r[live], lam[live], psi[live])
        flat = np.flatnonzero(np.max(np.abs(gradient), axis=1) < _GRADIENT_TOLERANCE)
        done = np.zeros(live.size, dtype=np.bool_)
        if flat.size:
            at = live[flat]
            lam[at], psi[at], value[at], moved = _leave_saddle(
                r[at], lam[at], psi[at], value[at], hessian=hessian[flat], free=free[flat]
            )
            converged[at[~moved]] = True
            steps[at[moved]] += 1
            done[flat] = True
        # A fit that left a saddle point gets new derivatives in the next round.
        todo = np.flatnonzero(~done)
        diagonal = np.einsum("bii->bi", expected) + 1e-8
        while todo.size:
            at = live[todo]
            system = hessian[todo].copy()
            np.einsum("bii->bi", system)[...] += (
                np.maximum(damping[at], 1e-12)[:, None] * diagonal[todo] + ~free[todo]
            )
            with np.errstate(all="ignore"):
                try:
                    step = np.linalg.solve(system, -gradient[todo][:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    step = np.full((todo.size, 2 * p), math.nan)
                trial_lam = lam[at] + step[:, :p]
                trial_psi = np.maximum(psi[at] + step[:, p:], HEYWOOD_FLOOR)
                trial = _objective(r[at], trial_lam, trial_psi)
            # Near the minimum the change of the discrepancy is below rounding. The derivatives
            # decide convergence, so a step is taken when it does not raise the value beyond that.
            accept = trial <= value[at] + 1e-12 * (1.0 + np.abs(value[at]))
            taken = at[accept]
            lam[taken], psi[taken], value[taken] = (
                trial_lam[accept],
                trial_psi[accept],
                trial[accept],
            )
            damping[taken] = np.where(damping[taken] > _MIN_DAMPING, damping[taken] / 10.0, 0.0)
            steps[taken] += 1
            damping[at[~accept]] = np.maximum(10.0 * damping[at[~accept]], 100.0 * _MIN_DAMPING)
            todo = todo[~accept]
            todo = todo[damping[live[todo]] <= _MAX_DAMPING]
        live = live[~converged[live] & (damping[live] <= _MAX_DAMPING)]
        if live.size == 0:
            break
    return lam, psi, steps, converged


def _fit_correlations(
    r: Floats, start: tuple[Floats, Floats] | None = None
) -> tuple[Floats, Floats, npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Return standardized loadings, unique variances, steps and convergence of a stack.

    Each fit starts from ``start`` when given. A fit that fails from there, and every fit
    with no ``start``, starts from ``_start``. The sum of the loadings is not negative.
    """
    count = r.shape[0]
    if start is None:
        lam, psi, steps, converged = _newton(r, *_start(r))
    else:
        lam, psi, steps, converged = _newton(
            r, np.tile(start[0], (count, 1)), np.tile(start[1], (count, 1))
        )
        again = np.flatnonzero(~converged)
        if again.size:
            lam[again], psi[again], steps[again], converged[again] = _newton(
                r[again], *_start(r[again])
            )
    lam = np.where(np.sum(lam, axis=1, keepdims=True) < 0.0, -lam, lam)
    return lam, psi, steps, converged


def _fit_covariance(covariance: Floats) -> tuple[OneFactorFit, tuple[Floats, Floats]]:
    """Return the fit of a covariance matrix with positive variances, and its standardized form.

    Raises:
        OneFactorFitError: If the fit does not reach its first-order conditions.
    """
    deviation = np.sqrt(np.diagonal(covariance))
    r = covariance / np.outer(deviation, deviation)
    loadings, uniquenesses, steps, converged = _fit_correlations(r[None])
    if not bool(converged[0]):
        raise OneFactorFitError(
            "the one-factor fit did not reach its first-order conditions in "
            f"{_MAX_ITERATIONS} iterations"
        )
    lam, psi = loadings[0], uniquenesses[0]
    residual = (r - np.outer(lam, lam))[np.triu_indices(r.shape[0], k=1)]
    fit = OneFactorFit(
        loadings=lam * deviation,
        uniquenesses=psi * deviation**2,
        heywood=tuple(int(i) for i in np.flatnonzero(psi <= HEYWOOD_FLOOR)),
        rmsr=float(np.sqrt(np.mean(residual**2))),
        iterations=int(steps[0]),
    )
    return fit, (lam, psi)


def fit_one_factor(covariance: npt.ArrayLike) -> OneFactorFit:
    """Return the maximum likelihood fit of one factor to a covariance or correlation matrix.

    The fit is done on the correlation matrix, and the result is in the units of
    ``covariance``. See the module notes for the algorithm and its convergence check.
    ``OneFactorFit.omega`` is then omega with the total variance of the model.

    Args:
        covariance: A symmetric matrix of at least 3 items with positive variances.

    Raises:
        UnfittableInput: If there are fewer than 3 items, or a variance is 0.
        OneFactorFitError: If the fit does not reach its first-order conditions.
        ValueError: If the matrix is not square, not symmetric or not finite, or a variance is
            negative.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != _MATRIX or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"covariance must be a square matrix, got shape {matrix.shape}")
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError("covariance must be finite")
    variances = np.diagonal(matrix)
    scale = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-10 * scale):
        raise ValueError("covariance must be symmetric")
    if bool(np.any(variances < 0.0)):
        raise ValueError("a variance on the diagonal is negative")
    if matrix.shape[0] < _MIN_ITEMS_OMEGA:
        raise UnfittableInput(
            f"one factor needs at least {_MIN_ITEMS_OMEGA} items, got {matrix.shape[0]}"
        )
    constant = np.flatnonzero(variances == 0.0)
    if constant.size:
        raise UnfittableInput(f"items {constant.tolist()} have variance 0: drop them")
    fit, _ = _fit_covariance((matrix + matrix.T) / 2.0)
    return fit


def _as_items(
    items: npt.ArrayLike, reverse: Sequence[int], missing: Missing, min_items: int, name: str
) -> Floats:
    """Return the people-by-items array, checked, with the ``reverse`` items negated."""
    if missing not in get_args(Missing):
        raise ValueError(f"missing must be 'refuse' or 'listwise', got {missing!r}")
    values = np.array(items, dtype=np.float64)
    if values.ndim != _MATRIX:
        raise ValueError(f"items must have shape (people, items), got {values.ndim} dimensions")
    if bool(np.any(np.isinf(values))):
        raise ValueError("items must not hold infinite values")
    incomplete = np.isnan(values).any(axis=1)
    if bool(incomplete.any()):
        if missing == "refuse":
            raise ValueError(
                f"{int(incomplete.sum())} of {values.shape[0]} people have a missing value; "
                "pass missing='listwise' to drop them"
            )
        values = values[~incomplete]
    n, k = values.shape
    if k < min_items:
        raise UnfittableInput(f"{name} needs at least {min_items} items, got {k}")
    if n < _MATRIX:
        raise UnfittableInput(f"{name} needs at least 2 people with every item, got {n}")
    columns = [int(i) for i in reverse]
    if len(set(columns)) != len(columns) or any(not 0 <= i < k for i in columns):
        raise ValueError(f"reverse must hold distinct item positions in 0..{k - 1}, got {columns}")
    values[:, columns] *= -1.0
    constant = np.flatnonzero(np.ptp(values, axis=0) == 0.0)
    if constant.size:
        raise UnfittableInput(
            f"items {constant.tolist()} are constant: they have no correlation with the other "
            "items; drop them"
        )
    return values


def _check_settings(level: float, method: str) -> None:
    """Raise ``ValueError`` for a level outside (0, 1) or an unknown interval method."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if method not in get_args(IntervalMethod):
        raise ValueError(f"method must be 'percentile', 'basic' or 'bca', got {method!r}")


def _warn_small(n: int) -> None:
    """Warn when there are fewer than ``SMALL_SAMPLE`` people."""
    if n < SMALL_SAMPLE:
        warnings.warn(
            f"{n} people is under {SMALL_SAMPLE}: the bootstrap interval holds the true value "
            "less often than its level",
            SmallSampleWarning,
            stacklevel=3,
        )


def _warn_direction(against: npt.NDArray[np.intp], why: str) -> None:
    """Warn when some items go against the others."""
    if against.size:
        warnings.warn(
            f"items {against.tolist()} {why}; if they are negatively keyed, pass them in reverse=",
            ItemDirectionWarning,
            stacklevel=3,
        )


def _covariances(samples: Floats) -> Floats:
    """Return the covariance matrix of the items of each sample of a stack (samples, people, items)."""
    centred = samples - samples.mean(axis=1, keepdims=True)
    return np.swapaxes(centred, 1, 2) @ centred / (samples.shape[1] - 1.0)


def _alpha(samples: Floats) -> Floats:
    """Return alpha of each sample of a stack, NaN when the sum score has no variance."""
    covariance = _covariances(samples)
    total = np.sum(covariance, axis=(1, 2))
    k = samples.shape[2]
    with np.errstate(all="ignore"):
        alpha = k / (k - 1.0) * (1.0 - np.trace(covariance, axis1=1, axis2=2) / total)
    return np.where(total > 0.0, alpha, math.nan)


def _omega_values(
    covariance: Floats, total_variance: TotalVariance, start: tuple[Floats, Floats] | None
) -> Floats:
    """Return omega of each covariance matrix of a stack, NaN where the fit did not converge."""
    deviation = np.sqrt(np.einsum("bii->bi", covariance))
    r = covariance / (deviation[:, :, None] * deviation[:, None, :])
    lam, psi, _, converged = _fit_correlations(r, start)
    common = _row_sums(lam * deviation) ** 2
    if total_variance == "model":
        total = common + _row_sums(psi * deviation**2)
    else:
        total = _row_sums(covariance.reshape(covariance.shape[0], -1))
    with np.errstate(all="ignore"):
        return np.where(converged & (total > 0.0), common / total, math.nan)


def _omega(
    samples: Floats, total_variance: TotalVariance, start: tuple[Floats, Floats] | None
) -> Floats:
    """Return omega of each sample of a stack (samples, people, items), NaN when it has no value.

    An item that is constant in a sample adds no variance to the sum score: the model is
    fitted on the other items of that sample.
    """
    varies = np.ptp(samples, axis=1) > 0.0
    whole = varies.all(axis=1)
    covariance = _covariances(samples)
    omega = np.full(samples.shape[0], math.nan)
    if bool(whole.any()):
        omega[whole] = _omega_values(covariance[whole], total_variance, start)
    for b in np.flatnonzero(~whole):
        keep = varies[b]
        if int(keep.sum()) >= _MIN_ITEMS_OMEGA:
            part = None if start is None else (start[0][keep], start[1][keep])
            omega[b] = _omega_values(covariance[b][np.ix_(keep, keep)][None], total_variance, part)[
                0
            ]
    return omega


def _check_replicates(replicates: Floats, lower: float, upper: float, name: str) -> None:
    """Raise when a resample, or the interval, has no value."""
    failed = int(np.count_nonzero(~np.isfinite(replicates)))
    if failed or not (math.isfinite(lower) and math.isfinite(upper)):
        raise UnfittableInput(
            f"{failed} of {replicates.size} bootstrap resamples have no {name} (no variance in "
            "the sum score, too few items that vary, or a fit that did not converge): there "
            "are too few people for an interval"
        )


def cronbach_alpha(  # noqa: PLR0913 (settings are keyword-only)
    items: npt.ArrayLike,
    *,
    reverse: Sequence[int] = (),
    missing: Missing = "refuse",
    level: float = 0.95,
    n_resamples: int = 2000,
    method: IntervalMethod = "percentile",
    seed: int = 0,
) -> Estimate:
    """Return Cronbach's alpha of the sum of the items, with a bootstrap interval over people.

    Alpha can be negative when items go against each other. It is not Krippendorff's alpha
    of ``statsx.agreement``, which measures agreement between raters.

    Args:
        items: Shape (people, items). One row per person, one column per item.
        reverse: Positions of the negatively keyed items. Each is scored as ``-x``, which
            changes the covariances as ``max + min - x`` does.
        missing: ``"refuse"`` raises on a NaN. ``"listwise"`` drops every person with a NaN.
        level: Coverage of the interval, in (0, 1).
        n_resamples: Number of bootstrap resamples of the people.
        method: ``"percentile"``, ``"basic"`` or ``"bca"``, as in ``statsx.bootstrap``.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If there are fewer than 2 items or 2 people, an item is constant, the
            sum score has no variance, or a bootstrap resample has no alpha.
        ValueError: If the array is not 2-D, a value is infinite, a value is missing and
            ``missing="refuse"``, or ``reverse``, ``missing``, ``level`` or ``method`` is not
            valid.
    """
    _check_settings(level, method)
    values = _as_items(items, reverse, missing, _MIN_ITEMS_ALPHA, "alpha")
    covariance = np.cov(values, rowvar=False)
    if math.isnan(float(_alpha(values[None])[0])):
        raise UnfittableInput("the sum score has no variance, so alpha has no value")
    n = int(values.shape[0])
    rest = covariance.sum(axis=1) - np.diagonal(covariance)
    _warn_direction(np.flatnonzero(rest < 0.0), "vary against the sum of the other items")
    _warn_small(n)
    result = bootstrap(
        values,
        _alpha,
        IID(),
        n_resamples=n_resamples,
        level=level,
        method=method,
        seed=seed,
        vectorized=True,
    )
    interval = result.estimate.interval
    _check_replicates(result.replicates, interval.lower, interval.upper, "alpha")
    assumption = (
        "people are independent; alpha is the reliability of the sum score only with "
        "uncorrelated errors and equal loadings on one factor; bootstrap over people; "
        f"{method} interval"
    )
    return Estimate(result.estimate.estimate, interval, n, assumption)


def mcdonald_omega(  # noqa: PLR0913 (settings are keyword-only)
    items: npt.ArrayLike,
    *,
    total_variance: TotalVariance = "model",
    reverse: Sequence[int] = (),
    missing: Missing = "refuse",
    level: float = 0.95,
    n_resamples: int = 2000,
    method: IntervalMethod = "percentile",
    seed: int = 0,
) -> OmegaResult:
    """Return McDonald's omega total under one factor, with a bootstrap interval over people.

    The one-factor model is fitted by maximum likelihood to all people, and again to each
    resample, starting from the fit on all people. See the module notes for the two forms of
    omega, the convergence check and Heywood cases.

    Args:
        items: Shape (people, items). One row per person, one column per item.
        total_variance: ``"model"`` (default) divides by the variance of the sum score that
            the model implies. ``"observed"`` divides by its observed variance.
        reverse: Positions of the negatively keyed items. Each is scored as ``-x``.
        missing: ``"refuse"`` raises on a NaN. ``"listwise"`` drops every person with a NaN.
        level: Coverage of the interval, in (0, 1).
        n_resamples: Number of bootstrap resamples of the people.
        method: ``"percentile"``, ``"basic"`` or ``"bca"``, as in ``statsx.bootstrap``.
        seed: Seed of the bootstrap.

    Raises:
        UnfittableInput: If there are fewer than 3 items, no more people than items, an item
            is constant, or a bootstrap resample has no omega.
        OneFactorFitError: If the fit on all people does not reach its first-order conditions.
        ValueError: If the array is not 2-D, a value is infinite, a value is missing and
            ``missing="refuse"``, or a setting is not valid.
    """
    _check_settings(level, method)
    if total_variance not in get_args(TotalVariance):
        raise ValueError(f"total_variance must be 'model' or 'observed', got {total_variance!r}")
    values = _as_items(items, reverse, missing, _MIN_ITEMS_OMEGA, "omega")
    n, k = int(values.shape[0]), int(values.shape[1])
    if n <= k:
        raise UnfittableInput(
            f"omega needs more people than items, got {n} people and {k} items: the covariance "
            "matrix is singular"
        )
    fit, start = _fit_covariance(np.cov(values, rowvar=False))
    _warn_direction(np.flatnonzero(fit.loadings < 0.0), "have a negative loading")
    if fit.heywood:
        warnings.warn(
            f"items {list(fit.heywood)} have a unique variance at the lower bound (a Heywood "
            "case): omega is the estimate under that bound",
            HeywoodWarning,
            stacklevel=2,
        )
    _warn_small(n)

    def statistic(samples: Floats) -> Floats:
        return _omega(samples, total_variance, start)

    result = bootstrap(
        values,
        statistic,
        IID(),
        n_resamples=n_resamples,
        level=level,
        method=method,
        seed=seed,
        vectorized=True,
    )
    interval = result.estimate.interval
    _check_replicates(result.replicates, interval.lower, interval.upper, "omega")
    assumption = (
        "people are independent; one factor with uncorrelated errors, fitted by maximum "
        f"likelihood; {total_variance} total variance; bootstrap over people; {method} interval"
    )
    return OmegaResult(
        omega=Estimate(result.estimate.estimate, interval, n, assumption),
        fit=fit,
        total_variance=total_variance,
    )
