"""Pooled sensitivity and specificity of several accuracy studies.

``pool_accuracy(studies)`` takes one 2x2 table per study and returns the pooled sensitivity
and specificity with intervals, the between-study variances and correlation, and a confidence
and a prediction region. It fits the bivariate random-effects model of Reitsma et al. (2005)
in the form that the R package mada fits.

The model. Study ``i`` has ``TP``, ``FN``, ``FP``, ``TN``. Its observed logits are::

    y_i = (ln(TP / FN), ln(TN / FP))        logit sensitivity, logit specificity
    S_i = diag(1/TP + 1/FN, 1/TN + 1/FP)    their variances (delta method), taken as known

    y_i ~ Normal(mu, Sigma + S_i)

``mu`` holds the mean logit sensitivity and the mean logit specificity. ``Sigma`` is the
between-study covariance: two variances and a correlation. Studies are independent. The pooled
sensitivity is the inverse logit of the first mean, so it is the median sensitivity over
studies and not the mean. mada models the logit of the false positive rate, ``-logit(Sp)``: its
second mean and its correlation have the opposite sign, and everything else is the same.

Zero cells. A zero cell gives an infinite logit. With ``corrected_studies="zero_cell"`` (the
default) ``correction`` (0.5) is added to the four cells of each study that has a zero cell,
and the other studies keep their counts. ``"all_if_any"`` adds it to every study when one
study has a zero cell: this is the default of mada. ``"none"`` refuses a zero cell. Any
correction gives a ``ContinuityCorrectionWarning``, and the result lists the studies in
``corrected``. The correction moves the corrected study toward 0.5 and sets its weight, so
the pooled values change with the number added: on the AUDIT-C example the pooled sensitivity
is 0.899 with 0.5 and 0.882 with 0.1. A model with the exact binomial likelihood (Chu and Cole
2006) does not need a correction; statsx does not have that model.

The fit. ``method="reml"`` (default) maximises the restricted likelihood, ``method="ml"`` the
full likelihood. With ``W_i`` the inverse of ``Sigma + S_i``, the mean at a given ``Sigma`` is
the weighted mean ``(sum W_i)^-1 sum W_i y_i``, and with ``r_i = y_i - mean`` and ``n``
studies::

    ML:   -n ln(2 pi) - 1/2 sum ln det(Sigma + S_i) - 1/2 sum r_i' W_i r_i
    REML: ML + ln(2 pi) - 1/2 ln det(sum W_i)

The REML form is the one in ``remlprof.fn`` of the R package mvmeta, which mada calls. REML
is the default because it is the default of mada, and because ML does not count the two
estimated means, so its variances are smaller (on the AUDIT-C example the between-study
standard deviations are 1.11 and 0.61 by ML, 1.17 and 0.64 by REML).

The search is over ``Sigma = L L'`` with ``L`` lower triangular. A step is the Fisher scoring
step with Levenberg-Marquardt damping, taken only when the likelihood does not go down. The
search runs from several starts over full matrices and over matrices of rank 1 (a correlation
of -1 or 1), and the zero matrix is also a candidate. A candidate is kept only when it passes
the first-order condition for a maximum over the allowed matrices: with ``G`` the derivative of
the log-likelihood by ``Sigma``, ``G`` has no positive eigenvalue and ``G Sigma = 0``. The
estimate is the kept candidate with the highest likelihood. When none passes, the function
raises ``PoolingFitError``. This search was written for statsx; the tests check its result
against the published mada output and against a second optimiser.

Intervals. The covariance of the two estimated means is ``C = (sum W_i)^-1`` at the estimated
``Sigma``. Each interval is ``mean -/+ z * SE`` on the logit scale, put through the inverse
logit (mada does the same). ``Sigma`` is taken as known, so with few studies the interval is
too narrow. No interval is given for the between-study variances and correlation.

Coverage of the intervals at 95%. 400 simulated meta-analyses per row from the model with
binomial counts, mean sensitivity 0.80 and specificity 0.90, between-study standard
deviations 0.5 and 0.6 on the logit scale, correlation -0.4, and 30 to 300 people per group
(``pooling_coverage`` in ``tests/test_meta.py``; each number has a simulation error of about
1.5 points). No fit failed:

| Studies | Method | Sensitivity | Specificity | Confidence region | Estimate on the edge |
|---|---|---|---|---|---|
| 5 | REML | 86.3% | 85.8% | 95.5% | 38.0% |
| 5 | ML | 82.8% | 84.3% | 92.8% | 52.3% |
| 10 | REML | 90.3% | 92.3% | 92.5% | 8.0% |
| 10 | ML | 88.0% | 90.0% | 90.3% | 10.8% |
| 30 | REML | 94.3% | 92.8% | 93.8% | 0.0% |
| 30 | ML | 93.5% | 92.5% | 93.0% | 0.0% |

With 5 or 10 studies the intervals hold the true value less often than 95%, and less often
with ML than with REML. The F quantile brings the region near its level with 5 studies.

Regions. ``PooledAccuracy.confidence_region()`` returns the edge of the ellipse
``(m - mu)' C^-1 (m - mu) = c`` on the logit scale, put through the inverse logit.
``prediction_region()`` uses ``C + Sigma`` in place of ``C``: it is for the true sensitivity
and specificity of one new study. ``c = 2 F(2, n - 2)``, twice the ``level`` quantile of the F
distribution, as in ``metandiplot`` of the Stata package metandi. In closed form
``c = (n - 2) ((1 - level)^(-2 / (n - 2)) - 1)``. mada draws its confidence region with the
chi-square quantile ``-2 ln(1 - level)``, which is smaller (5.99 against 7.77 at 95% with 14
studies) and is the limit for many studies. No summary ROC curve is returned.

What is refused, with ``UnfittableInput``: fewer than ``MIN_STUDIES`` studies, a count that
is not a whole number, a study with nobody with the condition or nobody without it.

What gives a warning (the text is also in ``PooledAccuracy.cautions``):

- ``BoundaryCovarianceWarning``: the estimated ``Sigma`` is on the edge of its range. Either
  the correlation is -1 or 1, or a variance is 0 (the correlation is then NaN). The data do
  not fix ``Sigma``. The intervals and regions are still given, and they are likely too narrow.
- ``FewStudiesWarning``: fewer than ``FEW_STUDIES`` studies.
- ``ContinuityCorrectionWarning``: a study got the correction.

What the model does not cover: studies that use different thresholds of one test are pooled
as if they were one test, the normal approximation is poor for small studies and for
sensitivities or specificities near 0 or 1, and there are no covariates.

References:
    Reitsma, J. B., Glas, A. S., Rutjes, A. W. S., Scholten, R. J. P. M., Bossuyt, P. M., &
    Zwinderman, A. H. (2005). Bivariate analysis of sensitivity and specificity produces
    informative summary measures in diagnostic reviews. *Journal of Clinical Epidemiology*
    58(10):982-990. https://doi.org/10.1016/j.jclinepi.2005.02.022. Only the abstract was
    read. The model here is the one the mada vignette states and attributes to this paper.

    Doebler, P., & Holling, H. Meta-analysis of diagnostic accuracy with mada. Vignette of
    the R package mada. https://CRAN.R-project.org/package=mada. The model, the variances,
    the correction, the interval, and the AUDIT-C example that the tests reproduce.
    ``reitsma.R`` and ``ROCellipse.R`` of the package were read.

    Gasparrini, A., Armstrong, B., & Kenward, M. G. mvmeta: multivariate and univariate
    meta-analysis and meta-regression. R package. https://CRAN.R-project.org/package=mvmeta.
    ``remlprof.fn.R``: the restricted likelihood.

    Harbord, R. M., & Whiting, P. (2009). metandi: meta-analysis of diagnostic accuracy using
    hierarchical logistic regression. *Stata Journal* 9(2):211-229. The article was not read.
    ``metandiplot.ado`` of the package was read: the two regions and the F quantile.

    Chu, H., & Cole, S. R. (2006). Bivariate meta-analysis of sensitivity and specificity
    with sparse data: a generalized linear mixed model approach. *Journal of Clinical
    Epidemiology* 59(12):1331-1332. https://doi.org/10.1016/j.jclinepi.2006.06.011. Not
    read: cited for the exact binomial model as later papers describe it.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.accuracy import TwoByTwo
from statsx.errors import StatsxError, UnfittableInput
from statsx.result import Estimate, Interval

Floats = npt.NDArray[np.float64]

Method = Literal["reml", "ml"]
CorrectedStudies = Literal["zero_cell", "all_if_any", "none"]
RegionKind = Literal["confidence", "prediction"]

FEW_STUDIES = 10
"""Fewer studies than this give a ``FewStudiesWarning``. A convention, not a proven limit."""

MIN_STUDIES = 3
"""Fewer studies than this are refused: 2 studies give 4 numbers for 5 parameters."""

_MAX_STEPS = 100
_DIFFERENCE = 1e-5
_LEAST_DAMPING = 1e-9
_STEP_TOLERANCE = 1e-10
_FIRST_DAMPING = 1e-3
_MAX_DAMPING = 1e12
_KKT_SLACK = 1e-6
_SAME_LIKELIHOOD = 1e-9
_SAME_ESTIMATE = 1e-4
_ZERO_VARIANCE = 1e-10
_START_CORRELATIONS = (0.0, 0.7, -0.7)
_SMALL_START = 0.2

# Basis of the symmetric 2x2 matrices, in the order (variance 1, covariance, variance 2).
_BASIS = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])


class BoundaryCovarianceWarning(UserWarning):
    """The between-study covariance is on its edge: a variance of 0 or a correlation of -1 or 1."""


class FewStudiesWarning(UserWarning):
    """Fewer than ``FEW_STUDIES`` studies; the intervals are likely too narrow."""


class ContinuityCorrectionWarning(UserWarning):
    """A study has a zero cell and got the continuity correction, or was left out."""


class PoolingFitError(StatsxError, RuntimeError):
    """The search did not end at a maximum from any starting point."""


@dataclass(frozen=True, slots=True)
class BetweenStudies:
    """Spread of the true logit sensitivity and logit specificity over studies.

    Args:
        variance_sensitivity: Variance of the true logit sensitivity over studies.
        variance_specificity: Variance of the true logit specificity over studies.
        correlation: Correlation of the two over studies. NaN when a variance is 0.
        covariance: The 2x2 matrix, sensitivity first.
    """

    variance_sensitivity: float
    variance_specificity: float
    correlation: float
    covariance: Floats = field(repr=False)


@dataclass(frozen=True, slots=True)
class Region:
    """Points on the edge of a region around the pooled sensitivity and specificity.

    The region is an ellipse on the logit scale. The first and the last point are the same.

    Args:
        sensitivity: Sensitivity of each point.
        specificity: Specificity of each point. A ROC plot shows ``1 - specificity`` on x.
        level: Coverage the region is built for.
        kind: ``"confidence"`` (the pooled point) or ``"prediction"`` (the true point of one
            new study).
    """

    sensitivity: Floats = field(repr=False)
    specificity: Floats = field(repr=False)
    level: float
    kind: RegionKind


@dataclass(frozen=True, slots=True)
class PooledAccuracy:
    """Pooled sensitivity and specificity of several studies under the bivariate model.

    Args:
        sensitivity: The pooled sensitivity with its interval. It is the inverse logit of the
            mean logit sensitivity: the median over studies, not the mean. ``n`` is the number
            of studies.
        specificity: The pooled specificity, the same way.
        logit_mean: Mean logit sensitivity and mean logit specificity.
        logit_covariance: Covariance matrix of the two estimated means, sensitivity first.
        between: Between-study variances and correlation. No interval is given for them.
        method: ``"reml"`` or ``"ml"``.
        log_likelihood: The restricted or full log-likelihood at the estimate, with its
            constant term.
        n_studies: Studies used.
        corrected: Positions (from 0) of the studies that got ``correction`` added to their
            four cells.
        correction: The number added.
        at_boundary: Which of ``"variance_sensitivity"``, ``"variance_specificity"`` and
            ``"correlation"`` are on the edge of their range. Empty for an estimate inside.
        n_starts: Starting points of the search.
        n_starts_at_maximum: Starting points that ended at the estimate.
        cautions: The warnings given, as text.
    """

    sensitivity: Estimate
    specificity: Estimate
    logit_mean: tuple[float, float]
    logit_covariance: Floats = field(repr=False)
    between: BetweenStudies
    method: Method
    log_likelihood: float
    n_studies: int
    corrected: tuple[int, ...]
    correction: float
    at_boundary: tuple[str, ...]
    n_starts: int
    n_starts_at_maximum: int
    cautions: tuple[str, ...]

    def confidence_region(self, *, level: float = 0.95, n_points: int = 200) -> Region:
        """Return the edge of the confidence region of the pooled point.

        The ellipse ``(m - mean)' C^-1 (m - mean) = c`` on the logit scale, with ``C`` the
        ``logit_covariance`` and ``c = 2 F(2, n_studies - 2)`` at ``level``. See the module
        notes.

        Raises:
            ValueError: If ``level`` is not in (0, 1) or ``n_points`` is under 4.
        """
        return self._region(self.logit_covariance, level, n_points, "confidence")

    def prediction_region(self, *, level: float = 0.95, n_points: int = 200) -> Region:
        """Return the edge of the prediction region for the true point of one new study.

        The same ellipse with the between-study covariance added to ``logit_covariance``. It
        is for the true sensitivity and specificity of a new study, not for the values the
        study observes.

        Raises:
            ValueError: If ``level`` is not in (0, 1) or ``n_points`` is under 4.
        """
        covariance = self.logit_covariance + self.between.covariance
        return self._region(covariance, level, n_points, "prediction")

    def _region(self, covariance: Floats, level: float, n_points: int, kind: RegionKind) -> Region:
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        if n_points < 4:  # noqa: PLR2004 (fewer points do not draw an ellipse)
            raise ValueError(f"n_points must be at least 4, got {n_points}")
        # Twice the quantile of F(2, m): its upper tail is (1 + 2 f / m)^(-m / 2).
        m = self.n_studies - 2
        radius = math.sqrt(m * ((1.0 - level) ** (-2.0 / m) - 1.0))
        # A symmetric square root: it exists when the matrix has a zero eigenvalue.
        values, vectors = np.linalg.eigh(covariance)
        root = vectors * np.sqrt(np.maximum(values, 0.0))
        angle = np.linspace(0.0, 2.0 * math.pi, n_points)
        circle = np.stack([np.cos(angle), np.sin(angle)])
        logits = np.asarray(self.logit_mean)[:, None] + radius * root @ circle
        points = _expit(logits)
        return Region(sensitivity=points[0], specificity=points[1], level=level, kind=kind)


@dataclass(frozen=True, slots=True)
class _Logits:
    """Observed logit sensitivity and specificity of each study, with their variances."""

    values: Floats  # shape (studies, 2), sensitivity first
    variances: Floats  # shape (studies, 2)


@dataclass(frozen=True, slots=True)
class _Profile:
    """The log-likelihood at one between-study covariance, with the mean maximised out."""

    log_likelihood: float
    mean: Floats
    mean_covariance: Floats
    gradient: Floats  # 2x2 matrix G with d(log-likelihood) = trace(G d(covariance))
    information: Floats  # 3x3, expected information in the order of ``_BASIS``


@dataclass(frozen=True, slots=True)
class _Candidate:
    """The end point of one search."""

    covariance: Floats
    profile: _Profile
    rank: int


def _expit(value: Floats) -> Floats:
    """Return the inverse logit."""
    return np.asarray(1.0 / (1.0 + np.exp(-value)), dtype=np.float64)


def _logits(
    studies: Sequence[TwoByTwo], correction: float, corrected_studies: CorrectedStudies
) -> tuple[_Logits, tuple[int, ...]]:
    """Return the logits and variances of the studies, and which studies were corrected."""
    cells = np.array(
        [
            [s.true_positives, s.false_negatives, s.true_negatives, s.false_positives]
            for s in studies
        ],
        dtype=np.float64,
    )
    for position, row in enumerate(cells):
        if bool(np.any(row != np.floor(row))):
            raise UnfittableInput(f"study {position} has a count that is not a whole number")
        if row[0] + row[1] == 0.0 or row[2] + row[3] == 0.0:
            raise UnfittableInput(
                f"study {position} has no people with the condition or none without it"
            )
    has_zero = (cells == 0.0).any(axis=1)
    match corrected_studies:
        case "zero_cell":
            corrected = has_zero
        case "all_if_any":
            corrected = np.full(len(cells), bool(has_zero.any()))
        case "none":
            corrected = np.zeros(len(cells), dtype=np.bool_)
            if bool(has_zero.any()):
                first = int(np.flatnonzero(has_zero)[0])
                raise UnfittableInput(
                    f"study {first} has a zero cell: its logit is not finite. Use "
                    'corrected_studies="zero_cell" or leave the study out'
                )
    cells = cells + correction * corrected[:, None]
    values = np.log(cells[:, [0, 2]] / cells[:, [1, 3]])
    variances = 1.0 / cells[:, [0, 2]] + 1.0 / cells[:, [1, 3]]
    return _Logits(values, variances), tuple(int(i) for i in np.flatnonzero(corrected))


def _profile(data: _Logits, covariance: Floats, method: Method) -> _Profile:
    """Return the log-likelihood at ``covariance`` with the mean at its best value.

    The total covariance of study ``i`` is ``V_i = covariance + diag(variances_i)`` and
    ``W_i`` is its inverse. The mean is the weighted mean with weights ``W_i``.
    """
    v11 = covariance[0, 0] + data.variances[:, 0]
    v22 = covariance[1, 1] + data.variances[:, 1]
    v12 = np.full_like(v11, covariance[0, 1])
    determinant = v11 * v22 - v12 * v12
    weights = np.empty((len(v11), 2, 2))
    weights[:, 0, 0] = v22 / determinant
    weights[:, 1, 1] = v11 / determinant
    weights[:, 0, 1] = weights[:, 1, 0] = -v12 / determinant

    total = weights.sum(axis=0)
    mean_covariance = np.linalg.inv(total)
    mean = mean_covariance @ np.einsum("nij,nj->i", weights, data.values)
    residual = data.values - mean
    weighted = np.einsum("nij,nj->ni", weights, residual)
    n = len(v11)
    log_likelihood = (
        -n * math.log(2.0 * math.pi)
        - 0.5 * float(np.log(determinant).sum())
        - 0.5 * float((weighted * residual).sum())
    )
    gradient = 0.5 * (np.einsum("ni,nj->ij", weighted, weighted) - total)
    if method == "reml":
        log_likelihood += math.log(2.0 * math.pi) - 0.5 * math.log(float(np.linalg.det(total)))
        gradient = gradient + 0.5 * np.einsum("nij,jk,nkl->il", weights, mean_covariance, weights)
    by_basis = np.einsum("nij,ajk->naik", weights, _BASIS)
    information = 0.5 * np.einsum("naik,nbki->ab", by_basis, by_basis)
    return _Profile(log_likelihood, mean, mean_covariance, gradient, information)


def _covariance(factor: Floats) -> Floats:
    """Return ``L L'`` for the lower triangle ``L = [[a, 0], [b, c]]`` given as ``(a, b, c)``."""
    a, b, c = (float(v) for v in factor)
    return np.array([[a * a, a * b], [a * b, b * b + c * c]])


def _jacobian(factor: Floats) -> Floats:
    """Return the derivative of (variance 1, covariance, variance 2) by ``(a, b, c)``."""
    a, b, c = (float(v) for v in factor)
    return np.array([[2.0 * a, 0.0, 0.0], [b, a, 0.0], [0.0, 2.0 * b, 2.0 * c]])


def _score(profile: _Profile, factor: Floats, free: slice) -> Floats:
    """Return the derivative of the log-likelihood by the free entries of the factor."""
    by_covariance: Floats = np.einsum("ij,aji->a", profile.gradient, _BASIS)
    return np.asarray(_jacobian(factor)[:, free].T @ by_covariance, dtype=np.float64)


def _hessian(data: _Logits, factor: Floats, method: Method, free: slice) -> Floats:
    """Return the second derivative by the free entries, from central differences of the score."""
    size = len(factor[free])
    hessian = np.empty((size, size))
    width = _DIFFERENCE * (1.0 + float(np.abs(factor).max()))
    for column in range(size):
        scores: list[Floats] = []
        for sign in (1.0, -1.0):
            moved = factor.copy()
            moved[column] += sign * width
            scores.append(_score(_profile(data, _covariance(moved), method), moved, free))
        hessian[:, column] = (scores[0] - scores[1]) / (2.0 * width)
    return 0.5 * (hessian + hessian.T)


def _climb(data: _Logits, start: Floats, method: Method, *, rank: int) -> _Candidate:
    """Return the end of a damped Newton search from ``start``, over the factor ``(a, b, c)``.

    With ``rank=1`` the search holds ``c`` at 0: the covariance stays ``(a, b)(a, b)'``, the
    matrices with correlation -1 or 1 or a variance of 0. A step solves
    ``(-H + damping * D) step = score``, with ``H`` the second derivative and ``D`` the
    diagonal of the expected information. It is taken only when the log-likelihood does not go
    down; if not, the damping grows. ``_is_maximum`` checks the end point, so a search that
    stops early is not used.
    """
    free = slice(0, 3 if rank == 2 else 2)  # noqa: PLR2004 (rank 2 is the full matrix)
    factor = start.astype(np.float64).copy()
    if rank == 1:
        factor[2] = 0.0
    profile = _profile(data, _covariance(factor), method)
    damping = _FIRST_DAMPING
    for _ in range(_MAX_STEPS):
        jacobian = _jacobian(factor)[:, free]
        score = _score(profile, factor, free)
        expected: Floats = jacobian.T @ profile.information @ jacobian
        scale: Floats = np.diag(np.diag(expected)) + 1e-12 * (1.0 + np.trace(expected)) * np.eye(
            len(score)
        )
        curvature = -_hessian(data, factor, method, free)
        moved = None
        while damping <= _MAX_DAMPING:
            step: Floats = np.linalg.solve(curvature + damping * scale, score)
            trial = factor.copy()
            trial[free] += step
            trial_profile = _profile(data, _covariance(trial), method)
            if trial_profile.log_likelihood >= profile.log_likelihood:
                moved = float(np.abs(step).max())
                factor, profile = trial, trial_profile
                damping = max(damping / 10.0, _LEAST_DAMPING)
                break
            damping *= 10.0
        if moved is None or moved <= _STEP_TOLERANCE * (1.0 + float(np.abs(factor).max())):
            break
    return _Candidate(_covariance(factor), profile, rank)


def _is_maximum(data: _Logits, candidate: _Candidate) -> bool:
    """Return True when no small move inside the allowed covariances raises the likelihood.

    With ``G`` the derivative of the log-likelihood by the covariance, the first-order
    condition for a maximum over the positive semidefinite matrices is: ``G`` has no positive
    eigenvalue, and ``G @ covariance = 0``. Inside the range this is ``G = 0``. ``G`` is
    multiplied by the mean within-study variance to give it the scale of a log-likelihood.
    """
    scale = float(data.variances.mean()) + 0.5 * float(np.trace(candidate.covariance))
    slack = _KKT_SLACK * len(data.values)
    gradient = candidate.profile.gradient
    largest = float(np.linalg.eigvalsh(gradient)[-1])
    along = float(np.abs(gradient @ candidate.covariance).max())
    return largest * scale <= slack and along <= slack


def _starts(data: _Logits) -> list[Floats]:
    """Return the starting factors: the moment estimate, then other sizes and correlations."""
    spread = np.var(data.values, axis=0, ddof=1) - data.variances.mean(axis=0)
    total = np.var(data.values, axis=0, ddof=1) + data.variances.mean(axis=0)
    sd = np.sqrt(np.maximum(spread, 0.05 * total))
    centred = data.values - data.values.mean(axis=0)
    observed = float((centred[:, 0] * centred[:, 1]).sum() / (len(centred) - 1))
    moment = float(np.clip(observed / (sd[0] * sd[1]), -0.9, 0.9))
    settings = [(1.0, moment), *((1.0, r) for r in _START_CORRELATIONS), (_SMALL_START, moment)]
    return [
        scale * np.array([sd[0], sd[1] * r, sd[1] * math.sqrt(1.0 - r * r)])
        for scale, r in settings
    ]


def _fit(data: _Logits, method: Method) -> tuple[_Candidate, int, int]:
    """Return the best end point that passes ``_is_maximum``, the starts and how many agree.

    Three kinds of candidate: the zero matrix, the end of each search over full matrices, and
    the end of each search over matrices of rank 1 (started from the full starts and from the
    main axis of the best full end point). Of two candidates with the same likelihood the one of
    lower rank is kept, so an estimate on the edge is exactly on the edge.
    """
    zero = np.zeros((2, 2))
    candidates = [_Candidate(zero, _profile(data, zero, method), 0)]
    starts = _starts(data)
    full = [_climb(data, start, method, rank=2) for start in starts]
    size = starts[0]
    side = math.hypot(size[1], size[2])
    values, vectors = np.linalg.eigh(max(full, key=lambda c: c.profile.log_likelihood).covariance)
    edge_starts = [
        np.array([size[0], side]),
        np.array([size[0], -side]),
        vectors[:, -1] * math.sqrt(max(float(values[-1]), 0.0)),
    ]
    edge = [_climb(data, np.append(start, 0.0), method, rank=1) for start in edge_starts]
    candidates += full + edge
    maxima = [c for c in candidates if _is_maximum(data, c)]
    if not maxima:
        raise PoolingFitError(
            f"no search ended at a maximum of the likelihood from {len(candidates)} starts"
        )
    top = max(c.profile.log_likelihood for c in maxima)
    tied = [c for c in maxima if c.profile.log_likelihood >= top - _SAME_LIKELIHOOD]
    best = min(tied, key=lambda c: c.rank)
    agree = sum(
        1
        for c in tied
        if float(np.abs(c.covariance - best.covariance).max())
        <= _SAME_ESTIMATE * (1.0 + float(np.abs(best.covariance).max()))
    )
    return best, len(candidates), agree


def _between(data: _Logits, candidate: _Candidate) -> tuple[BetweenStudies, tuple[str, ...]]:
    """Return the between-study estimates and the names of those on the edge."""
    covariance = candidate.covariance
    tiny = _ZERO_VARIANCE * float(data.variances.mean())
    v1, v2 = float(covariance[0, 0]), float(covariance[1, 1])
    at_boundary: list[str] = []
    if v1 <= tiny:
        at_boundary.append("variance_sensitivity")
    if v2 <= tiny:
        at_boundary.append("variance_specificity")
    if at_boundary:
        correlation = math.nan
    else:
        correlation = float(covariance[0, 1]) / math.sqrt(v1 * v2)
        if candidate.rank < 2:  # noqa: PLR2004 (rank 2 is the full matrix)
            correlation = math.copysign(1.0, correlation)
            at_boundary.append("correlation")
    return BetweenStudies(v1, v2, correlation, covariance), tuple(at_boundary)


def pool_accuracy(
    studies: Sequence[TwoByTwo],
    *,
    method: Method = "reml",
    level: float = 0.95,
    correction: float = 0.5,
    corrected_studies: CorrectedStudies = "zero_cell",
) -> PooledAccuracy:
    """Return the pooled sensitivity and specificity of several studies, with intervals.

    The bivariate random-effects model of Reitsma et al. (2005) on the logit scale, with the
    within-study variances taken as known. See the module notes.

    Args:
        studies: One 2x2 table per study, at least ``MIN_STUDIES``. Whole counts.
        method: ``"reml"`` (restricted maximum likelihood, default) or ``"ml"``.
        level: Interval coverage in (0, 1).
        correction: Number added to the four cells of a corrected study, above 0.
        corrected_studies: ``"zero_cell"`` (default) corrects each study that has a zero
            cell. ``"all_if_any"`` corrects every study when one has a zero cell.
            ``"none"`` refuses a study with a zero cell.

    Raises:
        UnfittableInput: If there are fewer than ``MIN_STUDIES`` studies, a count is not a
            whole number, a study has no people with the condition or none without it, or a
            study has a zero cell and ``corrected_studies="none"``.
        PoolingFitError: If the search did not end at a maximum from any starting point.
        ValueError: If ``level`` is not in (0, 1), ``correction`` is not above 0, or
            ``method`` or ``corrected_studies`` is unknown.
    """
    if method not in get_args(Method):
        raise ValueError(f"method must be one of {get_args(Method)}, got {method!r}")
    if corrected_studies not in get_args(CorrectedStudies):
        raise ValueError(
            f"corrected_studies must be one of {get_args(CorrectedStudies)}, "
            f"got {corrected_studies!r}"
        )
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if not (math.isfinite(correction) and correction > 0.0):
        raise ValueError(f"correction must be above 0, got {correction}")
    if len(studies) < MIN_STUDIES:
        raise UnfittableInput(f"need at least {MIN_STUDIES} studies, got {len(studies)}")

    data, corrected = _logits(studies, correction, corrected_studies)
    best, n_starts, agree = _fit(data, method)
    between, at_boundary = _between(data, best)
    cautions = _cautions(len(studies), corrected, correction, at_boundary)
    for category, text in cautions:
        warnings.warn(text, category, stacklevel=2)

    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    mean, mean_covariance = best.profile.mean, best.profile.mean_covariance
    errors = np.sqrt(np.diag(mean_covariance))
    assumption = (
        "true logit sensitivity and logit specificity of the studies are bivariate normal; "
        "observed logits are normal around them with known variances; studies are "
        f"independent; {method.upper()} fit; normal interval on the logit scale with the "
        "between-study covariance taken as known, many studies"
    )

    def estimate(index: int) -> Estimate:
        centre, error = float(mean[index]), float(errors[index])
        ends = _expit(np.array([centre, centre - z * error, centre + z * error]))
        return Estimate(
            float(ends[0]),
            Interval(float(ends[1]), float(ends[2]), level),
            len(studies),
            assumption,
        )

    return PooledAccuracy(
        sensitivity=estimate(0),
        specificity=estimate(1),
        logit_mean=(float(mean[0]), float(mean[1])),
        logit_covariance=mean_covariance,
        between=between,
        method=method,
        log_likelihood=best.profile.log_likelihood,
        n_studies=len(studies),
        corrected=corrected,
        correction=correction,
        at_boundary=at_boundary,
        n_starts=n_starts,
        n_starts_at_maximum=agree,
        cautions=tuple(text for _, text in cautions),
    )


def _cautions(
    n_studies: int, corrected: tuple[int, ...], correction: float, at_boundary: tuple[str, ...]
) -> list[tuple[type[UserWarning], str]]:
    """Return each warning to give, with its class."""
    cautions: list[tuple[type[UserWarning], str]] = []
    if corrected:
        cautions.append(
            (
                ContinuityCorrectionWarning,
                (
                    f"{correction:g} was added to the four cells of {len(corrected)} of "
                    f"{n_studies} studies because of a zero cell. The pooled estimates change "
                    "with the number added; a model with the exact binomial likelihood does "
                    "not need it"
                ),
            )
        )
    if at_boundary:
        cautions.append(
            (
                BoundaryCovarianceWarning,
                (
                    f"the between-study estimate is on the edge of its range ({', '.join(at_boundary)}). "
                    "The studies do not fix the between-study covariance, and the intervals and "
                    "regions take it as known: they are likely too narrow"
                ),
            )
        )
    if n_studies < FEW_STUDIES:
        cautions.append(
            (
                FewStudiesWarning,
                (
                    f"{n_studies} studies is under {FEW_STUDIES}: the between-study variances and "
                    "correlation are poorly estimated and the intervals are likely too narrow"
                ),
            )
        )
    return cautions
