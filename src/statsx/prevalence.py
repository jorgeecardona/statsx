"""Prevalence and test accuracy when no perfect reference exists.

``rogan_gladen(positives, tested, sensitivity=..., specificity=...)`` corrects the share of
positive tests for the error of the test (Rogan and Gladen 1978). ``hui_walter(first, second)``
takes two yes/no tests done on the same people in two populations and returns the sensitivity
and specificity of both tests and the prevalence of both populations, with no reference
standard (Hui and Walter 1980).

Corrected prevalence. With ``AP`` the share of positive tests (apparent prevalence), ``Se`` the
sensitivity, ``Sp`` the specificity and ``J = Se + Sp - 1``::

    P = (AP + Sp - 1) / J

``AP`` is ``P * Se + (1 - P) * (1 - Sp)``, so a true ``AP`` lies between ``1 - Sp`` and ``Se``.
An observed ``AP`` outside that range gives a ``P`` below 0 or above 1. The function then
returns 0 or 1 in ``prevalence``, keeps the number of the formula in ``raw``, and gives a
``TruncatedEstimateWarning``. The interval:

- ``Se`` and ``Sp`` both given as numbers (taken as known). The interval of ``AP`` from
  ``statsx.proportion`` (Wilson by default) is put through the formula. The formula rises with
  ``AP``, so the interval of ``P`` holds the true ``P`` exactly when the interval of ``AP``
  holds the true ``AP``. The ends are cut to [0, 1]. When the whole interval of ``AP`` is
  outside ``[1 - Sp, Se]`` the function raises ``UnfittableInput``: the data contradict the
  ``Se`` and ``Sp`` given, and no prevalence is consistent with both.
- ``Se`` or ``Sp`` given as a ``ValidationSample`` (estimated on ``n_se`` people with the
  condition, ``n_sp`` without). The interval is ``raw -/+ z * SE``, cut to [0, 1], with the
  variance attributed to Rogan and Gladen (1978)::

      Var(P) = (AP (1 - AP) / n + P^2 Se (1 - Se) / n_se + (1 - P)^2 Sp (1 - Sp) / n_sp) / J^2

  The term of a value given as a number is 0. This is a large-sample approximation. A
  validation sample with no error (``correct == total``) has a term of 0, as if the value
  were known. An interval with no point in [0, 1] raises ``UnfittableInput``.

Coverage of the second interval at 95%, 4000 simulated samples per row (``rogan_gladen_coverage``
in ``tests/test_prevalence.py``; each number has a simulation error of about 0.4 points):

| Prevalence | Se | Sp | Tested | n_se | n_sp | Coverage |
|---|---|---|---|---|---|---|
| 0.20 | 0.90 | 0.95 | 1000 | 200 | 400 | 95.1% |
| 0.20 | 0.90 | 0.95 | 300 | 50 | 50 | 94.6% |
| 0.05 | 0.90 | 0.95 | 1000 | 200 | 400 | 94.8% |
| 0.05 | 0.90 | 0.95 | 300 | 50 | 50 | 91.2% |
| 0.02 | 0.90 | 0.99 | 1000 | 100 | 300 | 94.4% |
| 0.50 | 0.70 | 0.80 | 300 | 50 | 50 | 97.3% |
| 0.30 | 0.95 | 0.98 | 500 | 30 | 30 | 96.4% |

No sample was refused. The interval is poorest for a low prevalence with small validation
samples.

A test with ``J <= 0`` is refused: it is positive no more often with the condition than
without it.

Two tests in two populations. The model of Hui and Walter (1980):

- Each person has the condition or not. In population ``g`` the chance is the prevalence
  ``p_g``.
- Test ``k`` is positive with chance ``Se_k`` with the condition and ``1 - Sp_k`` without it.
  ``Se_k`` and ``Sp_k`` are the same in both populations.
- Given the true state of a person, the two tests are independent.

The chance that test 1 gives ``a`` and test 2 gives ``b`` (1 positive, 0 negative) in
population ``g`` is::

    p_g * Se1^a (1 - Se1)^(1 - a) * Se2^b (1 - Se2)^(1 - b)
    + (1 - p_g) * (1 - Sp1)^a Sp1^(1 - a) * (1 - Sp2)^b Sp2^(1 - b)

The four counts of a population are multinomial with these chances. Two populations give
2 x 3 = 6 free shares for 6 parameters (Hui and Walter 1980: the model is saturated), so
there are no spare degrees of freedom and no test of fit.

The fit. The six equations "chance of a cell = share of the cell" have a closed solution.
When all six numbers of that solution are inside [0, 1], it is the maximum likelihood
estimate: the likelihood there equals the largest value any model for the tables can reach.
Otherwise no point inside the range fits the tables exactly, and the maximum is on the edge
of the range or at a point where the model is not identified (Hui and Walter 1980 say to
maximise numerically then). The function then searches from ``n_starts`` random starting
points and from the closed solution cut to the range. From each start it runs up to 200
steps of the EM algorithm, which never lower the likelihood, and then Fisher scoring with the
parameters at 0 or 1 held there. A search ends when the step is below ``1e-10``: the
derivative of the log-likelihood is then 0 for each free parameter and points out of the
range for each held one. The estimate is the end point with the highest likelihood. The EM
steps are the usual ones for a mixture of two classes. They were derived for this model and
not taken from a paper; the tests check the result against a second optimiser.

The mirror solution. The likelihood is the same when every person changes true state:
``Se_k -> 1 - Sp_k``, ``Sp_k -> 1 - Se_k``, ``p_g -> 1 - p_g``. The function returns the
solution with ``Se1 + Sp1 > 1`` (test 1 is positive more often with the condition), and the
other one in ``HuiWalterResult.mirror``. The data cannot say which of the two is true. With
``Se1 + Sp1 = 1`` exactly, the rule uses test 2.

Intervals. Each interval is ``estimate -/+ z * SE``, cut to [0, 1]. The standard errors come
from the inverse of the Fisher information of the two multinomials at the estimate (Hui and
Walter 1980 give the same large-sample variances). ``HuiWalterResult.covariance`` holds the
matrix.

Coverage of the intervals at 95%. 2000 simulated samples per row from the model, with
``Se1 = Sp1 = 0.9``, ``Se2 = 0.8``, ``Sp2 = 0.95`` unless stated (``hui_walter_coverage`` in
``tests/test_prevalence.py``; the tests run a smaller version). The coverage is over the
samples that have an interval, and the range is over the six parameters. Each number has a
simulation error of about 0.5 points:

| Prevalences | People per population | Coverage | Estimate on the edge |
|---|---|---|---|
| 0.1, 0.6 | 1000 | 94.6% to 95.2% | 0.0% |
| 0.1, 0.6 | 300 | 93.5% to 94.9% | 0.2% |
| 0.1, 0.6 | 100 | 93.3% to 96.8% | 10.5% |
| 0.1, 0.6, tests 0.7/0.8 and 0.6/0.85 | 1000 | 94.0% to 95.4% | 0.1% |
| 0.05, 0.5, tests 0.95/0.99 and 0.9/0.98 | 1000 | 94.2% to 96.1% | 0.6% |
| 0.2, 0.4 | 1000 | 95.4% to 97.3% | 3.0% |
| 0.2, 0.4 | 300 | 95.9% to 99.9% | 28.1% |
| 0.30, 0.33 (400 samples) | 1000 | 100% | 84.2% |

With prevalences far apart the intervals hold the true value near 95% of the time. With
prevalences close to each other, many samples have an estimate on the edge and no interval,
and the intervals of the others are wider than their level needs.

What is refused, with ``UnfittableInput``:

- A count that is negative or not a whole number, or an empty population.
- A test with the same share of positives in both populations. The difference of the two
  shares is ``(p_1 - p_2) * (Se + Sp - 1)``. At 0 the six equations have no single solution.

What gives a warning:

- ``BoundaryEstimateWarning``: a parameter is at 0 or 1. No interval is given (every end is
  NaN): the large-sample theory does not hold on the edge.
- ``WeakIdentificationWarning``: the interval of ``p_1 - p_2`` holds 0, or the information
  matrix cannot be inverted, or two starting points end at different estimates with the same
  likelihood. With equal prevalences the model has more parameters than the data can fix, so
  near that point the estimates are unstable and the intervals are very wide.
- ``SmallSampleWarning`` (of ``statsx.reliability``): a population under ``SMALL_SAMPLE``
  people.

References:
    Rogan, W. J., & Gladen, B. (1978). Estimating prevalence from the results of a screening
    test. *American Journal of Epidemiology* 107(1):71-76.
    https://doi.org/10.1093/oxfordjournals.aje.a112510. Not read: the formula and the
    variance are taken from the two sources below, which attribute them to this paper.

    Reiczigel, J., Foldi, J., & Ozsvari, L. (2010). Exact confidence limits for prevalence of
    a disease with an imperfect diagnostic test. *Epidemiology and Infection*
    138(11):1674-1678. https://doi.org/10.1017/S0950268810000385. The formula.

    Rosin, S. P., Shook-Sa, B. E., Cole, S. R., & Hudgens, M. G. (2021). Estimating
    SARS-CoV-2 seroprevalence. https://arxiv.org/abs/2111.02910. The variance (their
    equation 1). It is also the delta method applied to the formula.

    Hui, S. L., & Walter, S. D. (1980). Estimating the error rates of diagnostic tests.
    *Biometrics* 36(1):167-171. https://doi.org/10.2307/2530508.

    Stevenson, M., et al. epiR: Tools for the Analysis of Epidemiological Data. R package.
    https://CRAN.R-project.org/package=epiR. ``epi.prev`` puts the ends of the interval of
    the share of positives through the formula, as the first interval here does.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from statsx.errors import StatsxError, UnfittableInput
from statsx.proportion import Method, proportion_interval
from statsx.reliability import SmallSampleWarning
from statsx.result import Estimate, Interval

Floats = npt.NDArray[np.float64]

SMALL_SAMPLE = 100
"""A population under this many people gives a ``SmallSampleWarning``. A convention."""

PARAMETERS = (
    "sensitivity_1",
    "specificity_1",
    "sensitivity_2",
    "specificity_2",
    "prevalence_1",
    "prevalence_2",
)
"""Order of the parameters in ``HuiWalterResult.covariance`` and ``HuiWalterResult.mirror``."""

_EM_ITERATIONS = 200
_SCORING_STEPS = 200
_HALVINGS = 50
_STEP_TOLERANCE = 1e-10
_SCORE_SLACK = 1e-9
_ROUNDING = 1e-9
_SAME_LIKELIHOOD = 1e-8
_SAME_ESTIMATE = 1e-4
_MAX_CONDITION = 1e12
_START_RANGE = (0.05, 0.95)

# Test 1 result and test 2 result of the four cells, in the order of ``TwoTests.cells``.
_FIRST = np.array([1.0, 1.0, 0.0, 0.0])
_SECOND = np.array([1.0, 0.0, 1.0, 0.0])


class TruncatedEstimateWarning(UserWarning):
    """The corrected prevalence was below 0 or above 1 and was set to 0 or 1."""


class BoundaryEstimateWarning(UserWarning):
    """A Hui-Walter estimate is at 0 or 1; no interval is given."""


class WeakIdentificationWarning(UserWarning):
    """The data do not separate the two prevalences, so the estimates are unstable."""


class HuiWalterFitError(StatsxError, RuntimeError):
    """The search did not end at a maximum from any starting point."""


@dataclass(frozen=True, slots=True)
class ValidationSample:
    """A sensitivity or specificity estimated on people whose true state is known.

    Args:
        correct: People the test classified correctly: positives among people with the
            condition (sensitivity), or negatives among people without it (specificity).
        total: People in the sample, at least 1.

    Raises:
        UnfittableInput: If the counts are not whole numbers with ``0 <= correct <= total`` and
            ``total >= 1``.
    """

    correct: int
    total: int

    def __post_init__(self) -> None:
        whole = self.correct == math.floor(self.correct) and self.total == math.floor(self.total)
        if not whole or not 0 <= self.correct <= self.total or self.total < 1:
            raise UnfittableInput(
                "need whole counts with 0 <= correct <= total and total >= 1, got "
                f"{self.correct}/{self.total}"
            )

    @property
    def share(self) -> float:
        """Return ``correct / total``."""
        return self.correct / self.total


@dataclass(frozen=True, slots=True)
class CorrectedPrevalence:
    """A prevalence corrected for the error of the test, with what it was computed from.

    Args:
        prevalence: The corrected prevalence, inside [0, 1], with its interval. ``n`` is the
            number of people tested.
        apparent: The share of positive tests, with its interval.
        raw: The number the formula gives. Below 0 or above 1 when the share of positives is
            outside ``[1 - specificity, sensitivity]``.
        truncated: True when ``raw`` was outside [0, 1] and ``prevalence`` is 0 or 1.
        sensitivity: The sensitivity used.
        specificity: The specificity used.
        standard_error: Square root of the Rogan-Gladen variance of ``raw``.
    """

    prevalence: Estimate
    apparent: Estimate
    raw: float
    truncated: bool
    sensitivity: float
    specificity: float
    standard_error: float


@dataclass(frozen=True, slots=True)
class TwoTests:
    """Counts of two yes/no tests done on the same people of one population.

    Args:
        both_positive: Test 1 positive, test 2 positive.
        first_only: Test 1 positive, test 2 negative.
        second_only: Test 1 negative, test 2 positive.
        both_negative: Test 1 negative, test 2 negative.

    Raises:
        UnfittableInput: If a count is negative or not a whole number.
    """

    both_positive: int
    first_only: int
    second_only: int
    both_negative: int
    assumption: str = field(
        default=(
            "Given the true state of a person the two tests are independent, and the sensitivity and "
            "specificity of each test are the same in the populations compared."
        ),
        repr=False,
    )

    def __post_init__(self) -> None:
        for value in self.cells():
            if not math.isfinite(value) or value < 0 or value != math.floor(value):
                raise UnfittableInput(f"a count must be a whole number at least 0, got {value}")

    def cells(self) -> tuple[int, int, int, int]:
        """Return the four counts in the order of the arguments."""
        return (self.both_positive, self.first_only, self.second_only, self.both_negative)

    @property
    def total(self) -> int:
        """Return the number of people."""
        return sum(self.cells())


@dataclass(frozen=True, slots=True)
class HuiWalterResult:
    """Maximum likelihood estimates of the Hui-Walter model for two tests in two populations.

    Of the two solutions with the same likelihood, this is the one where test 1 is positive
    more often with the condition than without it.

    Args:
        sensitivity: One ``Estimate`` per test. ``n`` is the number of people in both
            populations.
        specificity: One ``Estimate`` per test.
        prevalence: One ``Estimate`` per population. ``n`` is the size of the population.
        covariance: Large-sample covariance matrix of the six estimates, in the order of
            ``PARAMETERS``. All NaN when no interval is given.
        mirror: The other solution with the same likelihood, in the order of ``PARAMETERS``.
        log_likelihood: The multinomial log-likelihood at the estimate, without the constant
            term.
        deviance: Twice the gap to the log-likelihood of the observed shares. 0 when the model
            fits the tables exactly, above 0 for an estimate on the edge.
        at_boundary: Names of the parameters at 0 or 1, from ``PARAMETERS``.
        identified: False when the data do not fix one estimate: the information matrix
            cannot be inverted, or two starts end at different estimates with the same
            likelihood.
        n_starts: Starting points used. 1 when the closed solution is the maximum.
        n_starts_at_maximum: Starting points that ended at the highest likelihood.
        iterations: Fisher scoring steps of the start that gave the estimate. 0 for the
            closed solution.
    """

    sensitivity: tuple[Estimate, Estimate]
    specificity: tuple[Estimate, Estimate]
    prevalence: tuple[Estimate, Estimate]
    covariance: Floats = field(repr=False)
    mirror: tuple[float, float, float, float, float, float]
    log_likelihood: float
    deviance: float
    at_boundary: tuple[str, ...]
    identified: bool
    n_starts: int
    n_starts_at_maximum: int
    iterations: int


def _accuracy(value: float | ValidationSample, name: str) -> tuple[float, float]:
    """Return the value of a sensitivity or specificity and its binomial variance."""
    if isinstance(value, ValidationSample):
        share = value.share
        return share, share * (1.0 - share) / value.total
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value), 0.0


def rogan_gladen(  # noqa: PLR0913 (settings are keyword-only)
    positives: int,
    tested: int,
    *,
    sensitivity: float | ValidationSample,
    specificity: float | ValidationSample,
    level: float = 0.95,
    method: Method = "wilson",
) -> CorrectedPrevalence:
    """Return the prevalence corrected for the sensitivity and specificity of the test.

    The estimate is ``(AP + Sp - 1) / (Se + Sp - 1)``, cut to [0, 1]. See the module notes for
    the two intervals and for an estimate outside [0, 1].

    Args:
        positives: People who tested positive.
        tested: People tested, at least 1. A simple random sample of the population.
        sensitivity: A number in [0, 1], taken as known, or a ``ValidationSample``.
        specificity: A number in [0, 1], taken as known, or a ``ValidationSample``.
        level: Interval coverage in (0, 1).
        method: The interval of the share of positives, as in ``proportion_interval``. With
            a ``ValidationSample`` it is used for ``apparent`` only.

    Raises:
        UnfittableInput: If ``sensitivity + specificity <= 1``, or the interval has no point
            inside [0, 1] (the data contradict the sensitivity and specificity given).
        ValueError: If the counts are not whole numbers with ``0 <= positives <= tested`` and
            ``tested >= 1``, a sensitivity or specificity is not in [0, 1], ``level`` is not
            in (0, 1), or ``method`` is unknown.
    """
    apparent = proportion_interval(positives, tested, method=method, level=level)
    se, se_variance = _accuracy(sensitivity, "sensitivity")
    sp, sp_variance = _accuracy(specificity, "specificity")
    youden = se + sp - 1.0
    if youden <= 0.0:
        raise UnfittableInput(
            f"sensitivity + specificity must be above 1, got {se:g} + {sp:g}: the test is "
            "positive no more often with the condition than without it"
        )

    share = apparent.estimate
    raw = (share + sp - 1.0) / youden
    variance = (
        share * (1.0 - share) / tested + raw * raw * se_variance + (1.0 - raw) ** 2 * sp_variance
    ) / (youden * youden)
    standard_error = math.sqrt(variance)
    if not _any_sample(sensitivity, specificity):
        lower = (apparent.interval.lower + sp - 1.0) / youden
        upper = (apparent.interval.upper + sp - 1.0) / youden
        assumption = (
            "simple random sample; sensitivity and specificity taken as known and the same "
            f"as in this population; {method} interval of the share of positives put through "
            "the Rogan-Gladen formula"
        )
    else:
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        lower, upper = raw - z * standard_error, raw + z * standard_error
        assumption = (
            "simple random sample; sensitivity and specificity from independent validation "
            "samples and the same as in this population; normal interval with the "
            "Rogan-Gladen variance, large samples"
        )
    if lower > 1.0 or upper < 0.0:
        raise UnfittableInput(
            f"the interval of the corrected prevalence, [{lower:.4g}, {upper:.4g}], has no "
            f"point in [0, 1]: a share of positives of {share:.4g} contradicts sensitivity "
            f"{se:g} and specificity {sp:g}"
        )
    truncated = not 0.0 <= raw <= 1.0
    if truncated:
        warnings.warn(
            f"the Rogan-Gladen estimate is {raw:.4g}: the share of positives {share:.4g} is "
            f"outside [1 - specificity, sensitivity] = [{1.0 - sp:.4g}, {se:.4g}]. The "
            f"prevalence is set to {min(1.0, max(0.0, raw)):g}",
            TruncatedEstimateWarning,
            stacklevel=2,
        )
    return CorrectedPrevalence(
        prevalence=Estimate(
            min(1.0, max(0.0, raw)),
            Interval(min(1.0, max(0.0, lower)), min(1.0, max(0.0, upper)), level),
            int(tested),
            assumption,
        ),
        apparent=apparent,
        raw=raw,
        truncated=truncated,
        sensitivity=se,
        specificity=sp,
        standard_error=standard_error,
    )


def _any_sample(*values: float | ValidationSample) -> bool:
    """Return True when a value is a ``ValidationSample``."""
    return any(isinstance(value, ValidationSample) for value in values)


def _cells(theta: Floats) -> Floats:
    """Return the chances of the four cells of both populations, shape (..., 2, 4)."""
    se1, sp1, se2, sp2 = (theta[..., i, None, None] for i in range(4))
    prevalence = theta[..., 4:6, None]
    return prevalence * _with_condition(se1, se2) + (1.0 - prevalence) * _with_condition(
        1.0 - sp1, 1.0 - sp2
    )


def _with_condition(positive_1: Floats, positive_2: Floats) -> Floats:
    """Return the chance of each cell given the chance of a positive result of each test."""
    first = positive_1 * _FIRST + (1.0 - positive_1) * (1.0 - _FIRST)
    second = positive_2 * _SECOND + (1.0 - positive_2) * (1.0 - _SECOND)
    return first * second


def _log_likelihood(counts: Floats, chances: Floats) -> Floats:
    """Return the sum of count times log chance; a cell with count 0 adds nothing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0.0, counts * np.log(chances), 0.0)
    return np.asarray(terms.sum(axis=(-2, -1)), dtype=np.float64)


def _closed_solution(counts: Floats) -> Floats | None:
    """Return the solution of "chance of a cell = share of the cell" with ``Se1 + Sp1 > 1``.

    None when the equations have no real solution. The solution can be outside [0, 1].
    The shares of positives ``a_g`` and ``b_g`` and the covariance ``c_g`` of the two tests
    satisfy ``a_1 - a_2 = D J1``, ``b_1 - b_2 = D J2`` and ``c_g = p_g (1 - p_g) J1 J2``, with
    ``D = p_1 - p_2`` and ``J_k = Se_k + Sp_k - 1``.
    """
    shares = counts / counts.sum(axis=1, keepdims=True)
    a = shares[:, 0] + shares[:, 1]
    b = shares[:, 0] + shares[:, 2]
    covariance = shares[:, 0] - a * b
    product = (a[0] - a[1]) * (b[0] - b[1])
    ratio = (covariance[0] - covariance[1]) / product
    inverse_square = 4.0 * covariance[0] / product + (ratio - 1.0) ** 2
    if not inverse_square > 0.0:
        return None
    # The sign of D that makes J1 = (a_1 - a_2) / D positive.
    difference = math.copysign(1.0 / math.sqrt(inverse_square), a[0] - a[1])
    total = 1.0 - ratio * difference
    p1, p2 = (total + difference) / 2.0, (total - difference) / 2.0
    j1, j2 = (a[0] - a[1]) / difference, (b[0] - b[1]) / difference
    sp1 = 1.0 - a[0] + p1 * j1
    sp2 = 1.0 - b[0] + p1 * j2
    return np.array([j1 + 1.0 - sp1, sp1, j2 + 1.0 - sp2, sp2, p1, p2])


def _em(counts: Floats, theta: Floats) -> Floats:
    """Return each row of ``theta`` after at most ``_EM_ITERATIONS`` steps of EM.

    A step never lowers the likelihood. EM brings each start near a maximum and
    ``_scoring`` ends the search. A parameter at 0 or 1 stays there.
    """
    theta = theta.copy()
    people = counts.sum(axis=1)
    for _ in range(_EM_ITERATIONS):
        chances = _cells(theta)
        with_condition = theta[:, 4:6, None] * _with_condition(
            theta[:, 0, None, None], theta[:, 2, None, None]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            posterior = np.where(chances > 0.0, with_condition / chances, 0.0)
        ill = counts * posterior
        well = counts * (1.0 - posterior)
        ill_total, well_total = ill.sum(axis=(1, 2)), well.sum(axis=(1, 2))
        updated = theta.copy()
        # A class with no people keeps its sensitivity or specificity: the data do not move it.
        has_ill, has_well = ill_total > 0.0, well_total > 0.0
        for column, result in ((0, _FIRST), (2, _SECOND)):
            updated[has_ill, column] = (ill * result).sum(axis=(1, 2))[has_ill] / ill_total[has_ill]
            updated[has_well, column + 1] = (well * (1.0 - result)).sum(axis=(1, 2))[
                has_well
            ] / well_total[has_well]
        updated[:, 4:6] = ill.sum(axis=2) / people
        moved = float(np.abs(updated - theta).max())
        theta = updated
        if moved <= _STEP_TOLERANCE:
            break
    return theta


def _jacobian(theta: Floats) -> Floats:
    """Return the derivative of each cell chance by each parameter, shape (2, 4, 6)."""
    se1, sp1, se2, sp2 = (float(theta[i]) for i in range(4))
    sign_1, sign_2 = 2.0 * _FIRST - 1.0, 2.0 * _SECOND - 1.0
    ill_1 = se1 * _FIRST + (1.0 - se1) * (1.0 - _FIRST)
    ill_2 = se2 * _SECOND + (1.0 - se2) * (1.0 - _SECOND)
    well_1 = (1.0 - sp1) * _FIRST + sp1 * (1.0 - _FIRST)
    well_2 = (1.0 - sp2) * _SECOND + sp2 * (1.0 - _SECOND)
    ill, well = ill_1 * ill_2, well_1 * well_2
    jacobian = np.zeros((2, 4, 6))
    for g in range(2):
        p = float(theta[4 + g])
        jacobian[g, :, 0] = p * sign_1 * ill_2
        jacobian[g, :, 1] = -(1.0 - p) * sign_1 * well_2
        jacobian[g, :, 2] = p * ill_1 * sign_2
        jacobian[g, :, 3] = -(1.0 - p) * well_1 * sign_2
        jacobian[g, :, 4 + g] = ill - well
    return jacobian


def _score_and_information(counts: Floats, theta: Floats) -> tuple[Floats, Floats]:
    """Return the derivative of the log-likelihood and the Fisher information at ``theta``.

    A cell with chance 0 is left out of both. That happens only for parameters at 0 or 1.
    """
    chances, jacobian = _cells(theta), _jacobian(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.where(chances > 0.0, 1.0 / chances, 0.0)
    score = np.einsum("gc,gck->k", counts * inverse, jacobian)
    people = counts.sum(axis=1)
    information = np.einsum("g,gck,gc,gcl->kl", people, jacobian, inverse, jacobian)
    return score, information


def _direction(theta: Floats, score: Floats, information: Floats, slack: float) -> Floats:
    """Return the Fisher scoring step, 0 for a parameter held at 0 or 1.

    A parameter at 0 or 1 is held there unless the log-likelihood rises as it moves into
    the range, by more than ``slack`` per unit, and the step moves it into the range.
    """
    at_zero, at_one = theta <= 0.0, theta >= 1.0
    free = ~((at_zero & (score <= slack)) | (at_one & (score >= -slack)))
    direction = np.zeros(6)
    for _ in range(6):
        direction = np.zeros(6)
        if not bool(free.any()):
            break
        direction[free] = np.linalg.lstsq(information[np.ix_(free, free)], score[free], rcond=None)[
            0
        ]
        outward = free & ((at_zero & (direction < 0.0)) | (at_one & (direction > 0.0)))
        if not bool(outward.any()):
            break
        free &= ~outward
    return direction


def _scoring(counts: Floats, start: Floats) -> tuple[Floats, int, bool]:
    """Return a maximum near ``start`` by Fisher scoring, the steps taken, and True if it ended.

    A step is cut so that no parameter leaves [0, 1], and halved until the likelihood does
    not fall. The search ends when the step is below ``_STEP_TOLERANCE``: the score of every
    free parameter is then 0, and that of a parameter held at 0 or 1 points out of the range.
    """
    theta = start.copy()
    value = float(_log_likelihood(counts, _cells(theta)))
    slack = _SCORE_SLACK * float(counts.sum())
    for step in range(1, _SCORING_STEPS + 1):
        score, information = _score_and_information(counts, theta)
        # A cell chance near 0 overflows the information: this start gives no end point.
        if not bool(np.isfinite(score).all() and np.isfinite(information).all()):
            return theta, step, False
        direction = _direction(theta, score, information, slack)
        if float(np.abs(direction).max()) <= _STEP_TOLERANCE:
            return theta, step, True
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(
                direction > 0.0,
                (1.0 - theta) / direction,
                np.where(direction < 0.0, -theta / direction, np.inf),
            )
        scale = min(1.0, float(room.min()))
        for _ in range(_HALVINGS):
            candidate = np.clip(theta + scale * direction, 0.0, 1.0)
            candidate_value = float(_log_likelihood(counts, _cells(candidate)))
            if candidate_value >= value:
                break
            scale /= 2.0
        else:
            return theta, step, False
        theta, value = candidate, candidate_value
    return theta, _SCORING_STEPS, False


def _mirror(theta: Floats) -> Floats:
    """Return the solution with every true state changed; it has the same likelihood."""
    return 1.0 - theta[..., [1, 0, 3, 2, 4, 5]]


def _first_test_informative(theta: Floats) -> Floats:
    """Return each row or its mirror: the one where test 1 has ``Se + Sp > 1``."""
    j1 = theta[:, 0] + theta[:, 1] - 1.0
    j2 = theta[:, 2] + theta[:, 3] - 1.0
    flip = (j1 < 0.0) | ((j1 == 0.0) & (j2 < 0.0))
    return np.where(flip[:, None], _mirror(theta), theta)


@dataclass(frozen=True, slots=True)
class _Fit:
    """The maximum found, and how the starting points ended."""

    theta: Floats
    log_likelihood: float
    n_starts: int
    n_starts_at_maximum: int
    iterations: int
    one_estimate: bool


def _fit(counts: Floats, n_starts: int, seed: int) -> _Fit:
    """Return the maximum likelihood estimate: the closed solution, or the best end point."""
    closed = _closed_solution(counts)
    if closed is not None and bool(np.all((closed > -_ROUNDING) & (closed < 1.0 + _ROUNDING))):
        closed = np.clip(closed, 0.0, 1.0)
        return _Fit(
            theta=closed,
            log_likelihood=float(_log_likelihood(counts, _cells(closed))),
            n_starts=1,
            n_starts_at_maximum=1,
            iterations=0,
            one_estimate=True,
        )

    low, high = _START_RANGE
    starts = np.random.default_rng(seed).uniform(low, high, size=(n_starts, 6))
    if closed is not None:
        starts = np.vstack([np.clip(closed, low, high), starts])
    near = _em(counts, starts)
    ends = np.empty_like(near)
    steps = np.zeros(near.shape[0], dtype=np.intp)
    ended = np.zeros(near.shape[0], dtype=np.bool_)
    for row in range(near.shape[0]):
        ends[row], steps[row], ended[row] = _scoring(counts, near[row])
    if not bool(ended.any()):
        raise HuiWalterFitError(
            f"the search did not end at a maximum from any of {starts.shape[0]} starting points"
        )
    ends = _first_test_informative(ends)
    likelihoods = np.where(ended, _log_likelihood(counts, _cells(ends)), -np.inf)
    best = int(np.argmax(likelihoods))
    at_maximum = likelihoods >= likelihoods[best] - _SAME_LIKELIHOOD
    spread = float(np.abs(ends[at_maximum] - ends[best]).max())
    return _Fit(
        ends[best],
        float(likelihoods[best]),
        starts.shape[0],
        int(at_maximum.sum()),
        int(steps[best]),
        spread <= _SAME_ESTIMATE,
    )


def _check_tables(first: TwoTests, second: TwoTests) -> Floats:
    """Return the counts as a (2, 4) array, or raise for tables the model cannot use."""
    counts = np.array([first.cells(), second.cells()], dtype=np.float64)
    people = counts.sum(axis=1)
    if bool(np.any(people == 0.0)):
        raise UnfittableInput("each population needs at least one person")
    shares = counts / people[:, None]
    for name, columns in (("test 1", [0, 1]), ("test 2", [0, 2])):
        positive = shares[:, columns].sum(axis=1)
        if positive[0] == positive[1]:
            raise UnfittableInput(
                f"{name} has the same share of positives in both populations "
                f"({positive[0]:.4g}): the tables cannot separate the prevalences from the "
                "accuracy of the tests. Use two populations with different prevalences"
            )
    return counts


def _warn(  # noqa: PLR0913 (the state of one fit)
    theta: Floats,
    covariance: Floats,
    at_boundary: tuple[str, ...],
    *,
    z: float,
    identified: bool,
    smallest: int,
) -> None:
    """Give the warnings of ``hui_walter`` for one fit."""
    if at_boundary:
        warnings.warn(
            f"estimate at 0 or 1 for {', '.join(at_boundary)}: no interval is given",
            BoundaryEstimateWarning,
            stacklevel=3,
        )
    if not identified:
        warnings.warn(
            "the tables do not fix one estimate: the information matrix cannot be inverted, "
            "or starting points end at different estimates with the same likelihood. No "
            "interval is given",
            WeakIdentificationWarning,
            stacklevel=3,
        )
    elif not at_boundary:
        gap = float(theta[4] - theta[5])
        gap_error = math.sqrt(covariance[4, 4] + covariance[5, 5] - 2.0 * covariance[4, 5])
        if abs(gap) <= z * gap_error:
            warnings.warn(
                f"the interval of the difference of the two prevalences, {gap:.3g} -/+ "
                f"{z * gap_error:.3g}, holds 0: with equal prevalences the model is not "
                "identified, so the estimates are unstable",
                WeakIdentificationWarning,
                stacklevel=3,
            )
    if smallest < SMALL_SAMPLE:
        warnings.warn(
            f"a population has {smallest} people, under {SMALL_SAMPLE}: the intervals are "
            "large-sample approximations",
            SmallSampleWarning,
            stacklevel=3,
        )


def hui_walter(
    first: TwoTests,
    second: TwoTests,
    *,
    level: float = 0.95,
    n_starts: int = 50,
    seed: int = 0,
) -> HuiWalterResult:
    """Return the accuracy of two tests and the prevalence of two populations, with intervals.

    Maximum likelihood under the model of Hui and Walter (1980): the tests are independent
    given the true state, their sensitivity and specificity are the same in both populations,
    and the prevalences differ. Of the two solutions with the same likelihood, the result is
    the one with ``sensitivity + specificity > 1`` for test 1. See the module notes.

    Args:
        first: Counts of the two tests in population 1.
        second: Counts of the same two tests in population 2.
        level: Interval coverage in (0, 1).
        n_starts: Random starting points of the search, at least 1. Used only when the closed solution
            is not inside [0, 1].
        seed: Seed of the starting points.

    Raises:
        UnfittableInput: If a population is empty, or a test has the same share of positives
            in both populations.
        HuiWalterFitError: If the search did not end at a maximum from any starting point.
        ValueError: If ``level`` is not in (0, 1) or ``n_starts`` is under 1.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if n_starts < 1:
        raise ValueError(f"n_starts must be at least 1, got {n_starts}")
    counts = _check_tables(first, second)
    people = counts.sum(axis=1)
    fit = _fit(counts, n_starts, seed)
    theta = fit.theta
    saturated = float(_log_likelihood(counts, counts / people[:, None]))
    at_boundary = tuple(
        name for name, value in zip(PARAMETERS, theta, strict=True) if value in (0.0, 1.0)
    )

    covariance = np.full((6, 6), np.nan)
    identified = fit.one_estimate
    if identified and not at_boundary:
        information = _score_and_information(counts, theta)[1]
        if np.linalg.cond(information) < _MAX_CONDITION:
            covariance = np.linalg.inv(information)
        else:
            identified = False
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    errors = np.sqrt(np.diag(covariance))
    _warn(theta, covariance, at_boundary, z=z, identified=identified, smallest=int(people.min()))

    assumption = (
        "tests independent given the true state; same sensitivity and specificity in both "
        "populations; different prevalences; of the two mirror solutions, the one with "
        "sensitivity + specificity > 1 for test 1; normal interval from the Fisher "
        "information, large samples"
    )

    def estimate(index: int, n: float) -> Estimate:
        value, error = float(theta[index]), float(errors[index])
        if math.isnan(error):
            interval = Interval(math.nan, math.nan, level)
        else:
            interval = Interval(max(0.0, value - z * error), min(1.0, value + z * error), level)
        return Estimate(value, interval, int(n), assumption)

    everyone = float(people.sum())
    mirror = _mirror(theta)
    return HuiWalterResult(
        sensitivity=(estimate(0, everyone), estimate(2, everyone)),
        specificity=(estimate(1, everyone), estimate(3, everyone)),
        prevalence=(estimate(4, people[0]), estimate(5, people[1])),
        covariance=covariance,
        mirror=(
            float(mirror[0]),
            float(mirror[1]),
            float(mirror[2]),
            float(mirror[3]),
            float(mirror[4]),
            float(mirror[5]),
        ),
        log_likelihood=fit.log_likelihood,
        deviance=max(0.0, 2.0 * (saturated - fit.log_likelihood)),
        at_boundary=at_boundary,
        identified=identified,
        n_starts=fit.n_starts,
        n_starts_at_maximum=fit.n_starts_at_maximum,
        iterations=fit.iterations,
    )
