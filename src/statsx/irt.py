"""Graded response model for ordered answers: item parameters and person levels with errors.

A questionnaire item has a few ordered answers, such as 0 to 3. ``fit_graded_response(answers)``
takes an array with one row per person and one column per item and fits Samejima's graded
response model. It returns the discrimination and the thresholds of each item with standard
errors and their covariance, the level of each person with its error, the log-likelihood,
AIC and BIC. ``score_graded_response(items, answers)`` gives the levels of other people from
item parameters that are known.

The model. Person ``p`` has one level ``theta_p``. Item ``i`` has ``K_i`` ordered categories
``0 .. K_i - 1``, a discrimination ``a_i`` and thresholds ``b_i1 < ... < b_i,K-1``::

    P(answer >= k | theta) = 1 / (1 + exp(-a_i (theta - b_ik)))      k = 1 .. K_i - 1
    P(answer = k | theta)  = P(answer >= k | theta) - P(answer >= k + 1 | theta)

with ``P(answer >= 0) = 1`` and ``P(answer >= K_i) = 0``. There is no constant 1.7 in the
exponent: ``a`` is on the logistic scale, as in the R packages ltm and mirt. Given the level,
the answers of a person to different items are independent. With two categories the model is
the two-parameter logistic model.

The scale. The levels of the people are standard normal: mean 0 and standard deviation 1.
This fixes the origin and the unit of ``theta``, ``a`` and ``b``. The model with every
``theta`` and ``b`` negated and every ``a`` negated is the same model, so the sign is set so
that the sum of the discriminations is not negative. The distribution of the levels is not
estimated and not tested.

The estimate is the marginal maximum likelihood estimate of Bock and Aitkin (1981): the
level is integrated out of the likelihood of each person, and the item parameters maximise
the product over people::

    L = prod_p  integral  prod_i P(answer_pi | theta) phi(theta) d theta

The integral is a sum over ``n_quadrature`` (121) equally spaced levels from -6 to 6 with
weights proportional to the normal density. mirt uses the same kind of grid with 61 points.
Against adaptive integration on 60 people and 4 items, the error of the log-likelihood with
121 points is about ``2e-8`` with a largest discrimination of 2, ``3e-10`` with 6 and
``2e-6`` with 10; with 61 points it is ``2e-6`` at 6 and ``0.02`` at 10.

The search. A deterministic start: the discrimination from the correlation of the item with
the mean of the other items, the thresholds from the shares of answers. Then EM steps
(Bock and Aitkin 1981) until no parameter changes by more than ``1e-3``, with two Fisher
scoring steps per item in each M-step. Then Newton steps on the marginal log-likelihood,
with its exact second derivatives on the grid, until the step is below ``1e-8``. A step is
halved until the likelihood does not go down. The search ends only at a point where the
second derivatives are negative definite; if it does not, the function raises
``GradedResponseFitError``. One start is used. ``max_gradient`` in the result is the largest
derivative left at the estimate.

Standard errors of the item parameters. The covariance is the inverse of the observed
information: the negative second derivatives of the marginal log-likelihood at the
estimate. They are computed in closed form on the grid by the identity of Louis (1982): the
mean over the posterior of a person of the second derivatives with the level known, plus
the posterior covariance of the first derivatives. The tests check them against central
differences of the gradient. The search works with ``a`` and ``-a b``; the covariance of
``a`` and ``b`` follows by the delta method. Each interval is ``estimate -/+ z * se``. The
errors assume the model holds, standard normal levels included.

Levels of people. ``"eap"`` is the mean of the posterior of the person on the grid, and its
error is the posterior standard deviation (Bock and Mislevy 1982). ``"map"`` is the mode of
the posterior, with error ``1 / sqrt(information + 1)``. ``"ml"`` is the maximum of the
likelihood of the person, with error ``1 / sqrt(information)``; a person whose answers are
all at the end that a high level favours gets ``inf``, all at the other end ``-inf``, and
the error is ``inf``. That end is the highest category of an item with a positive
discrimination and the lowest of an item with a negative one. A person with no answer gets
NaN, and a level beyond 60 in size is returned as infinite. ``information`` is the expected (Fisher) information of the answered items at the
level, as ``GradedItems.information`` returns it. The derivative of the log of a category
probability by the level is ``a (1 - P(>= k) - P(>= k + 1))``, which goes down as the level
goes up, so each person has one mode and it is found by bisection. Every error of a level
takes the item parameters as known. The EAP levels are pulled toward 0: their variance over
people is below 1.

Missing answers. NaN marks a missing answer. The likelihood of a person is the product over
the items the person answered. This is right when answers are missing at random: whether an
answer is missing may depend on the answers that are seen, and not on the missing answer
or on the level beyond them. It is wrong, for example, when people skip the items they would
answer low.

Categories. The categories of an item are the answer values seen, in ascending order, as in
``statsx.correlation``. Values 1 to 5 and 0 to 4 give the same fit. A value inside the range
of an item that nobody chose has no threshold of its own: the item is fitted with the values
seen, and the function gives an ``EmptyCategoryWarning``. The thresholds of that item are then
between neighbouring seen values, so they are not comparable with a fit where the value was
chosen. A value below the lowest or above the highest value seen cannot be noticed.

What is refused, with ``UnfittableInput``:

- Fewer than ``MIN_ITEMS`` (3) items.
- An item with fewer than 2 answer values among the people.
- An item with more than ``max_categories`` (10) answer values.
- A person with no answer.
- Fewer people than parameters. The number of parameters is the number of categories,
  summed over items.

What gives a warning (the text is also in ``GradedResponseFit.cautions``):

- ``ItemBoundaryWarning``: a discrimination reached ``MAX_DISCRIMINATION`` (10) in size and
  the likelihood still rises there. It is held at 10, its item gets no standard error, and
  the errors of the other items take it as known. This happens when an item splits the
  people with almost no error, for example two copies of one item. The same warning is given
  for a threshold beyond ``MAX_THRESHOLD`` (6) in size: a category with very few answers or
  a discrimination near 0. Its standard error is given and is large.
- ``ItemDirectionWarning`` (of ``statsx.reliability``): an item has a negative discrimination.
  Its thresholds are then in descending order.
- ``EmptyCategoryWarning``: see above.
- ``SmallSampleWarning`` (of ``statsx.reliability``): fewer than ``SMALL_SAMPLE`` (200)
  people.

Recovery of known parameters. Simulated answers of 5 items with 4 categories,
discriminations 0.8 to 2.0 and thresholds from -1.6 to 1.6, 300 samples per row
(``recovery`` in ``tests/test_irt.py``; the tests run a smaller version). Coverage is the
share of the 95% intervals that hold the true value, over all parameters of the kind; each
has a simulation error of about 0.3 to 0.6 points:

| People | Largest bias, discrimination | Largest bias, threshold | Coverage, discriminations | Coverage, thresholds | Coverage, level (EAP) | Not used |
|---|---|---|---|---|---|---|
| 100 | 0.18 | 0.22 | 96.5% | 94.8% | 92.3% | 1.3% |
| 250 | 0.08 | 0.05 | 95.1% | 95.4% | 93.8% | 0% |
| 500 | 0.04 | 0.03 | 94.8% | 95.4% | 94.5% | 0% |
| 1000 | 0.01 | 0.02 | 95.0% | 95.1% | 94.7% | 0% |

The bias is the largest size, over the parameters of the kind, of the mean estimate minus
the true value. "Not used" is the share of samples with a category that nobody chose. No fit
failed and none ended at the bound.

What the model does not cover: more than one dimension, a guessing parameter, groups of
people with different item parameters, and levels that are not normal. No test of fit is
returned.

References:
    Samejima, F. (1969). Estimation of latent ability using a response pattern of graded
    scores. *Psychometrika Monograph Supplement* 34. https://doi.org/10.1007/BF03372160.
    The text was not read (paywall). The model here is the one the help page of
    ``ltm::grm`` states and attributes to this monograph.

    Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item
    parameters: application of an EM algorithm. *Psychometrika* 46(4):443-459.
    https://doi.org/10.1007/BF02293801. Only the abstract was read.

    Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a
    microcomputer environment. *Applied Psychological Measurement* 6(4):431-444.
    https://doi.org/10.1177/014662168200600405. Only the record was read.

    Louis, T. A. (1982). Finding the observed information matrix when using the EM
    algorithm. *Journal of the Royal Statistical Society B* 44(2):226-233.
    https://doi.org/10.1111/j.2517-6161.1982.tb01203.x. Only the record was read; the
    second derivatives here were derived again and are checked against differences.

    Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American
    Statistical Association* 76(373):103-106. The abstract: the log-likelihood of an
    ordinal regression with logistic curves is concave. This is the M-step of one item.

    Chalmers, R. P. (2012). mirt: a multidimensional item response theory package for the R
    environment. *Journal of Statistical Software* 48(6). https://doi.org/10.18637/jss.v048.i06.
    The help pages of ``mirt`` and ``fscores`` were read: 61 points on -6 to 6, EAP by
    default, ``-Inf`` and ``Inf`` for ML.

    Rizopoulos, D. (2006). ltm: an R package for latent variable modelling and item
    response theory analyses. *Journal of Statistical Software* 17(5).
    https://doi.org/10.18637/jss.v017.i05. The help page of ``grm`` was read: the model,
    21 Gauss-Hermite points, the delta method for the thresholds.

    Reise, S. P., & Yu, J. (1990). Parameter recovery in the graded response model using
    MULTILOG. *Journal of Educational Measurement* 27(2):133-144.
    https://doi.org/10.1111/j.1745-3984.1990.tb00738.x. Not read: later papers cite it for
    about 500 people as the least for good estimates.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.errors import StatsxError, UnfittableInput
from statsx.reliability import ItemDirectionWarning, SmallSampleWarning
from statsx.result import Estimate, Interval

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

PersonMethod = Literal["eap", "map", "ml"]

MAX_DISCRIMINATION = 10.0
"""Largest size of a discrimination. An estimate that reaches it is held there, with a warning."""

MAX_THRESHOLD = 6.0
"""A threshold beyond this size gives a warning. It is the end of the grid of levels."""

SMALL_SAMPLE = 200
"""Fewer people than this gives a ``SmallSampleWarning``. A convention, not a proven limit."""

MIN_ITEMS = 3
"""Fewer items than this are refused: two items do not fix two discriminations."""

_MATRIX = 2
_MIN_CATEGORIES = 2
_MIN_NODES = 21
_GRID_END = 6.0
# Floor of a category probability inside a logarithm or a division.
_TINY = 1e-300
_EM_TOLERANCE = 1e-3
_M_STEPS = 2
_M_TOLERANCE = 1e-8
_HALVINGS = 30
_NEWTON_STEPS = 60
_STEP_TOLERANCE = 1e-8
# People per block in the sums over pairs of items, to bound the memory.
_CHUNK = 4096
_ROUNDS = 4
_KKT_SLACK = 1e-6
_BISECTIONS = 70
# Levels searched for the mode of one person. No finite mode is beyond it in practice.
_FAR = 60.0
# Ratio of a logistic to a normal-ogive slope (Haley's constant), used only for the start.
_OGIVE = 1.702
_START_SLOPES = (0.25, 4.0)


class EmptyCategoryWarning(UserWarning):
    """An answer value inside the range of an item was chosen by nobody; the item was recoded."""


class ItemBoundaryWarning(UserWarning):
    """A discrimination is at ``MAX_DISCRIMINATION`` or a threshold is beyond ``MAX_THRESHOLD``."""


class GradedResponseFitError(StatsxError, RuntimeError):
    """The search did not end at a maximum of the marginal likelihood."""


@dataclass(frozen=True, slots=True)
class _Curve:
    """The category curves of one item at some levels."""

    probability: Floats  # (levels, categories)
    at_least: Floats  # (levels, categories + 1): P(answer >= k), with 1 first and 0 last
    weight: Floats  # (levels, categories - 1): P(answer >= k) * P(answer < k)


def _sigmoid(z: Floats) -> Floats:
    """Return the logistic function."""
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0))), dtype=np.float64)


def _curve(slope: float, intercepts: Floats, levels: Floats) -> _Curve:
    """Return the curves of the item with ``P(answer >= k) = sigmoid(slope * level + intercept_k)``."""
    z = slope * levels[:, None] + intercepts[None, :]
    upper, lower = _sigmoid(z), _sigmoid(-z)
    ones, zeros = np.ones((levels.size, 1)), np.zeros((levels.size, 1))
    at_least = np.concatenate([ones, upper, zeros], axis=1)
    below = np.concatenate([zeros, lower, ones], axis=1)
    # Where both cumulative curves are near 1 their difference loses digits, so the
    # complements are subtracted there.
    probability = np.where(
        at_least[:, 1:] > 0.5,  # noqa: PLR2004 (the middle of the curve)
        below[:, 1:] - below[:, :-1],
        at_least[:, :-1] - at_least[:, 1:],
    )
    return _Curve(probability, at_least, upper * lower)


def _derivatives(curve: _Curve, levels: Floats) -> Floats:
    """Return the derivative of each category probability by (slope, intercepts).

    Shape (levels, categories, categories): the last axis is the parameter.
    """
    count, categories = curve.probability.shape
    padded = np.zeros((count, categories + 1))
    padded[:, 1:-1] = curve.weight
    derivative = np.zeros((count, categories, categories))
    derivative[:, :, 0] = levels[:, None] * (padded[:, :-1] - padded[:, 1:])
    inner = np.arange(1, categories, dtype=np.intp)
    derivative[:, inner, inner] = curve.weight
    derivative[:, inner - 1, inner] = -curve.weight
    return derivative


def _level_slope(slope: float, curve: _Curve) -> Floats:
    """Return the derivative by the level of the log of each category probability.

    For the logistic curve it is ``slope * (1 - P(>= k) - P(>= k + 1))``, with no division.
    It goes down as the level goes up, so the log-likelihood of a person is concave.
    """
    return slope * (1.0 - curve.at_least[:, :-1] - curve.at_least[:, 1:])


def _as_levels(theta: npt.ArrayLike) -> Floats:
    """Return ``theta`` as a 1-D array of finite levels."""
    levels = np.atleast_1d(np.asarray(theta, dtype=np.float64))
    if levels.ndim != 1 or not bool(np.all(np.isfinite(levels))):
        raise ValueError("theta must be a number or a 1-D array of finite numbers")
    return levels


@dataclass(frozen=True, slots=True)
class GradedItems:
    """Item parameters of a graded response model.

    Item ``i`` has the categories ``0 .. K_i - 1`` in the order of ``categories[i]``, and::

        P(answer >= k | theta) = 1 / (1 + exp(-discrimination[i] * (theta - thresholds[i][k - 1])))

    for ``k = 1 .. K_i - 1``. The probability of category ``k`` is
    ``P(answer >= k) - P(answer >= k + 1)``.

    Args:
        discrimination: One per item. Not 0. A negative value means that higher answers go
            with a lower level.
        thresholds: One array per item, of length ``K_i - 1``. Ascending for a positive
            discrimination and descending for a negative one.
        categories: One array per item: the answer value of each category, ascending.

    Raises:
        ValueError: If the lengths do not match, a value is not finite, a discrimination is
            0, or the thresholds of an item are not in order.
    """

    discrimination: Floats = field(repr=False)
    thresholds: tuple[Floats, ...] = field(repr=False)
    categories: tuple[Floats, ...] = field(repr=False)

    def __post_init__(self) -> None:
        slopes = self.discrimination
        if slopes.ndim != 1 or not len(self.thresholds) == len(self.categories) == slopes.size:
            raise ValueError("discrimination, thresholds and categories need one entry per item")
        if not bool(np.all(np.isfinite(slopes))) or bool(np.any(slopes == 0.0)):
            raise ValueError("every discrimination must be finite and not 0")
        for item, (slope, cuts, values) in enumerate(
            zip(slopes.tolist(), self.thresholds, self.categories, strict=True)
        ):
            if cuts.ndim != 1 or cuts.size < 1 or values.shape != (cuts.size + 1,):
                raise ValueError(
                    f"item {item} needs at least one threshold and one more category than "
                    "thresholds"
                )
            if not bool(np.all(np.isfinite(cuts))) or bool(np.any(np.diff(cuts) * slope <= 0.0)):
                raise ValueError(
                    f"the thresholds of item {item} must be finite and in order: ascending for "
                    "a positive discrimination, descending for a negative one"
                )
            if bool(np.any(np.diff(values) <= 0.0)):
                raise ValueError(f"the categories of item {item} must be ascending")

    @property
    def n_items(self) -> int:
        """Return the number of items."""
        return int(self.discrimination.size)

    @property
    def n_categories(self) -> tuple[int, ...]:
        """Return the number of categories of each item."""
        return tuple(int(values.size) for values in self.categories)

    def _item(self, item: int, levels: Floats) -> _Curve:
        if not 0 <= item < self.n_items:
            raise ValueError(f"item must be in 0..{self.n_items - 1}, got {item}")
        slope = float(self.discrimination[item])
        return _curve(slope, -slope * self.thresholds[item], levels)

    def category_probabilities(self, item: int, theta: npt.ArrayLike) -> Floats:
        """Return the probability of each category of ``item`` at each level.

        Shape (levels, categories of the item). Each row sums to 1.

        Raises:
            ValueError: If ``item`` is not an item or ``theta`` is not finite.
        """
        return self._item(item, _as_levels(theta)).probability

    def cumulative_probabilities(self, item: int, theta: npt.ArrayLike) -> Floats:
        """Return ``P(answer >= k)`` of ``item`` at each level, for ``k = 1 .. K - 1``.

        Shape (levels, categories of the item - 1).

        Raises:
            ValueError: If ``item`` is not an item or ``theta`` is not finite.
        """
        return self._item(item, _as_levels(theta)).at_least[:, 1:-1]

    def expected_answers(self, theta: npt.ArrayLike) -> Floats:
        """Return the expected answer value of each item at each level.

        Shape (levels, items). The sum over items is the expected sum score at a level.
        """
        levels = _as_levels(theta)
        return np.column_stack(
            [self._item(i, levels).probability @ self.categories[i] for i in range(self.n_items)]
        )

    def information(self, theta: npt.ArrayLike) -> Floats:
        """Return the Fisher information of each item about the level, at each level.

        Shape (levels, items). ``sum_k P_k'(theta)^2 / P_k(theta)``. The sum over items is
        the test information; ``1 / sqrt`` of it is the error of a maximum likelihood level.
        """
        levels = _as_levels(theta)
        columns: list[Floats] = []
        for i in range(self.n_items):
            curve = self._item(i, levels)
            slope = _level_slope(float(self.discrimination[i]), curve)
            columns.append(np.sum(curve.probability * slope**2, axis=1))
        return np.column_stack(columns)


@dataclass(frozen=True, slots=True)
class PersonLevels:
    """The level of each person on the scale of the items, with its error.

    Args:
        level: One per person. With ``method="ml"`` it is ``inf`` or ``-inf`` for a person
            whose answers are all at one end, and NaN for a person with no answer.
        se: One per person. The posterior standard deviation for ``"eap"``;
            ``1 / sqrt(information + 1)`` for ``"map"``; ``1 / sqrt(information)`` for
            ``"ml"`` (``inf`` where the level is not finite). The item parameters are taken
            as known.
        method: ``"eap"``, ``"map"`` or ``"ml"``.
        n_answered: Items each person answered.
    """

    level: Floats = field(repr=False)
    se: Floats = field(repr=False)
    method: PersonMethod
    n_answered: Ints = field(repr=False)


@dataclass(frozen=True, slots=True)
class GradedResponseFit:
    """A graded response model fitted by marginal maximum likelihood.

    The order of the parameters, in ``parameters``, ``parameter_names`` and ``covariance``,
    is item by item: the discrimination of an item, then its thresholds.

    Args:
        items: The estimated item parameters, with the answer value of each category.
        discrimination_se: Standard error of each discrimination. NaN for an item in
            ``discrimination_at_bound``.
        thresholds_se: Standard errors of the thresholds of each item. NaN the same way.
        covariance: Covariance matrix of all item parameters: the inverse of the negative
            second derivatives of the marginal log-likelihood. NaN in the rows and columns
            of an item in ``discrimination_at_bound``.
        parameter_names: Name of each parameter, such as ``"a[0]"`` and ``"b[0,1]"``.
        people: The level of each person in the data, by EAP.
        counts: Answers per category of each item.
        log_likelihood: The marginal log-likelihood at the estimate: the sum over people of
            the log of the probability of their answers.
        n_people: People fitted.
        n_missing: Answers that are missing. They are skipped.
        n_quadrature: Points of the grid of levels.
        n_iterations: EM steps taken.
        n_newton_steps: Newton steps taken after the EM steps.
        max_gradient: Largest size of a derivative of the log-likelihood at the estimate,
            over the parameters that are not held at a bound. Near 0 for a maximum.
        discrimination_at_bound: Items whose discrimination is held at
            ``MAX_DISCRIMINATION`` or its negative.
        thresholds_out_of_range: Items with a threshold beyond ``MAX_THRESHOLD`` in size.
        empty_categories: ``(item, answer value)`` for each value inside the range of an
            item that nobody chose.
        cautions: The warnings given, as text.
        assumption: The model assumption in words.
    """

    items: GradedItems
    discrimination_se: Floats = field(repr=False)
    thresholds_se: tuple[Floats, ...] = field(repr=False)
    covariance: Floats = field(repr=False)
    parameter_names: tuple[str, ...] = field(repr=False)
    people: PersonLevels = field(repr=False)
    counts: tuple[Ints, ...] = field(repr=False)
    log_likelihood: float
    n_people: int
    n_missing: int
    n_quadrature: int
    n_iterations: int
    n_newton_steps: int
    max_gradient: float
    discrimination_at_bound: tuple[int, ...]
    thresholds_out_of_range: tuple[int, ...]
    empty_categories: tuple[tuple[int, float], ...]
    cautions: tuple[str, ...]
    assumption: str

    @property
    def n_parameters(self) -> int:
        """Return the number of item parameters: one per category of each item."""
        return sum(self.items.n_categories)

    @property
    def parameters(self) -> Floats:
        """Return all item parameters in the order of ``covariance``."""
        parts = [
            np.concatenate([self.items.discrimination[i : i + 1], self.items.thresholds[i]])
            for i in range(self.items.n_items)
        ]
        return np.concatenate(parts)

    @property
    def aic(self) -> float:
        """Return ``-2 log_likelihood + 2 n_parameters``."""
        return -2.0 * self.log_likelihood + 2.0 * self.n_parameters

    @property
    def bic(self) -> float:
        """Return ``-2 log_likelihood + n_parameters ln(n_people)``."""
        return -2.0 * self.log_likelihood + self.n_parameters * math.log(self.n_people)

    def _estimate(self, value: float, se: float, level: float) -> Estimate:
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        half = NormalDist().inv_cdf(0.5 + level / 2.0) * se
        return Estimate(
            value, Interval(value - half, value + half, level), self.n_people, self.assumption
        )

    def discrimination_estimate(self, item: int, *, level: float = 0.95) -> Estimate:
        """Return the discrimination of ``item`` with its normal interval.

        ``estimate -/+ z * se``. The ends are NaN for an item in ``discrimination_at_bound``.

        Raises:
            ValueError: If ``item`` is not an item or ``level`` is not in (0, 1).
        """
        if not 0 <= item < self.items.n_items:
            raise ValueError(f"item must be in 0..{self.items.n_items - 1}, got {item}")
        return self._estimate(
            float(self.items.discrimination[item]), float(self.discrimination_se[item]), level
        )

    def threshold_estimate(self, item: int, threshold: int, *, level: float = 0.95) -> Estimate:
        """Return one threshold of ``item`` with its normal interval.

        ``threshold`` counts from 0: threshold ``k`` is between the categories ``k`` and
        ``k + 1``.

        Raises:
            ValueError: If ``item`` or ``threshold`` does not exist or ``level`` is not in
                (0, 1).
        """
        if not 0 <= item < self.items.n_items:
            raise ValueError(f"item must be in 0..{self.items.n_items - 1}, got {item}")
        cuts = self.items.thresholds[item]
        if not 0 <= threshold < cuts.size:
            raise ValueError(f"threshold must be in 0..{cuts.size - 1}, got {threshold}")
        return self._estimate(
            float(cuts[threshold]), float(self.thresholds_se[item][threshold]), level
        )


@dataclass(frozen=True, slots=True)
class _Grid:
    """Levels of the grid and the log of the weight of each."""

    nodes: Floats
    log_weights: Floats


@dataclass(frozen=True, slots=True)
class _Answers:
    """The answers of the people, as one 0/1 array per item."""

    indicators: tuple[Floats, ...]  # per item, shape (people, categories); a zero row is missing
    n_answered: Ints
    slices: tuple[slice, ...]  # place of the (slope, intercepts) of each item in the vector

    @property
    def n_people(self) -> int:
        return int(self.n_answered.size)

    @property
    def n_parameters(self) -> int:
        return self.slices[-1].stop


@dataclass(frozen=True, slots=True)
class _Search:
    """The end of the search, in slopes and intercepts."""

    x: Floats
    hessian: Floats  # over the free parameters
    free: Bools
    held: frozenset[int]  # items with the slope held at the bound
    n_iterations: int
    n_newton_steps: int
    max_gradient: float


def _grid(n_quadrature: int) -> _Grid:
    """Return ``n_quadrature`` equally spaced levels with normal weights that sum to 1."""
    nodes = np.linspace(-_GRID_END, _GRID_END, n_quadrature)
    log_density = -0.5 * nodes**2
    return _Grid(nodes, log_density - math.log(float(np.sum(np.exp(log_density)))))


def _slices(sizes: tuple[int, ...]) -> tuple[slice, ...]:
    """Return the place of each item in the parameter vector."""
    ends = np.cumsum(sizes).tolist()
    return tuple(slice(end - size, end) for end, size in zip(ends, sizes, strict=True))


def _read(answers: npt.ArrayLike) -> Floats:
    """Return the answers as a (people, items) array of whole numbers and NaN, or raise."""
    values = np.asarray(answers, dtype=np.float64)
    if values.ndim != _MATRIX:
        raise ValueError(f"answers must have shape (people, items), got {values.ndim} dimensions")
    if bool(np.any(np.isinf(values))):
        raise ValueError("answers must not hold infinite values")
    seen = values[~np.isnan(values)]
    if bool(np.any(seen != np.round(seen))):
        raise ValueError("answers must be whole numbers; NaN marks a missing answer")
    return values


def _indicators(values: Floats, categories: tuple[Floats, ...]) -> _Answers:
    """Return the 0/1 arrays of the answers, or raise for a value that is not a category."""
    indicators: list[Floats] = []
    for item, levels in enumerate(categories):
        column = values[:, item]
        missing = np.isnan(column)
        position = np.searchsorted(levels, np.where(missing, levels[0], column))
        position = np.minimum(position, levels.size - 1)
        unknown = ~missing & (levels[position] != column)
        if bool(unknown.any()):
            raise ValueError(
                f"item {item} has the answers {np.unique(column[unknown]).tolist()}, which are "
                f"not among its categories {levels.tolist()}"
            )
        one_hot = np.zeros((column.size, levels.size))
        rows = np.flatnonzero(~missing)
        one_hot[rows, position[rows]] = 1.0
        indicators.append(one_hot)
    n_answered = np.sum(~np.isnan(values), axis=1).astype(np.int64)
    return _Answers(tuple(indicators), n_answered, _slices(tuple(int(c.size) for c in categories)))


def _categories(values: Floats, max_categories: int) -> tuple[Floats, ...]:
    """Return the answer values seen for each item, or raise for an item that cannot be fitted."""
    categories = tuple(np.unique(column[~np.isnan(column)]) for column in values.T)
    constant = [i for i, levels in enumerate(categories) if levels.size < _MIN_CATEGORIES]
    if constant:
        raise UnfittableInput(
            f"items {constant} have fewer than 2 answer values among the people: they hold no "
            "information on the level; drop them"
        )
    many = [i for i, levels in enumerate(categories) if levels.size > max_categories]
    if many:
        raise UnfittableInput(
            f"items {many} have more than {max_categories} answer values: the model is for "
            "ordered categories; group the values or raise max_categories"
        )
    return categories


def _posterior(x: Floats, answers: _Answers, grid: _Grid) -> tuple[float, Floats]:
    """Return the marginal log-likelihood and the weight of each grid level for each person."""
    logs = np.tile(grid.log_weights, (answers.n_people, 1))
    for indicator, place in zip(answers.indicators, answers.slices, strict=True):
        part = x[place]
        curve = _curve(float(part[0]), part[1:], grid.nodes)
        logs += indicator @ np.log(np.maximum(curve.probability, _TINY)).T
    top = logs.max(axis=1, keepdims=True)
    likelihood = np.exp(logs - top)
    total = likelihood.sum(axis=1, keepdims=True)
    return float(np.sum(top) + np.sum(np.log(total))), likelihood / total


def _gradient(x: Floats, weights: Floats, answers: _Answers, grid: _Grid) -> Floats:
    """Return the derivative of the marginal log-likelihood by (slope, intercepts) of all items.

    The derivative of a marginal log-likelihood is the mean, over the weights of each
    person, of the derivative of the log-likelihood with the level known.
    """
    gradient = np.empty(x.size)
    for indicator, place in zip(answers.indicators, answers.slices, strict=True):
        part = x[place]
        curve = _curve(float(part[0]), part[1:], grid.nodes)
        expected = weights.T @ indicator
        ratio = expected / np.maximum(curve.probability, _TINY)
        gradient[place] = np.einsum("qk,qkj->j", ratio, _derivatives(curve, grid.nodes))
    return gradient


def _in_order(intercepts: Floats) -> bool:
    return bool(np.all(np.diff(intercepts) < 0.0))


def _maximise_item(expected: Floats, part: Floats, nodes: Floats, *, hold_slope: bool) -> Floats:
    """Return the (slope, intercepts) that raise ``sum expected * log(probability)`` of one item.

    Fisher scoring steps, each halved until the sum does not go down and the intercepts
    stay in order. ``expected`` has shape (grid levels, categories). The sum is concave in
    (slope, intercepts), so it has one maximum.
    """
    first = 1 if hold_slope else 0
    people = expected.sum(axis=1)

    def value(candidate: Floats) -> float:
        curve = _curve(float(candidate[0]), candidate[1:], nodes)
        return float(np.sum(expected * np.log(np.maximum(curve.probability, _TINY))))

    current = value(part)
    for _ in range(_M_STEPS):
        curve = _curve(float(part[0]), part[1:], nodes)
        probability = np.maximum(curve.probability, _TINY)
        derivative = _derivatives(curve, nodes)[:, :, first:]
        gradient: Floats = np.einsum("qk,qkj->j", expected / probability, derivative)
        information: Floats = np.einsum(
            "q,qkj,qkl->jl", people, derivative / probability[:, :, None], derivative
        )
        information += 1e-12 * float(np.trace(information)) * np.eye(gradient.size)
        step: Floats = np.linalg.solve(information, gradient)
        scale = 1.0
        for _ in range(_HALVINGS):
            candidate = part.copy()
            candidate[first:] += scale * step
            if _in_order(candidate[1:]) and (new := value(candidate)) >= current:
                part, current = candidate, new
                break
            scale /= 2.0
        else:
            break
        if float(np.max(np.abs(scale * step))) < _M_TOLERANCE:
            break
    return part


def _hold(part: Floats) -> bool:
    """Put a slope beyond the bound on the bound; return True when it was beyond."""
    if abs(float(part[0])) < MAX_DISCRIMINATION:
        return False
    part[0] = math.copysign(MAX_DISCRIMINATION, float(part[0]))
    return True


def _em(
    x: Floats, held: frozenset[int], answers: _Answers, grid: _Grid, max_iterations: int
) -> tuple[Floats, frozenset[int], int]:
    """Run EM steps until the largest change of a parameter is under ``_EM_TOLERANCE``."""
    held_now = set(held)
    iterations = 0
    for iterations in range(1, max_iterations + 1):  # noqa: B007 (the count is returned)
        _, weights = _posterior(x, answers, grid)
        new = x.copy()
        for item, (indicator, place) in enumerate(
            zip(answers.indicators, answers.slices, strict=True)
        ):
            expected = weights.T @ indicator
            part = _maximise_item(
                expected, x[place].copy(), grid.nodes, hold_slope=item in held_now
            )
            if item not in held_now and _hold(part):
                held_now.add(item)
                part = _maximise_item(expected, part, grid.nodes, hold_slope=True)
            new[place] = part
        change = float(np.max(np.abs(new - x)))
        x = new
        if change < _EM_TOLERANCE:
            break
    return x, frozenset(held_now), iterations


def _free(answers: _Answers, held: frozenset[int]) -> Bools:
    """Return which parameters the search moves: all but the slopes held at the bound."""
    free = np.ones(answers.n_parameters, dtype=np.bool_)
    for item in held:
        free[answers.slices[item].start] = False
    return free


def _hessian(x: Floats, weights: Floats, answers: _Answers, grid: _Grid) -> tuple[Floats, Floats]:
    """Return the second derivatives of the marginal log-likelihood, and the score of each person.

    With ``s`` the derivative of the log-likelihood of one person with the level known, the
    second derivatives of the marginal log-likelihood of that person are the mean of the
    second derivatives with the level known, plus the covariance of ``s``, both over the
    weights of the person (Louis 1982). On the grid this is exact for the likelihood that
    the grid computes. The score of a person is the mean of ``s``; the scores sum to the
    gradient. Shapes (parameters, parameters) and (people, parameters).
    """
    nodes = grid.nodes
    scores = np.empty((answers.n_people, x.size))
    hessian = np.zeros((x.size, x.size))
    log_derivatives: list[Floats] = []
    for indicator, place in zip(answers.indicators, answers.slices, strict=True):
        part = x[place]
        curve = _curve(float(part[0]), part[1:], nodes)
        probability = np.maximum(curve.probability, _TINY)
        log_derivative = _derivatives(curve, nodes) / probability[:, :, None]
        log_derivatives.append(log_derivative)
        block = np.zeros((answers.n_people, part.size))
        for k in range(part.size):
            block += indicator[:, k : k + 1] * (weights @ log_derivative[:, k, :])
        scores[:, place] = block
        # Second derivatives of the category probabilities, over the probabilities. The
        # products of first derivatives cancel against the same item's part of the covariance.
        ratio = (weights.T @ indicator) / probability
        at_least = curve.at_least[:, 1:-1]
        bend = curve.weight * (1.0 - 2.0 * at_least) * (ratio[:, 1:] - ratio[:, :-1])
        own = np.diag(np.concatenate([[float(np.sum(nodes**2 @ bend))], bend.sum(axis=0)]))
        own[0, 1:] = own[1:, 0] = nodes @ bend
        hessian[place, place] = own
    for first, (indicator, place) in enumerate(
        zip(answers.indicators, answers.slices, strict=True)
    ):
        size = place.stop - place.start
        for second in range(first + 1, len(answers.slices)):
            other, other_place = answers.indicators[second], answers.slices[second]
            both = np.zeros((nodes.size * size, other.shape[1]))
            for begin in range(0, answers.n_people, _CHUNK):
                rows = slice(begin, begin + _CHUNK)
                joint = weights[rows, :, None] * indicator[rows, None, :]
                both += joint.reshape(joint.shape[0], -1).T @ other[rows]
            block = np.einsum(
                "qkl,qkj,qlm->jm",
                both.reshape(nodes.size, size, other.shape[1]),
                log_derivatives[first],
                log_derivatives[second],
            )
            hessian[place, other_place] = block
            hessian[other_place, place] = block.T
    return hessian - scores.T @ scores, scores


def _feasible(x: Floats, answers: _Answers) -> bool:
    return all(_in_order(x[place][1:]) for place in answers.slices)


def _newton(
    x: Floats, held: frozenset[int], answers: _Answers, grid: _Grid
) -> tuple[Floats, Floats, frozenset[int], int, float]:
    """Return a point where the gradient over the free parameters is 0, and its Hessian.

    Newton steps on the marginal log-likelihood. A step is halved until the likelihood does
    not go down and the intercepts stay in order. A slope that passes the bound is put on
    it and held.

    Raises:
        GradedResponseFitError: If the search does not end at a point with negative
            definite second derivatives.
    """
    held_now = set(held)
    for steps in range(_NEWTON_STEPS):
        free = _free(answers, frozenset(held_now))
        value, weights = _posterior(x, answers, grid)
        gradient = _gradient(x, weights, answers, grid)[free]
        hessian = _hessian(x, weights, answers, grid)[0][np.ix_(free, free)]
        top = float(np.linalg.eigvalsh(hessian)[-1])
        # A matrix that is not negative definite is shifted until it is, so the step goes up.
        shift = max(0.0, top + 1e-6 * (1.0 + abs(top)))
        step = np.linalg.solve(shift * np.eye(gradient.size) - hessian, gradient)
        if float(np.max(np.abs(step))) < _STEP_TOLERANCE:
            if top < 0.0:
                return x, hessian, frozenset(held_now), steps, float(np.max(np.abs(gradient)))
            break
        scale = 1.0
        for _ in range(_HALVINGS):
            candidate = x.copy()
            candidate[free] += scale * step
            newly = [
                item
                for item, place in enumerate(answers.slices)
                if item not in held_now and _hold(candidate[place])
            ]
            if _feasible(candidate, answers) and (_posterior(candidate, answers, grid)[0] >= value):
                x = candidate
                held_now.update(newly)
                break
            scale /= 2.0
        else:
            break
    raise GradedResponseFitError(
        "the search did not end at a maximum of the marginal likelihood; the data may not fix "
        "the parameters (few people, an item that does not go with the others)"
    )


def _search(start: Floats, answers: _Answers, grid: _Grid, max_iterations: int) -> _Search:
    """Return the maximum of the marginal likelihood: EM steps, then Newton steps."""
    x, held = start, frozenset[int]()
    iterations = newton_steps = 0
    for _ in range(_ROUNDS):
        x, held, n_em = _em(x, held, answers, grid, max_iterations)
        x, hessian, held, n_newton, max_gradient = _newton(x, held, answers, grid)
        iterations += n_em
        newton_steps += n_newton
        # A slope held at the bound stays there only when the likelihood rises beyond it.
        gradient = _gradient(x, _posterior(x, answers, grid)[1], answers, grid)
        released = frozenset(
            item
            for item in held
            if float(gradient[answers.slices[item].start] * np.sign(x[answers.slices[item].start]))
            < -_KKT_SLACK
        )
        if not released:
            return _Search(
                x, hessian, _free(answers, held), held, iterations, newton_steps, max_gradient
            )
        held -= released
        for item in released:
            x[answers.slices[item].start] *= 0.9
    raise GradedResponseFitError("the search did not settle which discriminations are at the bound")


def _start(values: Floats, answers: _Answers) -> Floats:
    """Return the starting (slope, intercepts) of every item.

    The slope comes from the correlation of the item with the mean of the other items
    (standardized), read as a loading of a normal-ogive model. The intercepts come from the
    shares of people at or above each category.
    """
    mean = np.nanmean(values, axis=0)
    spread = np.nanstd(values, axis=0)
    standard = (values - mean) / spread
    seen = ~np.isnan(standard)
    filled = np.where(seen, standard, 0.0)
    x = np.empty(answers.n_parameters)
    for item, (indicator, place) in enumerate(zip(answers.indicators, answers.slices, strict=True)):
        others = seen.sum(axis=1) - seen[:, item]
        rows = seen[:, item] & (others > 0)
        rest = (filled.sum(axis=1) - filled[:, item])[rows] / np.maximum(others[rows], 1)
        own = standard[rows, item]
        loading = 0.0
        if rows.sum() > 1 and float(np.std(rest)) > 0.0 and float(np.std(own)) > 0.0:
            loading = float(np.corrcoef(own, rest)[0, 1])
        loading = float(np.clip(loading, -0.95, 0.95))
        size = float(np.clip(_OGIVE * abs(loading) / math.sqrt(1.0 - loading**2), *_START_SLOPES))
        slope = -size if loading < 0.0 else size
        counts = indicator.sum(axis=0)
        n = float(counts.sum())
        at_least = np.clip(np.cumsum(counts[::-1])[::-1][1:] / n, 0.5 / n, 1.0 - 0.5 / n)
        intercepts = np.log(at_least / (1.0 - at_least)) * math.sqrt(1.0 + (size / _OGIVE) ** 2)
        x[place] = np.concatenate([[slope], intercepts])
    return x


def _item_parameters(
    search: _Search, answers: _Answers
) -> tuple[Floats, tuple[Floats, ...], Floats]:
    """Return discriminations, thresholds and the covariance of both, from the search.

    ``threshold = -intercept / slope``, and the covariance follows by the delta method. The
    rows and columns of an item whose slope is held at the bound are NaN.
    """
    x, size = search.x, answers.n_parameters
    covariance_free = np.linalg.inv(-search.hessian)
    reported = np.ones(size, dtype=np.bool_)
    for item in search.held:
        reported[answers.slices[item]] = False
    inner = np.full((size, size), np.nan)
    free_index = np.flatnonzero(search.free)
    inner[np.ix_(free_index, free_index)] = covariance_free
    jacobian = np.zeros((size, size))
    thresholds: list[Floats] = []
    for place in answers.slices:
        slope = float(x[place.start])
        cuts = -x[place][1:] / slope
        thresholds.append(cuts)
        rows = np.arange(place.start + 1, place.stop, dtype=np.intp)
        jacobian[place.start, place.start] = 1.0
        jacobian[rows, place.start] = -cuts / slope
        jacobian[rows, rows] = -1.0 / slope
    keep = np.flatnonzero(reported)
    covariance = np.full((size, size), np.nan)
    block = jacobian[np.ix_(keep, keep)]
    covariance[np.ix_(keep, keep)] = block @ inner[np.ix_(keep, keep)] @ block.T
    slopes = np.array([float(x[place.start]) for place in answers.slices])
    return slopes, tuple(thresholds), covariance


def _eap(weights: Floats, grid: _Grid) -> tuple[Floats, Floats]:
    """Return the mean and the standard deviation of the level of each person over the grid."""
    mean = weights @ grid.nodes
    variance = weights @ grid.nodes**2 - mean**2
    return mean, np.sqrt(np.maximum(variance, 0.0))


def _vector(items: GradedItems) -> Floats:
    """Return the item parameters as (slope, intercepts) of every item, in one vector."""
    parts = [
        np.concatenate([[slope], -slope * cuts])
        for slope, cuts in zip(items.discrimination.tolist(), items.thresholds, strict=True)
    ]
    return np.concatenate(parts)


def _level_derivative(
    items: GradedItems, answers: _Answers, levels: Floats
) -> tuple[Floats, Floats]:
    """Return, per person, the derivative of the log-likelihood by the level and the information.

    Both are sums over the items the person answered.
    """
    derivative = np.zeros(levels.size)
    information = np.zeros(levels.size)
    for item, indicator in enumerate(answers.indicators):
        slope = float(items.discrimination[item])
        curve = _curve(slope, -slope * items.thresholds[item], levels)
        by_category = _level_slope(slope, curve)
        derivative += np.sum(indicator * by_category, axis=1)
        answered = indicator.sum(axis=1)
        information += answered * np.sum(curve.probability * by_category**2, axis=1)
    return derivative, information


def _modes(items: GradedItems, answers: _Answers, *, prior: bool) -> tuple[Floats, Floats]:
    """Return the level that maximises the likelihood (or the posterior) of each person.

    The derivative by the level goes down as the level goes up, so its zero is found by
    bisection. Without the prior, a person whose answers are all at the end that a high
    level favours has no finite maximum and gets ``inf``; the other end gets ``-inf``.
    """
    n = answers.n_people
    lower, upper = np.full(n, -_FAR), np.full(n, _FAR)
    finite = np.ones(n, dtype=np.bool_)
    level = np.zeros(n)
    if not prior:
        high = np.ones(n, dtype=np.bool_)
        low = np.ones(n, dtype=np.bool_)
        for item, indicator in enumerate(answers.indicators):
            rising = float(items.discrimination[item]) > 0.0
            top, bottom = (-1, 0) if rising else (0, -1)
            answered = indicator.sum(axis=1) > 0.0
            high &= ~answered | (indicator[:, top] > 0.0)
            low &= ~answered | (indicator[:, bottom] > 0.0)
        finite = ~(high | low)
        nobody = answers.n_answered == 0
        level[high], level[low], level[nobody] = np.inf, -np.inf, np.nan
    rows = np.flatnonzero(finite)
    some = _Answers(
        tuple(indicator[rows] for indicator in answers.indicators),
        answers.n_answered[rows],
        answers.slices,
    )
    low_end, high_end = lower[rows], upper[rows]
    for _ in range(_BISECTIONS):
        middle = (low_end + high_end) / 2.0
        derivative, _ = _level_derivative(items, some, middle)
        if prior:
            derivative -= middle
        rising = derivative > 0.0
        low_end = np.where(rising, middle, low_end)
        high_end = np.where(rising, high_end, middle)
    level[rows] = (low_end + high_end) / 2.0
    # A zero at the end of the range searched was not found: the level is beyond it.
    beyond = rows[np.abs(level[rows]) > _FAR - 1e-6]
    level[beyond] = np.sign(level[beyond]) * np.inf
    rows = np.setdiff1d(rows, beyond)
    some = _Answers(
        tuple(indicator[rows] for indicator in answers.indicators),
        answers.n_answered[rows],
        answers.slices,
    )
    se = np.full(n, np.inf)
    _, information = _level_derivative(items, some, level[rows])
    if prior:
        information += 1.0
    se[rows] = 1.0 / np.sqrt(np.maximum(information, _TINY))
    return level, se


def score_graded_response(
    items: GradedItems,
    answers: npt.ArrayLike,
    *,
    method: PersonMethod = "eap",
    n_quadrature: int = 121,
) -> PersonLevels:
    """Return the level of each person from their answers, with the item parameters known.

    The people have a standard normal level for ``"eap"`` and ``"map"``. ``"ml"`` uses no
    distribution of the people. A missing answer (NaN) is skipped.

    Args:
        items: The item parameters, for example ``GradedResponseFit.items``.
        answers: Shape (people, items). Each answer is one of the ``categories`` of its item,
            or NaN.
        method: ``"eap"`` (default) is the posterior mean, with the posterior standard
            deviation as error. ``"map"`` is the posterior mode and ``"ml"`` the maximum
            likelihood level, each with the error from the Fisher information at the level.
        n_quadrature: Points of the grid of levels for ``"eap"``, equally spaced on -6 to 6.

    Raises:
        ValueError: If the array is not (people, items of ``items``), an answer is not a
            category of its item, or a setting is not valid.
    """
    if method not in get_args(PersonMethod):
        raise ValueError(f"method must be one of {get_args(PersonMethod)}, got {method!r}")
    _check_quadrature(n_quadrature)
    values = _read(answers)
    if values.shape[1] != items.n_items:
        raise ValueError(f"answers has {values.shape[1]} columns for {items.n_items} items")
    data = _indicators(values, items.categories)
    if method == "eap":
        grid = _grid(n_quadrature)
        level, se = _eap(_posterior(_vector(items), data, grid)[1], grid)
    else:
        level, se = _modes(items, data, prior=method == "map")
    return PersonLevels(level, se, method, data.n_answered)


def _check_quadrature(n_quadrature: int) -> None:
    if n_quadrature < _MIN_NODES:
        raise ValueError(f"n_quadrature must be at least {_MIN_NODES}, got {n_quadrature}")


def _empty_categories(categories: tuple[Floats, ...]) -> tuple[tuple[int, float], ...]:
    """Return ``(item, value)`` for each whole number inside the range of an item that is not seen."""
    empty: list[tuple[int, float]] = []
    for item, levels in enumerate(categories):
        inside = np.arange(float(levels[0]), float(levels[-1]) + 1.0, dtype=np.float64)
        empty.extend((item, float(value)) for value in np.setdiff1d(inside, levels).tolist())
    return tuple(empty)


def fit_graded_response(
    answers: npt.ArrayLike,
    *,
    max_categories: int = 10,
    n_quadrature: int = 121,
    max_iterations: int = 500,
) -> GradedResponseFit:
    """Fit Samejima's graded response model to ordered answers by marginal maximum likelihood.

    The level of a person is standard normal (mean 0, standard deviation 1): this fixes the
    scale. The sign is set so that the sum of the discriminations is not negative. See the
    module notes.

    Args:
        answers: Shape (people, items). Whole numbers; the categories of an item are the
            values seen, in ascending order. NaN is a missing answer and is skipped.
        max_categories: An item with more answer values than this is refused.
        n_quadrature: Points of the grid of levels, equally spaced on -6 to 6.
        max_iterations: Most EM steps of one run of EM.

    Raises:
        UnfittableInput: If there are fewer than ``MIN_ITEMS`` items, an item has fewer than
            2 or more than ``max_categories`` answer values, a person has no answer, or
            there are fewer people than parameters.
        GradedResponseFitError: If the search does not end at a maximum.
        ValueError: If the array is not 2-D, an answer is infinite or not a whole number, or
            a setting is not valid.
    """
    if max_categories < _MIN_CATEGORIES:
        raise ValueError(f"max_categories must be at least 2, got {max_categories}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be at least 1, got {max_iterations}")
    _check_quadrature(n_quadrature)
    values = _read(answers)
    if values.shape[1] < MIN_ITEMS:
        raise UnfittableInput(f"need at least {MIN_ITEMS} items, got {values.shape[1]}")
    silent = int(np.sum(np.all(np.isnan(values), axis=1)))
    if silent:
        raise UnfittableInput(f"{silent} people have no answer; drop them")
    categories = _categories(values, max_categories)
    data = _indicators(values, categories)
    if data.n_people < data.n_parameters:
        raise UnfittableInput(
            f"{data.n_people} people for {data.n_parameters} parameters: need at least as many "
            "people as parameters, and many more for useful estimates"
        )

    grid = _grid(n_quadrature)
    start = _start(values, data)
    if float(sum(start[place.start] for place in data.slices)) < 0.0:
        for place in data.slices:
            start[place.start] *= -1.0
    search = _search(start, data, grid, max_iterations)
    slopes, thresholds, covariance = _item_parameters(search, data)
    if float(np.sum(slopes)) < 0.0:
        # The same model with the scale turned around: every level changes sign.
        slopes, thresholds = -slopes, tuple(-cuts for cuts in thresholds)
    log_likelihood, weights = _posterior(
        _vector(GradedItems(slopes, thresholds, categories)), data, grid
    )
    level, se = _eap(weights, grid)

    errors = np.sqrt(np.diag(covariance))
    out_of_range = tuple(
        item for item, cuts in enumerate(thresholds) if float(np.max(np.abs(cuts))) > MAX_THRESHOLD
    )
    empty = _empty_categories(categories)
    n_missing = int(np.sum(np.isnan(values)))
    held = tuple(sorted(search.held))
    cautions = _cautions(data.n_people, slopes, held, out_of_range, empty)
    for category, text in cautions:
        warnings.warn(text, category, stacklevel=2)
    names = tuple(
        name
        for item, place in enumerate(data.slices)
        for name in (f"a[{item}]", *(f"b[{item},{k}]" for k in range(place.stop - place.start - 1)))
    )
    return GradedResponseFit(
        items=GradedItems(slopes, thresholds, categories),
        discrimination_se=np.array([errors[place.start] for place in data.slices]),
        thresholds_se=tuple(errors[place][1:] for place in data.slices),
        covariance=covariance,
        parameter_names=names,
        people=PersonLevels(level, se, "eap", data.n_answered),
        counts=tuple(indicator.sum(axis=0).astype(np.int64) for indicator in data.indicators),
        log_likelihood=log_likelihood,
        n_people=data.n_people,
        n_missing=n_missing,
        n_quadrature=n_quadrature,
        n_iterations=search.n_iterations,
        n_newton_steps=search.n_newton_steps,
        max_gradient=search.max_gradient,
        discrimination_at_bound=held,
        thresholds_out_of_range=out_of_range,
        empty_categories=empty,
        cautions=tuple(text for _, text in cautions),
        assumption=_assumption(n_missing),
    )


def _assumption(n_missing: int) -> str:
    text = (
        "graded response model with logistic curves and one level per person; levels are "
        "standard normal; answers are independent given the level; people are independent; "
        "marginal maximum likelihood; normal interval from the second derivatives of the "
        "log-likelihood, many people"
    )
    if n_missing:
        text += f"; {n_missing} missing answers are skipped, taken as missing at random"
    return text


def _cautions(
    n_people: int,
    slopes: Floats,
    held: tuple[int, ...],
    out_of_range: tuple[int, ...],
    empty: tuple[tuple[int, float], ...],
) -> list[tuple[type[UserWarning], str]]:
    """Return each warning to give, with its class."""
    cautions: list[tuple[type[UserWarning], str]] = []
    if empty:
        cautions.append(
            (
                EmptyCategoryWarning,
                (
                    f"nobody chose these (item, answer value) pairs: {list(empty)}. Each item "
                    "is fitted with the values seen, so its thresholds are between "
                    "neighbouring seen values"
                ),
            )
        )
    if held:
        cautions.append(
            (
                ItemBoundaryWarning,
                (
                    f"the discrimination of items {list(held)} is held at the bound "
                    f"{MAX_DISCRIMINATION:g} and the likelihood still rises there: the answers "
                    "to the item split the people with almost no error. No standard error is "
                    "given for these items, and the errors of the others take them as known"
                ),
            )
        )
    if out_of_range:
        cautions.append(
            (
                ItemBoundaryWarning,
                (
                    f"items {list(out_of_range)} have a threshold beyond {MAX_THRESHOLD:g} in "
                    "size: a category with very few answers or a discrimination near 0. The "
                    "data hold almost no information on it"
                ),
            )
        )
    against = [item for item, slope in enumerate(slopes.tolist()) if slope < 0.0]
    if against:
        cautions.append(
            (
                ItemDirectionWarning,
                (
                    f"items {against} have a negative discrimination: higher answers go with a "
                    "lower level, and their thresholds are in descending order. Reverse the "
                    "answers of a negatively keyed item before the fit"
                ),
            )
        )
    if n_people < SMALL_SAMPLE:
        cautions.append(
            (
                SmallSampleWarning,
                (
                    f"{n_people} people is under {SMALL_SAMPLE}: the estimates are poor and the "
                    "intervals hold the true value less often than their level"
                ),
            )
        )
    return cautions
