"""Person fit under the graded response model: lz, lz* and the count of Guttman errors.

A person-fit statistic says whether the answers of one person look like answers the model
would give at that person's level. A low value means misfit: the person chose categories
that the model finds unlikely, for example by answering at random, by copying the high
answers of hard items, or by reading a reversed item the wrong way.

- ``person_fit_lz(items, answers, levels)``: lz, the standardised log-likelihood of the
  answers (Drasgow, Levine and Williams 1985).
- ``person_fit_lz_star(items, answers, levels)``: lz*, the same with the correction of
  Snijders (2001) for a level that was estimated from the same answers.
- ``person_fit_bootstrap(items, answers, levels)``: the p-value of lz or lz* from answers
  simulated from the model at the level of the person.
- ``guttman_errors(answers)``: the number of Guttman errors and its normed form, which use
  no item response model.
- ``simulate_answers(items, levels)``: answers drawn from the model.

``items`` is a ``GradedItems`` of ``statsx.irt``. The item parameters are taken as known.

lz. For person ``p`` at level ``theta``, with ``P_ik`` the probability of category ``k`` of
item ``i`` and ``x_i`` the answer, over the items the person answered::

    l0   = sum_i ln P_i,x_i
    E    = sum_i sum_k P_ik ln P_ik
    V    = sum_i [ sum_k P_ik (ln P_ik)^2 - (sum_k P_ik ln P_ik)^2 ]
    lz   = (l0 - E) / sqrt(V)

``E`` and ``V`` are the mean and the variance of ``l0`` when the answers come from the model
at ``theta`` and the items are independent given the level. With two categories this is the
lz of dichotomous items: ``V = sum_i P_i Q_i (ln(P_i / Q_i))^2``. The p-value is
``Phi(lz)``: the lower tail of the standard normal distribution. It is right for a long
test and the true level. With a level estimated from the same answers the variance of lz
is below 1, and the test flags fewer people than its level says.

lz*. Snijders (2001) corrects lz for an estimated level that solves
``r0(theta) + sum_i (x_i - P_i) r_i(theta) = 0``. Written for categories, with
``s_ik = d ln P_ik / d theta``, the maximum likelihood level solves ``sum_i s_i,x_i = 0``
and the posterior mode with a standard normal prior solves ``-theta + sum_i s_i,x_i = 0``.
With::

    A    = sum_i sum_k P_ik s_ik ln P_ik
    I    = sum_i sum_k P_ik s_ik^2                 (the Fisher information)
    c    = A / I
    r0   = 0 for "ml",  -theta for "map"
    lz*  = (l0 - E + c r0) / sqrt(V - A^2 / I)

``V - A^2 / I`` is the variance of ``sum_i (ln P_i,x_i - c s_i,x_i)``: the weights
``ln P_ik - c s_ik`` are those of Snijders. With two categories every line equals the
dichotomous formula of Snijders as the R package PerFit computes it (``lzstar``). For
``"ml"`` the numerator is that of lz and only the variance shrinks, so lz* has the sign
of lz and is at least as large in size. The correction is for ``"ml"`` and ``"map"``
levels. It is not derived for the posterior mean, so ``"eap"`` levels are refused: use
``person_fit_bootstrap``.

The bootstrap. For each person, ``n_replicates`` answer rows are drawn from the model at
the level of the person, on the items that person answered. When the level was estimated,
the level of each replicate is estimated again by the same method, and the statistic is
computed at it. The p-value is ``(1 + number of replicates at or below the statistic) /
(1 + n_replicates)``. A replicate with no statistic (answers all at one end under
``"ml"``) counts as above. Use it for short tests, levels far from the thresholds, and
``"eap"`` levels.

Guttman errors. Item ``i`` with categories ``0 .. K_i - 1`` has the steps ``k = 1 .. K_i - 1``;
a person passes step ``k`` when the answer is ``k`` or higher. The popularity of a step is
the share of people who pass it. A Guttman error is a pair of steps where the person fails
the more popular one and passes the less popular one (Molenaar 1991). ``errors`` counts
these pairs. ``normed`` divides by the largest count that a person with the same sum of
steps passed can have (Emons 2008). No null distribution is known: compare with values of
answers simulated from a model, as the methods page shows. A high value means misfit.

Missing answers. NaN marks a missing answer. Every statistic uses the items the person
answered and no other. ``has_missing`` marks those people. This is right when answers are
missing at random.

What gets no statistic (NaN), with the flag that says why:

- ``no_level``: the level is NaN or infinite. A maximum likelihood level is infinite when
  the answers are all at one end; the log-likelihood is then 0 with variance 0.
- ``degenerate``: the null variance is 0, for example lz* of a person with one answer.
- ``guttman_errors``: ``normed`` is NaN when no pair can be an error (answers all in the
  lowest or all in the highest category, or no answer).

``all_extreme`` marks people whose answers are all at one end. With a finite level (true,
``"eap"``, ``"map"``) they get a statistic like
anyone else.

What is refused, with ``ValueError``: answers that are not a (people, items) array of the
categories of the items; levels that do not match the people; lz* with ``"eap"`` levels;
lz* with levels that do not solve the equation of their method on these answers.

``EstimatedLevelWarning``: ``person_fit_lz`` got estimated levels, so its p-values are too
large.

References:
    Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with
    polychotomous item response models and standardized indices. *British Journal of
    Mathematical and Statistical Psychology* 38(1):67-86.
    https://doi.org/10.1111/j.2044-8317.1985.tb00817.x. The text was not read (paywall).
    The formulas are those of ``lzpoly`` in the R package PerFit, which cites this paper;
    the variance there is the double sum ``sum_j sum_h P_j P_h ln P_j ln(P_j / P_h)``,
    equal to the form above.

    Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with
    estimated person parameter. *Psychometrika* 66(3):331-342.
    https://doi.org/10.1007/BF02294437. The formulas are those of ``lzstar`` in PerFit
    (``ML``, ``BM`` and ``WL`` levels), which cites this paper.

    Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics
    beyond dichotomous items. *Psychometrika* 81(4):992-1013.
    https://doi.org/10.1007/s11336-015-9465-x. Only the abstract was read: it extends the
    correction of Snijders to polytomous and mixed-format tests. The form for categories
    used here was derived again and is checked by simulation in the tests.

    Molenaar, I. W. (1991). A weighted Loevinger H-coefficient extending Mokken scaling to
    multicategory items. *Kwantitatieve Methoden* 12(37):97-117. Not read: Emons (2008)
    and PerFit cite it for Guttman errors of item steps.

    Emons, W. H. M. (2008). Nonparametric person-fit analysis of polytomous item scores.
    *Applied Psychological Measurement* 32(3):224-247.
    https://doi.org/10.1177/0146621607302479. Only the abstract was read.

    Tendeiro, J. N., Meijer, R. R., & Niessen, A. S. M. (2016). PerFit: an R package for
    person-fit analysis in IRT. *Journal of Statistical Software* 74(5).
    https://doi.org/10.18637/jss.v074.i05. The source of ``lzpoly``, ``lzstar``, ``Gpoly``
    and ``Gnormed.poly`` was read.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.irt import GradedItems, PersonLevels, score_graded_response

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

LevelMethod = Literal["known", "eap", "map", "ml"]
EstimatedMethod = Literal["eap", "map", "ml"]
CorrectedMethod = Literal["map", "ml"]
Statistic = Literal["lz", "lz_star"]
PValueMethod = Literal["normal", "bootstrap"]

_MATRIX = 2
# Floor of a category probability inside a logarithm.
_TINY = 1e-300
# A null variance under this share of the uncorrected variance is taken as 0.
_NO_VARIANCE = 1e-10
# Largest distance, in levels, between a given level and the root of its estimating equation.
_ROOT_TOLERANCE = 1e-6
# Rows scored at once by the bootstrap, to bound the memory.
_BLOCK_ROWS = 20_000


class EstimatedLevelWarning(UserWarning):
    """lz was computed at estimated levels: its variance is below 1 and its p-values too large."""


@dataclass(frozen=True, slots=True)
class PersonFit:
    """The fit of each person to the graded response model, by lz or lz*.

    ``statistic = (log_likelihood - null_mean) / sqrt(null_variance)``. A low value means
    misfit. Every array has one entry per person.

    Args:
        statistic: lz or lz*. NaN where ``no_level`` or ``degenerate``.
        log_likelihood: Sum of the logs of the probabilities of the answers at the level.
        null_mean: Mean of ``log_likelihood`` under the model at the level. For lz* it
            holds the shift of Snijders (``- c r0``).
        null_variance: Variance of ``log_likelihood`` under the model at the level. For
            lz* it is the corrected variance ``V - A^2 / I``.
        p_value: Probability, under the model, of a statistic this low or lower. From the
            standard normal distribution, or from the bootstrap. NaN where the statistic is.
        level: The level used for each person.
        n_answered: Items each person answered. Only these enter the statistic.
        has_missing: The person has a missing answer.
        all_extreme: The answers of the person are all at the end that a high level
            favours, or all at the other end.
        no_level: The level is NaN or infinite, so there is no statistic.
        degenerate: The null variance is 0, so there is no statistic.
        kind: ``"lz"`` or ``"lz_star"``.
        level_method: ``"known"`` for levels given as numbers; else the method that
            estimated them.
        p_value_method: ``"normal"`` or ``"bootstrap"``.
        n_replicates: Replicates per person of the bootstrap; 0 for ``"normal"``.
        cautions: The warnings given, as text.
        assumption: What the p-value assumes, in words.
    """

    statistic: Floats = field(repr=False)
    log_likelihood: Floats = field(repr=False)
    null_mean: Floats = field(repr=False)
    null_variance: Floats = field(repr=False)
    p_value: Floats = field(repr=False)
    level: Floats = field(repr=False)
    n_answered: Ints = field(repr=False)
    has_missing: Bools = field(repr=False)
    all_extreme: Bools = field(repr=False)
    no_level: Bools = field(repr=False)
    degenerate: Bools = field(repr=False)
    kind: Statistic
    level_method: LevelMethod
    p_value_method: PValueMethod
    n_replicates: int
    cautions: tuple[str, ...]
    assumption: str

    @property
    def n_people(self) -> int:
        """Return the number of people."""
        return int(self.statistic.size)

    def flagged(self, alpha: float = 0.05) -> Bools:
        """Return which people have a p-value below ``alpha`` (strictly: equal is not flagged).

        A person with no statistic is not flagged.

        Raises:
            ValueError: If ``alpha`` is not in (0, 1).
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        with np.errstate(invalid="ignore"):
            return np.asarray(self.p_value < alpha, dtype=np.bool_)


@dataclass(frozen=True, slots=True)
class ItemSteps:
    """The steps of each item and the share of people who pass each.

    Item ``i`` with the categories ``categories[i]`` has one step per category but the
    lowest. A person passes step ``k`` when the answer is category ``k`` or higher.

    Args:
        categories: One array per item: the answer value of each category, ascending.
        popularity: One array per item, one value per step: the share of people who pass
            it. In [0, 1] and not rising along the steps of an item.

    Raises:
        ValueError: If the lengths do not match or a share is out of range or rises.
    """

    categories: tuple[Floats, ...] = field(repr=False)
    popularity: tuple[Floats, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if len(self.categories) != len(self.popularity) or not self.categories:
            raise ValueError("categories and popularity need one entry per item")
        for item, (values, shares) in enumerate(zip(self.categories, self.popularity, strict=True)):
            if values.ndim != 1 or values.size < _MATRIX or shares.shape != (values.size - 1,):
                raise ValueError(
                    f"item {item} needs at least 2 categories and one share per step "
                    "(one fewer than categories)"
                )
            if bool(np.any(np.diff(values) <= 0.0)):
                raise ValueError(f"the categories of item {item} must be ascending")
            in_range = bool(np.all((shares >= 0.0) & (shares <= 1.0)))
            if not in_range or bool(np.any(np.diff(shares) > 0.0)):
                raise ValueError(
                    f"the shares of item {item} must be in [0, 1] and must not rise along its steps"
                )

    @property
    def n_items(self) -> int:
        """Return the number of items."""
        return len(self.categories)

    @classmethod
    def from_answers(cls, answers: npt.ArrayLike) -> ItemSteps:
        """Return the steps of the items of ``answers``, with the shares seen there.

        The categories of an item are the answer values seen, in ascending order. A
        missing answer (NaN) is left out of the shares of its item.

        Raises:
            ValueError: If the array is not (people, items) of whole numbers and NaN, or
                an item has fewer than 2 answer values.
        """
        values = _read(answers)
        categories: list[Floats] = []
        popularity: list[Floats] = []
        for item, column in enumerate(values.T):
            seen = column[~np.isnan(column)]
            levels = np.unique(seen)
            if levels.size < _MATRIX:
                raise ValueError(
                    f"item {item} has fewer than 2 answer values among the people: it has no step"
                )
            categories.append(levels)
            popularity.append(np.mean(seen[:, None] >= levels[None, 1:], axis=0))
        return cls(tuple(categories), tuple(popularity))


@dataclass(frozen=True, slots=True)
class GuttmanErrors:
    """The Guttman errors of each person. A high value means misfit.

    Args:
        errors: Pairs of steps where the person fails the more popular step and passes
            the less popular one, over the items the person answered.
        max_errors: The largest ``errors`` of a person with the same answered items and
            the same number of steps passed.
        normed: ``errors / max_errors``, in [0, 1]. NaN where ``max_errors`` is 0.
        n_steps_passed: Steps the person passes: the sum of the category numbers.
        n_answered: Items each person answered.
        has_missing: The person has a missing answer.
        all_extreme: The answers are all in the lowest or all in the highest category.
            No pair can be an error then.
        steps: The steps and their shares that were used.
    """

    errors: Ints = field(repr=False)
    max_errors: Ints = field(repr=False)
    normed: Floats = field(repr=False)
    n_steps_passed: Ints = field(repr=False)
    n_answered: Ints = field(repr=False)
    has_missing: Bools = field(repr=False)
    all_extreme: Bools = field(repr=False)
    steps: ItemSteps = field(repr=False)


@dataclass(frozen=True, slots=True)
class _Moments:
    """Sums over the answered items of each person, at the level of the person."""

    log_likelihood: Floats  # l0
    mean: Floats  # E
    variance: Floats  # V
    drift: Floats  # A: the covariance of ln P and its derivative by the level
    information: Floats  # I
    score: Floats  # derivative of l0 by the level


@dataclass(frozen=True, slots=True)
class _Standardised:
    """A statistic per person with its null mean and variance."""

    statistic: Floats
    null_mean: Floats
    null_variance: Floats
    degenerate: Bools


@dataclass(frozen=True, slots=True)
class _Plan:
    """Which statistic to compute and how the levels were found."""

    kind: Statistic
    method: LevelMethod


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


def _positions(values: Floats, categories: tuple[Floats, ...]) -> Ints:
    """Return the category number of each answer, with -1 for a missing answer, or raise."""
    if values.shape[1] != len(categories):
        raise ValueError(f"answers has {values.shape[1]} columns for {len(categories)} items")
    positions = np.full(values.shape, -1, dtype=np.int64)
    for item, levels in enumerate(categories):
        column = values[:, item]
        missing = np.isnan(column)
        place = np.searchsorted(levels, np.where(missing, levels[0], column))
        place = np.minimum(place, levels.size - 1)
        unknown = ~missing & (levels[place] != column)
        if bool(unknown.any()):
            raise ValueError(
                f"item {item} has the answers {np.unique(column[unknown]).tolist()}, which are "
                f"not among its categories {levels.tolist()}"
            )
        positions[:, item] = np.where(missing, -1, place)
    return positions


def _values(positions: Ints, categories: tuple[Floats, ...]) -> Floats:
    """Return the answer values of category numbers, with NaN for -1."""
    values = np.full(positions.shape, np.nan)
    for item, levels in enumerate(categories):
        column = positions[:, item]
        values[:, item] = np.where(column >= 0, levels[np.maximum(column, 0)], np.nan)
    return values


def _moments(items: GradedItems, positions: Ints, levels: Floats) -> _Moments:
    """Return the sums that lz and lz* need. ``levels`` must be finite."""
    n = levels.size
    rows = np.arange(n)
    total = {name: np.zeros(n) for name in ("l0", "mean", "variance", "drift", "info", "score")}
    for item in range(items.n_items):
        probability = items.category_probabilities(item, levels)
        inner = items.cumulative_probabilities(item, levels)
        at_least = np.concatenate([np.ones((n, 1)), inner, np.zeros((n, 1))], axis=1)
        # d ln P_k / d theta, with no division.
        slope = float(items.discrimination[item]) * (1.0 - at_least[:, :-1] - at_least[:, 1:])
        log = np.log(np.maximum(probability, _TINY))
        answered = positions[:, item] >= 0
        chosen = np.maximum(positions[:, item], 0)
        mean = np.sum(probability * log, axis=1)
        total["l0"] += np.where(answered, log[rows, chosen], 0.0)
        total["score"] += np.where(answered, slope[rows, chosen], 0.0)
        total["mean"] += answered * mean
        total["variance"] += answered * (np.sum(probability * log**2, axis=1) - mean**2)
        total["drift"] += answered * np.sum(probability * slope * log, axis=1)
        total["info"] += answered * np.sum(probability * slope**2, axis=1)
    return _Moments(
        total["l0"], total["mean"], total["variance"], total["drift"], total["info"], total["score"]
    )


def _standardise(
    moments: _Moments, levels: Floats, kind: Statistic, method: LevelMethod, usable: Bools
) -> _Standardised:
    """Return lz or lz* from the sums. Rows that are not ``usable`` get NaN."""
    mean, variance = moments.mean, moments.variance
    if kind == "lz_star":
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(moments.information > 0.0, moments.drift / moments.information, np.nan)
        start = -levels if method == "map" else np.zeros(levels.size)
        mean = moments.mean - ratio * start
        variance = moments.variance - ratio * moments.drift
    with np.errstate(invalid="ignore"):
        positive = variance > _NO_VARIANCE * np.maximum(moments.variance, _TINY)
    degenerate = usable & ~positive
    defined = usable & positive
    statistic = np.full(levels.size, np.nan)
    statistic[defined] = (moments.log_likelihood[defined] - mean[defined]) / np.sqrt(
        variance[defined]
    )
    blank = ~usable
    return _Standardised(
        statistic,
        np.where(blank, np.nan, mean),
        np.where(blank, np.nan, variance),
        degenerate,
    )


def _all_extreme(items: GradedItems, positions: Ints) -> Bools:
    """Return who answered every item at the end a high level favours, or all at the other."""
    n = positions.shape[0]
    high = np.ones(n, dtype=np.bool_)
    low = np.ones(n, dtype=np.bool_)
    for item, size in enumerate(items.n_categories):
        column = positions[:, item]
        rising = float(items.discrimination[item]) > 0.0
        top, bottom = (size - 1, 0) if rising else (0, size - 1)
        high &= (column < 0) | (column == top)
        low &= (column < 0) | (column == bottom)
    some = np.any(positions >= 0, axis=1)
    return some & (high | low)


def _lower_tail(statistic: Floats) -> Floats:
    """Return the standard normal probability below each statistic; NaN stays NaN.

    It uses ``erfc``: ``NormalDist.cdf`` is built on ``erf`` before Python 3.14 and rounds a far
    lower tail to 0.
    """
    return np.array(
        [
            np.nan if math.isnan(z) else 0.5 * math.erfc(-z / math.sqrt(2.0))
            for z in statistic.tolist()
        ]
    )


def _given_levels(
    levels: PersonLevels | npt.ArrayLike, n_answered: Ints
) -> tuple[Floats, LevelMethod]:
    """Return the level of each person and how it was found, or raise when it does not match."""
    if isinstance(levels, PersonLevels):
        if levels.level.shape != n_answered.shape or bool(np.any(levels.n_answered != n_answered)):
            raise ValueError(
                "levels do not match answers: they must come from score_graded_response (or "
                "fit_graded_response) on these answers"
            )
        return levels.level, levels.method
    given = np.asarray(levels, dtype=np.float64)
    if given.ndim == 0:
        given = np.full(n_answered.size, float(given))
    if given.shape != n_answered.shape:
        raise ValueError(
            f"levels must be one number or one per person ({n_answered.size}), got shape "
            f"{given.shape}"
        )
    return given, "known"


def _assumption(kind: Statistic, method: LevelMethod, p_value: PValueMethod) -> str:
    text = (
        "graded response model with the item parameters known; answers are independent given "
        "the level; the items a person answered are used, taken as missing at random; "
    )
    if p_value == "bootstrap":
        text += "p-value from answers simulated from the model at the level of the person"
        if method != "known":
            text += f", with the level estimated again ({method}) in each replicate"
        return text
    if kind == "lz_star":
        return text + (
            f"lower tail of the standard normal distribution with the correction of Snijders "
            f"for a level estimated by {method}; many items"
        )
    text += "lower tail of the standard normal distribution; many items"
    if method == "known":
        return text + "; the level is the true level"
    return text + f"; the level was estimated ({method}), so the p-value is too large"


def _build(
    items: GradedItems,
    positions: Ints,
    levels: Floats,
    kind: Statistic,
    method: LevelMethod,
) -> tuple[PersonFit, _Moments]:
    """Return the result with normal p-values, and the sums it was built from."""
    n_answered = np.sum(positions >= 0, axis=1).astype(np.int64)
    usable = np.isfinite(levels) & (n_answered > 0)
    moments = _moments(items, positions, np.where(usable, levels, 0.0))
    standard = _standardise(moments, levels, kind, method, usable)
    fit = PersonFit(
        statistic=standard.statistic,
        log_likelihood=np.where(usable, moments.log_likelihood, np.nan),
        null_mean=standard.null_mean,
        null_variance=standard.null_variance,
        p_value=_lower_tail(standard.statistic),
        level=levels,
        n_answered=n_answered,
        has_missing=n_answered < items.n_items,
        all_extreme=_all_extreme(items, positions),
        no_level=~usable,
        degenerate=standard.degenerate,
        kind=kind,
        level_method=method,
        p_value_method="normal",
        n_replicates=0,
        cautions=(),
        assumption=_assumption(kind, method, "normal"),
    )
    return fit, moments


def person_fit_lz(
    items: GradedItems, answers: npt.ArrayLike, levels: PersonLevels | npt.ArrayLike
) -> PersonFit:
    """Return lz of each person: the standardised log-likelihood of the answers at the level.

    A low value means misfit, and the p-value is the lower tail of the standard normal
    distribution. It is right for the true level and many items. With estimated levels
    the p-values are too large: use ``person_fit_lz_star`` or ``person_fit_bootstrap``.

    Args:
        items: The item parameters, taken as known.
        answers: Shape (people, items). Each answer is a category of its item, or NaN. A
            missing answer is skipped.
        levels: The level of each person. A ``PersonLevels`` from
            ``score_graded_response`` on these answers is an estimated level. One number
            or an array with one number per person is taken as the true level.

    Raises:
        ValueError: If the answers are not (people, items of ``items``) of categories, or
            the levels do not match the people.

    Warns:
        EstimatedLevelWarning: If ``levels`` is a ``PersonLevels``.
    """
    positions = _positions(_read(answers), items.categories)
    n_answered = np.sum(positions >= 0, axis=1).astype(np.int64)
    level, method = _given_levels(levels, n_answered)
    fit = _build(items, positions, level, "lz", method)[0]
    if method == "known":
        return fit
    caution = (
        f"lz at levels estimated from the same answers ({method}) has a variance below 1: "
        "the p-values are too large and fewer people are flagged than the level says. Use "
        "person_fit_lz_star (ml or map levels) or person_fit_bootstrap"
    )
    warnings.warn(caution, EstimatedLevelWarning, stacklevel=2)
    return replace(fit, cautions=(caution,))


def _corrected_method(
    levels: PersonLevels | npt.ArrayLike, method: CorrectedMethod | None
) -> CorrectedMethod:
    """Return the method of the levels for lz*, or raise when the correction does not cover it."""
    if isinstance(levels, PersonLevels):
        if method is not None and method != levels.method:
            raise ValueError(
                f"method is {method!r} and the levels were estimated by {levels.method!r}"
            )
        if levels.method == "eap":
            raise ValueError(
                "the correction of lz* is for maximum likelihood and posterior mode levels, "
                'not for the posterior mean: score with method="ml" or "map", or use '
                "person_fit_bootstrap"
            )
        return levels.method
    if method is None:
        raise ValueError(
            'levels given as numbers need method="ml" or "map": how they were estimated'
        )
    if method not in get_args(CorrectedMethod):
        raise ValueError(f"method must be one of {get_args(CorrectedMethod)}, got {method!r}")
    return method


def person_fit_lz_star(
    items: GradedItems,
    answers: npt.ArrayLike,
    levels: PersonLevels | npt.ArrayLike,
    *,
    method: CorrectedMethod | None = None,
) -> PersonFit:
    """Return lz* of each person: lz with the correction of Snijders for an estimated level.

    The correction is for the maximum likelihood level (``"ml"``) and for the posterior
    mode with a standard normal prior (``"map"``), as ``score_graded_response`` returns
    them. With ``"ml"`` a person whose answers are all at one end has an infinite level
    and gets NaN (``no_level``).

    Args:
        items: The item parameters, taken as known.
        answers: Shape (people, items). Each answer is a category of its item, or NaN.
        levels: A ``PersonLevels`` from ``score_graded_response(items, answers,
            method="ml")`` or ``"map"``, or an array of such levels.
        method: How the levels were estimated. Needed when ``levels`` is an array.

    Raises:
        ValueError: If the answers or the levels do not match, the levels are ``"eap"``
            levels, or a level does not solve the equation of its method on these answers.
    """
    positions = _positions(_read(answers), items.categories)
    n_answered = np.sum(positions >= 0, axis=1).astype(np.int64)
    how = _corrected_method(levels, method)
    level, _ = _given_levels(levels, n_answered)
    fit, moments = _build(items, positions, level, "lz_star", how)
    usable = ~fit.no_level
    equation = moments.score - (level if how == "map" else 0.0)
    curvature = moments.information + (1.0 if how == "map" else 0.0)
    off = usable & (np.abs(equation) > _ROOT_TOLERANCE * np.maximum(curvature, _TINY))
    if bool(off.any()):
        raise ValueError(
            f"{int(off.sum())} levels are not the {how!r} levels of these answers with these "
            f"items (first: person {int(np.flatnonzero(off)[0])}); lz* needs the level that "
            "score_graded_response gives"
        )
    return fit


def _draw(items: GradedItems, levels: Floats, rng: np.random.Generator) -> Ints:
    """Return the category number of an answer to each item, drawn at each level."""
    positions = np.empty((levels.size, items.n_items), dtype=np.int64)
    for item in range(items.n_items):
        at_least = items.cumulative_probabilities(item, levels)
        positions[:, item] = np.sum(rng.random(levels.size)[:, None] < at_least, axis=1)
    return positions


def simulate_answers(items: GradedItems, levels: npt.ArrayLike, *, seed: int = 0) -> Floats:
    """Return answers drawn from the graded response model, one row per level.

    Shape (levels, items). Each answer is a value of ``items.categories``.

    Args:
        items: The item parameters.
        levels: The level of each person: finite numbers.
        seed: Seed of the random numbers.

    Raises:
        ValueError: If ``levels`` is not a 1-D array of finite numbers.
    """
    given = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    if given.ndim != 1 or not bool(np.all(np.isfinite(given))):
        raise ValueError("levels must be a number or a 1-D array of finite numbers")
    return _values(_draw(items, given, np.random.default_rng(seed)), items.categories)


def _replicate_statistics(
    items: GradedItems,
    positions: Ints,
    levels: Floats,
    plan: _Plan,
    rng: np.random.Generator,
) -> Floats:
    """Return the statistic of one simulated answer row per row of ``positions``.

    Each row is drawn at its level on the items answered in ``positions``. With an
    estimated level, the level of the simulated row is estimated again.
    """
    drawn = np.where(positions >= 0, _draw(items, levels, rng), -1)
    again = levels
    if plan.method != "known":
        again = score_graded_response(
            items, _values(drawn, items.categories), method=plan.method
        ).level
    usable = np.isfinite(again)
    moments = _moments(items, drawn, np.where(usable, again, 0.0))
    return _standardise(moments, again, plan.kind, plan.method, usable).statistic


def person_fit_bootstrap(  # noqa: PLR0913 (settings, all keyword-only after the levels)
    items: GradedItems,
    answers: npt.ArrayLike,
    levels: PersonLevels | npt.ArrayLike,
    *,
    statistic: Statistic = "lz",
    n_replicates: int = 1000,
    seed: int = 0,
) -> PersonFit:
    """Return lz or lz* of each person with a p-value from answers simulated from the model.

    For each person, ``n_replicates`` answer rows are drawn at the level of the person, on
    the items that person answered. With a ``PersonLevels``, the level of each replicate
    is estimated again by the same method. The p-value is the share of replicates with a
    statistic at or below that of the person, counting the person:
    ``(1 + count) / (1 + n_replicates)``. A replicate with no statistic counts as above.

    The p-value needs no long test and works for ``"eap"`` levels. The cost is
    ``people * n_replicates`` rows scored.

    Args:
        items: The item parameters, taken as known.
        answers: Shape (people, items). Each answer is a category of its item, or NaN.
        levels: A ``PersonLevels`` from ``score_graded_response`` on these answers, or
            numbers taken as the true levels.
        statistic: ``"lz"`` (default) or ``"lz_star"``. ``"lz_star"`` needs ``"ml"`` or
            ``"map"`` levels.
        n_replicates: Simulated answer rows per person.
        seed: Seed of the random numbers.

    Raises:
        ValueError: If the answers or the levels do not match, ``statistic`` is
            ``"lz_star"`` with levels that are not ``"ml"`` or ``"map"``, or a setting is
            not valid.
    """
    if statistic not in get_args(Statistic):
        raise ValueError(f"statistic must be one of {get_args(Statistic)}, got {statistic!r}")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be at least 1, got {n_replicates}")
    positions = _positions(_read(answers), items.categories)
    n_answered = np.sum(positions >= 0, axis=1).astype(np.int64)
    level, method = _given_levels(levels, n_answered)
    if statistic == "lz_star" and method not in get_args(CorrectedMethod):
        raise ValueError(
            'statistic="lz_star" needs levels estimated by "ml" or "map" (a PersonLevels); '
            f"these are {method!r} levels"
        )
    fit, _ = _build(items, positions, level, statistic, method)
    rng = np.random.default_rng(seed)
    people = np.flatnonzero(np.isfinite(fit.statistic))
    p_value = np.full(fit.n_people, np.nan)
    per_block = max(1, _BLOCK_ROWS // n_replicates)
    for begin in range(0, people.size, per_block):
        block = people[begin : begin + per_block]
        rows = np.repeat(block, n_replicates)
        replicates = _replicate_statistics(
            items, positions[rows], level[rows], _Plan(statistic, method), rng
        ).reshape(block.size, n_replicates)
        with np.errstate(invalid="ignore"):
            below = np.sum(replicates <= fit.statistic[block, None], axis=1)
        p_value[block] = (1.0 + below) / (1.0 + n_replicates)
    return PersonFit(
        statistic=fit.statistic,
        log_likelihood=fit.log_likelihood,
        null_mean=fit.null_mean,
        null_variance=fit.null_variance,
        p_value=p_value,
        level=fit.level,
        n_answered=fit.n_answered,
        has_missing=fit.has_missing,
        all_extreme=fit.all_extreme,
        no_level=fit.no_level,
        degenerate=fit.degenerate,
        kind=statistic,
        level_method=method,
        p_value_method="bootstrap",
        n_replicates=n_replicates,
        cautions=(),
        assumption=_assumption(statistic, method, "bootstrap"),
    )


def _most_errors(sizes: list[int], ranks: Ints) -> Ints:
    """Return the largest number of Guttman errors for each number of steps passed.

    ``ranks`` holds the rank of each step by popularity (1 is the most popular), item by
    item, and ``sizes`` the number of steps of each item. A person passes the first steps
    of each item, so the sum of the ranks of the steps passed is maximised over how many
    steps to pass in each item. The errors of a person are that sum minus ``r (r + 1) / 2``
    for ``r`` steps passed.
    """
    best = np.zeros(1, dtype=np.int64)
    begin = 0
    for size in sizes:
        gain = np.concatenate([[0], np.cumsum(ranks[begin : begin + size])])
        begin += size
        longer = np.full(best.size + size, -1, dtype=np.int64)
        for passed in range(size + 1):
            part = longer[passed : passed + best.size]
            np.maximum(part, best + gain[passed], out=part)
        best = longer
    passed_total = np.arange(best.size, dtype=np.int64)
    return best - passed_total * (passed_total + 1) // 2


def guttman_errors(answers: npt.ArrayLike, steps: ItemSteps | None = None) -> GuttmanErrors:
    """Return the number of Guttman errors of each person, and its normed form.

    No item response model is used. The steps of all items are put in the order of their
    popularity; steps with equal popularity keep the order of the items. A Guttman error
    is a pair of steps where the person fails the more popular one and passes the less
    popular one. ``normed`` is the count over the largest count of a person with the same
    number of steps passed. A high value means misfit. There is no p-value: compare with
    the values of answers simulated from a model (``simulate_answers``), scored with the
    same ``steps``.

    A missing answer (NaN) takes the steps of its item out of the count and of the
    largest count of that person.

    Args:
        answers: Shape (people, items). Whole numbers, or NaN.
        steps: The steps of the items and their popularity. Default: from ``answers``
            (``ItemSteps.from_answers``). Give the steps of the real sample to score
            simulated answers against it.

    Raises:
        ValueError: If the array is not (people, items) of whole numbers and NaN, an item
            has fewer than 2 answer values, or an answer is not a category of ``steps``.
    """
    values = _read(answers)
    if steps is None:
        steps = ItemSteps.from_answers(values)
    positions = _positions(values, steps.categories)
    n_people = positions.shape[0]
    sizes = [int(shares.size) for shares in steps.popularity]
    item_of_step = np.repeat(np.arange(steps.n_items), sizes)
    step_number = np.concatenate([np.arange(1, size + 1) for size in sizes])
    order = np.argsort(-np.concatenate(steps.popularity), kind="stable")

    answered = positions >= 0
    seen = answered[:, item_of_step]
    passed = seen & (positions[:, item_of_step] >= step_number[None, :])
    failed = seen & ~passed
    failed_before = np.cumsum(failed[:, order], axis=1) - failed[:, order]
    errors = np.sum(passed[:, order] * failed_before, axis=1).astype(np.int64)
    n_passed = passed.sum(axis=1).astype(np.int64)

    max_errors = np.zeros(n_people, dtype=np.int64)
    patterns, which = np.unique(answered, axis=0, return_inverse=True)
    which = np.asarray(which).reshape(-1)
    for pattern_number, pattern in enumerate(patterns):
        people = np.flatnonzero(which == pattern_number)
        kept = pattern[item_of_step]
        if not bool(kept.any()):
            continue
        # Rank among the steps of the answered items, in the order used for the count.
        ranks = np.zeros(item_of_step.size, dtype=np.int64)
        kept_in_order = order[kept[order]]
        ranks[kept_in_order] = np.arange(1, kept_in_order.size + 1)
        most = _most_errors(
            [size for size, used in zip(sizes, pattern, strict=True) if used], ranks[kept]
        )
        max_errors[people] = most[n_passed[people]]

    normed = np.full(n_people, np.nan)
    possible = max_errors > 0
    normed[possible] = errors[possible] / max_errors[possible]
    n_answered = answered.sum(axis=1).astype(np.int64)
    n_steps = seen.sum(axis=1)
    return GuttmanErrors(
        errors=errors,
        max_errors=max_errors,
        normed=normed,
        n_steps_passed=n_passed,
        n_answered=n_answered,
        has_missing=n_answered < steps.n_items,
        all_extreme=(n_answered > 0) & ((n_passed == 0) | (n_passed == n_steps)),
        steps=steps,
    )
