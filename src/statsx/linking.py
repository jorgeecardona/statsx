"""Scale linking: the levels of two questionnaires on one scale, with the error of the link.

Two questionnaires (forms) that measure the same trait are each fitted with the graded response
model of ``statsx.irt``. Each fit has its own scale. A link is the line that takes a level on
the scale of the other form to the scale of the base form::

    theta_base = A * theta_other + B
    a_base     = a_other / A
    b_base     = A * b_other + B

``A`` is ``slope`` and ``B`` is ``intercept`` in the results.

- ``link_common_items(base, other, anchors)``: some items are in both forms (anchor items), and
  different people answered each form. ``A`` and ``B`` come from the two sets of parameters of
  the anchor items.
- ``link_common_people(base, other)``: the same people answered both forms, and the item
  parameters of each form are known. ``A`` and ``B`` come from the two levels of each person.

Both return ``A`` and ``B`` with standard errors and their covariance.
``link.transform_items(items)`` and ``link.transform_levels(levels)`` apply the link.

What the scale of a fit is. ``fit_graded_response`` sets the levels of the people it is fitted
on to mean 0 and standard deviation 1. So when each form is fitted on its own group, ``B`` is
the mean of the group of the other form on the scale of the base form, and ``A`` is its
standard deviation. Two forms fitted on groups with the same distribution of levels have
``A = 1`` and ``B = 0``, and a link adds only error.

Common items, four methods. ``a_x``, ``b_x`` are the anchor parameters in the base form and
``a_y``, ``b_y`` in the other form. Means and standard deviations of ``b`` are over all
thresholds of all anchor items, pooled, as in the R package plink:

- ``"mean-sigma"``: ``A = sd(b_x) / sd(b_y)``, ``B = mean(b_x) - A mean(b_y)``.
- ``"mean-mean"``: ``A = mean(a_y) / mean(a_x)``, ``B = mean(b_x) - A mean(b_y)``.
- ``"haebara"``: ``A`` and ``B`` minimise the squared difference between the category
  probabilities of each anchor item, summed over items and categories and over a grid of
  levels.
- ``"stocking-lord"``: ``A`` and ``B`` minimise the squared difference between the expected
  sum of the anchor items (categories scored ``0 .. K - 1``), summed over a grid of levels.

The criterion of the last two, with ``symmetric=True`` (the default)::

    Q(A, B) = sum_q w_q |f_x(t_q) - f_y((t_q - B) / A)|^2 + sum_q w_q |f_y(t_q) - f_x(A t_q + B)|^2

``f_x(t)`` is the vector of category probabilities of all anchor items (Haebara) or their
expected sum (Stocking-Lord) with the base parameters at level ``t``. The curve of the other
form with transformed parameters at ``t`` equals its own curve at ``(t - B) / A``. The first
sum compares the forms on the base scale, the second on the other scale. With
``symmetric=False`` only the first sum is used. The grid is ``n_quadrature`` (61) equally
spaced levels from -6 to 6 with weights proportional to the standard normal density: the
distribution of each group on its own scale. With ``symmetric=True`` the link of base to
other is the inverse of the link of other to base. The search starts at the mean-sigma
values, takes Gauss-Newton steps and then Newton steps, and ends only where the step is below
``1e-10`` and the second derivatives are positive definite; otherwise it raises
``ScaleLinkError``.

The error of the link, common items. The two fits are on different people, so their errors
are independent. ``A`` and ``B`` are functions of the anchor parameters, so by the delta
method::

    Cov(A, B) = J_x Cov_x J_x' + J_y Cov_y J_y'

``Cov_x`` is the covariance of the anchor parameters from ``GradedResponseFit.covariance`` and
``J_x`` holds the derivatives of ``A`` and ``B`` by them. For the two moment methods ``J`` is in
closed form. For Haebara and Stocking-Lord ``A`` and ``B`` solve ``dQ/d(A, B) = 0``, so
``J = -H^-1 G`` with ``H`` the second derivatives of ``Q`` by ``(A, B)`` and ``G`` the
derivatives of ``dQ/d(A, B)`` by the item parameters (implicit function theorem). ``dQ/d(A, B)``
is in closed form; ``H`` and ``G`` are central differences of it. ``error="bootstrap"`` draws
the anchor parameters of each form ``n_replicates`` times from a normal distribution with the
estimates as mean and ``Cov`` as covariance, computes ``A`` and ``B`` of each draw, and returns
their covariance. A draw whose thresholds are out of order or whose discrimination changes
sign is not a model: it is left out and counted in ``n_discarded``. When the two errors of
``A`` or of ``B`` have a ratio above 1.25 or below 0.8 the function warns: the item parameters are
then too uncertain for the straight-line approximation of the delta method, so use the
bootstrap. Items given as ``GradedItems`` have no covariance: the errors are then NaN.

Anchor drift. After the link, each anchor parameter of the other form is put on the base
scale and subtracted from the base value. ``drift.discrimination_z`` and ``drift.threshold_z``
are the differences over their standard errors (delta method, with the error of ``A`` and
``B``). An anchor with a value beyond ``DRIFT_Z`` (3) in size gives an ``AnchorWarning``. The
anchor is still in the link: remove it and link again. ``drift.curve_distance`` is the size
of the difference between the category curves of the item, without errors.

Common people. ``A = sd_x / sd_y`` and ``B = mean_x - A mean_y`` over the people, with ``sd``
the standard deviation of the true levels. The variance of the estimated levels is the
variance of the true levels plus the error variance, so with ``correct=True`` (the default)
the mean of the squared standard errors is subtracted from the variance of the levels of each
form. This needs maximum likelihood levels (``method="ml"``). Without it ``A`` is multiplied by
``sqrt(reliability_y / reliability_x)``. The error is the standard deviation over
``n_replicates`` resamples of the people. It takes the item parameters as known.

What is refused, with ``UnfittableInput``: fewer than ``MIN_ANCHORS`` (2) anchor items; an
anchor pair with different numbers of categories or with discriminations of opposite sign; an
anchor parameter with no standard error; ``"mean-mean"`` with a negative discrimination;
``"mean-sigma"`` when all thresholds are equal; fewer than ``MIN_PEOPLE`` (3) people with
finite levels; levels with a correlation that is not positive; an error variance at or above
the variance of the levels.

What gives a warning (the text is also in ``cautions``): ``AnchorWarning`` for fewer than
``FEW_ANCHORS`` (5) anchor items and for drift; ``ScaleLinkWarning`` for no covariance,
discarded draws, a bootstrap error that differs from the delta method, people left out,
fewer than ``FEW_PEOPLE`` (100) people and ``correct=False``.

Recovery of known constants is in ``docs/methods/scale-linking.md``.

References:
    Weeks, J. P. (2010). plink: an R package for linking mixed-format tests using IRT-based
    methods. *Journal of Statistical Software* 35(12). https://doi.org/10.18637/jss.v035.i12.
    The source (``plink.R``, ``weight.R``) was read: the four methods for graded items, the
    pooled thresholds, the direction of the ratios, category probabilities in the Haebara
    criterion, scores ``0 .. K - 1`` in the Stocking-Lord criterion, ``symmetric``.

    Battauz, M. (2015). equateIRT: an R package for IRT test equating. *Journal of
    Statistical Software* 68(7). https://doi.org/10.18637/jss.v068.i07. The vignette was
    read: the delta method for the errors of ``A`` and ``B`` with a block-diagonal covariance
    of the item parameters. The package covers yes/no items only.

    Marco (1977), Loyd and Hoover (1980), Haebara (1980), Stocking and Lord (1983), Baker
    (1992), Ogasawara (2000, 2001) and Battauz (2013) were read. They cover yes/no items,
    except Baker (Stocking-Lord for graded items). The pooled thresholds of graded items, the
    category probabilities of graded items in the Haebara criterion and ``symmetric=True`` for
    Stocking-Lord are not in them: the first two follow plink, and only Haebara (1980) has the
    two-direction criterion. Not read: Cohen and Kim (1998), Kolen and Brennan (2014). The
    methods page lists all of them.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx.errors import StatsxError, UnfittableInput
from statsx.irt import GradedItems, GradedResponseFit, PersonLevels
from statsx.result import Estimate, Interval

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.intp]

LinkMethod = Literal["haebara", "stocking-lord", "mean-sigma", "mean-mean"]
ErrorMethod = Literal["delta", "bootstrap"]

MIN_ANCHORS = 2
"""Fewer anchor items than this are refused: one item cannot show that it drifted."""

FEW_ANCHORS = 5
"""Fewer anchor items than this give an ``AnchorWarning``. A convention, not a proven limit."""

DRIFT_Z = 3.0
"""An anchor parameter that differs by more than this many standard errors gives a warning."""

MIN_PEOPLE = 3
"""Fewer common people than this are refused."""

FEW_PEOPLE = 100
"""Fewer common people than this give a ``ScaleLinkWarning``. A convention, not a proven limit."""

_GRID_END = 6.0
_MIN_NODES = 21
_CHARACTERISTIC = ("haebara", "stocking-lord")
_GAUSS_NEWTON_STEPS = 200
_GAUSS_NEWTON_TOLERANCE = 1e-6
_NEWTON_STEPS = 20
_STEP_TOLERANCE = 1e-10
_LOOSE_TOLERANCE = 1e-4
_HALVINGS = 40
# Relative step of the central differences of the gradient of the criterion.
_DIFFERENCE = 1e-5
# Ratio of the bootstrap error to the delta-method error beyond which the function warns.
_DISAGREE = 1.25
# Share of bootstrap draws left out above which the function warns.
_DISCARDED = 0.05
_MIN_DRAWS = 20
_CHUNK = 256
_PAIR = 2


class AnchorWarning(UserWarning):
    """There are few anchor items, or an anchor item differs between the forms after the link."""


class ScaleLinkWarning(UserWarning):
    """The error of the link is missing or doubtful, or people were left out."""


class ScaleLinkError(StatsxError, RuntimeError):
    """The search for the linking constants did not end at a minimum of the criterion."""


@dataclass(frozen=True, slots=True)
class LinkedLevels:
    """Levels of people on the base scale, with the two parts of their error.

    The error of the link is shared by all people: it does not shrink in a mean over people.

    Args:
        level: ``A * level + B``, one per person.
        se: Standard error of the level: ``sqrt(se_measurement^2 + se_link^2)``. NaN when one
            part is not known.
        se_measurement: ``A`` times the standard error of the level on its own scale. NaN when
            no standard error was given.
        se_link: The part from the error of ``A`` and ``B``:
            ``sqrt(level^2 Var(A) + 2 level Cov(A, B) + Var(B))`` with the level on its own
            scale. NaN for a level that is not finite and for a link with no error.
    """

    level: Floats = field(repr=False)
    se: Floats = field(repr=False)
    se_measurement: Floats = field(repr=False)
    se_link: Floats = field(repr=False)


@dataclass(frozen=True, slots=True)
class ScaleLink:
    """The line ``theta_base = slope * theta_other + intercept`` with its error.

    Args:
        slope: ``A``. Positive.
        intercept: ``B``.
        slope_se: Standard error of ``A``. NaN when it is not known.
        intercept_se: Standard error of ``B``.
        covariance: Covariance of ``(A, B)``, shape (2, 2).
        method: How ``A`` and ``B`` were computed.
        error: ``"delta"`` or ``"bootstrap"``: how the covariance was computed.
        n_replicates: Bootstrap draws asked for. 0 for the delta method.
        n_discarded: Bootstrap draws left out.
        n: Anchor items, or people, the link rests on.
        cautions: The warnings given, as text.
        assumption: The assumption in words.
    """

    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    covariance: Floats = field(repr=False)
    method: str
    error: ErrorMethod
    n_replicates: int
    n_discarded: int
    n: int
    cautions: tuple[str, ...]
    assumption: str

    def _estimate(self, value: float, se: float, level: float) -> Estimate:
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        half = NormalDist().inv_cdf(0.5 + level / 2.0) * se
        return Estimate(value, Interval(value - half, value + half, level), self.n, self.assumption)

    def slope_estimate(self, *, level: float = 0.95) -> Estimate:
        """Return ``A`` with its normal interval ``A -/+ z * se``.

        Raises:
            ValueError: If ``level`` is not in (0, 1).
        """
        return self._estimate(self.slope, self.slope_se, level)

    def intercept_estimate(self, *, level: float = 0.95) -> Estimate:
        """Return ``B`` with its normal interval ``B -/+ z * se``.

        Raises:
            ValueError: If ``level`` is not in (0, 1).
        """
        return self._estimate(self.intercept, self.intercept_se, level)

    def transform_items(self, items: GradedItems) -> GradedItems:
        """Return item parameters of the other form on the base scale.

        ``a / A`` and ``A * b + B``. The categories are kept. No error is returned for the
        transformed parameters.
        """
        return GradedItems(
            items.discrimination / self.slope,
            tuple(self.slope * cuts + self.intercept for cuts in items.thresholds),
            items.categories,
        )

    def transform_levels(
        self, levels: PersonLevels | npt.ArrayLike, se: npt.ArrayLike | None = None
    ) -> LinkedLevels:
        """Return levels of the other form on the base scale, with their errors.

        The error of a level and the error of the link are taken as independent, and the
        errors are first order (delta method).

        Args:
            levels: A ``PersonLevels`` on the scale of the other form, or an array of levels.
            se: Standard error of each level, when ``levels`` is an array. Without it the
                measurement part and the total are NaN.

        Raises:
            ValueError: If ``se`` is given with a ``PersonLevels``, or the shapes differ.
        """
        if isinstance(levels, PersonLevels):
            if se is not None:
                raise ValueError("se is taken from the PersonLevels; do not pass it too")
            given, errors = levels.level, levels.se
        else:
            given = np.atleast_1d(np.asarray(levels, dtype=np.float64))
            errors = (
                np.full(given.shape, np.nan)
                if se is None
                else np.atleast_1d(np.asarray(se, dtype=np.float64))
            )
        if given.ndim != 1 or errors.shape != given.shape:
            raise ValueError("levels and se must be 1-D arrays of the same length")
        finite = np.isfinite(given)
        safe = np.where(finite, given, 0.0)
        variance = (
            safe**2 * self.covariance[0, 0]
            + 2.0 * safe * self.covariance[0, 1]
            + self.covariance[1, 1]
        )
        se_link = np.where(finite, np.sqrt(np.maximum(variance, 0.0)), np.nan)
        se_measurement = self.slope * errors
        total = np.where(finite, np.sqrt(se_measurement**2 + se_link**2), se_measurement)
        return LinkedLevels(self.slope * given + self.intercept, total, se_measurement, se_link)


@dataclass(frozen=True, slots=True)
class AnchorDrift:
    """Differences between the two forms on the anchor items, after the link.

    One entry per anchor pair, in the order of ``CommonItemLink.anchors``. A difference is the
    base value minus the value of the other form on the base scale.

    Args:
        discrimination_difference: ``a_x - a_y / A``.
        discrimination_z: The difference over its standard error. NaN with no covariance.
        threshold_difference: ``b_x - (A b_y + B)``, one array per anchor.
        threshold_z: The differences over their standard errors.
        curve_distance: Per anchor, the square root of the weighted mean over the grid of
            levels of the squared differences between the category probabilities, summed
            over categories. 0 for equal curves.
        flagged: Positions of the anchors with a ``z`` beyond ``DRIFT_Z`` in size.
    """

    discrimination_difference: Floats = field(repr=False)
    discrimination_z: Floats = field(repr=False)
    threshold_difference: tuple[Floats, ...] = field(repr=False)
    threshold_z: tuple[Floats, ...] = field(repr=False)
    curve_distance: Floats = field(repr=False)
    flagged: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CommonItemLink(ScaleLink):
    """A link from anchor items that are in both forms.

    Args:
        anchors: ``(item of the base form, item of the other form)`` for each anchor.
        symmetric: Whether the criterion has both sums. False for the moment methods.
        n_quadrature: Points of the grid of levels.
        criterion: The value of ``Q`` at ``(A, B)``. NaN for the moment methods.
        n_iterations: Steps of the search. 0 for the moment methods.
        max_gradient: Largest size of a derivative of ``Q`` at ``(A, B)``. Near 0 for a
            minimum. 0 for the moment methods.
        drift: The differences between the forms on the anchor items after the link.
    """

    anchors: tuple[tuple[int, int], ...]
    symmetric: bool
    n_quadrature: int
    criterion: float
    n_iterations: int
    max_gradient: float
    drift: AnchorDrift = field(repr=False)


@dataclass(frozen=True, slots=True)
class CommonPersonLink(ScaleLink):
    """A link from people who answered both forms.

    Args:
        n_dropped: People left out: a level or an error that is not finite on either form.
        corrected: Whether the error variance was subtracted from the variances.
        slope_uncorrected: ``sd`` of the base levels over ``sd`` of the other levels, as
            estimated, with no correction.
        base_reliability: Variance of the true levels over the variance of the estimated
            levels, base form. NaN when not corrected.
        other_reliability: The same for the other form.
        correlation: Correlation of the two estimated levels over the people.
        disattenuated_correlation: ``correlation / sqrt(base_reliability * other_reliability)``.
            Near 1 when both forms measure the same trait. NaN when not corrected.
    """

    n_dropped: int
    corrected: bool
    slope_uncorrected: float
    base_reliability: float
    other_reliability: float
    correlation: float
    disattenuated_correlation: float


@dataclass(frozen=True, slots=True)
class _Layout:
    """Where the parameters of the anchor items are in a vector and in a padded array.

    The vector is item by item: the discrimination, then the thresholds.
    """

    sizes: tuple[int, ...]  # thresholds of each anchor
    slope_at: Ints
    cut_at: Ints
    rows: Ints
    columns: Ints
    used: Floats  # (anchors, most thresholds): 1 where the anchor has the threshold

    @property
    def n_parameters(self) -> int:
        return len(self.sizes) + sum(self.sizes)

    def unpack(self, vector: Floats) -> tuple[Floats, Floats]:
        """Return the discriminations and the thresholds, padded with 0."""
        cuts = np.zeros(self.used.shape)
        cuts[self.rows, self.columns] = vector[self.cut_at]
        return vector[self.slope_at], cuts

    def is_model(self, vector: Floats, signs: Floats) -> bool:
        """Return whether each discrimination has its sign and the thresholds are in order."""
        slopes, cuts = self.unpack(vector)
        if bool(np.any(slopes * signs <= 0.0)):
            return False
        steps = np.diff(cuts, axis=1) * signs[:, None]
        return not bool(np.any((steps <= 0.0) & (self.used[:, 1:] > 0.0)))


@dataclass(frozen=True, slots=True)
class _Plan:
    """The criterion of a characteristic curve method."""

    layout: _Layout
    method: str
    symmetric: bool
    nodes: Floats
    weights: Floats  # sum to 1

    @property
    def characteristic(self) -> bool:
        return self.method in _CHARACTERISTIC


@dataclass(frozen=True, slots=True)
class _Value:
    """The criterion at one ``(A, B)``."""

    value: float
    gradient: Floats  # (2,)
    gauss_newton: Floats  # (2, 2): the second derivatives without the curvature of the curves


@dataclass(frozen=True, slots=True)
class _Optimum:
    constants: Floats  # (A, B)
    criterion: float
    n_iterations: int
    max_gradient: float


@dataclass(frozen=True, slots=True)
class _Form:
    """The anchor parameters of one form."""

    vector: Floats
    covariance: Floats | None


def _layout(sizes: tuple[int, ...]) -> _Layout:
    slope_at: list[int] = []
    cut_at: list[int] = []
    rows: list[int] = []
    columns: list[int] = []
    place = 0
    used = np.zeros((len(sizes), max(sizes)))
    for item, size in enumerate(sizes):
        slope_at.append(place)
        cut_at.extend(range(place + 1, place + 1 + size))
        rows.extend([item] * size)
        columns.extend(range(size))
        used[item, :size] = 1.0
        place += size + 1
    return _Layout(
        sizes,
        np.array(slope_at, dtype=np.intp),
        np.array(cut_at, dtype=np.intp),
        np.array(rows, dtype=np.intp),
        np.array(columns, dtype=np.intp),
        used,
    )


def _grid(n_quadrature: int) -> tuple[Floats, Floats]:
    """Return equally spaced levels on -6 to 6 and weights proportional to the normal density."""
    nodes = np.linspace(-_GRID_END, _GRID_END, n_quadrature)
    weights = np.exp(-0.5 * nodes**2)
    return nodes, weights / float(np.sum(weights))


def _curves(vector: Floats, levels: Floats, layout: _Layout) -> tuple[Floats, Floats]:
    """Return ``P(answer >= k)`` and its derivative by the level.

    Shape (levels, anchors, most thresholds). 0 where an anchor has no such threshold.
    """
    slopes, cuts = layout.unpack(vector)
    z = slopes[None, :, None] * (levels[:, None, None] - cuts[None, :, :])
    upper = layout.used[None, :, :] / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))
    return upper, slopes[None, :, None] * upper * (layout.used[None, :, :] - upper)


def _category(difference: Floats) -> Floats:
    """Return differences of category probabilities from differences of ``P(answer >= k)``.

    The last axis is the threshold; the result has one more entry there.
    """
    out = np.empty((*difference.shape[:-1], difference.shape[-1] + 1))
    out[..., 0] = -difference[..., 0]
    out[..., 1:-1] = difference[..., :-1] - difference[..., 1:]
    out[..., -1] = difference[..., -1]
    return out


def _compare(difference: Floats, plan: _Plan) -> Floats:
    """Return what the criterion squares, with the root of the weight of each level.

    ``difference`` has shape (parts, levels, anchors, thresholds); the result has shape
    (parts, entries). Haebara: the difference of each category probability of each anchor.
    Stocking-Lord: the difference of the expected sum, which is the sum of the differences
    of ``P(answer >= k)``.
    """
    root = np.sqrt(plan.weights)
    if plan.method == "stocking-lord":
        return np.sum(difference, axis=(2, 3)) * root[None, :]
    spread = _category(difference) * root[None, :, None, None]
    return spread.reshape(difference.shape[0], -1)


def _at_nodes(base: Floats, other: Floats, plan: _Plan) -> tuple[Floats, Floats]:
    """Return ``P(answer >= k)`` of both forms at the grid: the part that ``(A, B)`` leaves alone."""
    return _curves(base, plan.nodes, plan.layout)[0], _curves(other, plan.nodes, plan.layout)[0]


def _evaluate(
    constants: Floats,
    base: Floats,
    other: Floats,
    plan: _Plan,
    fixed: tuple[Floats, Floats] | None = None,
) -> _Value:
    """Return the criterion, its derivatives by ``(A, B)`` and the Gauss-Newton matrix.

    ``fixed`` is ``_at_nodes(base, other, plan)``, to compute it once per search.
    """
    slope, intercept = float(constants[0]), float(constants[1])
    nodes = plan.nodes
    back = (nodes - intercept) / slope
    here, at_nodes = _at_nodes(base, other, plan) if fixed is None else fixed
    there, there_slope = _curves(other, back, plan.layout)
    # Rows: the difference, its derivative by A, its derivative by B.
    parts = [
        _compare(
            np.stack(
                [here - there, there_slope * (back / slope)[:, None, None], there_slope / slope]
            ),
            plan,
        )
    ]
    if plan.symmetric:
        forward, forward_slope = _curves(base, slope * nodes + intercept, plan.layout)
        parts.append(
            _compare(
                np.stack(
                    [at_nodes - forward, -forward_slope * nodes[:, None, None], -forward_slope]
                ),
                plan,
            )
        )
    rows = np.concatenate(parts, axis=1)
    residual, jacobian = rows[0], rows[1:]
    return _Value(
        float(residual @ residual), 2.0 * (jacobian @ residual), 2.0 * (jacobian @ jacobian.T)
    )


def _step(point: float) -> float:
    return _DIFFERENCE * (1.0 + abs(point))


def _hessian(constants: Floats, base: Floats, other: Floats, plan: _Plan) -> Floats:
    """Return the second derivatives of the criterion by ``(A, B)``, by central differences."""
    hessian = np.empty((2, 2))
    for column in range(2):
        shift = np.zeros(2)
        shift[column] = _step(float(constants[column]))
        up = _evaluate(constants + shift, base, other, plan).gradient
        down = _evaluate(constants - shift, base, other, plan).gradient
        hessian[:, column] = (up - down) / (2.0 * shift[column])
    return 0.5 * (hessian + hessian.T)


def _is_minimum(hessian: Floats) -> bool:
    return bool(np.all(np.isfinite(hessian))) and float(np.linalg.eigvalsh(hessian)[0]) > 0.0


def _gauss_newton(start: Floats, base: Floats, other: Floats, plan: _Plan) -> tuple[Floats, int]:
    """Return the constants after Gauss-Newton steps with halving, and the steps taken."""
    constants = start
    fixed = _at_nodes(base, other, plan)
    state = _evaluate(constants, base, other, plan, fixed)
    for iteration in range(1, _GAUSS_NEWTON_STEPS + 1):
        try:
            step = -np.linalg.solve(state.gauss_newton, state.gradient)
        except np.linalg.LinAlgError as error:
            raise ScaleLinkError("the criterion is flat in A or B: no minimum") from error
        scale = 1.0
        trial, new = constants, state
        for _ in range(_HALVINGS):
            trial = constants + scale * step
            if float(trial[0]) > 0.0:
                new = _evaluate(trial, base, other, plan, fixed)
                if new.value <= state.value:
                    break
            scale /= 2.0
        else:
            return constants, iteration
        moved = float(np.max(np.abs(trial - constants)))
        constants, state = trial, new
        if moved < _GAUSS_NEWTON_TOLERANCE:
            return constants, iteration
    return constants, _GAUSS_NEWTON_STEPS


def _minimise(
    start: Floats, base: Floats, other: Floats, plan: _Plan, *, polish: bool = True
) -> _Optimum:
    """Return the minimum of the criterion near ``start``.

    With ``polish`` the Gauss-Newton steps are followed by Newton steps to a step below
    ``1e-10``. Without it (the bootstrap draws) the Gauss-Newton point is returned when one
    more step would move it by less than ``1e-4``.

    Raises:
        ScaleLinkError: If the search does not end at a point with a step below the
            tolerance and positive definite second derivatives.
    """
    constants, n_iterations = _gauss_newton(start, base, other, plan)
    if not polish:
        state = _evaluate(constants, base, other, plan)
        left = np.linalg.solve(state.gauss_newton, state.gradient)
        if not float(np.max(np.abs(left))) < _LOOSE_TOLERANCE:
            raise ScaleLinkError("the search for A and B did not end at a minimum")
        return _Optimum(constants, state.value, n_iterations, float(np.max(np.abs(state.gradient))))
    for _ in range(_NEWTON_STEPS):
        n_iterations += 1
        hessian = _hessian(constants, base, other, plan)
        if not _is_minimum(hessian):
            break
        state = _evaluate(constants, base, other, plan)
        step = -np.linalg.solve(hessian, state.gradient)
        if float(constants[0] + step[0]) <= 0.0:
            break
        constants = constants + step
        if float(np.max(np.abs(step))) < _STEP_TOLERANCE:
            final = _evaluate(constants, base, other, plan)
            return _Optimum(
                constants, final.value, n_iterations, float(np.max(np.abs(final.gradient)))
            )
    raise ScaleLinkError(
        "the search for A and B did not end at a minimum of the criterion: the anchor items "
        "of the two forms do not have curves of the same shape. Check the anchor pairs"
    )


def _implicit_jacobian(constants: Floats, base: Floats, other: Floats, plan: _Plan) -> Floats:
    """Return the derivatives of the minimiser ``(A, B)`` by the parameters of both forms.

    Shape (2, parameters of the base form + parameters of the other form). The minimiser
    solves ``gradient = 0``, so its derivative is ``-H^-1 G`` with ``G`` the derivative of the
    gradient by the item parameters.
    """
    size = plan.layout.n_parameters
    cross = np.empty((2, 2 * size))
    for column in range(2 * size):
        vectors = [base.copy(), other.copy()]
        form, place = divmod(column, size)
        shift = _step(float(vectors[form][place]))
        vectors[form][place] += shift
        up = _evaluate(constants, vectors[0], vectors[1], plan).gradient
        vectors[form][place] -= 2.0 * shift
        down = _evaluate(constants, vectors[0], vectors[1], plan).gradient
        cross[:, column] = (up - down) / (2.0 * shift)
    return -np.linalg.solve(_hessian(constants, base, other, plan), cross)


def _moments(base: Floats, other: Floats, layout: _Layout, *, sigma: bool) -> tuple[Floats, Floats]:
    """Return ``(A, B)`` of a moment method and their derivatives by the parameters.

    The derivatives have shape (2, parameters of the base form + parameters of the other
    form).

    Raises:
        UnfittableInput: If a standard deviation or a mean in a denominator is 0.
    """
    a_x, a_y = base[layout.slope_at], other[layout.slope_at]
    b_x, b_y = base[layout.cut_at], other[layout.cut_at]
    m_x, m_y = float(np.mean(b_x)), float(np.mean(b_y))
    size, count = layout.n_parameters, b_x.size
    d_slope_x, d_slope_y = np.zeros(size), np.zeros(size)
    if sigma:
        s_x, s_y = float(np.std(b_x)), float(np.std(b_y))
        if not (s_x > 0.0 and s_y > 0.0):
            raise UnfittableInput(
                "the thresholds of the anchor items are all equal on one form, so their "
                "standard deviation is 0: use another method"
            )
        slope = s_x / s_y
        d_slope_x[layout.cut_at] = (b_x - m_x) / (count * s_x * s_y)
        d_slope_y[layout.cut_at] = -slope * (b_y - m_y) / (count * s_y**2)
    else:
        mean_x, mean_y = float(np.mean(a_x)), float(np.mean(a_y))
        if mean_x == 0.0:
            raise UnfittableInput("the mean discrimination of the anchor items is 0")
        slope = mean_y / mean_x
        d_slope_x[layout.slope_at] = -slope / (a_x.size * mean_x)
        d_slope_y[layout.slope_at] = 1.0 / (a_x.size * mean_x)
    d_intercept_x, d_intercept_y = -m_y * d_slope_x, -m_y * d_slope_y
    d_intercept_x[layout.cut_at] += 1.0 / count
    d_intercept_y[layout.cut_at] -= slope / count
    jacobian = np.stack(
        [np.concatenate([d_slope_x, d_slope_y]), np.concatenate([d_intercept_x, d_intercept_y])]
    )
    return np.array([slope, m_x - slope * m_y]), jacobian


def _anchor_form(
    given: GradedResponseFit | GradedItems, chosen: Sequence[int], name: str
) -> tuple[GradedItems, _Form]:
    """Return the items of a form and the vector and covariance of its anchor parameters."""
    if isinstance(given, GradedResponseFit):
        items, covariance = given.items, given.covariance
    else:
        items, covariance = given, None
    for item in chosen:
        if not 0 <= item < items.n_items:
            raise ValueError(
                f"anchor item {item} is not an item of the {name} form (0..{items.n_items - 1})"
            )
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"an item of the {name} form is in more than one anchor pair")
    vector = np.concatenate(
        [np.concatenate([items.discrimination[i : i + 1], items.thresholds[i]]) for i in chosen]
    )
    if covariance is None:
        return items, _Form(vector, None)
    starts = [0, *np.cumsum(items.n_categories).tolist()]
    places = np.array(
        [place for i in chosen for place in range(starts[i], starts[i + 1])], dtype=np.intp
    )
    part = np.asarray(covariance[np.ix_(places, places)], dtype=np.float64)
    if not bool(np.all(np.isfinite(part))):
        bad = [i for i in chosen if not math.isfinite(float(covariance[starts[i], starts[i]]))]
        raise UnfittableInput(
            f"anchor items {bad} of the {name} form have no standard error (a discrimination "
            "held at the bound): leave them out of the anchors"
        )
    return items, _Form(vector, part)


def _check_anchors(
    base: GradedItems, other: GradedItems, anchors: tuple[tuple[int, int], ...], method: str
) -> None:
    for x, y in anchors:
        k_x, k_y = base.n_categories[x], other.n_categories[y]
        if k_x != k_y:
            raise UnfittableInput(
                f"anchor ({x}, {y}) has {k_x} categories in the base form and {k_y} in the "
                "other: an anchor needs the same categories in both forms. A category that "
                "nobody chose in one sample is left out of that fit"
            )
        if float(base.discrimination[x]) * float(other.discrimination[y]) < 0.0:
            raise UnfittableInput(
                f"anchor ({x}, {y}) has discriminations of opposite sign in the two forms: "
                "the scales run in opposite directions, or the item is keyed differently. A "
                "link needs a positive A"
            )
        if method == "mean-mean" and float(base.discrimination[x]) < 0.0:
            raise UnfittableInput(
                f"anchor ({x}, {y}) has a negative discrimination: the mean-mean method "
                "needs positive discriminations. Reverse the item or use another method"
            )


def _constants(
    base: Floats, other: Floats, plan: _Plan, start: Floats | None = None, *, polish: bool = True
) -> _Optimum:
    """Return ``(A, B)`` of the method of ``plan`` from the anchor parameters."""
    if not plan.characteristic:
        constants, _ = _moments(base, other, plan.layout, sigma=plan.method == "mean-sigma")
        return _Optimum(constants, math.nan, 0, 0.0)
    if start is None:
        try:
            start, _ = _moments(base, other, plan.layout, sigma=True)
        except UnfittableInput:
            slopes_x, slopes_y = base[plan.layout.slope_at], other[plan.layout.slope_at]
            slope = float(np.exp(np.mean(np.log(slopes_y / slopes_x))))
            cuts_x, cuts_y = base[plan.layout.cut_at], other[plan.layout.cut_at]
            start = np.array([slope, float(np.mean(cuts_x)) - slope * float(np.mean(cuts_y))])
    return _minimise(start, base, other, plan, polish=polish)


def _bootstrap_items(
    forms: tuple[_Form, _Form],
    covariances: tuple[Floats, Floats],
    start: Floats,
    plan: _Plan,
    draws: tuple[int, int],
) -> tuple[Floats, int]:
    """Return the covariance of ``(A, B)`` over draws of the anchor parameters, and draws left out.

    ``draws`` is ``(n_replicates, seed)``.
    """
    n_replicates, seed = draws
    rng = np.random.default_rng(seed)
    drawn_base = rng.multivariate_normal(forms[0].vector, covariances[0], size=n_replicates)
    drawn_other = rng.multivariate_normal(forms[1].vector, covariances[1], size=n_replicates)
    signs = [np.sign(form.vector[plan.layout.slope_at]) for form in forms]
    kept: list[Floats] = []
    for base, other in zip(drawn_base, drawn_other, strict=True):
        if not (plan.layout.is_model(base, signs[0]) and plan.layout.is_model(other, signs[1])):
            continue
        try:
            constants = _constants(base, other, plan, start, polish=False).constants
        except (StatsxError, np.linalg.LinAlgError):
            continue
        if float(constants[0]) > 0.0:
            kept.append(constants)
    if len(kept) < _MIN_DRAWS:
        raise ScaleLinkError(
            f"only {len(kept)} of {n_replicates} bootstrap draws of the item parameters gave "
            "a link: the item parameters are too uncertain"
        )
    return np.cov(np.array(kept), rowvar=False), n_replicates - len(kept)


def _drift(
    forms: tuple[_Form, _Form], constants: Floats, jacobian: Floats | None, plan: _Plan
) -> AnchorDrift:
    """Return the differences on the anchor items after the link, with their ``z``."""
    layout = plan.layout
    base, other = forms[0].vector, forms[1].vector
    slope, intercept = float(constants[0]), float(constants[1])
    size = layout.n_parameters
    on_base = other.copy()
    on_base[layout.slope_at] /= slope
    on_base[layout.cut_at] = slope * on_base[layout.cut_at] + intercept
    difference = base - on_base
    z = np.full(size, np.nan)
    cov_x, cov_y = forms[0].covariance, forms[1].covariance
    if jacobian is not None and cov_x is not None and cov_y is not None:
        by_other = np.zeros(size)
        by_other[layout.slope_at] = -1.0 / slope
        by_other[layout.cut_at] = -slope
        by_constants = np.zeros((size, 2))
        by_constants[layout.slope_at, 0] = other[layout.slope_at] / slope**2
        by_constants[layout.cut_at, 0] = -other[layout.cut_at]
        by_constants[layout.cut_at, 1] = -1.0
        total = np.hstack([np.eye(size), np.diag(by_other)]) + by_constants @ jacobian
        left, right = total[:, :size], total[:, size:]
        variance = np.sum((left @ cov_x) * left, axis=1) + np.sum((right @ cov_y) * right, axis=1)
        positive = variance > 1e-12 * (1.0 + difference**2)
        z[positive] = difference[positive] / np.sqrt(variance[positive])
    here, _ = _curves(base, plan.nodes, layout)
    there, _ = _curves(on_base, plan.nodes, layout)
    squared = np.sum(_category(here - there) ** 2, axis=2)
    distance = np.sqrt(plan.weights @ squared)
    starts = [0, *np.cumsum([s + 1 for s in layout.sizes]).tolist()]
    worst = [
        float(np.nanmax(np.abs(z[a:b]))) if np.any(np.isfinite(z[a:b])) else 0.0
        for a, b in itertools.pairwise(starts)
    ]
    return AnchorDrift(
        discrimination_difference=difference[layout.slope_at],
        discrimination_z=z[layout.slope_at],
        threshold_difference=tuple(difference[a + 1 : b] for a, b in itertools.pairwise(starts)),
        threshold_z=tuple(z[a + 1 : b] for a, b in itertools.pairwise(starts)),
        curve_distance=distance,
        flagged=tuple(i for i, value in enumerate(worst) if value > DRIFT_Z),
    )


def _read_anchors(anchors: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    pairs: list[tuple[int, int]] = []
    for pair in anchors:
        if len(pair) != _PAIR:
            raise ValueError(
                "each anchor is a pair (item of the base form, item of the other form)"
            )
        pairs.append((int(pair[0]), int(pair[1])))
    if len(pairs) < MIN_ANCHORS:
        raise UnfittableInput(f"need at least {MIN_ANCHORS} anchor items, got {len(pairs)}")
    return tuple(pairs)


@dataclass(frozen=True, slots=True)
class _LinkError:
    """The error of ``(A, B)`` from the anchor parameters."""

    covariance: Floats
    jacobian: Floats | None
    n_discarded: int
    cautions: list[tuple[type[UserWarning], str]]


def _link_error(
    forms: tuple[_Form, _Form], optimum: _Optimum, plan: _Plan, draws: tuple[int, int] | None
) -> _LinkError:
    """Return the covariance of ``(A, B)``: delta method, or bootstrap when ``draws`` is given."""
    base, other = forms
    if base.covariance is None or other.covariance is None:
        text = (
            "item parameters were given with no covariance, so the link has no standard "
            "error: pass the GradedResponseFit of both forms"
        )
        return _LinkError(np.full((2, 2), np.nan), None, 0, [(ScaleLinkWarning, text)])
    if plan.characteristic:
        jacobian = _implicit_jacobian(optimum.constants, base.vector, other.vector, plan)
    else:
        _, jacobian = _moments(
            base.vector, other.vector, plan.layout, sigma=plan.method == "mean-sigma"
        )
    size = plan.layout.n_parameters
    left, right = jacobian[:, :size], jacobian[:, size:]
    covariance = left @ base.covariance @ left.T + right @ other.covariance @ right.T
    if draws is None:
        return _LinkError(covariance, jacobian, 0, [])
    delta = np.sqrt(np.diag(covariance))
    covariance, n_discarded = _bootstrap_items(
        forms, (base.covariance, other.covariance), optimum.constants, plan, draws
    )
    cautions: list[tuple[type[UserWarning], str]] = []
    if n_discarded > _DISCARDED * draws[0]:
        text = (
            f"{n_discarded} of {draws[0]} draws of the item parameters were left out "
            "(thresholds out of order, a discrimination of the other sign, or no minimum): "
            "the errors come from the draws kept and are too small"
        )
        cautions.append((ScaleLinkWarning, text))
    ratio = np.sqrt(np.diag(covariance)) / delta
    if bool(np.any((ratio > _DISAGREE) | (ratio < 1.0 / _DISAGREE))):
        text = (
            f"the bootstrap errors of A and B are {ratio[0]:.2f} and {ratio[1]:.2f} times "
            "the delta-method errors: the item parameters are too uncertain for the delta "
            "method. The bootstrap errors are returned"
        )
        cautions.append((ScaleLinkWarning, text))
    return _LinkError(covariance, jacobian, n_discarded, cautions)


def _anchor_cautions(n_anchors: int, drift: AnchorDrift) -> list[tuple[type[UserWarning], str]]:
    cautions: list[tuple[type[UserWarning], str]] = []
    if n_anchors < FEW_ANCHORS:
        text = (
            f"{n_anchors} anchor items is under {FEW_ANCHORS}: one item that differs between "
            "the forms moves the link, and the drift check has little to compare"
        )
        cautions.append((AnchorWarning, text))
    if drift.flagged:
        text = (
            f"anchors {list(drift.flagged)} (positions in anchors) differ between the forms "
            f"by more than {DRIFT_Z:g} standard errors after the link. They are still in "
            "the link: remove them and link again"
        )
        cautions.append((AnchorWarning, text))
    return cautions


def _check_settings(method: str, error: str, n_quadrature: int, n_replicates: int) -> None:
    if method not in get_args(LinkMethod):
        raise ValueError(f"method must be one of {get_args(LinkMethod)}, got {method!r}")
    if error not in get_args(ErrorMethod):
        raise ValueError(f"error must be one of {get_args(ErrorMethod)}, got {error!r}")
    if n_quadrature < _MIN_NODES:
        raise ValueError(f"n_quadrature must be at least {_MIN_NODES}, got {n_quadrature}")
    if n_replicates < _MIN_DRAWS:
        raise ValueError(f"n_replicates must be at least {_MIN_DRAWS}, got {n_replicates}")


def link_common_items(  # noqa: PLR0913 (settings of one method, all with defaults)
    base: GradedResponseFit | GradedItems,
    other: GradedResponseFit | GradedItems,
    anchors: Sequence[tuple[int, int]],
    *,
    method: LinkMethod = "haebara",
    symmetric: bool = True,
    error: ErrorMethod = "delta",
    n_quadrature: int = 61,
    n_replicates: int = 1000,
    seed: int = 0,
) -> CommonItemLink:
    """Link the scale of ``other`` to the scale of ``base`` from items that are in both forms.

    Returns ``A`` and ``B`` of ``theta_base = A * theta_other + B`` with their errors. The two
    forms must be fitted on different people. See the module notes.

    Args:
        base: The fit of the base form, or its item parameters. Its scale is kept.
        other: The fit of the other form, or its item parameters.
        anchors: ``(item of the base form, item of the other form)`` for each item that is
            in both forms.
        method: ``"haebara"``, ``"stocking-lord"``, ``"mean-sigma"`` or ``"mean-mean"``.
        symmetric: For ``"haebara"`` and ``"stocking-lord"``: compare the curves on both
            scales, not only on the base scale.
        error: ``"delta"`` or ``"bootstrap"``. The errors are NaN when ``base`` or ``other``
            is a ``GradedItems``, which has no covariance.
        n_quadrature: Points of the grid of levels, equally spaced on -6 to 6.
        n_replicates: Draws of the item parameters for ``error="bootstrap"``.
        seed: Seed of the draws.

    Raises:
        UnfittableInput: If there are fewer than ``MIN_ANCHORS`` anchors, an anchor has
            different numbers of categories or discriminations of opposite sign in the two
            forms, an anchor has no standard error, or the method cannot be computed.
        ScaleLinkError: If the search does not end at a minimum, or too few bootstrap draws
            give a link.
        ValueError: If an anchor is not an item, an item is in two anchors, or a setting is
            not valid.
    """
    _check_settings(method, error, n_quadrature, n_replicates)
    pairs = _read_anchors(anchors)
    base_items, base_form = _anchor_form(base, [x for x, _ in pairs], "base")
    other_items, other_form = _anchor_form(other, [y for _, y in pairs], "other")
    _check_anchors(base_items, other_items, pairs, method)
    forms = (base_form, other_form)
    nodes, weights = _grid(n_quadrature)
    plan = _Plan(
        _layout(tuple(base_items.n_categories[x] - 1 for x, _ in pairs)),
        method,
        symmetric and method in _CHARACTERISTIC,
        nodes,
        weights,
    )
    optimum = _constants(base_form.vector, other_form.vector, plan)
    if not float(optimum.constants[0]) > 0.0:
        raise UnfittableInput(
            f"A is {float(optimum.constants[0]):g}: a link needs a positive A. Check the "
            "direction of the anchor items"
        )
    bootstrap = error == "bootstrap"
    errors = _link_error(forms, optimum, plan, (n_replicates, seed) if bootstrap else None)
    drift = _drift(forms, optimum.constants, errors.jacobian, plan)
    cautions = [*errors.cautions, *_anchor_cautions(len(pairs), drift)]
    for category, text in cautions:
        warnings.warn(text, category, stacklevel=2)
    return CommonItemLink(
        slope=float(optimum.constants[0]),
        intercept=float(optimum.constants[1]),
        slope_se=float(np.sqrt(errors.covariance[0, 0])),
        intercept_se=float(np.sqrt(errors.covariance[1, 1])),
        covariance=errors.covariance,
        method=method,
        error=error,
        n_replicates=n_replicates if bootstrap else 0,
        n_discarded=errors.n_discarded,
        n=len(pairs),
        cautions=tuple(text for _, text in cautions),
        assumption=_item_assumption(method, error),
        anchors=pairs,
        symmetric=plan.symmetric,
        n_quadrature=n_quadrature,
        criterion=optimum.criterion,
        n_iterations=optimum.n_iterations,
        max_gradient=optimum.max_gradient,
        drift=drift,
    )


def _item_assumption(method: str, error: str) -> str:
    how = (
        "delta method with the covariance of the item parameters of each form"
        if error == "delta"
        else "item parameters drawn from a normal distribution with their covariance"
    )
    return (
        f"common items, {method}: both forms measure one trait with the graded response "
        "model; the anchor items have the same parameters in both groups up to the line; "
        f"the two forms were fitted on different people; error by the {how}; normal interval"
    )


@dataclass(frozen=True, slots=True)
class _People:
    """The levels of the people used, with their squared errors (0 with no correction)."""

    x: Floats
    y: Floats
    error_x: Floats
    error_y: Floats
    n_dropped: int

    @property
    def n_people(self) -> int:
        return int(self.x.size)

    def constants(self, rows: Ints | None = None) -> tuple[float, float, float, float]:
        """Return ``A``, ``B`` and the two variances of the true levels, of all or some people.

        ``A`` and ``B`` are NaN when a variance is not positive.
        """
        chosen = slice(None) if rows is None else rows
        x, y = self.x[chosen], self.y[chosen]
        true_x = float(np.var(x, ddof=1)) - float(np.mean(self.error_x[chosen]))
        true_y = float(np.var(y, ddof=1)) - float(np.mean(self.error_y[chosen]))
        if not (true_x > 0.0 and true_y > 0.0):
            return math.nan, math.nan, true_x, true_y
        slope = math.sqrt(true_x / true_y)
        return slope, float(np.mean(x)) - slope * float(np.mean(y)), true_x, true_y


def _people(base: PersonLevels, other: PersonLevels, *, correct: bool) -> _People:
    """Return the people with finite levels on both forms.

    Raises:
        UnfittableInput: If there are fewer than ``MIN_PEOPLE``.
        ValueError: If the inputs do not match or the correction is not defined for them.
    """
    if base.level.shape != other.level.shape:
        raise ValueError("base and other must hold the levels of the same people")
    if correct and not (base.method == "ml" and other.method == "ml"):
        raise ValueError(
            'correct=True needs method="ml" levels on both forms: the error variance of '
            f"{base.method!r} and {other.method!r} levels does not add to the variance of the "
            'true levels. Score with method="ml" or pass correct=False'
        )
    usable = np.isfinite(base.level) & np.isfinite(other.level)
    if correct:
        usable &= np.isfinite(base.se) & np.isfinite(other.se)
    n_people = int(np.sum(usable))
    if n_people < MIN_PEOPLE:
        raise UnfittableInput(
            f"need at least {MIN_PEOPLE} people with finite levels on both forms, got {n_people}"
        )
    zeros = np.zeros(n_people)
    return _People(
        base.level[usable],
        other.level[usable],
        base.se[usable] ** 2 if correct else zeros,
        other.se[usable] ** 2 if correct else zeros,
        int(usable.size - n_people),
    )


def _person_cautions(
    people: _People, n_discarded: int, n_replicates: int, *, correct: bool
) -> list[tuple[type[UserWarning], str]]:
    texts: list[str] = []
    if people.n_dropped:
        texts.append(
            f"{people.n_dropped} people have a level that is not finite on one form (answers "
            "all at one end, or no answer) and are left out. They are the highest and lowest "
            "people, so A and B of the rest are biased when they are more than a few"
        )
    if people.n_people < FEW_PEOPLE:
        texts.append(f"{people.n_people} people is under {FEW_PEOPLE}: the link is poor")
    if not correct:
        texts.append(
            "the variances of the levels are not corrected for their error: A is the ratio of "
            "the standard deviations of the estimated levels, which differs from the ratio "
            "for the true levels when the two forms are not equally precise"
        )
    if n_discarded > _DISCARDED * n_replicates:
        texts.append(
            f"{n_discarded} of {n_replicates} resamples had an error variance at or above the "
            "variance of the levels and were left out: the errors are too small"
        )
    return [(ScaleLinkWarning, text) for text in texts]


def _person_assumption(*, correct: bool) -> str:
    error = (
        "maximum likelihood levels with error variance equal to the squared standard error"
        if correct
        else "no correction for the error of the levels"
    )
    return (
        "common people, mean-sigma: both forms measure one trait; each person has the same "
        "level on both forms (no effect of order, practice or time); the item parameters of "
        f"both forms are known; {error}; people are independent; error by resampling people; "
        "normal interval"
    )


def link_common_people(
    base: PersonLevels,
    other: PersonLevels,
    *,
    correct: bool = True,
    n_replicates: int = 2000,
    seed: int = 0,
) -> CommonPersonLink:
    """Link the scale of ``other`` to the scale of ``base`` from people who answered both forms.

    ``A = sd_x / sd_y`` and ``B = mean_x - A mean_y`` over the people (mean-sigma). With
    ``correct=True`` each variance is the variance of the levels minus the mean of their
    squared standard errors. The error is over resamples of the people and takes the item
    parameters of both forms as known. See the module notes.

    Args:
        base: The levels of the people on the base form, from ``score_graded_response``.
        other: The levels of the same people, in the same order, on the other form.
        correct: Subtract the error variance. Needs ``method="ml"`` levels on both forms.
        n_replicates: Resamples of the people.
        seed: Seed of the resamples.

    Raises:
        UnfittableInput: If fewer than ``MIN_PEOPLE`` people have finite levels on both forms,
            the levels are all equal on one form, their correlation is not positive, or the
            error variance is at or above the variance of the levels.
        ValueError: If the two inputs do not have the same people, ``correct`` is asked for
            levels that are not ``"ml"``, or a setting is not valid.
    """
    if n_replicates < _MIN_DRAWS:
        raise ValueError(f"n_replicates must be at least {_MIN_DRAWS}, got {n_replicates}")
    people = _people(base, other, correct=correct)
    spread_x, spread_y = float(np.var(people.x, ddof=1)), float(np.var(people.y, ddof=1))
    if not (spread_x > 0.0 and spread_y > 0.0):
        raise UnfittableInput("the levels of the people are all equal on one form")
    correlation = float(np.corrcoef(people.x, people.y)[0, 1])
    if not correlation > 0.0:
        raise UnfittableInput(
            f"the correlation of the two levels is {correlation:.3f}: the forms do not order "
            "the people the same way, so there is no link with a positive A"
        )
    slope, intercept, true_x, true_y = people.constants()
    if math.isnan(slope):
        raise UnfittableInput(
            "the mean squared standard error of the levels is at or above their variance on "
            "one form: the levels are too uncertain for the correction"
        )
    rng = np.random.default_rng(seed)
    resampled = [
        people.constants(rng.integers(0, people.n_people, people.n_people))[:2]
        for _ in range(n_replicates)
    ]
    kept = np.array([pair for pair in resampled if not math.isnan(pair[0])])
    n_discarded = n_replicates - int(kept.shape[0])
    if kept.shape[0] < _MIN_DRAWS:
        raise UnfittableInput(
            f"only {kept.shape[0]} of {n_replicates} resamples of the people gave a link"
        )
    covariance = np.cov(kept, rowvar=False)
    cautions = _person_cautions(people, n_discarded, n_replicates, correct=correct)
    for category, text in cautions:
        warnings.warn(text, category, stacklevel=2)
    base_reliability = true_x / spread_x if correct else math.nan
    other_reliability = true_y / spread_y if correct else math.nan
    return CommonPersonLink(
        slope=slope,
        intercept=intercept,
        slope_se=float(np.sqrt(covariance[0, 0])),
        intercept_se=float(np.sqrt(covariance[1, 1])),
        covariance=covariance,
        method="mean-sigma",
        error="bootstrap",
        n_replicates=n_replicates,
        n_discarded=n_discarded,
        n=people.n_people,
        cautions=tuple(text for _, text in cautions),
        assumption=_person_assumption(correct=correct),
        n_dropped=people.n_dropped,
        corrected=correct,
        slope_uncorrected=math.sqrt(spread_x / spread_y),
        base_reliability=base_reliability,
        other_reliability=other_reliability,
        correlation=correlation,
        disattenuated_correlation=(
            correlation / math.sqrt(base_reliability * other_reliability) if correct else math.nan
        ),
    )
