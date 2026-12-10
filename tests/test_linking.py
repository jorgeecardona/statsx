import math
import warnings
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pytest

from statsx.errors import UnfittableInput
from statsx.irt import (
    GradedItems,
    GradedResponseFit,
    GradedResponseFitError,
    PersonLevels,
    fit_graded_response,
    score_graded_response,
)
from statsx.linking import (
    DRIFT_Z,
    AnchorWarning,
    CommonItemLink,
    LinkMethod,
    ScaleLinkError,
    ScaleLinkWarning,
    link_common_items,
    link_common_people,
)
from statsx.personfit import simulate_answers

Floats = npt.NDArray[np.float64]
METHODS: tuple[LinkMethod, ...] = ("haebara", "stocking-lord", "mean-sigma", "mean-mean")
Z95 = 1.959963984540054

# The line of the tests: theta_base = SLOPE * theta_other + INTERCEPT.
SLOPE, INTERCEPT = 1.3, -0.4

# Five anchor items with 2 to 5 categories, on the base scale.
BASE = GradedItems(
    np.array([0.9, 1.4, 1.1, 1.8, 0.7]),
    (
        np.array([0.3]),
        np.array([-0.8, 0.6]),
        np.array([-1.2, -0.1, 1.0]),
        np.array([-1.5, -0.5, 0.4, 1.3]),
        np.array([-0.4, 0.9]),
    ),
    tuple(np.arange(k + 1.0) for k in (1, 2, 3, 4, 2)),
)
ALL = [(i, i) for i in range(5)]

# Minimisers of the two criteria for BASE against NOISY (below), by
# ``scipy.optimize.minimize`` (Nelder-Mead to 1e-12, then BFGS) on a criterion written with
# ``GradedItems.category_probabilities`` of the transformed items, 61 levels on -6 to 6 with
# normal weights, both sums. scipy is not a dependency: the values are stored here
# (``uv run --with scipy``, 2026-12-10).
SCIPY_HAEBARA = (1.244021575, -0.368121143)
SCIPY_STOCKING_LORD = (1.263262285, -0.391272330)


def _on_other_scale(items: GradedItems, slope: float, intercept: float) -> GradedItems:
    """Return the items on the scale with ``theta_base = slope * theta_other + intercept``."""
    return GradedItems(
        items.discrimination * slope,
        tuple((cuts - intercept) / slope for cuts in items.thresholds),
        items.categories,
    )


def _noisy() -> GradedItems:
    """Return BASE on the other scale with fixed errors added to every parameter."""
    exact = _on_other_scale(BASE, SLOPE, INTERCEPT)
    rng = np.random.default_rng(5)
    return GradedItems(
        exact.discrimination * np.exp(rng.normal(0.0, 0.08, 5)),
        tuple(np.sort(cuts + rng.normal(0.0, 0.08, cuts.size)) for cuts in exact.thresholds),
        exact.categories,
    )


NOISY = _noisy()


def _quiet_link(*args: object, **settings: object) -> CommonItemLink:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return link_common_items(*args, **settings)  # pyright: ignore[reportArgumentType]


def _grid(n: int = 61) -> tuple[Floats, Floats]:
    nodes = np.linspace(-6.0, 6.0, n)
    weights = np.exp(-0.5 * nodes**2)
    return nodes, weights / weights.sum()


def _criterion(
    base: GradedItems, other: GradedItems, slope: float, intercept: float, method: str
) -> float:
    """Return the criterion with both sums, written with the public curves of the items."""
    nodes, weights = _grid()
    on_base = GradedItems(
        other.discrimination / slope,
        tuple(slope * cuts + intercept for cuts in other.thresholds),
        other.categories,
    )
    on_other = GradedItems(
        base.discrimination * slope,
        tuple((cuts - intercept) / slope for cuts in base.thresholds),
        base.categories,
    )
    total = 0.0
    for first, second in ((base, on_base), (other, on_other)):
        if method == "haebara":
            for item in range(first.n_items):
                gap = first.category_probabilities(item, nodes) - second.category_probabilities(
                    item, nodes
                )
                total += float(weights @ np.sum(gap**2, axis=1))
        else:
            sums = [
                sum(
                    items.category_probabilities(item, nodes) @ np.arange(items.n_categories[item])
                    for item in range(items.n_items)
                )
                for items in (first, second)
            ]
            total += float(weights @ (sums[0] - sums[1]) ** 2)
    return total


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("symmetric", [True, False])
def test_exact_transforms_give_back_the_line(
    method: LinkMethod,
    symmetric: bool,  # noqa: FBT001
) -> None:
    other = _on_other_scale(BASE, SLOPE, INTERCEPT)
    link = _quiet_link(BASE, other, ALL, method=method, symmetric=symmetric)
    assert link.slope == pytest.approx(SLOPE, abs=1e-12)
    assert link.intercept == pytest.approx(INTERCEPT, abs=1e-12)
    assert link.drift.curve_distance == pytest.approx(0.0, abs=1e-12)
    assert link.drift.discrimination_difference == pytest.approx(0.0, abs=1e-12)
    if method in ("haebara", "stocking-lord"):
        assert link.criterion == pytest.approx(0.0, abs=1e-20)
        assert link.symmetric is symmetric
    else:
        assert math.isnan(link.criterion) and link.symmetric is False


@pytest.mark.parametrize("method", ["haebara", "stocking-lord", "mean-sigma"])
def test_a_negatively_keyed_anchor_and_other_item_order_give_back_the_line(
    method: LinkMethod,
) -> None:
    # Item 1 is reversed in both forms; the other form lists its items in another order.
    slopes = BASE.discrimination.copy()
    slopes[1] *= -1.0
    cuts = list(BASE.thresholds)
    cuts[1] = -cuts[1]
    base = GradedItems(slopes, tuple(cuts), BASE.categories)
    exact = _on_other_scale(base, SLOPE, INTERCEPT)
    order = [3, 0, 4, 2, 1]
    other = GradedItems(
        exact.discrimination[order],
        tuple(exact.thresholds[i] for i in order),
        tuple(exact.categories[i] for i in order),
    )
    anchors = [(item, place) for place, item in enumerate(order)]
    link = _quiet_link(base, other, anchors, method=method)
    assert (link.slope, link.intercept) == pytest.approx((SLOPE, INTERCEPT), abs=1e-10)
    assert link.anchors == tuple(anchors)


def test_the_moment_methods_of_a_case_computed_by_hand() -> None:
    # Thresholds: base (-1, 1), other (0, 1). Their standard deviations are 1 and 1/2, so
    # mean-sigma has A = 2 and B = 0 - 2 * 1/2 = -1. Discriminations: base (1, 2), other
    # (1.5, 2.5), so mean-mean has A = 2 / 1.5 = 4/3 and B = 0 - 4/3 * 1/2 = -2/3.
    categories = (np.arange(2.0), np.arange(2.0))
    base = GradedItems(np.array([1.0, 2.0]), (np.array([-1.0]), np.array([1.0])), categories)
    other = GradedItems(np.array([1.5, 2.5]), (np.array([0.0]), np.array([1.0])), categories)
    sigma = _quiet_link(base, other, [(0, 0), (1, 1)], method="mean-sigma")
    mean = _quiet_link(base, other, [(0, 0), (1, 1)], method="mean-mean")
    assert (sigma.slope, sigma.intercept) == pytest.approx((2.0, -1.0), abs=1e-12)
    assert (mean.slope, mean.intercept) == pytest.approx((4.0 / 3.0, -2.0 / 3.0), abs=1e-12)
    # After the mean-sigma link the thresholds are equal and the discriminations are
    # 1 - 1.5 / 2 and 2 - 2.5 / 2.
    assert sigma.drift.discrimination_difference == pytest.approx([0.25, 0.75])
    assert np.concatenate(sigma.drift.threshold_difference) == pytest.approx([0.0, 0.0], abs=1e-12)
    assert math.isnan(sigma.slope_se) and math.isnan(sigma.drift.discrimination_z[0])


def test_the_thresholds_of_all_anchors_are_pooled_in_the_moments() -> None:
    link = _quiet_link(BASE, NOISY, ALL, method="mean-sigma")
    b_x, b_y = np.concatenate(BASE.thresholds), np.concatenate(NOISY.thresholds)
    slope = float(np.std(b_x) / np.std(b_y))
    assert link.slope == pytest.approx(slope, abs=1e-12)
    assert link.intercept == pytest.approx(float(b_x.mean() - slope * b_y.mean()), abs=1e-12)
    mean = _quiet_link(BASE, NOISY, ALL, method="mean-mean")
    assert mean.slope == pytest.approx(
        float(NOISY.discrimination.mean() / BASE.discrimination.mean()), abs=1e-12
    )


@pytest.mark.parametrize("method", ["haebara", "stocking-lord"])
def test_the_criterion_equals_a_direct_computation_and_is_at_a_minimum(
    method: LinkMethod,
) -> None:
    link = _quiet_link(BASE, NOISY, ALL, method=method)
    at = _criterion(BASE, NOISY, link.slope, link.intercept, method)
    assert link.criterion == pytest.approx(at, rel=1e-10)
    assert link.criterion > 1e-6
    assert link.max_gradient < 1e-9
    for d_slope, d_intercept in (
        (1e-3, 0.0),
        (-1e-3, 0.0),
        (0.0, 1e-3),
        (0.0, -1e-3),
        (1e-3, 1e-3),
    ):
        near = _criterion(BASE, NOISY, link.slope + d_slope, link.intercept + d_intercept, method)
        assert near > at


def test_the_minimum_equals_that_of_a_second_implementation_with_scipy() -> None:
    haebara = _quiet_link(BASE, NOISY, ALL, method="haebara")
    stocking_lord = _quiet_link(BASE, NOISY, ALL, method="stocking-lord")
    assert (haebara.slope, haebara.intercept) == pytest.approx(SCIPY_HAEBARA, abs=2e-6)
    assert (stocking_lord.slope, stocking_lord.intercept) == pytest.approx(
        SCIPY_STOCKING_LORD, abs=2e-6
    )


@pytest.mark.parametrize("method", ["haebara", "stocking-lord"])
def test_the_symmetric_link_of_the_other_direction_is_the_inverse(method: LinkMethod) -> None:
    forward = _quiet_link(BASE, NOISY, ALL, method=method)
    backward = _quiet_link(NOISY, BASE, ALL, method=method)
    assert backward.slope == pytest.approx(1.0 / forward.slope, abs=1e-9)
    assert backward.intercept == pytest.approx(-forward.intercept / forward.slope, abs=1e-9)
    one_sided = _quiet_link(BASE, NOISY, ALL, method=method, symmetric=False)
    back_one_sided = _quiet_link(NOISY, BASE, ALL, method=method, symmetric=False)
    assert abs(back_one_sided.slope - 1.0 / one_sided.slope) > 1e-5


# Items of the simulations: 8 per form with 4 categories. The first 5 of the base form are
# the last 5 of the other form.
SIM_SLOPES = (0.9, 1.3, 1.7, 1.1, 1.5, 0.8, 2.0, 1.2, 1.6, 1.0, 1.4)
SIM_SHIFTS = (-0.5, -0.2, 0.0, 0.3, 0.6, -0.4, 0.1, 0.4, -0.3, 0.2, 0.5)
SIM_ANCHORS = [(i, i + 3) for i in range(5)]
SIM_SLOPE, SIM_INTERCEPT = 1.2, 0.5


def _sim_items(which: list[int]) -> GradedItems:
    return GradedItems(
        np.array([SIM_SLOPES[i] for i in which]),
        tuple(np.array([-1.1, 0.0, 1.1]) + SIM_SHIFTS[i] for i in which),
        tuple(np.arange(4.0) for _ in which),
    )


def _fit_two_forms(
    rng: np.random.Generator, n_people: int
) -> tuple[GradedResponseFit, GradedResponseFit]:
    """Return the fits of the two forms on two groups.

    The group of the base form has standard normal levels. The group of the other form has
    mean ``SIM_INTERCEPT`` and standard deviation ``SIM_SLOPE``, so these are ``B`` and ``A``.
    """
    base_items = _sim_items([0, 1, 2, 3, 4, 5, 6, 7])
    other_items = _sim_items([8, 9, 10, 0, 1, 2, 3, 4])
    seeds = rng.integers(0, 2**31, 2)
    base = simulate_answers(base_items, rng.standard_normal(n_people), seed=int(seeds[0]))
    other = simulate_answers(
        other_items,
        SIM_INTERCEPT + SIM_SLOPE * rng.standard_normal(n_people),
        seed=int(seeds[1]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_graded_response(base), fit_graded_response(other)


@pytest.fixture(scope="module")
def forms() -> tuple[GradedResponseFit, GradedResponseFit]:
    return _fit_two_forms(np.random.default_rng(3), 500)


@pytest.mark.parametrize("method", METHODS)
def test_the_delta_method_and_the_bootstrap_give_the_same_errors(
    forms: tuple[GradedResponseFit, GradedResponseFit], method: LinkMethod
) -> None:
    # With a covariance 100 times smaller the constants are a straight line in the item
    # parameters over the draws, so the two errors differ only by the error of 1500 draws.
    precise = (
        replace(forms[0], covariance=forms[0].covariance / 100.0),
        replace(forms[1], covariance=forms[1].covariance / 100.0),
    )
    delta = _quiet_link(*precise, SIM_ANCHORS, method=method)
    drawn = _quiet_link(
        *precise, SIM_ANCHORS, method=method, error="bootstrap", n_replicates=1500, seed=1
    )
    assert (drawn.slope, drawn.intercept) == (delta.slope, delta.intercept)
    assert drawn.slope_se == pytest.approx(delta.slope_se, rel=0.06)
    assert drawn.intercept_se == pytest.approx(delta.intercept_se, rel=0.06)
    assert drawn.covariance[0, 1] == pytest.approx(
        delta.covariance[0, 1], abs=0.08 * delta.slope_se * delta.intercept_se
    )
    assert (drawn.error, drawn.n_replicates, drawn.n_discarded) == ("bootstrap", 1500, 0)
    assert (delta.error, delta.n_replicates) == ("delta", 0)
    assert delta.covariance == pytest.approx(delta.covariance.T)
    # On the covariance of the fits (500 people) they agree within 10%.
    full = _quiet_link(*forms, SIM_ANCHORS, method=method)
    full_drawn = _quiet_link(*forms, SIM_ANCHORS, method=method, error="bootstrap", seed=1)
    assert full_drawn.slope_se == pytest.approx(full.slope_se, rel=0.1)
    assert full_drawn.intercept_se == pytest.approx(full.intercept_se, rel=0.1)
    assert full_drawn.cautions == ()


@pytest.mark.parametrize("method", METHODS)
def test_the_delta_method_is_the_derivative_of_the_constants(
    forms: tuple[GradedResponseFit, GradedResponseFit], method: LinkMethod
) -> None:
    # Move one parameter of one form at a time and link again: the differences are the
    # derivatives, and the covariance of (A, B) is J Cov J' over the two forms.
    base, other = forms
    link = _quiet_link(base, other, SIM_ANCHORS, method=method)
    total = np.zeros((2, 2))
    step = 1e-5
    for form, fit in enumerate((base, other)):
        chosen = [pair[form] for pair in SIM_ANCHORS]
        places = [4 * item + k for item in chosen for k in range(4)]
        jacobian = np.empty((2, len(places)))
        for column, place in enumerate(places):
            ends: list[tuple[float, float]] = []
            for sign in (1.0, -1.0):
                slopes = fit.items.discrimination.copy()
                cuts = [c.copy() for c in fit.items.thresholds]
                item, k = divmod(place, 4)
                if k == 0:
                    slopes[item] += sign * step
                else:
                    cuts[item][k - 1] += sign * step
                moved = GradedItems(slopes, tuple(cuts), fit.items.categories)
                pair = (moved, other.items) if form == 0 else (base.items, moved)
                again = _quiet_link(*pair, SIM_ANCHORS, method=method)
                ends.append((again.slope, again.intercept))
            jacobian[:, column] = (np.array(ends[0]) - np.array(ends[1])) / (2.0 * step)
        total += jacobian @ fit.covariance[np.ix_(places, places)] @ jacobian.T
    assert link.covariance == pytest.approx(total, rel=1e-4)


def test_uncertain_item_parameters_give_a_warning_with_the_bootstrap(
    forms: tuple[GradedResponseFit, GradedResponseFit],
) -> None:
    vague = (
        replace(forms[0], covariance=forms[0].covariance * 40.0),
        replace(forms[1], covariance=forms[1].covariance * 40.0),
    )
    with pytest.warns(ScaleLinkWarning) as caught:
        link = link_common_items(*vague, SIM_ANCHORS, method="mean-sigma", error="bootstrap")
    texts = " ".join(str(w.message) for w in caught)
    assert "times the delta-method errors" in texts or "were left out" in texts
    assert link.cautions == tuple(str(w.message) for w in caught)
    assert link.n_discarded > 0


def test_the_link_puts_items_and_levels_on_the_base_scale(
    forms: tuple[GradedResponseFit, GradedResponseFit],
) -> None:
    link = _quiet_link(*forms, SIM_ANCHORS)
    other = forms[1].items
    moved = link.transform_items(other)
    assert moved.discrimination == pytest.approx(other.discrimination / link.slope)
    assert moved.thresholds[2] == pytest.approx(link.slope * other.thresholds[2] + link.intercept)
    # A person at theta on the other scale has the same answer probabilities as a person at
    # A theta + B with the transformed items.
    theta = np.array([-1.3, 0.2, 2.1])
    for item in range(other.n_items):
        assert moved.category_probabilities(
            item, link.slope * theta + link.intercept
        ) == pytest.approx(other.category_probabilities(item, theta), abs=1e-12)

    levels = PersonLevels(
        np.array([0.0, 2.0, -1.0, math.inf, math.nan]),
        np.array([0.3, 0.4, 0.5, math.inf, math.nan]),
        "ml",
        np.array([8, 8, 8, 8, 0]),
    )
    out = link.transform_levels(levels)
    v_a, v_b, c_ab = link.covariance[0, 0], link.covariance[1, 1], link.covariance[0, 1]
    assert out.level[:3] == pytest.approx(link.slope * levels.level[:3] + link.intercept)
    assert out.se_measurement[:3] == pytest.approx(link.slope * levels.se[:3])
    assert out.se_link[0] == pytest.approx(math.sqrt(v_b))
    assert out.se_link[1] == pytest.approx(math.sqrt(4.0 * v_a + 4.0 * c_ab + v_b))
    assert out.se_link[2] == pytest.approx(math.sqrt(v_a - 2.0 * c_ab + v_b))
    assert out.se[:3] == pytest.approx(np.sqrt(out.se_measurement[:3] ** 2 + out.se_link[:3] ** 2))
    assert out.level[3] == math.inf and out.se[3] == math.inf and math.isnan(out.se_link[3])
    assert math.isnan(out.level[4]) and math.isnan(out.se[4])

    plain = link.transform_levels([0.0, 2.0])
    assert plain.se_link == pytest.approx(out.se_link[:2])
    assert np.all(np.isnan(plain.se)) and np.all(np.isnan(plain.se_measurement))
    with_se = link.transform_levels([0.0, 2.0], [0.3, 0.4])
    assert with_se.se == pytest.approx(out.se[:2])
    with pytest.raises(ValueError, match="do not pass it too"):
        link.transform_levels(levels, [0.1] * 5)
    with pytest.raises(ValueError, match="same length"):
        link.transform_levels([0.0, 1.0], [0.1])

    estimate = link.slope_estimate()
    assert estimate.estimate == link.slope and estimate.n == 5
    assert estimate.interval.upper - estimate.interval.lower == pytest.approx(
        2 * Z95 * link.slope_se
    )
    assert link.intercept_estimate(level=0.9).interval.level == 0.9
    with pytest.raises(ValueError, match="level"):
        link.slope_estimate(level=1.0)
    assert "different people" in link.assumption


def test_an_anchor_that_differs_between_the_forms_is_flagged(
    forms: tuple[GradedResponseFit, GradedResponseFit],
) -> None:
    base, other = forms
    clean = _quiet_link(base, other, SIM_ANCHORS)
    assert clean.drift.flagged == ()
    assert len(clean.drift.threshold_z) == 5 and clean.drift.threshold_z[0].shape == (3,)
    cuts = list(other.items.thresholds)
    cuts[5] = cuts[5] + 0.8
    drifted = replace(
        other, items=GradedItems(other.items.discrimination, tuple(cuts), other.items.categories)
    )
    with pytest.warns(AnchorWarning, match="remove them and link again"):
        link = link_common_items(base, drifted, SIM_ANCHORS)
    # The item moves the line, so another anchor can be flagged with it.
    assert 2 in link.drift.flagged
    assert float(np.max(np.abs(link.drift.threshold_z[2]))) > DRIFT_Z
    assert int(np.argmax(link.drift.curve_distance)) == 2
    assert any("remove them" in text for text in link.cautions)
    # Without the item the link is close to the clean one.
    without = _quiet_link(base, drifted, [SIM_ANCHORS[i] for i in (0, 1, 3, 4)])
    assert without.drift.flagged == ()
    assert abs(without.intercept - clean.intercept) < abs(link.intercept - clean.intercept)


def test_items_without_a_covariance_give_a_link_with_no_error() -> None:
    with pytest.warns(ScaleLinkWarning, match="no covariance"):
        link = link_common_items(BASE, NOISY, ALL)
    assert math.isnan(link.slope_se) and math.isnan(link.intercept_se)
    assert np.all(np.isnan(link.covariance))
    assert np.all(np.isnan(link.drift.discrimination_z))
    assert np.all(link.drift.curve_distance > 0.0)
    assert np.all(np.isnan(link.transform_levels([0.0], [0.2]).se))


def test_few_anchors_give_a_warning_and_fewer_than_two_are_refused() -> None:
    with (
        pytest.warns(AnchorWarning, match="3 anchor items is under 5"),
        pytest.warns(ScaleLinkWarning, match="no covariance"),
    ):
        link_common_items(BASE, NOISY, ALL[:3])
    with pytest.raises(UnfittableInput, match="at least 2 anchor items"):
        link_common_items(BASE, NOISY, ALL[:1])
    with pytest.raises(UnfittableInput, match="at least 2 anchor items"):
        link_common_items(BASE, NOISY, [])


def test_anchors_that_cannot_be_linked_are_refused(
    forms: tuple[GradedResponseFit, GradedResponseFit],
) -> None:
    with pytest.raises(UnfittableInput, match="2 categories in the base form and 3"):
        link_common_items(BASE, NOISY, [(0, 1), (2, 2)])
    flipped = GradedItems(
        NOISY.discrimination * np.array([1.0, -1.0, 1.0, 1.0, 1.0]),
        tuple(-c if i == 1 else c for i, c in enumerate(NOISY.thresholds)),
        NOISY.categories,
    )
    with pytest.raises(UnfittableInput, match="opposite sign"):
        link_common_items(BASE, flipped, ALL, method="mean-sigma")
    both = GradedItems(
        BASE.discrimination * np.array([1.0, -1.0, 1.0, 1.0, 1.0]),
        tuple(-c if i == 1 else c for i, c in enumerate(BASE.thresholds)),
        BASE.categories,
    )
    with pytest.raises(UnfittableInput, match="mean-mean method needs positive"):
        link_common_items(both, flipped, ALL, method="mean-mean")
    yes_no = GradedItems(
        np.array([1.0, 2.0]), (np.array([0.5]), np.array([0.5])), (np.arange(2.0), np.arange(2.0))
    )
    with pytest.raises(UnfittableInput, match="all equal"):
        link_common_items(yes_no, yes_no, [(0, 0), (1, 1)], method="mean-sigma")
    # The other methods link two yes/no items with equal thresholds.
    assert _quiet_link(yes_no, yes_no, [(0, 0), (1, 1)]).slope == pytest.approx(1.0)

    base, other = forms
    covariance = base.covariance.copy()
    covariance[4:8, :] = np.nan
    covariance[:, 4:8] = np.nan
    with pytest.raises(UnfittableInput, match=r"anchor items \[1\] of the base form"):
        link_common_items(replace(base, covariance=covariance), other, SIM_ANCHORS)


def test_bad_anchors_and_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="not an item of the other form"):
        link_common_items(BASE, NOISY, [(0, 0), (1, 5)])
    with pytest.raises(ValueError, match="more than one anchor pair"):
        link_common_items(BASE, NOISY, [(0, 0), (0, 4)])
    with pytest.raises(ValueError, match="each anchor is a pair"):
        link_common_items(BASE, NOISY, [(0, 0, 0), (1, 1, 1)])  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="method must be one of"):
        link_common_items(BASE, NOISY, ALL, method="lord")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="error must be one of"):
        link_common_items(BASE, NOISY, ALL, error="jackknife")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="n_quadrature"):
        link_common_items(BASE, NOISY, ALL, n_quadrature=5)
    with pytest.raises(ValueError, match="n_replicates"):
        link_common_items(BASE, NOISY, ALL, n_replicates=3)


def test_curves_of_another_shape_have_no_minimum_or_a_flag() -> None:
    # The other form has the items in the opposite order of difficulty: no line makes the
    # curves agree. The function raises or returns a link with a large distance, never a
    # silent small one.
    other = GradedItems(
        np.array([8.0, 0.2]), (np.array([-3.0]), np.array([3.0])), (np.arange(2.0), np.arange(2.0))
    )
    base = GradedItems(
        np.array([0.2, 8.0]), (np.array([3.0]), np.array([-3.0])), (np.arange(2.0), np.arange(2.0))
    )
    try:
        link = _quiet_link(base, other, [(0, 0), (1, 1)])
    except (ScaleLinkError, UnfittableInput):
        return
    assert float(link.drift.curve_distance.max()) > 0.1


@dataclass(frozen=True, slots=True)
class Recovery:
    """How well the link gives back a known line over simulated samples, per method."""

    methods: tuple[str, ...]
    bias_slope: Floats  # mean of A minus the true A
    bias_intercept: Floats
    sd_slope: Floats  # standard deviation of A over the samples
    sd_intercept: Floats
    se_slope: Floats  # mean delta-method standard error of A
    se_intercept: Floats
    coverage_slope: Floats  # share of the 95% delta-method intervals with the true A
    coverage_intercept: Floats
    bootstrap_se_slope: Floats  # mean bootstrap standard error of A (NaN when not run)
    bootstrap_se_intercept: Floats
    bootstrap_coverage_slope: Floats
    bootstrap_coverage_intercept: Floats
    drift_z_sd: float  # root mean square of the drift z of all anchor parameters (Haebara)
    drift_flagged: float  # share of samples with a flagged anchor (Haebara)
    not_used: float  # share of samples with a fit that failed or an empty category


def recovery_samples(
    n_people: int, samples: range, *, seed: int = 28, n_bootstrap: int = 0
) -> tuple[Floats, Floats]:
    """Return ``(A, B, se, se, bootstrap se, bootstrap se)`` per sample and method, and drift z.

    Sample ``i`` has its own random numbers, so ``range(0, 100)`` and ``range(100, 200)``
    are two parts of one run. A sample that cannot be used is a row of NaN.
    """
    rows = np.full((len(samples), len(METHODS), 6), np.nan)
    drift = np.full((len(samples), 20), np.nan)
    for row, sample in enumerate(samples):
        rng = np.random.default_rng([seed, n_people, sample])
        try:
            base, other = _fit_two_forms(rng, n_people)
        except (UnfittableInput, GradedResponseFitError):
            continue
        if base.empty_categories or other.empty_categories:
            continue
        for column, method in enumerate(METHODS):
            link = _quiet_link(base, other, SIM_ANCHORS, method=method)
            rows[row, column, :4] = (link.slope, link.intercept, link.slope_se, link.intercept_se)
            if method == "haebara":
                drift[row] = np.concatenate([link.drift.discrimination_z, *link.drift.threshold_z])
            if n_bootstrap:
                drawn = _quiet_link(
                    base,
                    other,
                    SIM_ANCHORS,
                    method=method,
                    error="bootstrap",
                    n_replicates=n_bootstrap,
                    seed=sample,
                )
                rows[row, column, 4:] = (drawn.slope_se, drawn.intercept_se)
    return rows, drift


def summarise(rows: Floats, drift: Floats) -> Recovery:
    """Return the summary of the samples of ``recovery_samples``."""
    used = ~np.isnan(rows[:, 0, 0])
    kept, z = rows[used], drift[used]
    truth = np.array([SIM_SLOPE, SIM_INTERCEPT])
    error = kept[:, :, :2] - truth
    inside = np.abs(error) <= Z95 * kept[:, :, 2:4]
    inside_drawn = np.abs(error) <= Z95 * kept[:, :, 4:]
    drawn = ~np.isnan(kept[:, 0, 4])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bootstrap_se = np.nanmean(kept[:, :, 4:], axis=0)
        bootstrap_coverage = (
            inside_drawn[drawn].mean(axis=0) if drawn.any() else np.full((len(METHODS), 2), np.nan)
        )
    bias, spread = error.mean(axis=0), error.std(axis=0, ddof=1)
    se, coverage = kept[:, :, 2:4].mean(axis=0), inside.mean(axis=0)
    return Recovery(
        methods=METHODS,
        bias_slope=bias[:, 0],
        bias_intercept=bias[:, 1],
        sd_slope=spread[:, 0],
        sd_intercept=spread[:, 1],
        se_slope=se[:, 0],
        se_intercept=se[:, 1],
        coverage_slope=coverage[:, 0],
        coverage_intercept=coverage[:, 1],
        bootstrap_se_slope=bootstrap_se[:, 0],
        bootstrap_se_intercept=bootstrap_se[:, 1],
        bootstrap_coverage_slope=bootstrap_coverage[:, 0],
        bootstrap_coverage_intercept=bootstrap_coverage[:, 1],
        drift_z_sd=float(np.sqrt(np.mean(z**2))),
        drift_flagged=float(np.mean(np.max(np.abs(z), axis=1) > DRIFT_Z)),
        not_used=1.0 - float(used.mean()),
    )


def recovery(n_people: int, *, n_samples: int, seed: int = 28, n_bootstrap: int = 0) -> Recovery:
    """Return the bias, the spread and the coverage at 95% of ``A`` and ``B`` over samples.

    Two forms of 8 items with 4 categories, 5 of them in both forms. ``n_people`` answer each
    form. The group of the base form has standard normal levels, the group of the other form
    has mean 0.5 and standard deviation 1.2, so ``A = 1.2`` and ``B = 0.5``. Each form is
    fitted on its own. The table of the methods page uses ``n_samples=300``.
    """
    return summarise(
        *recovery_samples(n_people, range(n_samples), seed=seed, n_bootstrap=n_bootstrap)
    )


def test_the_line_comes_back_and_the_intervals_cover_near_their_level() -> None:
    result = recovery(400, n_samples=16)
    assert result.not_used == 0.0
    assert np.all(np.abs(result.bias_slope) < 0.1)
    assert np.all(np.abs(result.bias_intercept) < 0.1)
    assert np.all(result.se_slope / result.sd_slope > 0.6)
    assert np.all(result.se_slope / result.sd_slope < 1.6)
    assert np.all(result.coverage_slope >= 0.83)
    assert np.all(result.coverage_intercept >= 0.83)
    assert 0.8 < result.drift_z_sd < 1.2


# Common people: a long base form and a short other form, with known item parameters.
PEOPLE_SLOPE, PEOPLE_INTERCEPT = 0.8, 0.3


def _people_forms(n_other_items: int = 12) -> tuple[GradedItems, GradedItems]:
    rng = np.random.default_rng(11)

    def items(n_items: int) -> GradedItems:
        return GradedItems(
            rng.uniform(1.0, 2.2, n_items),
            tuple(np.linspace(-1.6, 1.6, 4) + rng.uniform(-0.6, 0.6) for _ in range(n_items)),
            tuple(np.arange(5.0) for _ in range(n_items)),
        )

    return items(30), _on_other_scale(items(n_other_items), PEOPLE_SLOPE, PEOPLE_INTERCEPT)


def _two_levels(
    rng: np.random.Generator, n_people: int, method: str = "ml", n_other_items: int = 12
) -> tuple[PersonLevels, PersonLevels]:
    """Return the levels of the same people on both forms, from simulated answers."""
    base_items, other_items = _people_forms(n_other_items)
    theta = 0.2 + 0.9 * rng.standard_normal(n_people)
    seeds = rng.integers(0, 2**31, 2)
    base = simulate_answers(base_items, theta, seed=int(seeds[0]))
    other = simulate_answers(
        other_items, (theta - PEOPLE_INTERCEPT) / PEOPLE_SLOPE, seed=int(seeds[1])
    )
    return (
        score_graded_response(base_items, base, method=method),  # pyright: ignore[reportArgumentType]
        score_graded_response(other_items, other, method=method),  # pyright: ignore[reportArgumentType]
    )


def test_the_common_person_link_of_a_case_computed_by_hand() -> None:
    # Levels x = (0, 1, 2, 3) and y = (0, 2, 4, 6): the variances are 5/3 and 20/3.
    # Without correction A = sqrt(1/4) = 1/2 and B = 1.5 - 3/2 = 0. With squared errors of
    # 2/3 on x and 8/3 on y the variances of the true levels are 1 and 4: again A = 1/2,
    # and the reliabilities are 1 / (5/3) = 0.6 on both forms.
    count = np.full(4, 5)
    x = PersonLevels(np.arange(4.0), np.full(4, math.sqrt(2.0 / 3.0)), "ml", count)
    y = PersonLevels(2.0 * np.arange(4.0), np.full(4, math.sqrt(8.0 / 3.0)), "ml", count)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        link = link_common_people(x, y)
    assert any("4 people is under 100" in text for text in link.cautions)
    assert (link.slope, link.intercept) == pytest.approx((0.5, 0.0), abs=1e-12)
    assert (link.base_reliability, link.other_reliability) == pytest.approx((0.6, 0.6))
    assert link.correlation == pytest.approx(1.0)
    assert link.disattenuated_correlation == pytest.approx(1.0 / 0.6)
    assert link.corrected and link.n == 4 and link.n_dropped == 0
    # A less precise other form: its true variance is 20/3 - 14/3 = 2, so A = sqrt(1/2).
    vague = PersonLevels(y.level, np.full(4, math.sqrt(14.0 / 3.0)), "ml", count)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corrected = link_common_people(x, vague)
        plain = link_common_people(x, vague, correct=False)
    assert corrected.slope == pytest.approx(math.sqrt(0.5))
    assert corrected.intercept == pytest.approx(1.5 - 3.0 * math.sqrt(0.5))
    assert corrected.slope_uncorrected == pytest.approx(0.5)
    assert (plain.slope, plain.intercept) == pytest.approx((0.5, 0.0), abs=1e-12)
    assert math.isnan(plain.base_reliability) and not plain.corrected
    assert any("not corrected" in text for text in plain.cautions)


@dataclass(frozen=True, slots=True)
class PeopleRecovery:
    """How well the common-person link gives back a known line over simulated samples."""

    bias_slope: float
    bias_intercept: float
    bias_slope_uncorrected: float
    coverage_slope: float
    coverage_intercept: float
    se_over_sd_slope: float
    dropped: float  # mean share of people left out
    other_reliability: float  # mean reliability of the levels of the other form


def people_recovery(
    n_people: int, *, n_samples: int, n_other_items: int = 12, seed: int = 29
) -> PeopleRecovery:
    """Return the bias and the coverage at 95% of the common-person link over samples.

    The same people (levels with mean 0.2 and standard deviation 0.9 on the base scale)
    answer a base form of 30 items and another form of ``n_other_items`` items with 5
    categories. The item
    parameters are known. Levels by maximum likelihood. ``A = 0.8`` and ``B = 0.3``. The
    methods page uses ``n_samples=300``.
    """
    rows: list[tuple[float, ...]] = []
    for sample in range(n_samples):
        rng = np.random.default_rng([seed, n_people, sample])
        base, other = _two_levels(rng, n_people, n_other_items=n_other_items)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            link = link_common_people(base, other, n_replicates=400, seed=sample)
        rows.append(
            (
                link.slope - PEOPLE_SLOPE,
                link.intercept - PEOPLE_INTERCEPT,
                link.slope_uncorrected - PEOPLE_SLOPE,
                float(abs(link.slope - PEOPLE_SLOPE) <= Z95 * link.slope_se),
                float(abs(link.intercept - PEOPLE_INTERCEPT) <= Z95 * link.intercept_se),
                link.slope_se,
                link.n_dropped / n_people,
                link.other_reliability,
            )
        )
    table = np.array(rows)
    means = table.mean(axis=0)
    return PeopleRecovery(
        bias_slope=float(means[0]),
        bias_intercept=float(means[1]),
        bias_slope_uncorrected=float(means[2]),
        coverage_slope=float(means[3]),
        coverage_intercept=float(means[4]),
        se_over_sd_slope=float(means[5] / table[:, 0].std(ddof=1)),
        dropped=float(means[6]),
        other_reliability=float(means[7]),
    )


def test_the_common_person_line_comes_back_only_with_the_correction() -> None:
    result = people_recovery(300, n_samples=16)
    assert abs(result.bias_slope) < 0.03
    assert abs(result.bias_intercept) < 0.03
    # The short other form has more error, so the plain ratio of standard deviations is low.
    assert result.bias_slope_uncorrected < -0.03
    assert result.coverage_slope >= 0.85
    assert result.coverage_intercept >= 0.85
    assert 0.7 < result.se_over_sd_slope < 1.4


def test_people_with_no_finite_level_are_left_out_with_a_warning() -> None:
    base, other = _two_levels(np.random.default_rng(2), 300)
    level = base.level.copy()
    level[:3] = (math.inf, -math.inf, math.nan)
    holed = PersonLevels(level, base.se, "ml", base.n_answered)
    with pytest.warns(ScaleLinkWarning, match="are left out"):
        link = link_common_people(holed, other)
    assert link.n_dropped >= 3 and link.n == 300 - link.n_dropped
    assert link.error == "bootstrap" and link.n_replicates == 2000
    assert 0.9 < link.disattenuated_correlation < 1.1
    assert link.base_reliability > link.other_reliability
    moved = link.transform_levels(other)
    assert moved.level.shape == (300,)
    assert "no effect of order" in link.assumption


def test_common_people_that_cannot_be_linked_are_refused() -> None:
    base, other = _two_levels(np.random.default_rng(4), 120)
    eap = _two_levels(np.random.default_rng(4), 120, "eap")
    with pytest.raises(ValueError, match='needs method="ml"'):
        link_common_people(eap[0], other)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert link_common_people(*eap, correct=False).corrected is False
    with pytest.raises(ValueError, match="same people"):
        link_common_people(
            base, PersonLevels(other.level[:5], other.se[:5], "ml", other.n_answered[:5])
        )
    with pytest.raises(ValueError, match="n_replicates"):
        link_common_people(base, other, n_replicates=2)
    mirrored = PersonLevels(-other.level, other.se, "ml", other.n_answered)
    with pytest.raises(UnfittableInput, match="correlation of the two levels"):
        link_common_people(base, mirrored)
    vague = PersonLevels(other.level, other.se * 20.0, "ml", other.n_answered)
    with pytest.raises(UnfittableInput, match="at or above their variance"):
        link_common_people(base, vague)
    few = PersonLevels(base.level[:2], base.se[:2], "ml", base.n_answered[:2])
    with pytest.raises(UnfittableInput, match="at least 3 people"):
        link_common_people(
            few, PersonLevels(other.level[:2], other.se[:2], "ml", other.n_answered[:2])
        )
    flat = PersonLevels(np.zeros(120), base.se, "ml", base.n_answered)
    with pytest.raises(UnfittableInput, match="all equal"):
        link_common_people(flat, other)
