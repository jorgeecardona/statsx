import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

from statsx import irt as module
from statsx.errors import UnfittableInput
from statsx.evals import Responses, fit_rasch
from statsx.irt import (
    MAX_DISCRIMINATION,
    MAX_THRESHOLD,
    EmptyCategoryWarning,
    GradedItems,
    GradedResponseFit,
    GradedResponseFitError,
    ItemBoundaryWarning,
    PersonMethod,
    fit_graded_response,
    score_graded_response,
)
from statsx.reliability import ItemDirectionWarning, SmallSampleWarning

Floats = npt.NDArray[np.float64]
Z95 = NormalDist().inv_cdf(0.975)

# Four items with 2, 3, 4 and 3 categories.
SLOPES = (1.2, 0.7, 2.0, 1.5)
CUTS = ((0.0,), (-1.0, 0.8), (-1.2, 0.0, 1.1), (-0.5, 0.6))

# Log-likelihood of ``_mixed(7, 60)`` (60 people, 19 missing answers) at fixed parameters, by
# ``scipy.integrate.quad`` over the level, person by person (relative tolerance 1e-12). scipy is
# not a dependency: the values are stored here.
BY_ADAPTIVE_INTEGRATION = {
    "usual": (SLOPES, CUTS, -223.72262380559877),
    "steep": ((4.0, 0.7, 6.0, 3.0), CUTS, -255.76916006794323),
    "bound": ((10.0, 0.7, 10.0, 3.0), CUTS, -305.1522335757462),
    "reverse": (
        (1.2, -0.7, 2.0, 1.5),
        ((0.0,), (0.8, -1.0), (-1.2, 0.0, 1.1), (-0.5, 0.6)),
        -234.82969106856416,
    ),
}
# Maximum of the likelihood of ``_mixed(11, 400)`` (399 people, 148 missing answers) by
# ``scipy.optimize.minimize`` (BFGS, then Nelder-Mead, 3 starts, all at the same value) on a
# likelihood written a second time with 161 Gauss-Hermite points.
SECOND_OPTIMISER_SLOPES = (1.270699, 0.770746, 2.100828, 1.234529)
SECOND_OPTIMISER_CUTS = (
    (-0.032161,),
    (-1.06776, 0.782263),
    (-1.093512, -0.058982, 1.077498),
    (-0.645842, 0.596722),
)
SECOND_OPTIMISER_LOG_LIKELIHOOD = -1470.5909394400892

# Five items with 4 categories: the items of the recovery simulation.
RECOVERY_SLOPES = (0.8, 1.2, 1.6, 2.0, 1.0)
RECOVERY_CUTS = tuple((-1.2 + shift, shift, 1.2 + shift) for shift in (-0.4, -0.2, 0.0, 0.2, 0.4))


def _simulate(
    rng: np.random.Generator,
    n_people: int,
    slopes: tuple[float, ...],
    cuts: tuple[tuple[float, ...], ...],
) -> tuple[Floats, Floats]:
    """Return answers drawn from the model, and the level of each person."""
    theta = rng.standard_normal(n_people)
    answers = np.empty((n_people, len(slopes)))
    for item, (slope, thresholds) in enumerate(zip(slopes, cuts, strict=True)):
        at_least = 1.0 / (1.0 + np.exp(-slope * (theta[:, None] - np.array(thresholds)[None, :])))
        answers[:, item] = (rng.random(n_people)[:, None] < at_least).sum(axis=1)
    return answers, theta


def _mixed(seed: int, n_people: int) -> Floats:
    """Return answers to the four mixed items with a tenth of them missing."""
    rng = np.random.default_rng(seed)
    answers, _ = _simulate(rng, n_people, SLOPES, CUTS)
    answers[rng.random(answers.shape) < 0.1] = np.nan
    return answers[~np.isnan(answers).all(axis=1)]


def _quiet(answers: npt.ArrayLike, **settings: int) -> GradedResponseFit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_graded_response(answers, **settings)


def _items(slopes: tuple[float, ...], cuts: tuple[tuple[float, ...], ...]) -> GradedItems:
    thresholds = tuple(np.array(c) for c in cuts)
    return GradedItems(
        np.array(slopes), thresholds, tuple(np.arange(c.size + 1.0) for c in thresholds)
    )


def _log_likelihood(answers: Floats, parameters: Floats, n_nodes: int = 101) -> float:
    """Return the marginal log-likelihood, written a second time.

    One person at a time, with Gauss-Hermite points in place of the equally spaced grid.
    ``parameters`` holds the discrimination and then the thresholds of each item; the
    number of thresholds of an item is its largest answer.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()
    sizes = [int(np.nanmax(column)) for column in answers.T]
    total = 0.0
    for row in answers:
        likelihood = np.ones(nodes.size)
        place = 0
        for answer, size in zip(row.tolist(), sizes, strict=True):
            slope, cuts = parameters[place], parameters[place + 1 : place + 1 + size]
            place += 1 + size
            if math.isnan(answer):
                continue
            k = int(answer)
            above = 1.0 if k == 0 else 1.0 / (1.0 + np.exp(-slope * (nodes - cuts[k - 1])))
            below = 0.0 if k == size else 1.0 / (1.0 + np.exp(-slope * (nodes - cuts[k])))
            likelihood = likelihood * (above - below)
        total += math.log(float(likelihood @ weights))
    return total


@pytest.fixture(scope="module")
def mixed() -> tuple[Floats, GradedResponseFit]:
    answers = _mixed(11, 400)
    return answers, _quiet(answers)


@pytest.fixture(scope="module")
def graded() -> tuple[Floats, Floats, GradedResponseFit]:
    answers, theta = _simulate(np.random.default_rng(5), 600, RECOVERY_SLOPES, RECOVERY_CUTS)
    return answers, theta, _quiet(answers)


@pytest.mark.parametrize("case", sorted(BY_ADAPTIVE_INTEGRATION))
def test_the_log_likelihood_on_the_grid_equals_adaptive_integration(case: str) -> None:
    slopes, cuts, expected = BY_ADAPTIVE_INTEGRATION[case]
    answers = _mixed(7, 60)
    assert answers.shape == (60, 4)
    assert int(np.isnan(answers).sum()) == 19
    items = _items(slopes, cuts)
    data = module._indicators(answers, items.categories)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    vector = module._vector(items)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    value, _ = module._posterior(vector, data, module._grid(121))  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert value == pytest.approx(expected, abs=5e-6)
    if case != "bound":
        coarse, _ = module._posterior(vector, data, module._grid(61))  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        assert coarse == pytest.approx(expected, abs=5e-6)


def test_the_estimate_matches_a_second_optimiser(
    mixed: tuple[Floats, GradedResponseFit],
) -> None:
    answers, fit = mixed
    assert answers.shape == (399, 4)
    assert fit.n_missing == 148
    assert fit.items.discrimination == pytest.approx(SECOND_OPTIMISER_SLOPES, abs=2e-5)
    for cuts, expected in zip(fit.items.thresholds, SECOND_OPTIMISER_CUTS, strict=True):
        assert cuts == pytest.approx(expected, abs=2e-5)
    assert fit.log_likelihood == pytest.approx(SECOND_OPTIMISER_LOG_LIKELIHOOD, abs=1e-6)
    assert fit.log_likelihood == pytest.approx(_log_likelihood(answers, fit.parameters), abs=1e-6)
    assert fit.max_gradient < 1e-6


def test_no_nearby_parameters_have_a_higher_likelihood(
    mixed: tuple[Floats, GradedResponseFit],
) -> None:
    answers, fit = mixed
    best = _log_likelihood(answers, fit.parameters)
    rng = np.random.default_rng(0)
    for _ in range(60):
        other = fit.parameters + rng.normal(0.0, 0.05, fit.parameters.size)
        assert _log_likelihood(answers, other) <= best + 1e-9


def test_the_gradient_matches_differences_of_the_log_likelihood() -> None:
    answers = _mixed(7, 60)
    items = _items((0.9, -0.6, 1.7, 1.1), ((0.2,), (0.9, -0.7), (-1.0, 0.1, 0.9), (-0.3, 0.8)))
    data = module._indicators(answers, items.categories)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    grid = module._grid(121)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    x = module._vector(items)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    _, weights = module._posterior(x, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    gradient = module._gradient(x, weights, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    hessian, scores = module._hessian(x, weights, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert scores.sum(axis=0) == pytest.approx(gradient, abs=1e-10)
    width = 1e-6
    for j in range(x.size):
        above, below = x.copy(), x.copy()
        above[j] += width
        below[j] -= width
        up, up_weights = module._posterior(above, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        down, down_weights = module._posterior(below, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        assert gradient[j] == pytest.approx((up - down) / (2 * width), rel=1e-6, abs=1e-6)
        slope = (
            module._gradient(above, up_weights, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            - module._gradient(below, down_weights, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        ) / (2 * width)
        assert hessian[:, j] == pytest.approx(slope, rel=1e-6, abs=1e-6)


def test_the_covariance_is_the_inverse_of_the_curvature_of_a_second_likelihood() -> None:
    answers = _mixed(12, 150)
    fit = _quiet(answers)
    centre, size, width = fit.parameters, fit.parameters.size, 2e-3
    curvature = np.empty((size, size))

    def at(i: int, j: int, di: float, dj: float) -> float:
        point = centre.copy()
        point[i] += di * width
        point[j] += dj * width
        return _log_likelihood(answers, point, n_nodes=41)

    middle = at(0, 0, 0.0, 0.0)
    for i in range(size):
        curvature[i, i] = (at(i, i, 1.0, 0.0) - 2 * middle + at(i, i, -1.0, 0.0)) / width**2
        for j in range(i):
            mixed_difference = (
                at(i, j, 1.0, 1.0)
                - at(i, j, 1.0, -1.0)
                - at(i, j, -1.0, 1.0)
                + at(i, j, -1.0, -1.0)
            ) / (4 * width**2)
            curvature[i, j] = curvature[j, i] = mixed_difference
    expected = np.linalg.inv(-curvature)
    assert fit.covariance == pytest.approx(expected, rel=1e-2, abs=2e-4)
    errors = np.sqrt(np.diag(fit.covariance))
    assert fit.discrimination_se[2] == errors[5]
    assert fit.thresholds_se[2] == pytest.approx(errors[6:9])
    assert fit.parameter_names[5:9] == ("a[2]", "b[2,0]", "b[2,1]", "b[2,2]")


def test_the_cross_product_of_the_scores_is_near_the_observed_information() -> None:
    answers, _ = _simulate(np.random.default_rng(2), 4000, RECOVERY_SLOPES, RECOVERY_CUTS)
    items = _items(RECOVERY_SLOPES, RECOVERY_CUTS)
    data = module._indicators(answers, items.categories)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    grid = module._grid(121)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    x = module._vector(items)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    _, weights = module._posterior(x, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    hessian, scores = module._hessian(x, weights, data, grid)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    observed, crossed = np.diag(-hessian), np.diag(scores.T @ scores)
    assert crossed == pytest.approx(observed, rel=0.15)


def test_two_categories_give_the_two_parameter_logistic_model() -> None:
    slopes = (0.8, 1.4, 2.0, 1.1, 1.6)
    cuts = ((-1.0,), (-0.3,), (0.2,), (0.7,), (1.2,))
    answers, _ = _simulate(np.random.default_rng(4), 800, slopes, cuts)
    fit = _quiet(answers)
    nodes, weights = np.polynomial.hermite_e.hermegauss(101)
    weights = weights / weights.sum()

    def two_parameter(a: Floats, b: Floats) -> float:
        chance = 1.0 / (1.0 + np.exp(-a[None, :] * (nodes[:, None] - b[None, :])))
        yes, no = np.log(np.maximum(chance, 1e-300)), np.log(np.maximum(1.0 - chance, 1e-300))
        logs = answers @ yes.T + (1.0 - answers) @ no.T
        return float(np.sum(np.log(np.exp(logs) @ weights)))

    a = fit.items.discrimination
    b = np.array([float(c[0]) for c in fit.items.thresholds])
    best = two_parameter(a, b)
    assert fit.log_likelihood == pytest.approx(best, abs=1e-6)
    for item in range(5):
        for shift in (-0.02, 0.02):
            moved_a, moved_b = a.copy(), b.copy()
            moved_a[item] += shift
            assert two_parameter(moved_a, b) < best
            moved_b[item] += shift
            assert two_parameter(a, moved_b) < best
    assert np.abs(a - np.array(slopes)).max() < 0.5
    assert fit.n_parameters == 10


def test_equal_discriminations_give_the_order_of_the_rasch_difficulties() -> None:
    cuts = tuple((b,) for b in (-1.5, -0.8, -0.2, 0.3, 0.9, 1.6))
    answers, _ = _simulate(np.random.default_rng(6), 500, (1.0,) * 6, cuts)
    fit = _quiet(answers)
    people, items = np.indices(answers.shape)
    rasch = fit_rasch(
        Responses.from_long(
            [f"p{p}" for p in people.ravel()], [f"i{i}" for i in items.ravel()], answers.ravel()
        )
    )
    # A Rasch difficulty is ``a * b`` in logits. The Rasch fit estimates one ability per
    # person with a prior, so the two agree in order and nearly in size, not exactly.
    intercepts = fit.items.discrimination * np.array([float(c[0]) for c in fit.items.thresholds])
    assert float(np.corrcoef(intercepts, rasch.difficulty)[0, 1]) > 0.99
    centred = rasch.difficulty - rasch.difficulty.mean()
    assert np.abs(intercepts - intercepts.mean() - centred).max() < 0.5


def test_many_people_give_back_the_parameters() -> None:
    answers, theta = _simulate(np.random.default_rng(1), 4000, RECOVERY_SLOPES, RECOVERY_CUTS)
    fit = _quiet(answers)
    truth = np.concatenate(
        [[slope, *cuts] for slope, cuts in zip(RECOVERY_SLOPES, RECOVERY_CUTS, strict=True)]
    )
    errors = np.sqrt(np.diag(fit.covariance))
    assert np.abs(fit.parameters - truth).max() < 0.2
    assert np.all(np.abs(fit.parameters - truth) < 4 * errors)
    assert float(np.corrcoef(fit.people.level, theta)[0, 1]) > 0.8
    inside = np.abs(fit.people.level - theta) <= Z95 * fit.people.se
    assert 0.93 <= float(inside.mean()) <= 0.97


def test_missing_answers_are_skipped_and_the_parameters_come_back() -> None:
    rng = np.random.default_rng(8)
    answers, _ = _simulate(rng, 3000, RECOVERY_SLOPES, RECOVERY_CUTS)
    answers[rng.random(answers.shape) < 0.25] = np.nan
    answers = answers[~np.isnan(answers).all(axis=1)]
    fit = _quiet(answers)
    truth = np.concatenate(
        [[slope, *cuts] for slope, cuts in zip(RECOVERY_SLOPES, RECOVERY_CUTS, strict=True)]
    )
    assert np.all(np.abs(fit.parameters - truth) < 4 * np.sqrt(np.diag(fit.covariance)))
    assert fit.n_missing == int(np.isnan(answers).sum())
    assert "missing at random" in fit.assumption
    assert fit.people.n_answered.tolist() == np.sum(~np.isnan(answers), axis=1).tolist()


@pytest.mark.parametrize("method", ["eap", "map", "ml"])
def test_a_missing_answer_scores_like_a_test_without_that_item(method: PersonMethod) -> None:
    items = _items(SLOPES, CUTS)
    shorter = GradedItems(items.discrimination[1:], items.thresholds[1:], items.categories[1:])
    answers = np.array([[np.nan, 1.0, 2.0, 0.0], [np.nan, 2.0, 3.0, 1.0]])
    with_missing = score_graded_response(items, answers, method=method)
    without = score_graded_response(shorter, answers[:, 1:], method=method)
    assert with_missing.level == pytest.approx(without.level, abs=1e-12)
    assert with_missing.se == pytest.approx(without.se, abs=1e-12)
    assert with_missing.n_answered.tolist() == [3, 3]


def test_the_thresholds_are_in_order_and_the_probabilities_sum_to_one(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    _, _, fit = graded
    theta = np.linspace(-5.0, 5.0, 41)
    for item in range(fit.items.n_items):
        assert np.all(np.diff(fit.items.thresholds[item]) > 0.0)
        chance = fit.items.category_probabilities(item, theta)
        assert chance.shape == (41, 4)
        assert np.all(chance > 0.0)
        assert chance.sum(axis=1) == pytest.approx(1.0, abs=1e-12)
        at_least = fit.items.cumulative_probabilities(item, theta)
        assert np.all(np.diff(at_least, axis=1) < 0.0)
        assert np.all(np.diff(at_least, axis=0) > 0.0)
        assert at_least[:, 0] == pytest.approx(1.0 - chance[:, 0])
        # The chance of the answer at or above k is one half at threshold k.
        cuts = fit.items.thresholds[item]
        assert np.diag(fit.items.cumulative_probabilities(item, cuts)) == pytest.approx(0.5)
    expected = fit.items.expected_answers(theta)
    by_hand = fit.items.category_probabilities(2, theta) @ np.arange(4.0)
    assert expected[:, 2] == pytest.approx(by_hand)
    assert np.all(np.diff(expected, axis=0) > 0.0)


def test_the_information_is_the_squared_slope_over_the_probability() -> None:
    items = _items(SLOPES, CUTS)
    theta = np.linspace(-3.0, 3.0, 13)
    width = 1e-5
    information = items.information(theta)
    assert information.shape == (13, 4)
    for item in range(4):
        slope = (
            items.category_probabilities(item, theta + width)
            - items.category_probabilities(item, theta - width)
        ) / (2 * width)
        by_hand = np.sum(slope**2 / items.category_probabilities(item, theta), axis=1)
        assert information[:, item] == pytest.approx(by_hand, rel=1e-7)
    # With two categories: a^2 p (1 - p).
    chance = items.category_probabilities(0, theta)[:, 1]
    assert information[:, 0] == pytest.approx(SLOPES[0] ** 2 * chance * (1.0 - chance))


def test_the_levels_of_people_match_a_search_over_a_fine_grid(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, fit = graded
    some = answers[:40]
    fine = np.linspace(-9.0, 9.0, 18001)
    logs = np.zeros((40, fine.size))
    for item in range(5):
        chance = np.log(fit.items.category_probabilities(item, fine))
        logs += chance[:, some[:, item].astype(np.intp)].T
    posterior = logs - fine**2 / 2.0
    density = np.exp(posterior - posterior.max(axis=1, keepdims=True))
    density /= density.sum(axis=1, keepdims=True)
    mean = density @ fine
    spread = np.sqrt(density @ fine**2 - mean**2)

    eap = score_graded_response(fit.items, some)
    assert eap.level == pytest.approx(mean, abs=1e-6)
    assert eap.se == pytest.approx(spread, abs=1e-6)
    assert eap.level == pytest.approx(fit.people.level[:40], abs=1e-12)
    assert eap.se == pytest.approx(fit.people.se[:40], abs=1e-12)

    posterior_mode = score_graded_response(fit.items, some, method="map")
    assert posterior_mode.level == pytest.approx(fine[posterior.argmax(axis=1)], abs=1e-3)
    total = fit.items.information(posterior_mode.level).sum(axis=1)
    assert posterior_mode.se == pytest.approx(1.0 / np.sqrt(total + 1.0))

    likelihood_mode = score_graded_response(fit.items, some, method="ml")
    finite = np.isfinite(likelihood_mode.level)
    ends = (some == 0).all(axis=1) | (some == 3).all(axis=1)
    assert finite.tolist() == (~ends).tolist()
    assert 0 < int(finite.sum()) < 40
    assert likelihood_mode.level[finite] == pytest.approx(
        fine[logs.argmax(axis=1)][finite], abs=1e-3
    )
    total = fit.items.information(likelihood_mode.level[finite]).sum(axis=1)
    assert likelihood_mode.se[finite] == pytest.approx(1.0 / np.sqrt(total))
    assert np.all(np.isinf(likelihood_mode.se[~finite]))


def test_answers_all_at_one_end_have_no_finite_maximum_likelihood_level() -> None:
    items = _items((1.2, -0.7, 2.0, 1.5), ((0.0,), (0.8, -1.0), (-1.2, 0.0, 1.1), (-0.5, 0.6)))
    # Item 1 has a negative discrimination: its lowest answer is at the high end.
    answers = np.array([[1, 0, 3, 2], [0, 2, 0, 0], [1, np.nan, 3, 2], [1, 2, 3, 2]], dtype=float)
    levels = score_graded_response(items, answers, method="ml")
    assert levels.level[:3].tolist() == [np.inf, -np.inf, np.inf]
    assert math.isfinite(levels.level[3])
    for method in ("eap", "map"):
        assert np.all(np.isfinite(score_graded_response(items, answers, method=method).level))


def test_a_person_with_no_answer_has_the_prior_or_no_level() -> None:
    items = _items(SLOPES, CUTS)
    nothing = np.full((1, 4), np.nan)
    prior = score_graded_response(items, nothing)
    assert prior.level == pytest.approx([0.0], abs=1e-12)
    assert prior.se == pytest.approx([1.0], abs=1e-6)
    likelihood = score_graded_response(items, nothing, method="ml")
    assert math.isnan(likelihood.level[0])
    assert math.isinf(likelihood.se[0])


def test_a_maximum_likelihood_level_beyond_the_range_searched_is_infinite() -> None:
    flat = GradedItems(
        np.array([0.02, 0.02, 0.02, 0.02]),
        tuple(np.array([-1.0, 1.0]) for _ in range(4)),
        tuple(np.arange(3.0) for _ in range(4)),
    )
    levels = score_graded_response(
        flat, np.array([[2.0, 2.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0]]), method="ml"
    )
    assert levels.level[0] == np.inf
    assert math.isinf(levels.se[0])
    assert levels.level[1] == pytest.approx(0.0, abs=1e-6)


def test_a_reversed_item_gives_the_mirror_parameters_and_a_warning(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, fit = graded
    reversed_answers = answers.copy()
    reversed_answers[:, 1] = 3 - reversed_answers[:, 1]
    with pytest.warns(ItemDirectionWarning, match=r"items \[1\]"):
        mirror = fit_graded_response(reversed_answers)
    assert mirror.log_likelihood == pytest.approx(fit.log_likelihood, abs=1e-8)
    assert mirror.items.discrimination[1] == pytest.approx(-fit.items.discrimination[1], abs=1e-6)
    assert mirror.items.thresholds[1] == pytest.approx(fit.items.thresholds[1][::-1], abs=1e-6)
    assert mirror.thresholds_se[1] == pytest.approx(fit.thresholds_se[1][::-1], abs=1e-6)
    assert mirror.people.level == pytest.approx(fit.people.level, abs=1e-6)


def test_reversing_every_item_keeps_the_sign_of_the_scale(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, fit = graded
    mirror = _quiet(3 - answers)
    assert np.all(mirror.items.discrimination > 0.0)
    assert mirror.items.discrimination == pytest.approx(fit.items.discrimination, abs=1e-6)
    assert mirror.people.level == pytest.approx(-fit.people.level, abs=1e-6)
    assert mirror.items.thresholds[0] == pytest.approx(-fit.items.thresholds[0][::-1], abs=1e-6)


def test_the_answer_values_and_the_order_of_people_do_not_change_the_fit(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, fit = graded
    relabelled = _quiet(answers[::-1] + 1)
    assert relabelled.parameters == pytest.approx(fit.parameters, abs=1e-7)
    assert relabelled.items.categories[0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert relabelled.people.level[::-1] == pytest.approx(fit.people.level, abs=1e-7)
    assert relabelled.empty_categories == ()


def test_a_value_nobody_chose_is_left_out_with_a_warning(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, _ = graded
    gap = answers.copy()
    gap[gap[:, 0] == 2, 0] = 3
    with pytest.warns(EmptyCategoryWarning, match=r"\(0, 2\.0\)"):
        fit = fit_graded_response(gap)
    assert fit.empty_categories == ((0, 2.0),)
    assert fit.items.categories[0].tolist() == [0.0, 1.0, 3.0]
    assert fit.items.thresholds[0].size == 2
    assert fit.n_parameters == 19
    assert fit.counts[0].sum() == 600
    with pytest.raises(ValueError, match="not among its categories"):
        score_graded_response(fit.items, answers[:5])


def test_two_copies_of_an_item_end_at_the_bound_with_a_warning(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, _ = graded
    copies = np.column_stack([answers[:300], answers[:300, 2]])
    with pytest.warns(ItemBoundaryWarning, match="held at the bound"):
        fit = fit_graded_response(copies)
    assert fit.discrimination_at_bound == (2, 5)
    assert fit.items.discrimination[[2, 5]].tolist() == [MAX_DISCRIMINATION, MAX_DISCRIMINATION]
    assert np.all(np.isnan(fit.discrimination_se[[2, 5]]))
    assert np.all(np.isnan(fit.thresholds_se[5]))
    assert np.all(np.isfinite(fit.discrimination_se[[0, 1, 3, 4]]))
    assert math.isnan(fit.discrimination_estimate(2).interval.lower)
    assert math.isfinite(fit.log_likelihood)
    assert any("held at the bound" in text for text in fit.cautions)


def test_an_item_of_noise_has_thresholds_out_of_range_and_a_warning(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, _ = graded
    noise = np.random.default_rng(3).integers(0, 3, 600)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fit_graded_response(np.column_stack([answers, noise]))
    assert ItemBoundaryWarning in [w.category for w in caught]
    assert fit.thresholds_out_of_range == (5,)
    assert float(np.abs(fit.items.thresholds[5]).max()) > MAX_THRESHOLD
    assert abs(float(fit.items.discrimination[5])) < 0.3
    assert float(fit.thresholds_se[5].max()) > 1.0


def test_few_people_give_a_warning(graded: tuple[Floats, Floats, GradedResponseFit]) -> None:
    answers, _, _ = graded
    with pytest.warns(SmallSampleWarning, match="150 people"):
        fit = fit_graded_response(answers[:150])
    assert fit.n_people == 150
    assert len(fit.cautions) == 1


def test_the_result_has_the_criteria_and_the_intervals(
    graded: tuple[Floats, Floats, GradedResponseFit],
) -> None:
    answers, _, fit = graded
    assert fit.cautions == ()
    assert fit.n_parameters == 20
    assert fit.parameters.shape == (20,)
    assert len(fit.parameter_names) == 20
    assert fit.aic == pytest.approx(-2 * fit.log_likelihood + 40)
    assert fit.bic == pytest.approx(-2 * fit.log_likelihood + 20 * math.log(600))
    assert [c.tolist() for c in fit.counts] == [
        [int(np.count_nonzero(answers[:, i] == k)) for k in range(4)] for i in range(5)
    ]
    assert fit.n_missing == 0
    assert "missing" not in fit.assumption
    slope = fit.discrimination_estimate(3)
    assert slope.estimate == fit.items.discrimination[3]
    assert slope.interval.upper - slope.estimate == pytest.approx(Z95 * fit.discrimination_se[3])
    assert slope.n == 600
    cut = fit.threshold_estimate(3, 2, level=0.9)
    assert cut.estimate == fit.items.thresholds[3][2]
    z90 = NormalDist().inv_cdf(0.95)
    assert cut.estimate - cut.interval.lower == pytest.approx(z90 * fit.thresholds_se[3][2])
    with pytest.raises(ValueError, match="item"):
        fit.discrimination_estimate(5)
    with pytest.raises(ValueError, match="threshold"):
        fit.threshold_estimate(0, 3)
    with pytest.raises(ValueError, match="level"):
        fit.threshold_estimate(0, 0, level=1.0)


def test_a_search_that_does_not_end_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_NEWTON_STEPS", 0)
    with pytest.raises(GradedResponseFitError, match="did not end at a maximum"):
        _quiet(_mixed(11, 400))


def test_data_that_cannot_be_fitted_are_refused() -> None:
    answers, _ = _simulate(np.random.default_rng(9), 300, RECOVERY_SLOPES, RECOVERY_CUTS)
    with pytest.raises(UnfittableInput, match="at least 3 items"):
        fit_graded_response(answers[:, :2])
    constant = answers.copy()
    constant[:, 4] = 1
    with pytest.raises(UnfittableInput, match=r"items \[4\] have fewer than 2"):
        fit_graded_response(constant)
    score = answers.copy()
    score[:, 0] = np.arange(300) % 12
    with pytest.raises(UnfittableInput, match=r"items \[0\] have more than 10"):
        fit_graded_response(score)
    assert _quiet(score, max_categories=12).items.n_categories[0] == 12
    silent = answers.copy()
    silent[7] = np.nan
    with pytest.raises(UnfittableInput, match="1 people have no answer"):
        fit_graded_response(silent)
    with pytest.raises(UnfittableInput, match="19 people for 20 parameters"):
        fit_graded_response(np.vstack([answers[:15], [[0] * 5, [1] * 5, [2] * 5, [3] * 5]]))


def test_bad_answers_and_settings_are_refused() -> None:
    answers, _ = _simulate(np.random.default_rng(9), 300, RECOVERY_SLOPES, RECOVERY_CUTS)
    with pytest.raises(ValueError, match="shape"):
        fit_graded_response(answers[:, 0])
    half = answers.copy()
    half[0, 0] = 1.5
    with pytest.raises(ValueError, match="whole numbers"):
        fit_graded_response(half)
    half[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        fit_graded_response(half)
    with pytest.raises(ValueError, match="max_categories"):
        fit_graded_response(answers, max_categories=1)
    with pytest.raises(ValueError, match="n_quadrature"):
        fit_graded_response(answers, n_quadrature=11)
    with pytest.raises(ValueError, match="max_iterations"):
        fit_graded_response(answers, max_iterations=0)
    items = _items(SLOPES, CUTS)
    with pytest.raises(ValueError, match="method"):
        score_graded_response(items, [[0, 0, 0, 0]], method="wle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="columns"):
        score_graded_response(items, [[0, 0, 0]])
    with pytest.raises(ValueError, match="not among its categories"):
        score_graded_response(items, [[2, 0, 0, 0]])
    with pytest.raises(ValueError, match="theta"):
        items.category_probabilities(0, [math.nan])
    with pytest.raises(ValueError, match="item must be"):
        items.category_probabilities(4, 0.0)


def test_item_parameters_that_are_not_a_model_are_refused() -> None:
    categories = (np.arange(3.0), np.arange(3.0))
    with pytest.raises(ValueError, match="in order"):
        GradedItems(np.array([1.0, 1.0]), (np.array([0.5, -0.5]), np.array([0.0, 1.0])), categories)
    with pytest.raises(ValueError, match="in order"):
        GradedItems(np.array([1.0, -1.0]), (np.array([0.0, 1.0]), np.array([0.0, 1.0])), categories)
    with pytest.raises(ValueError, match="not 0"):
        GradedItems(np.array([1.0, 0.0]), (np.array([0.0, 1.0]), np.array([0.0, 1.0])), categories)
    with pytest.raises(ValueError, match="one entry per item"):
        GradedItems(np.array([1.0]), (np.array([0.0, 1.0]), np.array([0.0, 1.0])), categories)
    with pytest.raises(ValueError, match="one more category"):
        GradedItems(np.array([1.0, 1.0]), (np.array([0.0]), np.array([0.0, 1.0])), categories)


@dataclass(frozen=True, slots=True)
class Recovery:
    """How well the fit gives back known parameters over simulated samples."""

    bias_discrimination: float  # largest size of the mean error of a discrimination
    bias_threshold: float  # the same for a threshold
    coverage_discrimination: float  # share of the 95% intervals with the true value
    coverage_threshold: float
    coverage_level: float  # share of people with the true level within 1.96 errors (EAP)
    not_used: float  # share of samples refused, at the bound or with an empty category


def recovery(n_people: int, *, n_samples: int, seed: int = 26) -> Recovery:
    """Return the bias and the coverage at 95% over samples drawn from the model.

    Five items with 4 categories, discriminations 0.8 to 2.0, thresholds from -1.6 to 1.6,
    standard normal levels. The table of the module notes uses ``n_samples=300``.
    """
    rng = np.random.default_rng(seed)
    truth = np.concatenate(
        [[slope, *cuts] for slope, cuts in zip(RECOVERY_SLOPES, RECOVERY_CUTS, strict=True)]
    )
    slope_places = np.arange(truth.size) % 4 == 0
    estimates: list[Floats] = []
    inside: list[npt.NDArray[np.bool_]] = []
    level_inside: list[float] = []
    for _ in range(n_samples):
        answers, theta = _simulate(rng, n_people, RECOVERY_SLOPES, RECOVERY_CUTS)
        try:
            fit = _quiet(answers)
        except (UnfittableInput, GradedResponseFitError):
            continue
        if fit.discrimination_at_bound or fit.empty_categories or fit.n_parameters != truth.size:
            continue
        estimates.append(fit.parameters)
        inside.append(np.abs(fit.parameters - truth) <= Z95 * np.sqrt(np.diag(fit.covariance)))
        level_inside.append(float(np.mean(np.abs(fit.people.level - theta) <= Z95 * fit.people.se)))
    bias = np.abs(np.mean(estimates, axis=0) - truth)
    covered = np.mean(inside, axis=0)
    return Recovery(
        bias_discrimination=float(bias[slope_places].max()),
        bias_threshold=float(bias[~slope_places].max()),
        coverage_discrimination=float(covered[slope_places].mean()),
        coverage_threshold=float(covered[~slope_places].mean()),
        coverage_level=float(np.mean(level_inside)),
        not_used=1.0 - len(estimates) / n_samples,
    )


def test_the_parameters_come_back_and_the_intervals_cover_near_their_level() -> None:
    result = recovery(300, n_samples=30)
    assert result.not_used == 0.0
    assert result.bias_discrimination < 0.15
    assert result.bias_threshold < 0.2
    assert 0.88 <= result.coverage_discrimination <= 1.0
    assert 0.88 <= result.coverage_threshold <= 1.0
    assert 0.93 <= result.coverage_level <= 0.97
