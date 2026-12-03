import itertools
import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

from statsx.irt import GradedItems, PersonLevels, PersonMethod, score_graded_response
from statsx.personfit import (
    EstimatedLevelWarning,
    GuttmanErrors,
    ItemSteps,
    PersonFit,
    guttman_errors,
    person_fit_bootstrap,
    person_fit_lz,
    person_fit_lz_star,
    simulate_answers,
)

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
LN2 = math.log(2.0)

# At level 0 the yes/no item has the probabilities (1/2, 1/2) and the item with three
# categories has (1/4, 1/2, 1/4): the cumulative curves are sigmoid(ln 3) = 3/4 and 1/4.
HALVES = GradedItems(
    np.array([1.0, 1.0, 1.0]),
    (np.array([0.0]), np.array([0.0]), np.array([-math.log(3.0), math.log(3.0)])),
    (np.arange(2.0), np.arange(2.0), np.arange(3.0)),
)
# Three items with 2, 3 and 4 categories, for the sums over all answer patterns.
SMALL = GradedItems(
    np.array([1.3, 0.8, 1.7]),
    (np.array([0.3]), np.array([-0.9, 0.7]), np.array([-1.1, 0.1, 1.2])),
    (np.arange(2.0), np.arange(3.0), np.arange(4.0)),
)


def _test_items(n_items: int, *, n_categories: int = 5, seed: int = 3) -> GradedItems:
    """Return items with discriminations in 0.8 to 2.0 and thresholds spread around 0."""
    rng = np.random.default_rng(seed)
    slopes = rng.uniform(0.8, 2.0, n_items)
    cuts = tuple(
        np.linspace(-1.5, 1.5, n_categories - 1) + rng.uniform(-0.7, 0.7) for _ in range(n_items)
    )
    return GradedItems(slopes, cuts, tuple(np.arange(float(n_categories)) for _ in cuts))


def _quiet_lz(items: GradedItems, answers: Floats, levels: PersonLevels) -> PersonFit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EstimatedLevelWarning)
        return person_fit_lz(items, answers, levels)


def _patterns(items: GradedItems) -> Floats:
    """Return every answer pattern of the items, one per row."""
    return np.array(list(itertools.product(*(range(k) for k in items.n_categories))), dtype=float)


def _pattern_logs(items: GradedItems, patterns: Floats, level: float) -> Floats:
    """Return the log of the probability of each category chosen, shape (patterns, items)."""
    logs = np.empty(patterns.shape)
    for item in range(items.n_items):
        probability = items.category_probabilities(item, level)[0]
        logs[:, item] = np.log(probability[patterns[:, item].astype(int)])
    return logs


def test_lz_of_a_case_computed_by_hand() -> None:
    # Answers (1, ., 2) at level 0: l0 = ln(1/2) + ln(1/4) = -3 ln 2. The mean is
    # ln(1/2) + (1/2 ln(1/4) + 1/2 ln(1/2)) = -2.5 ln 2. The yes/no item adds no variance
    # (both logs are equal); the other adds (2 + 1/2 - 1.5^2) ln^2 2 = (ln 2 / 2)^2.
    # So lz = (-3 + 2.5) ln 2 / (ln 2 / 2) = -1, and for (0, ., 1) it is (-2 + 2.5) / 0.5 = 1.
    answers = np.array([[1.0, np.nan, 2.0], [0.0, np.nan, 1.0]])
    fit = person_fit_lz(HALVES, answers, 0.0)
    assert fit.statistic == pytest.approx([-1.0, 1.0], abs=1e-12)
    assert fit.log_likelihood == pytest.approx([-3.0 * LN2, -2.0 * LN2], abs=1e-12)
    assert fit.null_mean == pytest.approx([-2.5 * LN2] * 2, abs=1e-12)
    assert fit.null_variance == pytest.approx([(LN2 / 2.0) ** 2] * 2, abs=1e-12)
    assert fit.p_value == pytest.approx([NormalDist().cdf(-1.0), NormalDist().cdf(1.0)])
    assert fit.n_answered.tolist() == [2, 2]
    assert fit.has_missing.tolist() == [True, True]
    assert (fit.kind, fit.level_method, fit.p_value_method) == ("lz", "known", "normal")
    assert fit.n_replicates == 0
    assert fit.n_people == 2
    assert "true level" in fit.assumption


@pytest.mark.parametrize("level", [-1.4, 0.2, 2.1])
def test_the_null_mean_and_variance_equal_sums_over_all_answer_patterns(level: float) -> None:
    patterns = _patterns(SMALL)
    logs = _pattern_logs(SMALL, patterns, level).sum(axis=1)
    weight = np.exp(logs)
    assert float(weight.sum()) == pytest.approx(1.0)
    mean = float(weight @ logs)
    variance = float(weight @ (logs - mean) ** 2)
    fit = person_fit_lz(SMALL, patterns, level)
    assert fit.log_likelihood == pytest.approx(logs, abs=1e-12)
    assert fit.null_mean == pytest.approx(mean, abs=1e-12)
    assert fit.null_variance == pytest.approx(variance, abs=1e-12)
    assert fit.statistic == pytest.approx((logs - mean) / math.sqrt(variance), abs=1e-10)
    # Under the model lz has mean 0 and variance 1, exactly.
    assert float(weight @ fit.statistic) == pytest.approx(0.0, abs=1e-12)
    assert float(weight @ fit.statistic**2) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("method", ["ml", "map"])
def test_lz_star_equals_a_second_computation_over_all_answer_patterns(
    method: PersonMethod,
) -> None:
    """The weights ``ln P - c s`` are built from differences of the curves, pattern by pattern."""
    patterns = _patterns(SMALL)
    levels = score_graded_response(SMALL, patterns, method=method)
    fit = person_fit_lz_star(SMALL, patterns, levels)
    assert bool(np.any(fit.no_level)) == (method == "ml")
    step = 1e-5
    for person in np.flatnonzero(~fit.no_level).tolist():
        level = float(levels.level[person])
        logs = _pattern_logs(SMALL, patterns, level)
        slopes = (
            _pattern_logs(SMALL, patterns, level + step)
            - _pattern_logs(SMALL, patterns, level - step)
        ) / (2.0 * step)
        weight = np.exp(logs.sum(axis=1))
        # c: the mean derivative of the statistic over the Fisher information.
        drift = float(weight @ np.sum(logs * slopes, axis=1))
        information = float(weight @ slopes.sum(axis=1) ** 2)
        ratio = drift / information
        corrected = (logs - ratio * slopes).sum(axis=1)
        mean = float(weight @ corrected)
        variance = float(weight @ (corrected - mean) ** 2)
        start = -level if method == "map" else 0.0
        centred = float(logs[person].sum() - weight @ logs.sum(axis=1))
        expected = (centred + ratio * start) / math.sqrt(variance)
        assert fit.statistic[person] == pytest.approx(expected, abs=1e-6)
        assert fit.null_variance[person] == pytest.approx(variance, abs=1e-7)


def _two_parameter_items(n_items: int, seed: int) -> tuple[GradedItems, Floats, Floats]:
    rng = np.random.default_rng(seed)
    slopes = rng.uniform(0.7, 2.0, n_items)
    cuts = rng.uniform(-1.5, 1.5, n_items)
    items = GradedItems(
        slopes, tuple(np.array([b]) for b in cuts), tuple(np.arange(2.0) for _ in cuts)
    )
    return items, slopes, cuts


def test_two_categories_give_the_classic_lz() -> None:
    items, slopes, cuts = _two_parameter_items(12, 5)
    rng = np.random.default_rng(6)
    theta = rng.standard_normal(40)
    answers = simulate_answers(items, theta, seed=7)
    p = 1.0 / (1.0 + np.exp(-slopes[None, :] * (theta[:, None] - cuts[None, :])))
    q = 1.0 - p
    l0 = np.sum(answers * np.log(p) + (1.0 - answers) * np.log(q), axis=1)
    mean = np.sum(p * np.log(p) + q * np.log(q), axis=1)
    variance = np.sum(p * q * np.log(p / q) ** 2, axis=1)
    fit = person_fit_lz(items, answers, theta)
    assert fit.statistic == pytest.approx((l0 - mean) / np.sqrt(variance), abs=1e-10)


@pytest.mark.parametrize("method", ["ml", "map"])
def test_two_categories_give_the_lz_star_of_snijders_as_perfit_computes_it(
    method: PersonMethod,
) -> None:
    """The lines of ``lzstar`` of the R package PerFit (2PL, ``ML`` and ``BM``), in numpy."""
    items, slopes, cuts = _two_parameter_items(15, 8)
    answers = simulate_answers(items, np.random.default_rng(9).standard_normal(60), seed=10)
    levels = score_graded_response(items, answers, method=method)
    keep = np.isfinite(levels.level)
    ability = levels.level[keep, None]
    matrix = answers[keep]
    e = np.exp(slopes[None, :] * (ability - cuts[None, :]))
    p = 1.0 / (1.0 + 1.0 / e)
    q = 1.0 - p
    d1p = slopes[None, :] * e / (1.0 + e) ** 2
    ri = d1p / (p * q)
    r0 = 0.0 if method == "ml" else (0.0 - ability[:, 0]) / 1.0
    wi = np.log(p / q)
    wn = np.sum((matrix - p) * wi, axis=1)
    cn = np.sum(d1p * wi, axis=1) / np.sum(d1p * ri, axis=1)
    wi_tilde = wi - cn[:, None] * ri
    vwn = np.sum(wi_tilde**2 * p * q, axis=1)
    expected = (wn + cn * r0) / np.sqrt(vwn)
    fit = person_fit_lz_star(items, answers, levels)
    assert fit.statistic[keep] == pytest.approx(expected, abs=1e-8)
    assert bool(np.all(np.isnan(fit.statistic[~keep])))
    assert (fit.kind, fit.level_method) == ("lz_star", method)
    assert method in fit.assumption


def test_lz_star_equals_lz_when_the_correction_vanishes() -> None:
    # At level 0 the curves of HALVES are symmetric, so sum P s ln P = 0 and c = 0. The
    # answers (0, 1, 1) have a score of -1/2 + 1/2 + 0 = 0, so 0 is their maximum
    # likelihood level. By hand: l0 = -3 ln 2, mean -3.5 ln 2, sd ln 2 / 2, so lz = 1.
    answers = np.array([[0.0, 1.0, 1.0]])
    levels = score_graded_response(HALVES, answers, method="ml")
    assert levels.level == pytest.approx([0.0], abs=1e-9)
    star = person_fit_lz_star(HALVES, answers, levels)
    plain = _quiet_lz(HALVES, answers, levels)
    assert star.statistic == pytest.approx([1.0], abs=1e-9)
    assert plain.statistic == pytest.approx([1.0], abs=1e-9)
    assert star.null_variance == pytest.approx(plain.null_variance, abs=1e-12)


def test_lz_star_at_maximum_likelihood_levels_has_the_sign_of_lz_and_is_larger() -> None:
    items = _test_items(12)
    answers = simulate_answers(items, np.random.default_rng(2).standard_normal(300), seed=3)
    levels = score_graded_response(items, answers, method="ml")
    star = person_fit_lz_star(items, answers, levels)
    plain = _quiet_lz(items, answers, levels)
    seen = ~star.no_level
    assert bool(np.all(star.null_variance[seen] <= plain.null_variance[seen]))
    assert bool(np.all(np.sign(star.statistic[seen]) == np.sign(plain.statistic[seen])))
    assert bool(np.all(np.abs(star.statistic[seen]) >= np.abs(plain.statistic[seen])))
    # With "ml" the numerator is not moved: only the variance changes.
    assert star.null_mean[seen] == pytest.approx(plain.null_mean[seen])
    assert float(np.mean(star.null_variance[seen] < 0.95 * plain.null_variance[seen])) > 0.5


def test_under_the_model_lz_is_standard_normal_on_a_long_test() -> None:
    items = _test_items(60)
    theta = np.random.default_rng(11).standard_normal(3000)
    answers = simulate_answers(items, theta, seed=12)
    fit = person_fit_lz(items, answers, theta)
    assert float(np.mean(fit.statistic)) == pytest.approx(0.0, abs=0.06)
    assert float(np.std(fit.statistic)) == pytest.approx(1.0, abs=0.05)
    assert 0.035 <= float(np.mean(fit.flagged())) <= 0.075


def test_an_estimated_level_shrinks_lz_and_lz_star_gives_the_variance_back() -> None:
    items = _test_items(60)
    answers = simulate_answers(items, np.random.default_rng(13).standard_normal(1500), seed=14)
    for method in ("ml", "map"):
        levels = score_graded_response(items, answers, method=method)
        plain = _quiet_lz(items, answers, levels)
        star = person_fit_lz_star(items, answers, levels)
        assert float(np.nanstd(plain.statistic)) < 0.93
        assert float(np.nanstd(star.statistic)) == pytest.approx(1.0, abs=0.05)
        assert float(np.nanmean(star.statistic)) == pytest.approx(0.0, abs=0.12)
        assert float(np.mean(plain.flagged())) < float(np.mean(star.flagged()))
        assert 0.03 <= float(np.mean(star.flagged())) <= 0.07


def test_a_missing_answer_gives_the_statistic_of_a_test_without_that_item() -> None:
    items = _test_items(6)
    answers = simulate_answers(items, np.random.default_rng(15).standard_normal(50), seed=16)
    holed = answers.copy()
    holed[:, 2] = np.nan
    fewer = GradedItems(
        np.delete(items.discrimination, 2),
        tuple(c for i, c in enumerate(items.thresholds) if i != 2),
        tuple(c for i, c in enumerate(items.categories) if i != 2),
    )
    rest = np.delete(answers, 2, axis=1)
    known = person_fit_lz(items, holed, 0.3)
    assert known.statistic == pytest.approx(person_fit_lz(fewer, rest, 0.3).statistic)
    assert known.n_answered.tolist() == [5] * 50
    assert bool(np.all(known.has_missing))
    levels = score_graded_response(items, holed, method="map")
    star = person_fit_lz_star(items, holed, levels)
    other = person_fit_lz_star(fewer, rest, score_graded_response(fewer, rest, method="map"))
    assert star.statistic == pytest.approx(other.statistic)
    assert bool(np.all(other.has_missing == False))  # noqa: E712 (an array)
    errors = guttman_errors(holed, ItemSteps.from_answers(answers))
    steps = ItemSteps.from_answers(rest)
    assert errors.errors.tolist() == guttman_errors(rest, steps).errors.tolist()
    assert errors.max_errors.tolist() == guttman_errors(rest, steps).max_errors.tolist()


def test_answers_all_at_one_end_are_flagged_and_have_no_statistic_without_a_level() -> None:
    items = _test_items(5, n_categories=3)
    answers = np.array([[2.0] * 5, [0.0] * 5, [2.0, 1.0, 0.0, 1.0, 2.0], [np.nan] * 5])
    by_ml = score_graded_response(items, answers, method="ml")
    star = person_fit_lz_star(items, answers, by_ml)
    assert star.all_extreme.tolist() == [True, True, False, False]
    assert star.no_level.tolist() == [True, True, False, True]
    assert np.isnan(star.statistic).tolist() == [True, True, False, True]
    assert np.isnan(star.p_value).tolist() == [True, True, False, True]
    assert star.flagged().tolist() == [False, False, bool(star.p_value[2] < 0.05), False]
    by_map = score_graded_response(items, answers, method="map")
    kept = person_fit_lz_star(items, answers, by_map)
    # With a finite level the pattern at one end has a statistic like anyone else.
    assert kept.no_level.tolist() == [False, False, False, True]
    assert bool(np.all(np.isfinite(kept.statistic[:2])))
    assert kept.flagged().tolist()[:2] == [False, False]
    reverse = GradedItems(
        -items.discrimination, tuple(-c for c in items.thresholds), items.categories
    )
    mixed = np.array([[2.0] * 5])
    assert person_fit_lz(reverse, mixed, 0.0).all_extreme.tolist() == [True]


def test_one_answer_has_no_corrected_variance() -> None:
    answers = np.array([[np.nan, 1.0, np.nan], [0.0, 1.0, 1.0]])
    # One yes/no answer never has a finite maximum likelihood level; the level is given.
    fit = person_fit_bootstrap(
        HALVES,
        answers[1:],
        score_graded_response(HALVES, answers[1:], method="ml"),
        n_replicates=20,
    )
    assert not bool(fit.degenerate[0])
    two = GradedItems(
        np.array([1.0, 1.0]),
        (np.array([-1.0, 1.0]), np.array([0.0])),
        (np.arange(3.0), np.arange(2.0)),
    )
    middle = np.array([[1.0, np.nan]])
    by_ml = score_graded_response(two, middle, method="ml")
    assert by_ml.level == pytest.approx([0.0], abs=1e-9)
    star = person_fit_lz_star(two, middle, by_ml)
    # The one weight ln P - c s is ln P - (A / I) s; its variance is V - A^2 / I > 0 with
    # three categories, and 0 with two.
    assert not bool(star.degenerate[0])
    single = GradedItems(
        np.array([1.0, 1.0]), (np.array([0.0]), np.array([0.5])), (np.arange(2.0),) * 2
    )
    one = np.array([[1.0, np.nan]])
    by_map = score_graded_response(single, one, method="map")
    gone = person_fit_lz_star(single, one, by_map)
    assert gone.degenerate.tolist() == [True]
    assert np.isnan(gone.statistic).tolist() == [True]
    assert not bool(gone.no_level[0])


def test_guttman_errors_of_cases_counted_by_hand() -> None:
    # Four yes/no items, most popular first. The person fails items 0 and 2 and passes 1
    # and 3. Pairs (failed, more popular; passed, less popular): (0,1), (0,3), (2,3) = 3.
    # With 2 of 4 passed the most is 2 * 2 = 4: fail the two most popular.
    yes_no = ItemSteps(
        tuple(np.arange(2.0) for _ in range(4)),
        tuple(np.array([share]) for share in (0.8, 0.6, 0.4, 0.2)),
    )
    result = guttman_errors(np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]), yes_no)
    assert result.errors.tolist() == [3, 0]
    assert result.max_errors.tolist() == [4, 4]
    assert result.normed == pytest.approx([0.75, 0.0])
    # Two items with three categories. Steps by popularity: item 0 step 1 (0.9), item 1
    # step 1 (0.7), item 1 step 2 (0.5), item 0 step 2 (0.3).
    # (2, 0) passes the first and the last and fails the two between: 2 errors, and no
    #        pattern with 2 steps has more.
    # (1, 2) passes the first three: 0 errors. With 3 steps the other pattern is (2, 1),
    #        which fails the third and passes the fourth: the most is 1.
    # (0, 2) fails the first and passes the next two: 2 errors, the most with 2 steps.
    # (0, 1) fails the first and passes the second: 1 error, the most with 1 step.
    # (0, 0) and (2, 2): no pair can be an error.
    steps = ItemSteps(
        (np.arange(3.0), np.arange(3.0)), (np.array([0.9, 0.3]), np.array([0.7, 0.5]))
    )
    answers = np.array([[2.0, 0.0], [1.0, 2.0], [0.0, 2.0], [0.0, 1.0], [0.0, 0.0], [2.0, 2.0]])
    result = guttman_errors(answers, steps)
    assert result.errors.tolist() == [2, 0, 2, 1, 0, 0]
    assert result.max_errors.tolist() == [2, 1, 2, 1, 0, 0]
    assert result.n_steps_passed.tolist() == [2, 3, 2, 1, 0, 4]
    assert result.normed[:4] == pytest.approx([1.0, 0.0, 1.0, 1.0])
    assert np.isnan(result.normed).tolist() == [False] * 4 + [True, True]
    assert result.all_extreme.tolist() == [False] * 4 + [True, True]
    assert not bool(result.has_missing.any())


def _count_by_pairs(row: Floats, steps: ItemSteps) -> int:
    """Return the Guttman errors of one person by a loop over all pairs of steps."""
    listed = [
        (-float(share), item, number + 1)
        for item, shares in enumerate(steps.popularity)
        for number, share in enumerate(shares.tolist())
        if not math.isnan(float(row[item]))
    ]
    listed.sort()
    passed = [float(row[item]) >= number for _, item, number in listed]
    return sum(
        1
        for first in range(len(listed))
        for second in range(first + 1, len(listed))
        if not passed[first] and passed[second]
    )


def test_guttman_errors_and_their_largest_count_equal_a_search_over_all_patterns() -> None:
    rng = np.random.default_rng(17)
    sizes = (2, 4, 3, 3)
    sample = np.column_stack([rng.integers(0, k, 400).astype(float) for k in sizes])
    # More low answers than high ones, so the shares of the steps differ.
    sample = np.floor(sample * rng.random(sample.shape) ** 0.5 + 0.5)
    steps = ItemSteps.from_answers(sample)
    assert tuple(c.size for c in steps.categories) == sizes
    patterns = np.array(list(itertools.product(*(range(k) for k in sizes))), dtype=float)
    holed = patterns.copy()
    holed[:, 1] = np.nan
    for answers in (patterns, holed):
        result: GuttmanErrors = guttman_errors(answers, steps)
        counts = [_count_by_pairs(row, steps) for row in answers]
        assert result.errors.tolist() == counts
        totals = np.nansum(answers, axis=1).astype(int)
        most = [
            max(c for c, t in zip(counts, totals.tolist(), strict=True) if t == total)
            for total in totals.tolist()
        ]
        assert result.max_errors.tolist() == most
        assert result.n_steps_passed.tolist() == totals.tolist()
    with_two = guttman_errors(
        np.array([[0.0, 1.0, 0.0, 1.0]]), ItemSteps.from_answers(sample[:, :1].repeat(4, axis=1))
    )
    # Equal shares keep the order of the items: this is the yes/no count, 3 of at most 4.
    assert (with_two.errors.tolist(), with_two.max_errors.tolist()) == ([3], [4])


def test_the_steps_of_a_sample_are_the_shares_at_or_above_each_category() -> None:
    answers = np.array([[1.0, 3.0], [2.0, 3.0], [2.0, 5.0], [np.nan, 4.0], [3.0, 3.0]])
    steps = ItemSteps.from_answers(answers)
    assert steps.n_items == 2
    assert steps.categories[0].tolist() == [1.0, 2.0, 3.0]
    assert steps.popularity[0] == pytest.approx([0.75, 0.25])
    assert steps.popularity[1] == pytest.approx([0.4, 0.2])
    default = guttman_errors(answers)
    assert default.steps.popularity[1] == pytest.approx([0.4, 0.2])
    assert default.has_missing.tolist() == [False, False, False, True, False]
    assert default.n_answered.tolist() == [2, 2, 2, 1, 2]


def test_simulated_answers_have_the_category_shares_of_the_model() -> None:
    answers = simulate_answers(SMALL, np.full(40_000, 0.4), seed=18)
    for item in range(SMALL.n_items):
        expected = SMALL.category_probabilities(item, 0.4)[0]
        shares = [
            np.count_nonzero(answers[:, item] == value) / 40_000
            for value in SMALL.categories[item].tolist()
        ]
        assert shares == pytest.approx(expected, abs=0.01)
    assert (
        simulate_answers(SMALL, [0.0, 1.0], seed=1).tolist()
        == simulate_answers(SMALL, [0.0, 1.0], seed=1).tolist()
    )
    reverse = GradedItems(np.array([-1.5]), (np.array([0.8, -0.6]),), (np.array([1.0, 2.0, 3.0]),))
    drawn = simulate_answers(reverse, np.full(40_000, -0.2), seed=19)
    expected = reverse.category_probabilities(0, -0.2)[0]
    assert [np.count_nonzero(drawn == v) / 40_000 for v in (1.0, 2.0, 3.0)] == pytest.approx(
        expected, abs=0.01
    )
    with pytest.raises(ValueError, match="finite"):
        simulate_answers(SMALL, [0.0, np.inf])


def test_the_bootstrap_p_value_is_the_exact_lower_tail_at_a_known_level() -> None:
    level = 0.2
    patterns = _patterns(SMALL)
    exact = person_fit_lz(SMALL, patterns, level)
    weight = np.exp(_pattern_logs(SMALL, patterns, level).sum(axis=1))
    lower = np.array([float(weight[exact.statistic <= z + 1e-12].sum()) for z in exact.statistic])
    fit = person_fit_bootstrap(SMALL, patterns, level, n_replicates=4000, seed=20)
    assert fit.p_value == pytest.approx(lower, abs=0.03)
    assert fit.statistic == pytest.approx(exact.statistic)
    assert (fit.p_value_method, fit.n_replicates, fit.level_method) == ("bootstrap", 4000, "known")
    assert "simulated" in fit.assumption
    again = person_fit_bootstrap(SMALL, patterns, level, n_replicates=4000, seed=20)
    assert again.p_value.tolist() == fit.p_value.tolist()
    # With 3 items the normal p-value of the least likely pattern is far from the exact one.
    worst = int(np.argmin(exact.statistic))
    assert exact.p_value[worst] < 0.5 * lower[worst]


@pytest.mark.parametrize("method", ["eap", "ml"])
def test_the_bootstrap_flags_near_its_level_on_a_short_test(method: PersonMethod) -> None:
    items = _test_items(8)
    answers = simulate_answers(items, np.random.default_rng(21).standard_normal(250), seed=22)
    levels = score_graded_response(items, answers, method=method)
    statistic = "lz_star" if method == "ml" else "lz"
    fit = person_fit_bootstrap(
        items, answers, levels, statistic=statistic, n_replicates=100, seed=23
    )
    assert 0.015 <= float(np.mean(fit.flagged())) <= 0.095
    assert fit.kind == statistic
    assert method in fit.assumption
    assert bool(np.all(np.isnan(fit.p_value) == fit.no_level))
    assert float(np.nanmin(fit.p_value)) >= 1.0 / 101.0


def test_estimated_levels_give_a_warning_with_lz() -> None:
    items = _test_items(6)
    answers = simulate_answers(items, np.zeros(20), seed=24)
    levels = score_graded_response(items, answers)
    with pytest.warns(EstimatedLevelWarning, match="variance below 1"):
        fit = person_fit_lz(items, answers, levels)
    assert len(fit.cautions) == 1
    assert fit.level_method == "eap"
    assert "too large" in fit.assumption
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert person_fit_lz(items, answers, levels.level).cautions == ()


def test_levels_the_correction_does_not_cover_are_refused() -> None:
    items = _test_items(6)
    answers = simulate_answers(items, np.zeros(20), seed=25)
    by_eap = score_graded_response(items, answers)
    by_map = score_graded_response(items, answers, method="map")
    with pytest.raises(ValueError, match="not for the posterior mean"):
        person_fit_lz_star(items, answers, by_eap)
    with pytest.raises(ValueError, match="need method"):
        person_fit_lz_star(items, answers, by_map.level)
    with pytest.raises(ValueError, match="method must be one of"):
        person_fit_lz_star(items, answers, by_map.level, method="eap")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="were estimated by 'map'"):
        person_fit_lz_star(items, answers, by_map, method="ml")
    with pytest.raises(ValueError, match="are not the 'ml' levels"):
        person_fit_lz_star(items, answers, by_map.level, method="ml")
    with pytest.raises(ValueError, match="are not the 'map' levels"):
        person_fit_lz_star(items, answers, by_map.level + 0.01, method="map")
    given = person_fit_lz_star(items, answers, by_map.level, method="map")
    assert given.statistic == pytest.approx(person_fit_lz_star(items, answers, by_map).statistic)
    with pytest.raises(ValueError, match="lz_star"):
        person_fit_bootstrap(items, answers, by_eap, statistic="lz_star")
    with pytest.raises(ValueError, match="lz_star"):
        person_fit_bootstrap(items, answers, 0.0, statistic="lz_star")


def test_bad_answers_levels_and_settings_are_refused() -> None:
    items = _test_items(4, n_categories=3)
    answers = simulate_answers(items, np.zeros(10), seed=26)
    with pytest.raises(ValueError, match="shape"):
        person_fit_lz(items, answers[0], 0.0)
    with pytest.raises(ValueError, match="columns"):
        person_fit_lz(items, answers[:, :3], 0.0)
    with pytest.raises(ValueError, match="not among its categories"):
        person_fit_lz(items, answers + 5.0, 0.0)
    with pytest.raises(ValueError, match="whole numbers"):
        person_fit_lz(items, answers + 0.5, 0.0)
    with pytest.raises(ValueError, match="infinite"):
        person_fit_lz(items, np.where(answers == 0.0, np.inf, answers), 0.0)
    with pytest.raises(ValueError, match="one per person"):
        person_fit_lz(items, answers, np.zeros(3))
    other = score_graded_response(items, answers[:5], method="map")
    with pytest.raises(ValueError, match="do not match"):
        person_fit_lz_star(items, answers, other)
    holed = answers.copy()
    holed[0, 0] = np.nan
    with pytest.raises(ValueError, match="do not match"):
        person_fit_lz_star(items, holed, score_graded_response(items, answers, method="map"))
    with pytest.raises(ValueError, match="statistic must be"):
        person_fit_bootstrap(items, answers, 0.0, statistic="g")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="n_replicates"):
        person_fit_bootstrap(items, answers, 0.0, n_replicates=0)
    with pytest.raises(ValueError, match="alpha"):
        person_fit_lz(items, answers, 0.0).flagged(1.0)
    # A level that is not finite gives no statistic and no error.
    lost = person_fit_lz(items, answers, np.array([np.nan, np.inf] + [0.0] * 8))
    assert lost.no_level.tolist() == [True, True] + [False] * 8
    assert np.isnan(lost.log_likelihood).tolist() == lost.no_level.tolist()
    assert np.isnan(lost.null_mean).tolist() == lost.no_level.tolist()


def test_steps_that_are_not_steps_are_refused() -> None:
    values = (np.arange(3.0),)
    with pytest.raises(ValueError, match="one entry per item"):
        ItemSteps(values, ())
    with pytest.raises(ValueError, match="one share per step"):
        ItemSteps(values, (np.array([0.5]),))
    with pytest.raises(ValueError, match="ascending"):
        ItemSteps((np.array([1.0, 1.0, 2.0]),), (np.array([0.5, 0.4]),))
    with pytest.raises(ValueError, match="must not rise"):
        ItemSteps(values, (np.array([0.4, 0.5]),))
    with pytest.raises(ValueError, match="must not rise"):
        ItemSteps(values, (np.array([1.4, 0.5]),))
    with pytest.raises(ValueError, match="fewer than 2 answer values"):
        guttman_errors(np.array([[1.0, 2.0], [1.0, 3.0]]))
    with pytest.raises(ValueError, match="not among its categories"):
        guttman_errors(np.array([[7.0]]), ItemSteps(values, (np.array([0.5, 0.4]),)))


@dataclass(frozen=True, slots=True)
class Rates:
    """Share of people flagged at the nominal 5%, by each statistic."""

    lz_true: float  # lz at the true level, normal p-value
    lz_eap: float  # lz at the EAP level, normal p-value
    lz_star_ml: float  # lz* at the maximum likelihood level; no level counts as not flagged
    lz_star_map: float  # lz* at the posterior mode
    bootstrap_eap: float  # lz at the EAP level, bootstrap p-value, on the first people only
    guttman: float  # normed Guttman errors above the 95th percentile of simulated answers
    no_ml_level: float  # share of people with an infinite maximum likelihood level


@dataclass(frozen=True, slots=True)
class Study:
    """Flag rates for answers from the model and for three kinds of answers that are not."""

    model: Rates  # false alarms
    guess: Rates  # half of the items answered at random
    lift: Rates  # people below 0: the hardest quarter of the items answered at the top
    reverse: Rates  # half of the items answered on the reversed scale


def rates(
    n_items: int,
    *,
    n_people: int = 2000,
    n_bootstrap_people: int = 500,
    n_replicates: int = 500,
    seed: int = 27,
) -> Study:
    """Return the false-alarm and the detection rates of each statistic at the nominal 5%.

    Items with 5 categories, discriminations 0.8 to 2.0 and thresholds from -2.2 to 2.2
    (``_test_items``), taken as known. Levels are standard normal. The table of the methods
    page uses the defaults for 10, 20 and 40 items.

    - ``guess``: for each person, a random half of the items gets a category drawn with
      equal probabilities.
    - ``lift``: for people with a level below 0, the quarter of the items with the highest
      mean threshold gets the highest category.
    - ``reverse``: for each person, a random half of the items gets ``4 - answer``.

    The cut of the normed Guttman errors is the 95th percentile of a second sample from
    the model, scored with the steps of the first one.
    """
    items = _test_items(n_items)
    rng = np.random.default_rng(seed)
    top = items.n_categories[0] - 1
    theta = rng.standard_normal(n_people)
    fitting = simulate_answers(items, theta, seed=seed + 1)
    steps = ItemSteps.from_answers(fitting)
    second = simulate_answers(items, rng.standard_normal(n_people), seed=seed + 2)
    cut = float(np.nanquantile(guttman_errors(second, steps).normed, 0.95))

    half = rng.random((n_people, n_items)).argsort(axis=1) < n_items // 2
    guess = np.where(half, rng.integers(0, top + 1, fitting.shape).astype(float), fitting)
    hardest = np.argsort([float(np.mean(c)) for c in items.thresholds])[-(n_items // 4) :]
    low = theta < 0.0
    lift = fitting[low].copy()
    lift[:, hardest] = float(top)
    reverse = np.where(half, top - fitting, fitting)

    def measure(answers: Floats, level: Floats) -> Rates:
        by_eap = score_graded_response(items, answers)
        by_ml = score_graded_response(items, answers, method="ml")
        by_map = score_graded_response(items, answers, method="map")
        first = slice(0, n_bootstrap_people)
        some = PersonLevels(by_eap.level[first], by_eap.se[first], "eap", by_eap.n_answered[first])
        simulated = person_fit_bootstrap(
            items, answers[first], some, n_replicates=n_replicates, seed=seed + 3
        )
        with np.errstate(invalid="ignore"):
            above = guttman_errors(answers, steps).normed > cut
        return Rates(
            lz_true=float(np.mean(person_fit_lz(items, answers, level).flagged())),
            lz_eap=float(np.mean(_quiet_lz(items, answers, by_eap).flagged())),
            lz_star_ml=float(np.mean(person_fit_lz_star(items, answers, by_ml).flagged())),
            lz_star_map=float(np.mean(person_fit_lz_star(items, answers, by_map).flagged())),
            bootstrap_eap=float(np.mean(simulated.flagged())),
            guttman=float(np.mean(above)),
            no_ml_level=float(np.mean(~np.isfinite(by_ml.level))),
        )

    return Study(
        model=measure(fitting, theta),
        guess=measure(guess, theta),
        lift=measure(lift, theta[low]),
        reverse=measure(reverse, theta),
    )


def test_false_alarms_are_near_the_level_and_answers_off_the_model_are_detected() -> None:
    study = rates(20, n_people=600, n_bootstrap_people=150, n_replicates=150)
    null = study.model
    assert 0.03 <= null.lz_true <= 0.09
    assert null.lz_eap < 0.04
    assert 0.02 <= null.lz_star_ml <= 0.08
    assert 0.02 <= null.lz_star_map <= 0.08
    assert 0.01 <= null.bootstrap_eap <= 0.10
    assert 0.02 <= null.guttman <= 0.09
    for off in (study.guess, study.lift, study.reverse):
        assert off.lz_star_ml > 0.3
        assert off.lz_star_map > 0.3
        assert off.bootstrap_eap > 0.3
        assert off.lz_eap <= off.lz_star_map
    # The normed Guttman errors find fewer of them than lz*.
    assert study.guess.guttman > 0.15
    assert study.reverse.guttman > 0.15
