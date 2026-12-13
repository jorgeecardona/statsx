import numpy as np
import pytest

from statsx.bootstrap import Clustered
from statsx.simultaneous import (
    ratio_of_sums,
    simultaneous_differences,
    simultaneous_intervals,
)


def _scores(seed: int, items: int = 200, candidates: int = 10, shift: float = 0.0) -> np.ndarray:
    """Items x (candidates + 1) scores: column 0 is the reference, candidates share its noise."""
    rng = np.random.default_rng(seed)
    item_effect = rng.normal(size=(items, 1))
    scores = item_effect + rng.normal(size=(items, candidates + 1))
    scores[:, 1:] += shift
    return scores


def _differences(scores: np.ndarray) -> np.ndarray:
    return scores[:, 1:] - scores[:, [0]]


def test_the_intervals_hold_together_more_often_than_each_alone() -> None:
    # All true differences are 0. Count how often every interval holds the truth.
    together = 0
    alone = 0
    runs = 120
    for seed in range(runs):
        result = simultaneous_differences(
            _differences(_scores(seed)), level=0.9, n_resamples=500, seed=seed
        )
        holds = (result.lower <= 0.0) & (result.upper >= 0.0)
        together += int(holds.all())
        z = 1.6449 * result.se
        alone += int(np.all(np.abs(result.estimate) <= z))
    assert together / runs > 0.8
    assert alone / runs < 0.65


def test_the_critical_value_lies_between_the_pointwise_and_the_bonferroni_value() -> None:
    result = simultaneous_differences(_differences(_scores(1)), level=0.95, seed=0)
    assert 1.96 < result.critical_value < 3.1  # K = 10: Bonferroni is 2.81 for a two-sided 0.95


def test_the_critical_value_does_not_depend_on_the_scale_or_order_of_the_columns() -> None:
    diff = _differences(_scores(2))
    base = simultaneous_differences(diff, seed=3)
    scaled = diff.copy()
    scaled[:, 0] *= 1000.0
    permuted = diff[:, ::-1]
    assert simultaneous_differences(scaled, seed=3).critical_value == pytest.approx(
        base.critical_value
    )
    assert simultaneous_differences(permuted, seed=3).critical_value == pytest.approx(
        base.critical_value
    )


def test_a_duplicated_column_changes_nothing() -> None:
    diff = _differences(_scores(3))
    base = simultaneous_differences(diff, seed=5)
    doubled = simultaneous_differences(np.column_stack([diff, diff[:, 0]]), seed=5)
    assert doubled.critical_value == pytest.approx(base.critical_value)
    assert np.allclose(doubled.lower[:-1], base.lower)


def test_an_interval_that_excludes_zero_has_an_adjusted_p_value_within_alpha() -> None:
    diff = _differences(_scores(4, shift=0.6))
    result = simultaneous_differences(diff, level=0.9, seed=1)
    excludes = (result.lower > 0.0) | (result.upper < 0.0)
    assert excludes.any()
    assert np.all(result.p_adjusted[excludes] <= 0.1)
    assert np.all(result.p_adjusted[~excludes] > 0.1 - 1e-12)
    assert np.all(result.p_adjusted >= 1.0 / (result.n_resamples + 1))


def test_the_adjusted_p_value_grows_as_the_difference_shrinks() -> None:
    diff = _differences(_scores(5, shift=0.5))
    result = simultaneous_differences(diff, seed=2)
    order = np.argsort(np.abs(result.estimate) / result.se)[::-1]
    assert np.all(np.diff(result.p_adjusted[order]) >= -1e-12)


def test_the_same_seed_gives_the_same_result() -> None:
    diff = _differences(_scores(6))
    a = simultaneous_differences(diff, seed=7)
    b = simultaneous_differences(diff, seed=7)
    assert np.array_equal(a.lower, b.lower) and a.critical_value == b.critical_value
    assert simultaneous_differences(diff, seed=8).critical_value != a.critical_value


def test_one_column_gives_the_symmetric_percentile_interval() -> None:
    diff = _differences(_scores(7, candidates=1))
    result = simultaneous_differences(diff, level=0.95, n_resamples=4000, seed=0)
    assert result.estimate[0] == pytest.approx(diff.mean())
    half = result.upper[0] - result.estimate[0]
    assert half == pytest.approx(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)), rel=0.08)


def test_clustered_resampling_widens_the_intervals_for_clustered_rows() -> None:
    rng = np.random.default_rng(8)
    clusters = np.repeat(np.arange(40), 10)
    shared = rng.normal(size=(40, 3))[clusters]
    diff = shared + 0.3 * rng.normal(size=(400, 3))
    iid = simultaneous_differences(diff, seed=0)
    clustered = simultaneous_differences(diff, unit=Clustered(clusters.tolist()), seed=0)
    assert np.all(clustered.upper - clustered.lower > 1.5 * (iid.upper - iid.lower))
    assert "clusters" in clustered.assumption


def test_a_constant_column_is_a_point_and_does_not_widen_the_others() -> None:
    diff = _differences(_scores(9, candidates=3))
    with_flat = np.column_stack([diff, np.zeros(len(diff)), np.full(len(diff), 0.4)])
    base = simultaneous_differences(diff, seed=0)
    flat = simultaneous_differences(with_flat, seed=0)
    assert flat.critical_value == pytest.approx(base.critical_value)
    assert flat.lower[3] == flat.upper[3] == 0.0 and flat.p_adjusted[3] == 1.0
    assert flat.lower[4] == flat.upper[4] == pytest.approx(0.4)
    assert flat.p_adjusted[4] == pytest.approx(1.0 / (flat.n_resamples + 1))


def test_bad_input_is_refused() -> None:
    good = _differences(_scores(10, candidates=2))
    with pytest.raises(ValueError, match="at least 2 items"):
        simultaneous_differences(good[:1])
    with pytest.raises(ValueError, match="items x K"):
        simultaneous_differences(good[:, 0])
    with pytest.raises(ValueError, match="finite"):
        simultaneous_differences(np.where(good > 1.0, np.nan, good))
    with pytest.raises(ValueError, match="constant"):
        simultaneous_differences(np.ones((10, 2)))
    with pytest.raises(ValueError, match="level"):
        simultaneous_differences(good, level=1.0)
    with pytest.raises(ValueError, match="too few"):
        simultaneous_differences(good, level=0.99, n_resamples=50)


def test_a_ratio_of_sums_has_the_linearised_influence_and_the_difference_of_two_ratios_works() -> (
    None
):
    rng = np.random.default_rng(11)
    expected = rng.integers(1, 6, size=300).astype(float)
    missed_ref = rng.binomial(expected.astype(int), 0.30).astype(float)
    missed_new = rng.binomial(expected.astype(int), 0.20).astype(float)
    ref = ratio_of_sums(missed_ref, expected)
    new = ratio_of_sums(missed_new, expected)
    assert ref.estimate == pytest.approx(missed_ref.sum() / expected.sum())
    assert ref.values.mean() == pytest.approx(0.0, abs=1e-12)
    result = simultaneous_intervals(
        [new.estimate - ref.estimate], (new.values - ref.values)[:, None], seed=0
    )
    assert result.estimate[0] == pytest.approx(new.estimate - ref.estimate)
    assert result.upper[0] < 0.0  # the new system misses clearly fewer codes
    # The standard error matches the delta method for the difference of the two ratios.
    delta = (new.values - ref.values).std(ddof=1) / np.sqrt(300)
    assert result.se[0] == pytest.approx(delta, rel=0.1)


def test_the_mean_form_is_the_influence_form_with_the_centred_values() -> None:
    diff = _differences(_scores(12, candidates=4))
    by_mean = simultaneous_differences(diff, seed=4)
    by_influence = simultaneous_intervals(diff.mean(axis=0), diff - diff.mean(axis=0), seed=4)
    assert np.array_equal(by_mean.lower, by_influence.lower)
    assert np.array_equal(by_mean.p_greater, by_influence.p_greater)


def test_the_one_sided_p_values_say_which_side() -> None:
    scores = _scores(13, candidates=6)
    scores[:, 1] += 0.7  # candidate 1 is better than the reference
    scores[:, 2] -= 0.7  # candidate 2 is worse
    result = simultaneous_differences(_differences(scores), seed=0)
    assert result.p_greater[0] < 0.05 < result.p_less[0]
    assert result.p_less[1] < 0.05 < result.p_greater[1]
    assert np.all(result.p_greater >= 1.0 / (result.n_resamples + 1))
    # Where the two-sided interval excludes 0, the matching one-sided p-value is within alpha.
    excludes = (result.lower > 0.0) | (result.upper < 0.0)
    best = np.minimum(result.p_greater, result.p_less)
    assert np.all(best[excludes] <= 0.05)


def test_a_constant_column_has_one_sided_p_values_on_its_side() -> None:
    diff = _differences(_scores(14, candidates=2))
    flat = simultaneous_differences(np.column_stack([diff, np.full(len(diff), 0.4)]), seed=0)
    assert flat.p_greater[2] == pytest.approx(1.0 / (flat.n_resamples + 1))
    assert flat.p_less[2] == 1.0


def test_the_influence_inputs_are_checked() -> None:
    influence = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(ValueError, match="3 values"):
        simultaneous_intervals([0.0, 0.0], influence)
    with pytest.raises(ValueError, match="finite"):
        simultaneous_intervals([0.0, 0.0, np.nan], influence)
    with pytest.raises(ValueError, match="denominator sums"):
        ratio_of_sums([1.0, 2.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="one length"):
        ratio_of_sums([1.0, 2.0, 3.0], [1.0, 2.0])
