import numpy as np
import pytest

from statsx.posterior import credible_interval, hdi, quantiles, simultaneous_band


def test_quantiles_are_one_call_and_match_linear_interpolation() -> None:
    draws = np.random.default_rng(0).normal(10.0, 2.0, 5000)
    result = quantiles(draws, (0.025, 0.5, 0.975))
    assert result.probs == (0.025, 0.5, 0.975)
    assert result[0.5] == pytest.approx(np.quantile(draws, 0.5), rel=1e-12)
    assert result[0.5] == pytest.approx(10.0, abs=0.1)
    assert result[0.975] == pytest.approx(10.0 + 1.96 * 2.0, abs=0.2)
    assert quantiles([1.0, 2.0, 3.0, 4.0], (0.5,))[0.5] == 2.5


def test_credible_interval_has_equal_tails() -> None:
    draws = np.random.default_rng(1).gamma(2.0, 1.0, 20000)
    interval = credible_interval(draws, 0.9)
    assert interval.level == 0.9
    assert np.mean(draws < interval.lower) == pytest.approx(0.05, abs=0.005)
    assert np.mean(draws > interval.upper) == pytest.approx(0.05, abs=0.005)


def test_hdi_is_the_shortest_interval_with_the_stated_mass() -> None:
    draws = np.random.default_rng(2).gamma(2.0, 1.0, 20000)
    interval = hdi(draws, 0.9)
    inside = np.mean((draws >= interval.lower) & (draws <= interval.upper))
    assert inside == pytest.approx(0.9, abs=0.001)
    equal_tailed = credible_interval(draws, 0.9)
    # A right-skewed density: the HDI is shorter and starts lower than the equal-tailed interval.
    assert interval.upper - interval.lower < equal_tailed.upper - equal_tailed.lower
    assert interval.lower < equal_tailed.lower
    # Brute force over every window of the sorted draws.
    x = np.sort(draws)
    k = int(np.ceil(0.9 * x.size))
    assert interval.upper - interval.lower == pytest.approx(np.min(x[k:] - x[:-k]))


def test_hdi_of_a_symmetric_sample_matches_the_equal_tailed_interval() -> None:
    draws = np.random.default_rng(3).normal(0.0, 1.0, 100000)
    a, b = hdi(draws, 0.95), credible_interval(draws, 0.95)
    assert a.lower == pytest.approx(b.lower, abs=0.05)
    assert a.upper == pytest.approx(b.upper, abs=0.05)
    assert a.upper == pytest.approx(1.96, abs=0.05)


@pytest.mark.parametrize("bad", [[], [1.0], [1.0, float("nan")], [[1.0, 2.0], [3.0, 4.0]]])
def test_unusable_draws_are_refused(bad: list[object]) -> None:
    for call in (quantiles, credible_interval, hdi):
        with pytest.raises(ValueError, match="draws"):
            call(bad)  # type: ignore[arg-type]


def test_levels_and_probabilities_are_checked() -> None:
    with pytest.raises(ValueError, match="level"):
        hdi([1.0, 2.0, 3.0], 1.0)
    with pytest.raises(ValueError, match="level"):
        credible_interval([1.0, 2.0, 3.0], 0.0)
    with pytest.raises(ValueError, match="probs"):
        quantiles([1.0, 2.0, 3.0], (1.5,))


def _random_walk_draws(seed: int, n: int = 4000, months: int = 24) -> np.ndarray:
    return np.cumsum(np.random.default_rng(seed).normal(size=(n, months)), axis=1)


def _share_inside(draws: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.all((draws >= lower) & (draws <= upper), axis=1)))


@pytest.mark.parametrize("level", [0.5, 0.8, 0.95])
def test_a_simultaneous_band_holds_the_whole_draw_with_at_least_the_level(level: float) -> None:
    draws = _random_walk_draws(0)
    lower, upper, _ = simultaneous_band(draws, level)
    assert _share_inside(draws, lower, upper) >= level
    # The pointwise band at the same level holds whole draws much less often.
    tail = (1.0 - level) / 2.0
    point = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    assert _share_inside(draws, point[0], point[1]) < level - 0.05


def test_a_simultaneous_band_holds_the_pointwise_band_and_the_levels_nest() -> None:
    draws = _random_walk_draws(1)
    previous = None
    for level in (0.5, 0.8, 0.95):
        lower, upper, pointwise = simultaneous_band(draws, level)
        tail = (1.0 - level) / 2.0
        point = np.quantile(draws, [tail, 1.0 - tail], axis=0)
        assert np.all(lower <= point[0]) and np.all(upper >= point[1])
        assert pointwise > level
        if previous is not None:
            assert np.all(lower <= previous[0]) and np.all(upper >= previous[1])
        previous = (lower, upper)


def test_one_month_gives_about_the_pointwise_band() -> None:
    draws = np.random.default_rng(2).normal(size=(20000, 1))
    lower, upper, pointwise = simultaneous_band(draws, 0.9)
    tail = 0.05
    point = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    assert lower[0] == pytest.approx(point[0][0], abs=0.01)
    assert upper[0] == pytest.approx(point[1][0], abs=0.01)
    assert pointwise == pytest.approx(0.9, abs=0.01)


def test_the_order_of_the_draws_does_not_change_the_band() -> None:
    draws = _random_walk_draws(3, n=500)
    shuffled = draws[np.random.default_rng(4).permutation(draws.shape[0])]
    a = simultaneous_band(draws, 0.9)
    b = simultaneous_band(shuffled, 0.9)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_a_constant_month_does_not_widen_the_other_months() -> None:
    draws = _random_walk_draws(5, n=1000, months=6)
    with_constant = np.column_stack([draws, np.full(draws.shape[0], 7.0)])
    a = simultaneous_band(draws, 0.9)
    b = simultaneous_band(with_constant, 0.9)
    assert np.array_equal(a[0], b[0][:-1]) and np.array_equal(a[1], b[1][:-1])
    assert b[0][-1] == b[1][-1] == 7.0


@pytest.mark.parametrize("level", [0.5, 0.8, 0.9, 0.95, 0.99])
def test_one_column_of_counts_gives_whole_number_ends(level: float) -> None:
    counts = np.random.default_rng(8).poisson(np.random.default_rng(9).gamma(2.0, 3.0, 300))
    lower, upper, pointwise = simultaneous_band(counts.astype(float)[:, None], level)
    assert lower[0] == np.floor(lower[0]) and upper[0] == np.floor(upper[0])
    assert pointwise > level


def test_fresh_draws_fall_inside_about_as_often_as_the_level() -> None:
    # Several correlated months with unequal spread: the true joint coverage, not the sample's.
    months = np.arange(24)
    cov = 0.8 ** np.abs(months[:, None] - months[None, :]) * np.outer(
        1 + months / 12, 1 + months / 12
    )
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(10)
    fresh = rng.normal(size=(20000, 24)) @ chol.T
    shares: list[float] = []
    for _ in range(20):
        lower, upper, _ = simultaneous_band(rng.normal(size=(2000, 24)) @ chol.T, 0.9)
        shares.append(_share_inside(fresh, lower, upper))
    assert 0.87 < np.mean(shares) < 0.93


def test_counts_with_ties_give_whole_number_ends_and_hold_the_level() -> None:
    rng = np.random.default_rng(6)
    counts = rng.poisson(rng.gamma(2.0, 1.0, size=(3000, 1)) * np.ones((1, 12))).astype(float)
    lower, upper, _ = simultaneous_band(counts, 0.9)
    assert np.all(lower == np.floor(lower)) and np.all(upper == np.floor(upper))
    assert np.all(lower >= 0.0)
    assert _share_inside(counts, lower, upper) >= 0.9


def test_with_few_draws_the_simultaneous_band_is_the_range() -> None:
    draws = _random_walk_draws(7, n=4, months=30)
    lower, upper, pointwise = simultaneous_band(draws, 0.99)
    assert np.array_equal(lower, draws.min(axis=0)) and np.array_equal(upper, draws.max(axis=0))
    assert pointwise == 1.0


def test_a_simultaneous_band_refuses_bad_input() -> None:
    with pytest.raises(ValueError, match="level"):
        simultaneous_band(_random_walk_draws(7, n=50), 1.0)
    with pytest.raises(ValueError, match="2-D"):
        simultaneous_band(np.arange(10.0), 0.9)
    with pytest.raises(ValueError, match="finite"):
        simultaneous_band(np.array([[1.0, np.nan], [2.0, 3.0]]), 0.9)
