"""``statsx.filtering``: the errors against a brute-force whitening, the rate, and the refusal.

The reference for the filter does not use a filter. With a flat prior on the first state, the
standardised one-step errors are the Cholesky whitening of the differences of the observations,
whose covariance follows from the noise variances alone.
"""

import numpy as np
import numpy.typing as npt
import pytest

from statsx import _accel
from statsx.errors import StatsxError
from statsx.filtering import FilterCheckError, FilterShiftError, anomaly_scores

F64 = npt.NDArray[np.float64]


def _noise_to_y(n: int, *, trend: bool) -> F64:
    """Return A with ``y = A @ noise`` for a start at level 0 and slope 0.

    The noise is (eps_1..eps_n, eta_1..eta_{n-1}, xi_1..xi_{n-1}) for a trend, without the xi for
    a level.
    """
    width = n + (n - 1) * (2 if trend else 1)
    a = np.zeros((n, width))
    for j in range(width):
        level, slope = 0.0, 0.0
        for t in range(n):
            observed = level + (1.0 if j == t else 0.0)
            a[t, j] = observed
            if t < n - 1:
                step = 1.0 if j == n + t else 0.0
                kick = 1.0 if trend and j == n + (n - 1) + t else 0.0
                level, slope = level + slope + step, slope + kick
    return a


def _whitened(y: F64, noise: float, level: float, slope: float | None) -> F64:
    """Return the errors from the 2nd (level) or 3rd (trend) observation by whitening."""
    n = y.size
    trend = slope is not None
    a = _noise_to_y(n, trend=trend)
    variances = [noise] * n + [level] * (n - 1) + ([slope] * (n - 1) if trend else [])
    cov = (a * np.array(variances)) @ a.T
    order = 2 if trend else 1
    diff = np.eye(n)
    for _ in range(order):
        diff = np.diff(diff, axis=0)
    chol = np.linalg.cholesky(diff @ cov @ diff.T)
    return np.linalg.solve(chol, diff @ y)


def _series(n: int, seed: int) -> F64:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0.0, 0.4, n)) + rng.normal(0.0, 1.0, n)


def test_the_errors_of_a_local_level_are_the_whitened_differences() -> None:
    y = _series(40, 0)
    result = anomaly_scores(
        y, false_alarm_rate=0.05, observation_variance=1.0, level_variance=0.16, require=False
    )
    expected = _whitened(y, 1.0, 0.16, None)
    assert np.isnan(result.errors[0])
    assert np.allclose(result.errors[1:], expected, rtol=0, atol=1e-10)
    assert result.n_undefined == 1


def test_the_errors_of_a_local_trend_are_the_whitened_second_differences() -> None:
    y = _series(40, 1)
    result = anomaly_scores(
        y,
        false_alarm_rate=0.05,
        observation_variance=1.0,
        level_variance=0.16,
        slope_variance=0.01,
        require=False,
    )
    expected = _whitened(y, 1.0, 0.16, 0.01)
    assert np.isnan(result.errors[:2]).all()
    assert np.allclose(result.errors[2:], expected, rtol=0, atol=1e-9)
    assert result.n_undefined == 2


def test_a_missing_observation_is_skipped_and_the_gap_widens_the_next_error() -> None:
    y = _series(30, 2)
    gap = y.copy()
    gap[10] = np.nan
    result = anomaly_scores(
        gap, false_alarm_rate=0.05, observation_variance=1.0, level_variance=0.16, require=False
    )
    kept = np.delete(np.arange(30), 10)
    # without the point the observed values are not 1 step apart: whiten with the gap in the
    # covariance of the levels
    a = _noise_to_y(30, trend=False)[kept]
    variances = [1.0] * 30 + [0.16] * 29
    cov = (a * np.array(variances)) @ a.T
    diff = np.diff(np.eye(kept.size), axis=0)
    expected = np.linalg.solve(np.linalg.cholesky(diff @ cov @ diff.T), diff @ gap[kept])
    assert np.isnan(result.errors[10])
    assert result.n_missing == 1
    assert np.allclose(result.errors[kept][1:], expected, rtol=0, atol=1e-10)


def test_a_model_that_is_right_flags_the_stated_rate_of_the_observations() -> None:
    rng = np.random.default_rng(3)
    n = 20_000
    y = np.cumsum(rng.normal(0.0, 0.3, n)) + rng.normal(0.0, 1.0, n)
    result = anomaly_scores(y, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09)
    scored = int((~np.isnan(result.errors)).sum())
    flagged = int(result.flagged.sum())
    assert abs(flagged - 0.01 * scored) < 4.0 * np.sqrt(0.01 * 0.99 * scored)
    assert result.check.passed
    assert np.isclose(result.threshold, 2.5758293035489004, rtol=1e-12)


def test_the_one_sided_alternatives_flag_one_direction() -> None:
    y = _series(200, 4)
    y[100] += 12.0
    up = anomaly_scores(
        y,
        false_alarm_rate=0.001,
        observation_variance=1.0,
        level_variance=0.16,
        alternative="greater",
        train=90,
    )
    down = anomaly_scores(
        y,
        false_alarm_rate=0.001,
        observation_variance=1.0,
        level_variance=0.16,
        alternative="less",
        train=90,
    )
    assert up.flagged[100] and not down.flagged[100]
    assert up.p_values[100] < 1e-6 < down.p_values[100]
    assert np.isclose(up.threshold, 3.090232306167813, rtol=1e-12)


def test_an_anomaly_in_the_window_fails_the_check_and_outside_it_is_flagged() -> None:
    y = _series(300, 5)
    y[250] += 15.0
    with pytest.raises(FilterCheckError):
        anomaly_scores(y, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.16)
    result = anomaly_scores(
        y, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.16, train=200
    )
    assert result.flagged[250]
    assert result.check.n_checked == 199


def test_correlated_errors_are_refused_and_their_flags_are_not_trusted() -> None:
    rng = np.random.default_rng(6)
    x = np.zeros(3000)
    for t in range(1, x.size):
        x[t] = 0.9 * x[t - 1] + rng.normal()
    with pytest.raises(FilterCheckError) as refused:
        anomaly_scores(x, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.1)
    check = refused.value.check
    assert not check.whiteness.passed
    assert any("correlated" in reason for reason in check.reasons)
    assert isinstance(refused.value, StatsxError)
    returned = anomaly_scores(
        x, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.1, require=False
    )
    assert not returned.check.passed
    assert returned.flagged.mean() > 0.015  # the stated rate is 0.01


def test_variances_that_are_too_small_fail_the_scale_check_and_not_the_whiteness_check() -> None:
    y = _series(2000, 7)
    result = anomaly_scores(
        y, false_alarm_rate=0.01, observation_variance=0.25, level_variance=0.04, require=False
    )
    assert result.check.whiteness.passed
    assert not result.check.scale.passed
    assert result.flagged.mean() > 0.1
    assert any("variance 1" in reason for reason in result.check.reasons)


def test_the_ljung_box_statistic_follows_its_formula() -> None:
    y = _series(120, 8)
    check = anomaly_scores(
        y,
        false_alarm_rate=0.05,
        observation_variance=1.0,
        level_variance=0.16,
        lags=6,
        require=False,
    ).check
    e = _whitened(y, 1.0, 0.16, None)
    c = e - e.mean()
    n = e.size
    r = np.array([(c[k:] @ c[:-k]) / (c @ c) for k in range(1, 7)])
    q = n * (n + 2) * sum(r[k - 1] ** 2 / (n - k) for k in range(1, 7))
    assert np.isclose(check.whiteness.statistic, q, rtol=1e-10)
    assert check.whiteness.df == 6
    assert np.allclose(check.whiteness.autocorrelations, r, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"false_alarm_rate": 0.0}, "false_alarm_rate"),
        ({"false_alarm_rate": 1.0}, "false_alarm_rate"),
        ({"observation_variance": 0.0}, "observation_variance"),
        ({"level_variance": -1.0}, "level_variance"),
        ({"slope_variance": float("nan")}, "slope_variance"),
        ({"check_level": 1.0}, "check_level"),
        ({"alternative": "both"}, "alternative"),
        ({"train": 1}, "train"),
        ({"lags": 0}, "lags"),
        ({"lags": 500}, "needs at least"),
    ],
)
def test_bad_settings_are_refused(change: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {
        "false_alarm_rate": 0.05,
        "observation_variance": 1.0,
        "level_variance": 0.16,
    }
    with pytest.raises(ValueError, match=message):
        anomaly_scores(_series(60, 9), **(settings | change))  # type: ignore[arg-type]


def test_bad_series_are_refused() -> None:
    settings = {"false_alarm_rate": 0.05, "observation_variance": 1.0, "level_variance": 0.16}
    with pytest.raises(ValueError, match="1-D"):
        anomaly_scores(np.ones((5, 2)), **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        anomaly_scores(np.array([1.0, np.inf, 2.0, 3.0]), **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="first 1"):
        anomaly_scores(np.array([np.nan, 1.0, 2.0, 3.0]), **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="first 2"):
        anomaly_scores(
            np.array([1.0, np.nan, 2.0, 3.0]),
            slope_variance=0.0,
            **settings,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="more than"):
        anomaly_scores(np.array([1.0]), **settings)  # type: ignore[arg-type]


def _reference_errors(
    y: npt.NDArray[np.float64],
    noise: float | npt.NDArray[np.float64],
    level: float,
    slope: float | None,
) -> npt.NDArray[np.float64]:
    """The recursions of Durbin and Koopman, written as plain Python loops, for the Rust code."""
    h = np.broadcast_to(np.asarray(noise, dtype=np.float64), y.shape)
    errors = np.full(y.size, np.nan)
    if slope is None:
        mean, var = y[0], h[0] + level
        for t in range(1, y.size):
            if np.isnan(y[t]):
                var += level
                continue
            forecast_var = var + h[t]
            v = y[t] - mean
            errors[t] = v / np.sqrt(forecast_var)
            gain = var / forecast_var
            mean += gain * v
            var = var * (1.0 - gain) + level
        return errors
    m0, m1 = y[1], y[1] - y[0]
    p00, p01, p11 = h[1], h[1], h[0] + h[1] + level + slope
    for t in range(2, y.size):
        m0 += m1
        p00, p01, p11 = p00 + 2.0 * p01 + p11 + level, p01 + p11, p11 + slope
        if np.isnan(y[t]):
            continue
        forecast_var = p00 + h[t]
        v = y[t] - m0
        errors[t] = v / np.sqrt(forecast_var)
        k0, k1 = p00 / forecast_var, p01 / forecast_var
        m0 += k0 * v
        m1 += k1 * v
        p00, p01, p11 = p00 - k0 * p00, p01 - k0 * p01, p11 - k1 * p01
    return errors


@pytest.mark.parametrize("slope", [None, 0.01])
def test_the_compiled_filter_equals_the_plain_loops(slope: float | None) -> None:
    rng = np.random.default_rng(11)
    y = np.cumsum(rng.normal(size=500)) + rng.normal(size=500)
    y[[50, 51, 300]] = np.nan
    expected = _reference_errors(y, 1.0, 0.2, slope)
    got = (
        _accel.filter_errors(y, np.ones(y.size), 0.2)
        if slope is None
        else _accel.filter_errors(y, np.ones(y.size), 0.2, slope)
    )
    assert np.array_equal(np.isnan(got), np.isnan(expected))
    assert got[~np.isnan(got)] == pytest.approx(expected[~np.isnan(expected)], rel=1e-12)


@pytest.mark.parametrize("slope", [None, 0.01])
def test_a_variance_at_each_step_follows_the_plain_loops(slope: float | None) -> None:
    rng = np.random.default_rng(13)
    noise = np.exp(rng.uniform(-2.0, 3.0, size=400))
    y = np.cumsum(rng.normal(scale=0.1, size=400)) + rng.normal(size=400) * np.sqrt(noise)
    y[[60, 200]] = np.nan
    expected = _reference_errors(y, noise, 0.2, slope)
    result = anomaly_scores(
        y,
        false_alarm_rate=0.05,
        observation_variance=noise,
        level_variance=0.2,
        slope_variance=slope,
        require=False,
    )
    ok = ~np.isnan(expected)
    assert np.array_equal(np.isnan(result.errors), ~ok)
    assert result.errors[ok] == pytest.approx(expected[ok], rel=1e-12)


def test_one_value_and_the_same_value_at_each_step_give_the_same_errors() -> None:
    rng = np.random.default_rng(14)
    y = rng.normal(size=100)
    one = anomaly_scores(
        y, false_alarm_rate=0.05, observation_variance=0.7, level_variance=0.1, require=False
    )
    many = anomaly_scores(
        y,
        false_alarm_rate=0.05,
        observation_variance=np.full(100, 0.7),
        level_variance=0.1,
        require=False,
    )
    assert np.array_equal(one.errors, many.errors, equal_nan=True)


def test_the_false_alarm_rate_holds_at_every_step_only_with_the_variance_of_each_step() -> None:
    # Log ratio of two Poisson counts: variance about 1/a + 1/b, 100 times larger in some weeks.
    rng = np.random.default_rng(15)
    n = 4000
    a = rng.choice([8.0, 800.0], size=n)
    b = a * 1.0
    noise = 1.0 / a + 1.0 / b
    y = rng.normal(size=n) * np.sqrt(noise)
    few = noise > 0.1  # low counts, large variance
    each = anomaly_scores(
        y, false_alarm_rate=0.05, observation_variance=noise, level_variance=0.0, require=False
    )
    one = anomaly_scores(
        y,
        false_alarm_rate=0.05,
        observation_variance=float(noise.mean()),
        level_variance=0.0,
        require=False,
    )
    assert each.flagged[1:][few[1:]].mean() == pytest.approx(0.05, abs=0.02)
    assert each.flagged[1:][~few[1:]].mean() == pytest.approx(0.05, abs=0.02)
    assert one.flagged[1:][few[1:]].mean() > 0.1
    assert one.flagged[1:][~few[1:]].mean() < 0.02


def test_the_scale_is_a_factor_on_every_variance_and_overdispersion_needs_it() -> None:
    rng = np.random.default_rng(16)
    noise = np.exp(rng.uniform(-3.0, 1.0, size=600))
    y = rng.normal(size=600) * np.sqrt(noise * 2.5)
    settings = {"false_alarm_rate": 0.05, "level_variance": 0.0}
    with pytest.raises(FilterCheckError, match="variance 1"):
        anomaly_scores(y, observation_variance=noise, **settings)  # type: ignore[arg-type]
    scaled = anomaly_scores(
        y,
        observation_variance=noise,
        observation_scale=2.5,
        **settings,  # type: ignore[arg-type]
    )
    by_hand = anomaly_scores(
        y,
        observation_variance=noise * 2.5,
        **settings,  # type: ignore[arg-type]
    )
    assert scaled.check.passed
    assert np.array_equal(scaled.errors, by_hand.errors, equal_nan=True)


def test_a_variance_that_is_not_known_where_y_is_missing_may_be_nan() -> None:
    y = np.array([1.0, 2.0, np.nan, 1.5, 2.5, 1.0, 2.0])
    noise = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0])
    result = anomaly_scores(
        y, false_alarm_rate=0.05, observation_variance=noise, level_variance=0.1, require=False
    )
    assert result.n_missing == 1
    assert np.isfinite(result.errors[[1, 3, 4, 5, 6]]).all()


def test_a_variance_for_each_step_that_does_not_fit_is_refused() -> None:
    y = np.arange(10.0)
    settings = {"false_alarm_rate": 0.05, "level_variance": 0.1}
    with pytest.raises(ValueError, match="one for each of the 10"):
        anomaly_scores(y, observation_variance=np.ones(9), **settings)  # type: ignore[arg-type]
    bad = np.ones(10)
    bad[4] = 0.0
    with pytest.raises(ValueError, match="position 4"):
        anomaly_scores(y, observation_variance=bad, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="observation_scale"):
        anomaly_scores(
            y,
            observation_variance=1.0,
            observation_scale=0.0,
            **settings,  # type: ignore[arg-type]
        )


def test_anomaly_scores_uses_the_compiled_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = _accel.filter_errors

    def spy(*args: object) -> npt.NDArray[np.float64]:
        calls.append(1)
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(_accel, "filter_errors", spy)
    rng = np.random.default_rng(12)
    anomaly_scores(
        rng.normal(size=80),
        false_alarm_rate=0.05,
        observation_variance=1.0,
        level_variance=0.0,
        require=False,
    )
    assert calls


def _reference_skipping(
    y: npt.NDArray[np.float64], level: float, slope: float | None, z: float, max_run: int
) -> tuple[npt.NDArray[np.float64], int | None]:
    """The skip rule as plain Python: an error beyond z becomes a missing value for the future."""
    seen = y.copy()
    errors = np.full(y.size, np.nan)
    run, broke = 0, None
    for t in range(2 if slope is not None else 1, y.size):
        errors[t] = _reference_errors(seen[: t + 1], 1.0, level, slope)[-1]
        if abs(errors[t]) <= z:
            run = 0
            continue
        run += 1
        if run > max_run:
            broke = t if broke is None else broke
            run = 0
        else:
            seen[t] = np.nan
    return errors, broke


@pytest.mark.parametrize("slope", [None, 0.01])
def test_the_compiled_skip_rule_equals_the_plain_loops(slope: float | None) -> None:
    rng = np.random.default_rng(21)
    y = np.cumsum(rng.normal(0.0, 0.2, 90)) + rng.normal(size=90)
    y[[20, 21, 50, 70, 71, 72, 73, 74]] += [9.0, 9.0, -8.0, 9.0, 9.0, 9.0, 9.0, 9.0]
    z = 2.5758293035489
    want, broke = _reference_skipping(y, 0.04, slope, z, 2)
    got = anomaly_scores(
        y,
        false_alarm_rate=0.01,
        observation_variance=1.0,
        level_variance=0.04,
        slope_variance=slope,
        skip_flagged=True,
        max_skipped=2,
        require=False,
    )
    ok = ~np.isnan(want)
    assert np.array_equal(ok, ~np.isnan(got.errors))
    assert got.errors[ok] == pytest.approx(want[ok], rel=1e-9)
    assert got.shift_at == broke
    assert got.shift_at is not None


def test_a_flagged_value_that_is_kept_out_does_not_hide_the_next_one() -> None:
    rng = np.random.default_rng(22)
    y = np.cumsum(rng.normal(0.0, 0.3, 200)) + rng.normal(size=200)
    y[100] += 7.0
    y[101] += 7.0
    settings = {"false_alarm_rate": 0.01, "observation_variance": 1.0, "level_variance": 0.09}
    plain = anomaly_scores(y, require=False, **settings)  # type: ignore[arg-type]
    kept_out = anomaly_scores(
        y,
        skip_flagged=True,
        max_skipped=3,
        require=False,
        **settings,  # type: ignore[arg-type]
    )
    assert abs(kept_out.errors[101]) > abs(plain.errors[101]) + 1.0
    assert kept_out.flagged[100] and kept_out.flagged[101]
    assert kept_out.skipped is not None
    assert kept_out.skipped[[100, 101]].all()
    assert kept_out.shift_at is None
    assert plain.skipped is None


def test_a_run_of_flagged_values_longer_than_the_limit_is_a_shift_and_is_refused() -> None:
    rng = np.random.default_rng(23)
    y = np.cumsum(rng.normal(0.0, 0.1, 300)) + rng.normal(size=300)
    y[150:] += 8.0
    settings = {
        "false_alarm_rate": 0.01,
        "observation_variance": 1.0,
        "level_variance": 0.01,
        "skip_flagged": True,
        "max_skipped": 3,
    }
    with pytest.raises(FilterShiftError, match="shift of the level") as raised:
        anomaly_scores(y, **settings)  # type: ignore[arg-type]
    assert raised.value.index == 153
    assert raised.value.max_skipped == 3
    got = anomaly_scores(y, require=False, **settings)  # type: ignore[arg-type]
    assert got.shift_at == 153
    assert got.skipped is not None
    assert got.skipped[150:153].all()
    assert not got.skipped[153]
    assert np.abs(got.errors[170:]).max() < 4.0


def test_the_skip_rule_follows_the_side_of_a_one_sided_alternative() -> None:
    rng = np.random.default_rng(24)
    y = rng.normal(size=120)
    y[60] = -9.0
    settings = {
        "false_alarm_rate": 0.01,
        "observation_variance": 1.0,
        "level_variance": 0.0,
        "skip_flagged": True,
        "max_skipped": 2,
        "require": False,
    }
    up = anomaly_scores(y, alternative="greater", **settings)  # type: ignore[arg-type]
    down = anomaly_scores(y, alternative="less", **settings)  # type: ignore[arg-type]
    assert up.skipped is not None and not up.skipped[60]
    assert down.skipped is not None and down.skipped[60]


def test_the_assumption_says_that_the_limit_decides_between_an_outlier_and_a_shift() -> None:
    rng = np.random.default_rng(25)
    got = anomaly_scores(
        rng.normal(size=60),
        false_alarm_rate=0.05,
        observation_variance=1.0,
        level_variance=0.0,
        skip_flagged=True,
        max_skipped=2,
        require=False,
    )
    assert "max_skipped" in got.assumption
    assert "look alike" in got.assumption


def test_the_skip_rule_needs_a_stated_limit() -> None:
    y = np.arange(30.0)
    settings = {"false_alarm_rate": 0.05, "observation_variance": 1.0, "level_variance": 0.1}
    with pytest.raises(ValueError, match="max_skipped is required"):
        anomaly_scores(y, skip_flagged=True, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not allowed without"):
        anomaly_scores(y, max_skipped=2, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 1"):
        anomaly_scores(y, skip_flagged=True, max_skipped=0, **settings)  # type: ignore[arg-type]
