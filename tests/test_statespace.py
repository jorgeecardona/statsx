"""The state-space filter, smoother and forecast (FL-1, FL-8, FL-9), against a dense Gaussian."""

import numpy as np
import numpy.typing as npt
import pytest

from statsx.filtering import FilterCheckError, anomaly_scores
from statsx.statespace import (
    StateSpace,
    StateSpaceError,
    check,
    diffuse_start,
    ewma,
    ewma_variance_ratio,
    ewma_weight,
    filter_series,
    forecast,
    smooth,
    start,
    update,
)

Floats = npt.NDArray[np.float64]


class Dense:
    """The same model as one joint Gaussian over the initial state and every random step."""

    def __init__(
        self,
        model: StateSpace,
        mean: Floats,
        cov: Floats,
        y: Floats,
        noise: Floats,
    ) -> None:
        m, n = model.size, y.size
        dim = m * (n + 1)
        prior = np.zeros((dim, dim))
        prior[:m, :m] = cov
        for t in range(n):
            prior[m * (t + 1) : m * (t + 2), m * (t + 1) : m * (t + 2)] = model.state_noise
        mu = np.zeros(dim)
        mu[:m] = mean
        loads = [np.hstack([np.eye(m), np.zeros((m, dim - m))])]
        for t in range(n):
            step = np.zeros((m, dim))
            step[:, m * (t + 1) : m * (t + 2)] = np.eye(m)
            loads.append(model.transition @ loads[-1] + step)
        self.model, self.n, self.m, self.dim = model, n, m, dim
        self.alpha = np.vstack(loads[1:])
        self.read = np.vstack([model.observation @ a for a in loads[1:]])
        self.prior, self.mu = prior, mu
        self.seen = np.flatnonzero(~np.isnan(y))
        self.y, self.noise = y, noise
        c = self.read[self.seen]
        s = c @ prior @ c.T + np.diag(noise[self.seen])
        self.s_inv = np.linalg.inv(s)
        gain = prior @ c.T @ self.s_inv
        self.xi = mu + gain @ (y[self.seen] - c @ mu)
        self.xi_cov = prior - gain @ c @ prior
        self.c = c

    def smoothed(self) -> tuple[Floats, Floats]:
        mean = (self.alpha @ self.xi).reshape(self.n, self.m)
        cov = self.alpha @ self.xi_cov @ self.alpha.T
        var = np.array(
            [
                np.diag(cov[t * self.m : (t + 1) * self.m, t * self.m : (t + 1) * self.m])
                for t in range(self.n)
            ]
        )
        return mean, var

    def observation_residual(self) -> Floats:
        out = np.full(self.n, np.nan)
        u = self.s_inv @ (self.y[self.seen] - self.c @ self.mu)
        out[self.seen] = u / np.sqrt(np.diag(self.s_inv))
        return out

    def state_residual(self) -> Floats:
        out = np.full((self.n, self.m), np.nan)
        t_mat, q = self.model.transition, self.model.state_noise
        for t in range(self.n - 1):
            step = np.zeros((self.m, self.dim))
            step[:, self.m * (t + 2) : self.m * (t + 3)] = np.eye(self.m)
            eta = step @ self.xi
            # E[eta | y] = Q r, Var(E[eta | y]) = Q N Q; here from the posterior of eta directly
            post = step @ self.xi_cov @ step.T
            var_hat = q - post
            out[t] = eta / np.sqrt(np.diag(var_hat))
        _ = t_mat
        return out


def _series(
    rng: np.random.Generator, model: StateSpace, n: int, mean: Floats, cov: Floats
) -> tuple[Floats, Floats]:
    a = rng.multivariate_normal(mean, cov)
    y = np.empty(n)
    states = np.empty((n, model.size))
    for t in range(n):
        a = model.transition @ a + rng.multivariate_normal(np.zeros(model.size), model.state_noise)
        states[t] = a
        y[t] = model.observation @ a + rng.normal(0.0, np.sqrt(model.observation_noise))
    return y, states


def _trend() -> StateSpace:
    return StateSpace.local_linear_trend(
        observation_variance=1.0, level_variance=0.2, slope_variance=0.01
    )


def test_the_filter_equals_the_dense_posterior_of_the_last_state_with_gaps_and_steps() -> None:
    rng = np.random.default_rng(1)
    model = _trend()
    mean, cov = np.array([0.5, 0.1]), np.array([[2.0, 0.3], [0.3, 1.0]])
    y, _ = _series(rng, model, 14, mean, cov)
    y[[3, 8]] = np.nan
    noise = np.exp(rng.uniform(-1.0, 1.0, 14))
    run = filter_series(model, start(model, mean, cov), y, noise=noise)
    dense = Dense(model, mean, cov, y, noise)
    smoothed_mean, smoothed_var = dense.smoothed()
    assert run.state.mean == pytest.approx(smoothed_mean[-1], abs=1e-9)
    assert np.diag(run.state.cov) == pytest.approx(smoothed_var[-1], abs=1e-9)
    assert np.isnan(run.errors[[3, 8]]).all()


def test_the_smoother_equals_the_dense_posterior_with_gaps_and_a_noise_at_each_step() -> None:
    rng = np.random.default_rng(2)
    model = _trend()
    mean, cov = np.array([0.5, 0.1]), np.array([[2.0, 0.3], [0.3, 1.0]])
    y, _ = _series(rng, model, 16, mean, cov)
    y[[0, 5, 6]] = np.nan
    noise = np.exp(rng.uniform(-1.0, 1.0, 16))
    got = smooth(model, start(model, mean, cov), y, noise=noise, require=False)
    dense = Dense(model, mean, cov, y, noise)
    want_mean, want_var = dense.smoothed()
    assert got.mean == pytest.approx(want_mean, abs=1e-8)
    assert got.variance == pytest.approx(want_var, abs=1e-8)
    assert got.uses_future


def test_the_auxiliary_residuals_equal_the_dense_residuals() -> None:
    rng = np.random.default_rng(3)
    model = StateSpace.local_level(observation_variance=1.0, level_variance=0.3)
    mean, cov = np.array([0.0]), np.array([[3.0]])
    y, _ = _series(rng, model, 12, mean, cov)
    y[4] = np.nan
    noise = np.exp(rng.uniform(-1.0, 1.0, 12))
    got = smooth(model, start(model, mean, cov), y, noise=noise, require=False)
    dense = Dense(model, mean, cov, y, noise)
    assert got.observation_residual == pytest.approx(
        dense.observation_residual(), nan_ok=True, abs=1e-8
    )
    assert got.state_residual == pytest.approx(dense.state_residual(), nan_ok=True, abs=1e-8)


@pytest.mark.parametrize("trend", [False, True])
def test_the_filter_gives_the_errors_of_anomaly_scores(*, trend: bool) -> None:
    rng = np.random.default_rng(4)
    y = np.cumsum(rng.normal(0.0, 0.3, 300)) + rng.normal(size=300)
    y[[50, 120]] = np.nan
    if trend:
        model = StateSpace.local_linear_trend(
            observation_variance=1.0, level_variance=0.09, slope_variance=0.001
        )
        scores = anomaly_scores(
            y,
            false_alarm_rate=0.01,
            observation_variance=1.0,
            level_variance=0.09,
            slope_variance=0.001,
            require=False,
        )
    else:
        model = StateSpace.local_level(observation_variance=1.0, level_variance=0.09)
        scores = anomaly_scores(
            y, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09, require=False
        )
    run = filter_series(model, diffuse_start(model, scale=1e12), y)
    ok = ~np.isnan(scores.errors)
    assert np.isnan(run.errors[[50, 120]]).all()
    assert run.errors[ok] == pytest.approx(scores.errors[ok], abs=1e-4)


def test_updating_one_observation_at_a_time_equals_the_batch() -> None:
    rng = np.random.default_rng(5)
    model = _trend()
    state = start(model, [0.0, 0.0], np.eye(2))
    y, _ = _series(rng, model, 60, np.zeros(2), np.eye(2))
    y[[7, 30]] = np.nan
    batch = filter_series(model, state, y)
    errors: list[float] = []
    step = update(model, state, float(y[0]))
    state = step.state
    errors.append(step.error)
    for value in y[1:]:
        step = update(model, state, float(value))
        state = step.state
        errors.append(step.error)
    assert np.array(errors) == pytest.approx(batch.errors, nan_ok=True, abs=1e-12)
    assert state.mean == pytest.approx(batch.state.mean, abs=1e-12)
    assert state.cov == pytest.approx(batch.state.cov, abs=1e-12)
    assert state.n_observed == 58
    assert state.n_missing == 2
    assert step.forecast.mean == pytest.approx(batch.forecast_mean[-1], abs=1e-12)
    assert step.forecast.lower < step.forecast.mean < step.forecast.upper


def _plain_form_asymmetry(kappa: float, n: int) -> float:
    """The same recursion with P = (I - KZ) P, for the contrast."""
    t_mat = np.array([[1.0, 1.0], [0.0, 1.0]])
    z = np.array([1.0, 0.0])
    p = kappa * np.eye(2)
    worst = 0.0
    for _ in range(n):
        p = t_mat @ p @ t_mat.T
        gain = p @ z / (z @ p @ z + 1.0)
        p = (np.eye(2) - np.outer(gain, z)) @ p
        worst = max(worst, abs(p[0, 1] - p[1, 0]))
    return worst


def test_the_joseph_covariance_stays_symmetric_and_non_negative_where_the_plain_form_does_not() -> (
    None
):
    model = StateSpace.local_linear_trend(
        observation_variance=1.0, level_variance=0.0, slope_variance=0.0
    )
    rng = np.random.default_rng(6)
    y = rng.normal(size=2000)
    run = filter_series(model, diffuse_start(model, scale=1e16), y)
    cov = run.state.cov
    assert np.abs(cov - cov.T).max() <= 1e-9 * max(1.0, np.abs(cov).max())
    assert np.linalg.eigvalsh(cov).min() >= -1e-9
    assert run.variance.min() >= -1e-9
    assert _plain_form_asymmetry(1e16, 50) > 1e-3


def test_a_million_updates_with_almost_no_noise_keep_the_covariance_valid() -> None:
    model = StateSpace.local_linear_trend(
        observation_variance=1e-3, level_variance=0.0, slope_variance=0.0
    )
    rng = np.random.default_rng(7)
    y = np.cumsum(np.full(1_000_000, 0.01)) + rng.normal(0.0, np.sqrt(1e-3), 1_000_000)
    run = filter_series(model, diffuse_start(model), y)
    cov = run.state.cov
    assert np.abs(cov - cov.T).max() <= 1e-12 * max(1.0, np.abs(cov).max())
    assert np.linalg.eigvalsh(cov).min() >= -1e-12
    assert run.variance.min() >= -1e-12
    assert np.all(np.isfinite(run.mean))


def test_the_forecast_variance_adds_the_state_noise_of_each_step() -> None:
    rng = np.random.default_rng(8)
    model = _trend()
    y, _ = _series(rng, model, 120, np.zeros(2), np.eye(2))
    state = filter_series(model, diffuse_start(model), y).state
    path = forecast(model, state, 6, require=False)
    a, p = state.mean, state.cov
    for h in range(6):
        a = model.transition @ a
        p = model.transition @ p @ model.transition.T + model.state_noise
        assert path.mean[h] == pytest.approx(float(model.observation @ a), abs=1e-12)
        assert path.variance[h] == pytest.approx(
            float(model.observation @ p @ model.observation) + 1.0, abs=1e-12
        )
    assert np.all(np.diff(path.variance) > 0.0)


def test_the_interval_of_a_forecast_holds_its_level() -> None:
    rng = np.random.default_rng(9)
    model = StateSpace.local_level(observation_variance=1.0, level_variance=0.1)
    hits, total = 0, 0
    for _ in range(500):
        y, _ = _series(rng, model, 105, np.zeros(1), np.eye(1) * 2.0)
        state = filter_series(model, diffuse_start(model), y[:100]).state
        path = forecast(model, state, 5, level=0.9, check_level=1e-6)
        hits += int(np.sum((y[100:] >= path.lower) & (y[100:] <= path.upper)))
        total += 5
    assert hits / total == pytest.approx(0.9, abs=0.03)


def test_the_one_step_forecast_of_the_filter_holds_its_level() -> None:
    rng = np.random.default_rng(10)
    model = _trend()
    y, _ = _series(rng, model, 4000, np.zeros(2), np.eye(2))
    run = filter_series(model, diffuse_start(model), y, level=0.8)
    inside = (y[1:] >= run.forecast_lower[:-1]) & (y[1:] <= run.forecast_upper[:-1])
    assert inside[10:].mean() == pytest.approx(0.8, abs=0.03)


def test_variances_that_do_not_fit_are_refused_by_the_forecast_and_the_smoother() -> None:
    rng = np.random.default_rng(11)
    true = StateSpace.local_level(observation_variance=1.0, level_variance=0.1)
    wrong = StateSpace.local_level(observation_variance=0.1, level_variance=0.01)
    y, _ = _series(rng, true, 300, np.zeros(1), np.eye(1))
    state = filter_series(wrong, diffuse_start(wrong), y).state
    assert not check(state).passed
    with pytest.raises(FilterCheckError, match="variance 1"):
        forecast(wrong, state, 3)
    assert not forecast(wrong, state, 3, require=False).check.passed
    with pytest.raises(FilterCheckError, match="variance 1"):
        smooth(wrong, diffuse_start(wrong), y)
    good = filter_series(true, diffuse_start(true), y).state
    assert forecast(true, good, 3, check_level=1e-6).check.passed


def test_the_logged_check_equals_the_check_of_the_errors_taken_in_pieces() -> None:
    rng = np.random.default_rng(12)
    model = _trend()
    y, _ = _series(rng, model, 200, np.zeros(2), np.eye(2))
    whole = filter_series(model, diffuse_start(model), y).state
    first = filter_series(model, diffuse_start(model), y[:77]).state
    parts = filter_series(model, first, y[77:]).state
    assert parts.log.count == whole.log.count
    assert parts.log.sum_squares == pytest.approx(whole.log.sum_squares, rel=1e-12)
    assert parts.log.lag_products == pytest.approx(whole.log.lag_products, rel=1e-9)
    assert check(parts).whiteness.statistic == pytest.approx(
        check(whole).whiteness.statistic, rel=1e-9
    )


def test_one_bad_value_shows_in_the_observation_residual_and_a_shift_in_the_state_residual() -> (
    None
):
    rng = np.random.default_rng(13)
    model = StateSpace.local_level(observation_variance=1.0, level_variance=0.01)
    y, _ = _series(rng, model, 200, np.zeros(1), np.eye(1))
    bad = y.copy()
    bad[60] += 9.0
    out = smooth(model, diffuse_start(model), bad, require=False)
    assert 60 in out.outliers()
    assert out.breaks().size == 0 or 60 not in out.breaks()
    shifted = y.copy()
    shifted[120:] += 6.0
    out = smooth(model, diffuse_start(model), shifted, require=False)
    assert any(117 <= b <= 121 for b in out.breaks())
    assert 60 not in out.outliers()


def test_a_model_or_a_state_that_is_not_valid_is_refused() -> None:
    eye = np.eye(2)
    with pytest.raises(StateSpaceError, match="positive semi-definite"):
        StateSpace(eye, np.array([1.0, 0.0]), np.diag([1.0, -1.0]), 1.0)
    with pytest.raises(StateSpaceError, match="symmetric"):
        StateSpace(eye, np.array([1.0, 0.0]), np.array([[1.0, 0.5], [0.0, 1.0]]), 1.0)
    with pytest.raises(StateSpaceError, match="above 0"):
        StateSpace(eye, np.array([1.0, 0.0]), eye, 0.0)
    with pytest.raises(StateSpaceError, match="observation"):
        StateSpace(eye, np.ones(3), eye, 1.0)
    with pytest.raises(StateSpaceError, match="square"):
        StateSpace(np.ones((2, 3)), np.ones(2), eye, 1.0)
    model = _trend()
    with pytest.raises(StateSpaceError, match="positive semi-definite"):
        start(model, [0.0, 0.0], np.diag([1.0, -1.0]))
    with pytest.raises(StateSpaceError, match="mean"):
        start(model, [0.0], eye)
    with pytest.raises(ValueError, match="scale"):
        diffuse_start(model, scale=0.0)


def test_bad_series_and_settings_are_refused() -> None:
    model = StateSpace.local_level(observation_variance=1.0, level_variance=0.1)
    state = diffuse_start(model)
    with pytest.raises(ValueError, match="non-empty"):
        filter_series(model, state, np.array([]))
    with pytest.raises(ValueError, match="finite"):
        filter_series(model, state, np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="level"):
        filter_series(model, state, np.array([1.0, 2.0]), level=1.0)
    with pytest.raises(ValueError, match="noise"):
        filter_series(model, state, np.array([1.0, 2.0]), noise=np.ones(3))
    with pytest.raises(ValueError, match="above 0"):
        filter_series(model, state, np.array([1.0, 2.0]), noise=np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="steps"):
        forecast(model, filter_series(model, state, np.arange(30.0)).state, 0)
    with pytest.raises(ValueError, match="needs at least"):
        check(filter_series(model, state, np.array([1.0, 2.0, 3.0])).state)


def test_the_weight_of_the_weighted_mean_is_the_gain_of_the_settled_filter() -> None:
    assert ewma_weight(1.0, 1.0) == pytest.approx((np.sqrt(5.0) - 1.0) / 2.0, abs=1e-15)
    assert ewma_variance_ratio(ewma_weight(1.0, 1.0)) == pytest.approx(1.0, abs=1e-14)
    for ratio in (0.01, 0.3, 1.0, 25.0):
        w = ewma_weight(2.0, 2.0 * ratio)
        assert ewma_variance_ratio(w) == pytest.approx(ratio, rel=1e-12)
        # the gain of the filter, from the steady-state predicted variance p = P / H
        p = (ratio + np.sqrt(ratio * ratio + 4.0 * ratio)) / 2.0
        assert w == pytest.approx(p / (1.0 + p), rel=1e-12)


@pytest.mark.parametrize("ratio", [0.01, 0.3, 1.0, 25.0])
def test_the_weighted_mean_equals_the_level_of_the_filter_after_it_has_settled(
    ratio: float,
) -> None:
    rng = np.random.default_rng(31)
    model = StateSpace.local_level(observation_variance=1.0, level_variance=ratio)
    y, _ = _series(rng, model, 600, np.zeros(1), np.eye(1))
    fit = ewma(y, observation_variance=1.0, level_variance=ratio)
    run = filter_series(model, diffuse_start(model), y)
    assert fit.level[300:] == pytest.approx(run.mean[300:, 0], abs=1e-9)
    assert fit.weight == pytest.approx(ewma_weight(1.0, ratio))
    plain = np.empty(y.size)
    m = y[0]
    for t, value in enumerate(y):
        m += fit.weight * (value - m)
        plain[t] = m
    assert fit.level == pytest.approx(plain, abs=1e-12)


def test_a_weight_is_the_same_as_the_variances_it_comes_from() -> None:
    y = np.cumsum(np.random.default_rng(32).normal(size=50))
    by_weight = ewma(y, weight=0.25)
    by_variance = ewma(y, observation_variance=1.0, level_variance=ewma_variance_ratio(0.25))
    assert by_variance.weight == pytest.approx(0.25, abs=1e-14)
    assert by_variance.level == pytest.approx(by_weight.level, abs=1e-12)
    assert by_weight.variance_ratio == pytest.approx(0.25**2 / 0.75)
    assert "constant variances" in by_weight.assumption


def test_the_weighted_mean_is_refused_for_a_variance_at_each_step_and_for_missing_values() -> None:
    y = np.arange(20.0)
    with pytest.raises(ValueError, match="constant variances"):
        ewma(y, observation_variance=np.ones(20), level_variance=0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="constant variances"):
        ewma(y, observation_variance=1.0, level_variance=np.full(20, 0.1))  # type: ignore[arg-type]
    gap = y.copy()
    gap[5] = np.nan
    with pytest.raises(ValueError, match="no missing value"):
        ewma(gap, weight=0.3)
    with pytest.raises(ValueError, match="finite"):
        ewma(np.append(y, np.inf), weight=0.3)
    with pytest.raises(ValueError, match="not both"):
        ewma(y, weight=0.3, observation_variance=1.0, level_variance=0.1)
    with pytest.raises(ValueError, match="not both"):
        ewma(y)
    with pytest.raises(ValueError, match="not both"):
        ewma(y, observation_variance=1.0)
    with pytest.raises(ValueError, match="weight must be in"):
        ewma(y, weight=1.0)
    with pytest.raises(ValueError, match="weight must be in"):
        ewma(y, weight=0.0)
    with pytest.raises(ValueError, match="above 0"):
        ewma_weight(1.0, 0.0)
    with pytest.raises(ValueError, match="non-empty"):
        ewma(np.array([]), weight=0.3)
