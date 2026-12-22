"""A linear Gaussian state-space model filtered one observation at a time, smoothed and forecast.

``StateSpace`` states the model: ``y_t = Z a_t + e_t`` and ``a_{t+1} = T a_t + w_t``, one
observation per step, with noise variances the caller states. ``update`` takes the state and one
new observation and returns the next state, the standardised one-step error and the forecast of the
next observation with an interval. ``filter_series`` does the same over many observations in one
call. ``smooth`` gives the state at each past date from all the data, and the auxiliary residuals
that tell one bad value from a lasting shift. ``forecast`` looks several steps ahead.

The covariance update is the Joseph form ``P = (I - KZ) P (I - KZ)' + H K K'``, kept symmetric,
which stays positive semi-definite where ``P = (I - KZ) P`` does not.

Every function takes the variances as known. A smoothed value uses the future, so it is not for an
alarm: use ``statsx.filtering.anomaly_scores`` for that.

This is a statistical tool, not a medical device. It must not be the only basis of a decision
about the health or safety of a person.

References:
    Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed.
    Oxford University Press. Chapter 4 (filter, smoother, forecast).
    https://doi.org/10.1093/acprof:oso/9780199641178.001.0001.

    Bucy, R. S., & Joseph, P. D. (1968). *Filtering for Stochastic Processes with Applications to
    Guidance*. Interscience. The Joseph form of the covariance update.

    Harvey, A. C., & Koopman, S. J. (1992). Diagnostic checking of unobserved-components time
    series models. *Journal of Business & Economic Statistics* 10(4):377-389.
    https://doi.org/10.1080/07350015.1992.10509913. The auxiliary residuals.

    Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models.
    *Biometrika* 65(2):297-303. https://doi.org/10.1093/biomet/65.2.297.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx.errors import StatsxError
from statsx.filtering import (
    MAX_LAGS,
    FilterCheck,
    FilterCheckError,
    ScaleCheck,
    Whiteness,
    _check,  # pyright: ignore[reportPrivateUsage]
)
from statsx.special import chi2_cdf, chi2_sf, norm_ppf

Floats = npt.NDArray[np.float64]

DIFFUSE_SCALE = 1e8
SYMMETRY_TOLERANCE = 1e-9
MATRIX_NDIM = 2


class StateSpaceError(StatsxError, ValueError):
    """The model or the state is not a valid linear Gaussian state-space model."""


def _matrix(values: npt.ArrayLike, name: str, rows: int | None = None) -> Floats:
    a = np.array(values, dtype=np.float64)
    if (
        a.ndim != MATRIX_NDIM
        or a.shape[0] != a.shape[1]
        or (rows is not None and a.shape[0] != rows)
    ):
        raise StateSpaceError(
            f"{name} must be a square matrix{'' if rows is None else f' of {rows}'}"
        )
    if not np.all(np.isfinite(a)):
        raise StateSpaceError(f"{name} must hold finite values")
    return a


def _covariance(values: npt.ArrayLike, name: str, size: int) -> Floats:
    a = _matrix(values, name, size)
    scale = max(1.0, float(np.abs(a).max()))
    if np.abs(a - a.T).max() > SYMMETRY_TOLERANCE * scale:
        raise StateSpaceError(f"{name} must be symmetric")
    sym = 0.5 * (a + a.T)
    if float(np.linalg.eigvalsh(sym).min()) < -SYMMETRY_TOLERANCE * scale:
        raise StateSpaceError(f"{name} must be positive semi-definite")
    return sym


@dataclass(frozen=True, slots=True)
class StateSpace:
    """A linear Gaussian state-space model with one observation per step.

    Args:
        transition: ``T``, the ``m`` by ``m`` matrix that moves the state one step.
        observation: ``Z``, the ``m`` values that read the observation off the state.
        state_noise: ``Q``, the ``m`` by ``m`` covariance of the random step of the state:
            symmetric, positive semi-definite.
        observation_noise: ``H``, the variance of the noise of an observation, above 0.
        assumption: What the results rest on.

    Raises:
        StateSpaceError: If a shape is wrong, a value is not finite, ``state_noise`` is not
            symmetric and positive semi-definite, or ``observation_noise`` is not above 0.
    """

    transition: Floats
    observation: Floats
    state_noise: Floats
    observation_noise: float
    assumption: str = field(
        default=(
            "The series is the observation of a state that follows the stated linear Gaussian "
            "model, and the transition, the observation and the two noise variances stated are "
            "the true ones."
        ),
        repr=False,
    )

    def __post_init__(self) -> None:
        t = _matrix(self.transition, "transition")
        size = t.shape[0]
        z = np.array(self.observation, dtype=np.float64)
        if z.shape != (size,) or not np.all(np.isfinite(z)):
            raise StateSpaceError(f"observation must be {size} finite values")
        q = _covariance(self.state_noise, "state_noise", size)
        h = float(self.observation_noise)
        if not math.isfinite(h) or h <= 0.0:
            raise StateSpaceError(f"observation_noise must be a finite number above 0, got {h}")
        object.__setattr__(self, "transition", t)
        object.__setattr__(self, "observation", z)
        object.__setattr__(self, "state_noise", q)
        object.__setattr__(self, "observation_noise", h)

    @property
    def size(self) -> int:
        """Return ``m``, the number of values in the state."""
        return int(self.transition.shape[0])

    @classmethod
    def local_level(cls, *, observation_variance: float, level_variance: float) -> StateSpace:
        """Return the local level model: a level plus noise, the level moving by a random step."""
        return cls(
            np.eye(1), np.ones(1), np.array([[float(level_variance)]]), float(observation_variance)
        )

    @classmethod
    def local_linear_trend(
        cls, *, observation_variance: float, level_variance: float, slope_variance: float
    ) -> StateSpace:
        """Return the local linear trend: a level and a slope that each move by a random step."""
        return cls(
            np.array([[1.0, 1.0], [0.0, 1.0]]),
            np.array([1.0, 0.0]),
            np.diag([float(level_variance), float(slope_variance)]),
            float(observation_variance),
        )


@dataclass(frozen=True, slots=True)
class ErrorLog:
    """What a filter keeps of its standardised errors, to check them later in constant memory.

    Args:
        count: Errors logged.
        sum_squares: Their sum of squares.
        recent: The last ``MAX_LAGS`` errors.
        lag_products: ``sum e_t e_(t-k)`` for ``k`` from 1 to ``MAX_LAGS``.
    """

    count: int
    sum_squares: float
    recent: Floats
    lag_products: Floats

    @staticmethod
    def empty() -> ErrorLog:
        """Return a log with no error."""
        return ErrorLog(0, 0.0, np.empty(0), np.zeros(MAX_LAGS))

    def extend(self, errors: Floats) -> ErrorLog:
        """Return the log after the observed values of ``errors`` (NaN is skipped)."""
        new = errors[~np.isnan(errors)]
        if new.size == 0:
            return self
        both = np.concatenate([self.recent, new])
        lags = self.lag_products.copy()
        base = self.recent.size
        for k in range(1, MAX_LAGS + 1):
            start = max(base, k)
            if start >= both.size:
                continue
            lags[k - 1] += float(both[start:] @ both[start - k : both.size - k])
        return ErrorLog(
            self.count + new.size,
            self.sum_squares + float(new @ new),
            both[-MAX_LAGS:],
            lags,
        )


@dataclass(frozen=True, slots=True)
class FilterState:
    """The state of a filter after some observations: what is needed to take the next one.

    Args:
        mean: The filtered mean of the state.
        cov: Its covariance, symmetric and positive semi-definite.
        n_observed: Observations used.
        n_missing: Missing observations skipped.
        diffuse_left: Observations still to come that fix an approximate diffuse start: their
            errors are not logged.
        log: The log of the standardised errors, for ``check``.
    """

    mean: Floats
    cov: Floats
    n_observed: int
    n_missing: int
    diffuse_left: int
    log: ErrorLog


def start(model: StateSpace, mean: npt.ArrayLike, cov: npt.ArrayLike) -> FilterState:
    """Return the state before the first observation, with the mean and covariance stated.

    The first prediction is ``T mean``, so ``mean`` is the state one step before the first
    observation.

    Raises:
        StateSpaceError: If ``mean`` has the wrong length, or ``cov`` is not symmetric and
            positive semi-definite.
    """
    m = model.size
    a = np.array(mean, dtype=np.float64)
    if a.shape != (m,) or not np.all(np.isfinite(a)):
        raise StateSpaceError(f"mean must be {m} finite values")
    return FilterState(a, _covariance(cov, "cov", m), 0, 0, 0, ErrorLog.empty())


def diffuse_start(model: StateSpace, *, scale: float = DIFFUSE_SCALE) -> FilterState:
    """Return a start that knows nothing: mean 0 and covariance ``scale`` times the identity.

    The start is approximately diffuse: the errors of the first ``m`` observations are not used
    in a check, and the result differs from an exact diffuse start by about ``1 / scale`` of the
    scale of the data. The Joseph form keeps the covariance valid at a large ``scale``.

    Raises:
        ValueError: If ``scale`` is not above 0.
    """
    if not scale > 0.0:
        raise ValueError(f"scale must be above 0, got {scale}")
    m = model.size
    return FilterState(np.zeros(m), scale * np.eye(m), 0, 0, m, ErrorLog.empty())


@dataclass(frozen=True, slots=True)
class Forecast:
    """The forecast of one observation, with a normal interval.

    Args:
        mean: The forecast.
        variance: Its variance: the state variance read off by ``Z``, plus the noise.
        lower: Lower end of the interval.
        upper: Upper end.
        level: Coverage of the interval.
    """

    mean: float
    variance: float
    lower: float
    upper: float
    level: float


@dataclass(frozen=True, slots=True)
class Update:
    """The result of one observation: the next state, how surprising it was, and the forecast.

    Args:
        state: The filtered state after the observation.
        error: The standardised one-step error of the observation, NaN when it was missing.
        forecast: The forecast of the next observation.
        assumption: What the result rests on.
    """

    state: FilterState
    error: float
    forecast: Forecast
    assumption: str = field(
        default=(
            "The model and its variances are the true ones, so that the errors are independent "
            "standard normal and the interval holds its level; the interval does not allow for "
            "variances that were estimated."
        ),
        repr=False,
    )


@dataclass(frozen=True, slots=True)
class FilterRun:
    """The result of filtering many observations.

    Args:
        mean: The filtered mean of the state after each observation, ``n`` by ``m``.
        variance: The filtered variance of each state value, ``n`` by ``m``.
        errors: The standardised one-step error of each observation. NaN where missing and for the
            first ``m`` observations after an approximate diffuse start.
        forecast_mean: The forecast of the next observation, made after each observation.
        forecast_lower: Lower end of its interval.
        forecast_upper: Upper end.
        level: Coverage of the intervals.
        state: The final state, to continue from.
        assumption: What the result rests on.
    """

    mean: Floats
    variance: Floats
    errors: Floats
    forecast_mean: Floats
    forecast_lower: Floats
    forecast_upper: Floats
    level: float
    state: FilterState
    assumption: str = field(
        default=(
            "The model and its variances are the true ones, so that the errors are independent "
            "standard normal and the intervals hold their level."
        ),
        repr=False,
    )


def _series(
    y: npt.ArrayLike, noise: npt.ArrayLike | None, model: StateSpace
) -> tuple[Floats, Floats]:
    a = np.array(y, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("y must be a non-empty 1-D array")
    if np.any(np.isinf(a)):
        raise ValueError("y must hold finite values or NaN for a missing one")
    if noise is None:
        return a, np.full(a.size, model.observation_noise)
    h = np.array(noise, dtype=np.float64)
    if h.shape != a.shape:
        raise ValueError(f"noise must have one value for each of the {a.size} observations")
    bad = ~np.isnan(a) & ~(np.isfinite(h) & (h > 0.0))
    if np.any(bad):
        raise ValueError(f"noise must be finite and above 0 where y is observed, got {h[bad][0]}")
    return a, np.where(np.isnan(a), 1.0, h)


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def filter_series(
    model: StateSpace,
    state: FilterState,
    y: npt.ArrayLike,
    *,
    level: float = 0.95,
    noise: npt.ArrayLike | None = None,
) -> FilterRun:
    """Return the filter over ``y``, from ``state``, in one pass.

    Each observation gives the filtered state, its standardised one-step error and the forecast of
    the next observation. A NaN in ``y`` is a missing observation: the state is predicted and not
    updated, and the error is NaN. The result is the same as ``update`` called once for each
    observation, and much faster.

    Args:
        model: The model.
        state: The state before the first value of ``y``.
        y: The observations, a 1-D array, NaN for a missing one.
        level: Coverage of the forecast intervals, in (0, 1).
        noise: The variance of the noise at each step, one value for each observation. None
            uses ``model.observation_noise`` at every step. A value is not used where ``y`` is
            missing. The forecast after the last value uses ``model.observation_noise``.

    Raises:
        ValueError: If ``y`` or ``noise`` has the wrong shape or an invalid value, or ``level``
            is out of range.
    """
    _check_level(level)
    a, h = _series(y, noise, model)
    means, variances, errors, fmean, fvar, last_mean, last_cov = _accel.kalman_run(
        np.ascontiguousarray(a),
        h,
        model.observation_noise,
        model.transition,
        model.observation,
        model.state_noise,
        state.mean,
        state.cov,
    )
    skip = np.zeros(a.size, dtype=bool)
    if state.diffuse_left:
        seen = np.flatnonzero(~np.isnan(a))[: state.diffuse_left]
        skip[seen] = True
        errors = np.where(skip, np.nan, errors)
    z = float(norm_ppf((1.0 + level) / 2.0))
    sd = np.sqrt(fvar)
    observed = int((~np.isnan(a)).sum())
    final = FilterState(
        last_mean,
        0.5 * (last_cov + last_cov.T),
        state.n_observed + observed,
        state.n_missing + a.size - observed,
        max(0, state.diffuse_left - observed),
        state.log.extend(errors),
    )
    return FilterRun(means, variances, errors, fmean, fmean - z * sd, fmean + z * sd, level, final)


def update(model: StateSpace, state: FilterState, y: float, *, level: float = 0.95) -> Update:
    """Return the state after one observation, its standardised error and the next forecast.

    A NaN ``y`` is a missing observation: the state is predicted, not updated, and the error is NaN.

    Args:
        model: The model.
        state: The state before ``y``.
        y: The new observation.
        level: Coverage of the forecast interval, in (0, 1).

    Raises:
        ValueError: If ``y`` is infinite or ``level`` is out of range.
    """
    run = filter_series(model, state, np.array([float(y)]), level=level)
    z = float(norm_ppf((1.0 + level) / 2.0))
    mean = float(run.forecast_mean[0])
    sd = (float(run.forecast_upper[0]) - mean) / z
    return Update(
        state=run.state,
        error=float(run.errors[0]),
        forecast=Forecast(
            mean, sd * sd, float(run.forecast_lower[0]), float(run.forecast_upper[0]), level
        ),
    )


def check(state: FilterState, *, level: float = 0.01, lags: int | None = None) -> FilterCheck:
    """Return the checks on the standardised errors that a filter has logged.

    The Ljung-Box test that the errors are not correlated (autocorrelations taken about 0, which
    is their mean when the model is right), and the chi-square test that their sum of squares is
    right for variance 1. Each fails at ``level``.

    Raises:
        ValueError: If ``level`` is out of range, or fewer errors are logged than ``lags + 2``.
    """
    _check_level(level)
    log = state.log
    chosen = max(1, min(MAX_LAGS, log.count // 5)) if lags is None else lags
    if not 1 <= chosen <= MAX_LAGS:
        raise ValueError(f"lags must be between 1 and {MAX_LAGS}, got {lags}")
    n = log.count
    if n < chosen + 2:
        raise ValueError(
            f"the filter has logged {n} errors, and a check with {chosen} lags needs at least "
            f"{chosen + 2}: give more observations or fewer lags"
        )
    r = log.lag_products[:chosen] / log.sum_squares
    k = np.arange(1, chosen + 1)
    q = float(n * (n + 2) * np.sum(r**2 / (n - k)))
    p_white = float(chi2_sf(q, chosen))
    whiteness = Whiteness(q, chosen, p_white, chosen, r, p_white >= level)
    total = log.sum_squares
    p_scale = min(1.0, 2.0 * min(float(chi2_cdf(total, n)), float(chi2_sf(total, n))))
    scale = ScaleCheck(total, n, p_scale, p_scale >= level)
    reasons: list[str] = []
    if not whiteness.passed:
        reasons.append(
            f"the errors are correlated (Ljung-Box Q = {q:.1f} on {chosen} lags, p = {p_white:.2g})"
        )
    if not scale.passed:
        reasons.append(
            f"the errors do not have variance 1 (sum of squares {total:.1f} on {n} errors, "
            f"p = {p_scale:.2g}): the variances stated do not fit"
        )
    return FilterCheck(whiteness, scale, level, n, tuple(reasons))


@dataclass(frozen=True, slots=True)
class ForecastPath:
    """The forecast of the next observations, with intervals.

    Args:
        mean: The forecast ``h`` steps ahead, for ``h`` from 1.
        variance: Its variance.
        lower: Lower end of the interval.
        upper: Upper end.
        level: Coverage of the intervals.
        check: The check on the errors of the filter that the forecast starts from.
        assumption: What the intervals rest on.
    """

    mean: Floats
    variance: Floats
    lower: Floats
    upper: Floats
    level: float
    check: FilterCheck
    assumption: str = field(
        default=(
            "The model and its variances are the true ones. The interval takes the variances as "
            "known, so it is too narrow when they were estimated, and it does not allow for a "
            "change of the model after the last observation."
        ),
        repr=False,
    )


def forecast(  # noqa: PLR0913 (settings are keyword-only)
    model: StateSpace,
    state: FilterState,
    steps: int,
    *,
    level: float = 0.95,
    check_level: float = 0.01,
    require: bool = True,
) -> ForecastPath:
    """Return the forecast ``steps`` steps ahead from a filter, with intervals.

    The mean ``h`` steps ahead is ``Z T^h a`` and its variance is ``Z P_h Z' + H``, with
    ``P_h = T P_(h-1) T' + Q`` from the filtered covariance ``P``. The interval is normal.

    The intervals hold their level only when the model fits. So before it gives a forecast the
    function checks the errors that the filter logged (see ``check``). When a check fails it
    raises ``FilterCheckError``. With ``require=False`` it returns the forecast with the failed
    check, and the intervals are not to be trusted.

    Args:
        model: The model.
        state: The filtered state to forecast from.
        steps: Number of steps ahead, at least 1.
        level: Coverage of the intervals, in (0, 1).
        check_level: Each check fails when its p-value is below this.
        require: When True, raise if a check fails.

    Raises:
        FilterCheckError: If a check fails and ``require`` is True.
        ValueError: If ``steps`` is below 1, a level is out of range, or too few errors are
            logged to check.
    """
    _check_level(level)
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    verdict = check(state, level=check_level)
    if require and not verdict.passed:
        raise FilterCheckError(verdict)
    a, p = state.mean, state.cov
    means = np.empty(steps)
    variances = np.empty(steps)
    for h in range(steps):
        a = model.transition @ a
        p = model.transition @ p @ model.transition.T + model.state_noise
        means[h] = float(model.observation @ a)
        variances[h] = float(model.observation @ p @ model.observation) + model.observation_noise
    z = float(norm_ppf((1.0 + level) / 2.0))
    sd = np.sqrt(variances)
    return ForecastPath(means, variances, means - z * sd, means + z * sd, level, verdict)


@dataclass(frozen=True, slots=True)
class SmoothedSeries:
    """The state at each past date given all the data, and the residuals that explain a surprise.

    A smoothed value uses the observations after it. It is not for an alarm.

    Args:
        mean: The smoothed mean of the state at each observation, ``n`` by ``m``.
        variance: The variance of each state value given all the data.
        observation_residual: The standardised auxiliary residual of the observation noise at each
            step (Harvey and Koopman, 1992). NaN where missing. Large (about 3) for one bad value.
        state_residual: The standardised auxiliary residual of the random step of each state value
            from step ``t`` to ``t + 1``, ``n`` by ``m``. NaN for the last step. Large for a lasting
            shift of that value.
        check: The check on the errors of the filter pass.
        uses_future: Always True. A smoothed value uses the observations after it.
        assumption: What the result rests on.
    """

    mean: Floats
    variance: Floats
    observation_residual: Floats
    state_residual: Floats
    check: FilterCheck
    uses_future: bool = True
    assumption: str = field(
        default=(
            "The model and its variances are the true ones. A smoothed value uses the "
            "observations after it, so it is not for an alarm and it is not what a filter knew at "
            "the time."
        ),
        repr=False,
    )

    def outliers(self, threshold: float = 3.0) -> npt.NDArray[np.intp]:
        """Return the steps where the observation residual is beyond ``threshold``: bad values."""
        with np.errstate(invalid="ignore"):
            return np.flatnonzero(np.abs(self.observation_residual) > threshold)

    def breaks(self, threshold: float = 3.0, component: int = 0) -> npt.NDArray[np.intp]:
        """Return the steps where a state residual is beyond ``threshold``: lasting shifts."""
        with np.errstate(invalid="ignore"):
            return np.flatnonzero(np.abs(self.state_residual[:, component]) > threshold)


def smooth(  # noqa: PLR0913 (settings are keyword-only)
    model: StateSpace,
    state: FilterState,
    y: npt.ArrayLike,
    *,
    noise: npt.ArrayLike | None = None,
    check_level: float = 0.01,
    require: bool = True,
) -> SmoothedSeries:
    """Return the state at each date from all of ``y`` (the fixed-interval smoother).

    The recursion is the backward one of Durbin and Koopman (2012, section 4.4), from the same
    forward pass as ``filter_series``. The auxiliary residuals are those of Harvey and Koopman
    (1992): the standardised residual of the observation noise points at one bad value, and the
    standardised residual of the state step points at a lasting shift.

    The result uses the future of each date, so it is not for an alarm. And it holds only when the
    model fits, so the function checks the errors of the forward pass (see ``check``) and raises
    ``FilterCheckError`` when a check fails. With ``require=False`` it returns the result with the
    failed check.

    Args:
        model: The model.
        state: The state before the first value of ``y``.
        y: The observations, a 1-D array, NaN for a missing one.
        noise: The variance of the noise at each step, as in ``filter_series``.
        check_level: Each check fails when its p-value is below this.
        require: When True, raise if a check fails.

    Raises:
        FilterCheckError: If a check fails and ``require`` is True.
        ValueError: If ``y`` or ``noise`` is invalid, or too few errors are available to check.
    """
    _check_level(check_level)
    a, h = _series(y, noise, model)
    run = filter_series(model, state, a, noise=noise)
    verdict = _check(run.errors, None, None, check_level)
    if require and not verdict.passed:
        raise FilterCheckError(verdict)
    means, variances, obs, resid = _accel.kalman_smooth(
        np.ascontiguousarray(a),
        h,
        model.transition,
        model.observation,
        model.state_noise,
        state.mean,
        state.cov,
    )
    return SmoothedSeries(means, variances, obs, resid, verdict)


@dataclass(frozen=True, slots=True)
class Ewma:
    """An exponentially weighted mean, and the local level model it is optimal for.

    Args:
        level: The weighted mean after each observation: ``m_0 = y_0`` and
            ``m_t = m_(t-1) + weight * (y_t - m_(t-1))``.
        weight: The weight of the new observation, in (0, 1).
        variance_ratio: The level variance over the observation variance of the local level model
            for which this weight is the steady-state gain of the filter: ``weight**2 / (1 - weight)``.
        assumption: What the equivalence rests on.
    """

    level: Floats
    weight: float
    variance_ratio: float
    assumption: str = field(
        default=(
            "The series is a local level model with constant variances and no missing value, and "
            "then this weight is the steady-state gain of its filter. With a variance that changes "
            "by step, or a missing value, the gain changes and the equivalence does not hold."
        ),
        repr=False,
    )


def ewma_weight(observation_variance: float, level_variance: float) -> float:
    """Return the weight of the exponentially weighted mean that the local level model gives.

    With ``q = level_variance / observation_variance`` the weight is
    ``(-q + sqrt(q**2 + 4 q)) / 2``: the gain of the Kalman filter of the local level model once
    it has settled (Muth, 1960; Harvey, 1989).

    Raises:
        ValueError: If a variance is not a finite number, ``observation_variance`` is not above 0,
            or ``level_variance`` is not above 0 (the weight would be 0).
    """
    for name, v in (
        ("observation_variance", observation_variance),
        ("level_variance", level_variance),
    ):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{name} must be a finite number above 0, got {v}")
    q = level_variance / observation_variance
    return (-q + math.sqrt(q * q + 4.0 * q)) / 2.0


def ewma_variance_ratio(weight: float) -> float:
    """Return the level variance over the observation variance that a weight is optimal for.

    The inverse of ``ewma_weight``: ``weight**2 / (1 - weight)``.

    Raises:
        ValueError: If ``weight`` is not in (0, 1).
    """
    if not 0.0 < weight < 1.0:
        raise ValueError(f"weight must be in (0, 1), got {weight}")
    return weight * weight / (1.0 - weight)


def ewma(
    y: npt.ArrayLike,
    *,
    weight: float | None = None,
    observation_variance: float | None = None,
    level_variance: float | None = None,
) -> Ewma:
    """Return the exponentially weighted mean of ``y`` and the local level model it is optimal for.

    Give either ``weight``, or both variances: then the weight is ``ewma_weight`` of them. The mean
    is the filtered level of the local level model once the filter has settled, so it is optimal
    (minimum mean squared error) for that model.

    The equivalence holds only for constant variances and no missing value. The function refuses a
    variance given at each step, and a NaN in ``y``, because the gain of the filter then changes
    and the weighted mean is no longer the filter.

    Args:
        y: The observations, a 1-D array of finite values.
        weight: The weight of the new observation, in (0, 1).
        observation_variance: Variance of the noise around the level, one value.
        level_variance: Variance of the random step of the level, one value.

    Raises:
        ValueError: If both a weight and variances are given, or neither; a variance is not one
            number; ``y`` has a missing or infinite value; or a value is out of range.
    """
    given = [v is not None for v in (observation_variance, level_variance)]
    if (weight is not None and any(given)) or (weight is None and not all(given)):
        raise ValueError("give a weight, or both observation_variance and level_variance, not both")
    for name, v in (
        ("observation_variance", observation_variance),
        ("level_variance", level_variance),
    ):
        if v is not None and np.ndim(v) != 0:
            raise ValueError(
                f"{name} must be one number: the weighted mean is the local level filter only for "
                "constant variances"
            )
    a = np.array(y, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("y must be a non-empty 1-D array")
    if np.any(np.isnan(a)):
        raise ValueError(
            "y must have no missing value: a gap changes the gain of the filter, and the weighted "
            "mean is then not the local level filter"
        )
    if not np.all(np.isfinite(a)):
        raise ValueError("y must hold finite values")
    if weight is not None:
        w = float(weight)
    elif observation_variance is None or level_variance is None:
        raise ValueError("give a weight, or both observation_variance and level_variance")
    else:
        w = ewma_weight(float(observation_variance), float(level_variance))
    ratio = ewma_variance_ratio(w)
    return Ewma(_accel.ewma(np.ascontiguousarray(a), w), w, ratio)
