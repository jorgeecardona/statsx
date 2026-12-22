"""Anomaly scores of a series from a Gaussian local-level or local-trend filter.

``anomaly_scores`` filters a series with a linear Gaussian state-space model whose noise
variances the caller states, and returns the standardised one-step prediction error of each
observation. An error is flagged when it is beyond the limit of a false-alarm rate the caller
states. Before it gives a flag it checks that the errors look like white noise with variance 1.
When they do not, the stated rate is not the true rate, and it refuses.

This is a statistical tool, not a medical device. It must not be the only basis of a decision
about the health or safety of a person.

References:
    Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed.
    Oxford University Press. Chapter 2 (the local level model, section 2.12 on its diagnostic
    tests of the forecast errors), chapter 4 (the Kalman filter) and chapter 5 (the exact
    diffuse start). https://doi.org/10.1093/acprof:oso/9780199641178.001.0001.

    Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models.
    *Biometrika* 65(2):297-303. https://doi.org/10.1093/biomet/65.2.297.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx.errors import StatsxError
from statsx.special import chi2_cdf, chi2_sf, norm_ppf, norm_sf

Alternative = Literal["two-sided", "greater", "less"]
Floats = npt.NDArray[np.float64]

MAX_LAGS = 10
"""The most lags the default number of lags reaches."""


@dataclass(frozen=True, slots=True)
class Whiteness:
    """The Ljung-Box test that the errors are not correlated with their own past.

    Args:
        statistic: Q = n (n + 2) * sum over k of r_k^2 / (n - k), with ``r_k`` the autocorrelation
            of the errors at lag k.
        df: Degrees of freedom of the chi-square distribution of Q, equal to ``lags``: the noise
            variances are stated and not estimated.
        p_value: The probability of a Q at least this large when the errors are white.
        lags: Number of lags.
        autocorrelations: ``r_1`` to ``r_lags``.
        passed: True when ``p_value`` is at least the level of the check.
    """

    statistic: float
    df: int
    p_value: float
    lags: int
    autocorrelations: Floats
    passed: bool


@dataclass(frozen=True, slots=True)
class ScaleCheck:
    """The test that the errors have variance 1.

    The sum of the squared errors is chi-square with ``df`` degrees of freedom when the model
    and its variances are right. The p-value is two-sided: errors that are too small fail too.

    Args:
        statistic: Sum of the squared errors.
        df: Number of errors checked.
        p_value: Two-sided p-value.
        passed: True when ``p_value`` is at least the level of the check.
    """

    statistic: float
    df: int
    p_value: float
    passed: bool


@dataclass(frozen=True, slots=True)
class FilterCheck:
    """The two checks that make the false-alarm rate trustworthy, and the reasons one failed.

    Args:
        whiteness: The Ljung-Box test.
        scale: The variance test.
        level: Each check fails when its p-value is below this.
        n_checked: Errors in the window of the checks.
        reasons: One sentence for each failed check; empty when both passed.
    """

    whiteness: Whiteness
    scale: ScaleCheck
    level: float
    n_checked: int
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return True when no check failed."""
        return not self.reasons

    def require(self) -> None:
        """Raise ``FilterCheckError`` when a check failed; return None otherwise."""
        if self.reasons:
            raise FilterCheckError(self)


class FilterCheckError(StatsxError, RuntimeError):
    """Raised when the errors are not white noise of variance 1; ``check`` holds the numbers.

    The filter ran, so a retry with other variances, a longer window or a better model can work.
    """

    def __init__(self, check: FilterCheck) -> None:
        super().__init__("filter check failed: " + "; ".join(check.reasons))
        self.check = check


class FilterShiftError(StatsxError, RuntimeError):
    """Raised when more flagged values in a row were skipped than the caller allowed.

    A run of flagged values that long is a shift of the level, not a set of outliers. ``index`` is the
    first value that would be the one after the run, and ``max_skipped`` is the run the caller allowed.
    """

    def __init__(self, index: int, max_skipped: int) -> None:
        super().__init__(
            f"{max_skipped + 1} flagged values in a row ended at position {index}: that is a shift "
            "of the level and not an outlier. Skipping them keeps the filter on the old level"
        )
        self.index = index
        self.max_skipped = max_skipped


@dataclass(frozen=True, slots=True)
class AnomalyScores:
    """The standardised one-step errors of a series, and which of them are flagged.

    Args:
        errors: The error of each observation: its distance from the one-step forecast, in
            standard deviations of the forecast. NaN where there is none (the first
            ``n_undefined`` observations and every missing one).
        p_values: The p-value of each error for ``alternative``; NaN where ``errors`` is.
        flagged: True where the error is beyond ``threshold``.
        threshold: The limit, in standard deviations.
        false_alarm_rate: The chance that one observation is flagged when the model is right.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        n_undefined: Leading observations that have no error: 1 for a local level, 2 for a trend.
        n_missing: Missing observations after them.
        n_samples: Observations in the series.
        check: The checks on the errors of the window.
        skipped: True where a flagged value was kept out of the state (``skip_flagged=True``). None
            when no value was kept out.
        shift_at: With ``skip_flagged=True``, the first position where more than ``max_skipped``
            flagged values in a row were skipped, and the value was used. None when there is none.
    """

    errors: Floats
    p_values: Floats
    flagged: npt.NDArray[np.bool_]
    threshold: float
    false_alarm_rate: float
    alternative: Alternative
    n_undefined: int
    n_missing: int
    n_samples: int
    check: FilterCheck
    skipped: npt.NDArray[np.bool_] | None = None
    shift_at: int | None = None
    assumption: str = field(
        default=(
            "The series is a level plus independent Gaussian noise, the level (and the slope, with a "
            "trend) follows a Gaussian random walk, and the three variances stated are the true ones."
        ),
        repr=False,
    )


_SKIP_ASSUMPTION = (
    "The series is a level plus independent Gaussian noise, the level (and the slope, with a trend) "
    "follows a Gaussian random walk, and the variances stated are the true ones. A flagged value is "
    "kept out of the state. At arrival an outlier and the first value of a shift of the level look "
    "alike, and max_skipped, which the caller states, decides which it is: a run of flagged values "
    "longer than that is taken as a shift."
)


def _flags(errors: Floats, alternative: Alternative, z: float) -> npt.NDArray[np.bool_]:
    with np.errstate(invalid="ignore"):
        if alternative == "two-sided":
            return np.abs(errors) > z
        if alternative == "greater":
            return errors > z
        return errors < -z


def _run_filter(
    a: Floats,
    noise: Floats,
    variances: tuple[float, float | None],
    limit: tuple[Alternative, float],
    max_skipped: int | None,
) -> tuple[Floats, int | None]:
    """Return the errors and, with a skip rule, where a run of skipped values was too long."""
    level_variance, slope_variance = variances
    if max_skipped is None:
        if slope_variance is None:
            return _filter_level(a, noise, level_variance), None
        return _filter_trend(a, noise, level_variance, slope_variance), None
    alternative, z = limit
    low = -math.inf if alternative == "greater" else -z
    high = math.inf if alternative == "less" else z
    errors, found = _accel.filter_errors_robust(
        np.ascontiguousarray(a), noise, level_variance, low, high, max_skipped, slope_variance
    )
    return errors, None if found < 0 else int(found)


def _filter_level(y: Floats, noise: Floats, level: float) -> Floats:
    """Return the standardised errors of the local level model from the second observation."""
    return _accel.filter_errors(np.ascontiguousarray(y), noise, level)


def _filter_trend(y: Floats, noise: Floats, level: float, slope: float) -> Floats:
    """Return the standardised errors of the local linear trend from the third observation."""
    return _accel.filter_errors(np.ascontiguousarray(y), noise, level, slope)


def _autocorrelations(e: Floats, lags: int) -> Floats:
    c = e - e.mean()
    denominator = float(c @ c)
    return np.array([float(c[k:] @ c[:-k]) / denominator for k in range(1, lags + 1)])


def _whiteness(e: Floats, lags: int, level: float) -> Whiteness:
    n = e.size
    r = _autocorrelations(e, lags)
    k = np.arange(1, lags + 1)
    q = float(n * (n + 2) * np.sum(r**2 / (n - k)))
    p = float(chi2_sf(q, lags))
    return Whiteness(q, lags, p, lags, r, p >= level)


def _scale(e: Floats, level: float) -> ScaleCheck:
    total = float(e @ e)
    p = min(1.0, 2.0 * min(float(chi2_cdf(total, e.size)), float(chi2_sf(total, e.size))))
    return ScaleCheck(total, e.size, p, p >= level)


def _check(errors: Floats, train: int | None, lags: int | None, level: float) -> FilterCheck:
    window = errors if train is None else errors[:train]
    e = window[~np.isnan(window)]
    n = e.size
    chosen = max(1, min(MAX_LAGS, n // 5)) if lags is None else lags
    if lags is not None and lags < 1:
        raise ValueError(f"lags must be at least 1, got {lags}")
    if n < chosen + 2:
        raise ValueError(
            f"the window holds {n} errors, and a check with {chosen} lags needs at least "
            f"{chosen + 2}: give more observations or fewer lags"
        )
    whiteness = _whiteness(e, chosen, level)
    scale = _scale(e, level)
    reasons: list[str] = []
    if not whiteness.passed:
        reasons.append(
            f"the errors are correlated (Ljung-Box Q = {whiteness.statistic:.1f} on "
            f"{whiteness.lags} lags, p = {whiteness.p_value:.2g}), so alarms come in runs "
            "and the false-alarm rate is higher than stated"
        )
    if not scale.passed:
        reasons.append(
            f"the errors do not have variance 1 (sum of squares {scale.statistic:.1f} on "
            f"{scale.df} errors, p = {scale.p_value:.2g}): the variances stated do not fit"
        )
    return FilterCheck(whiteness, scale, level, n, tuple(reasons))


def _p_values(e: Floats, alternative: Alternative) -> Floats:
    out = np.full(e.size, np.nan)
    ok = ~np.isnan(e)
    if alternative == "two-sided":
        out[ok] = 2.0 * norm_sf(np.abs(e[ok]))
    elif alternative == "greater":
        out[ok] = norm_sf(e[ok])
    else:
        out[ok] = norm_sf(-e[ok])
    return out


def _check_variance(name: str, value: float, *, positive: bool) -> None:
    if not math.isfinite(value) or value < 0.0 or (positive and value == 0.0):
        raise ValueError(
            f"{name} must be a finite number {'above' if positive else 'at least'} 0, got {value}"
        )


def _noise_by_step(variance: float | npt.ArrayLike, scale: float, y: Floats) -> Floats:
    """Return the observation variance at each step, times ``scale``, as an array as long as ``y``."""
    _check_variance("observation_scale", scale, positive=True)
    v = np.asarray(variance, dtype=np.float64)
    if v.ndim == 0:
        _check_variance("observation_variance", float(v), positive=True)
        return np.full(y.size, float(v) * scale)
    if v.ndim != 1 or v.size != y.size:
        raise ValueError(
            f"observation_variance must be one value or one for each of the {y.size} "
            f"observations, got shape {v.shape}"
        )
    seen = ~np.isnan(y)
    bad = seen & ~(np.isfinite(v) & (v > 0.0))
    if np.any(bad):
        t = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"observation_variance must be finite and above 0 where y is observed, "
            f"got {v[t]} at position {t}"
        )
    return np.where(seen, v, 1.0) * scale


def _check_settings(rate: float, level: float, alternative: str) -> None:
    if not 0.0 < rate < 1.0:
        raise ValueError(f"false_alarm_rate must be in (0, 1), got {rate}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"check_level must be in (0, 1), got {level}")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )


def _as_series(y: npt.ArrayLike, leading: int, train: int | None) -> Floats:
    a = np.asarray(y, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("y must be a 1-D array")
    if np.any(np.isinf(a)):
        raise ValueError("y must hold finite values or NaN for a missing one")
    if a.size <= leading:
        raise ValueError(f"y needs more than {leading} observations, got {a.size}")
    if np.any(np.isnan(a[:leading])):
        raise ValueError(f"the first {leading} observations must not be missing")
    if train is not None and not leading < train <= a.size:
        raise ValueError(f"train must be in ({leading}, {a.size}], got {train}")
    return a


def anomaly_scores(  # noqa: PLR0913 (settings are keyword-only)
    y: npt.ArrayLike,
    *,
    false_alarm_rate: float,
    observation_variance: float | npt.ArrayLike,
    level_variance: float,
    slope_variance: float | None = None,
    observation_scale: float = 1.0,
    alternative: Alternative = "two-sided",
    train: int | None = None,
    lags: int | None = None,
    check_level: float = 0.01,
    require: bool = True,
    skip_flagged: bool = False,
    max_skipped: int | None = None,
) -> AnomalyScores:
    """Return the standardised one-step errors of ``y`` and flag those beyond a stated rate.

    The model is the local level model of Durbin and Koopman (2012, chapter 2): the series is a
    level plus noise, and the level moves by a random step each time. With ``slope_variance``
    it is the local linear trend: the level also moves by a slope that itself moves by a random
    step. The caller states the variances. The observation variance may differ at each step. The state starts diffuse (exact, chapter 5), so the
    first observation of a level model has no error, and the first two of a trend model.

    An error is ``(y_t - forecast_t) / sd_t``, with the forecast made from the observations
    before ``t``. When the model and its variances are right the errors are independent standard
    normal. An error is flagged when ``|error|`` is above the ``1 - false_alarm_rate / 2``
    quantile of the standard normal (``"two-sided"``), or when ``error`` is above (``"greater"``)
    or below minus (``"less"``) the ``1 - false_alarm_rate`` quantile.

    The false-alarm rate is per observation. Over ``n`` observations the chance of at least one
    false alarm is ``1 - (1 - false_alarm_rate) ** n``, which is large for a long series.

    Serial correlation inflates false alarms. If the errors follow their own past, a large error
    is followed by another, the flags come in runs, and the real false-alarm rate is above the
    stated one. A rate stated in the wrong variance has the same effect. So before it returns
    a flag the function checks the errors of the first ``train`` observations: the Ljung and Box
    (1978) test that they are not correlated, and a chi-square test that their sum of squares
    is right for variance 1. When a check fails, it raises ``FilterCheckError``. With
    ``require=False`` it returns the flags with the failed check, and they are not to be trusted.
    Each check fails at ``check_level``, so a correct model is refused about
    ``2 * check_level`` of the time.

    The check cannot see a model that is wrong in a way that keeps the errors white with variance
    1, and an anomaly inside the window of the check raises its sum of squares. Give ``train``
    as the observations known to be normal, and the rest are scored by the same filter.

    With ``skip_flagged=True`` a flagged value is kept out of the state: the filter treats it as
    missing, so one bad value does not move the level and hide the values after it. At the moment
    a value arrives, an outlier and the first value of a shift of the level look alike. The caller
    decides which it is with ``max_skipped``: after more than that many flagged values in a row, the
    next value is used by the filter and the function raises ``FilterShiftError``, because a run
    that long is a shift. With ``require=False`` it returns the scores and ``shift_at``.

    This is a statistical tool, not a medical device. Do not use it as the only basis of a
    decision about the health or safety of a person.

    Args:
        y: The observations, a 1-D array. NaN marks a missing one: it has no error, and the filter
            goes on without it. The first 1 (level) or 2 (trend) values must not be missing.
        false_alarm_rate: Probability, in (0, 1), that one observation is flagged when the model
            is right. There is no default: the caller states it.
        observation_variance: Variance of the noise around the level, above 0. One value for
            every step, or a 1-D array with one value for each observation of ``y`` (known at each
            step, for example ``1 / a + 1 / b`` for the log of a ratio of two counts ``a`` and
            ``b``). Where ``y`` is missing its value is not used and may be NaN.
        level_variance: Variance of the random step of the level, at least 0.
        slope_variance: Variance of the random step of the slope, at least 0. None gives a model
            without a slope.
        observation_scale: Factor on every observation variance, above 0. 1 trusts the variances
            as given. A value above 1 allows for overdispersion: counts that vary more than
            Poisson give an error scale above 1 and a failed scale check.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        train: Number of leading observations whose errors are checked. None checks all.
        lags: Lags of the Ljung-Box test. None takes ``min(10, n / 5)``, with ``n`` the errors in
            the window.
        check_level: Each check fails when its p-value is below this, in (0, 1).
        require: When True, raise ``FilterCheckError`` if a check fails, and ``FilterShiftError``
            on a run of skipped values that is too long.
        skip_flagged: When True, a flagged value does not update the state.
        max_skipped: The most flagged values in a row that are skipped, at least 1. Required with
            ``skip_flagged=True`` and not allowed without it. There is no default: the caller
            states how long a run is an outlier and not a shift.

    Raises:
        FilterShiftError: If more than ``max_skipped`` flagged values come in a row and
            ``require`` is True.
        FilterCheckError: If a check fails and ``require`` is True.
        ValueError: If ``y`` is not a 1-D array of finite values or NaN, a leading value is
            missing, a variance or a rate is out of range, or the window holds too few errors.
    """
    _check_settings(false_alarm_rate, check_level, alternative)
    _check_variance("level_variance", level_variance, positive=False)
    if slope_variance is not None:
        _check_variance("slope_variance", slope_variance, positive=False)
    if skip_flagged != (max_skipped is not None):
        raise ValueError(
            "max_skipped is required with skip_flagged=True and not allowed without it"
        )
    if max_skipped is not None and max_skipped < 1:
        raise ValueError(f"max_skipped must be at least 1, got {max_skipped}")
    leading = 1 if slope_variance is None else 2
    a = _as_series(y, leading, train)
    noise = _noise_by_step(observation_variance, observation_scale, a)
    z = -float(norm_ppf(false_alarm_rate / (2.0 if alternative == "two-sided" else 1.0)))
    errors, shift_at = _run_filter(
        a, noise, (level_variance, slope_variance), (alternative, z), max_skipped
    )
    if require and shift_at is not None and max_skipped is not None:
        raise FilterShiftError(shift_at, max_skipped)
    check = _check(errors, train, lags, check_level)
    if require:
        check.require()
    flagged = _flags(errors, alternative, z)
    skipped: npt.NDArray[np.bool_] | None = None
    assumption: dict[str, str] = {}
    if max_skipped is not None:
        skipped = flagged.copy()
        if shift_at is not None:
            skipped[shift_at] = False
        assumption = {"assumption": _SKIP_ASSUMPTION}
    return AnomalyScores(
        errors=errors,
        p_values=_p_values(errors, alternative),
        flagged=flagged,
        threshold=z,
        false_alarm_rate=false_alarm_rate,
        alternative=alternative,
        n_undefined=leading,
        n_missing=int(np.isnan(a[leading:]).sum()),
        n_samples=a.size,
        check=check,
        skipped=skipped,
        shift_at=shift_at,
        **assumption,
    )
