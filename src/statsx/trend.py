"""Trend, forecast and anomalies of a count series.

``fit_trend`` fits a negative binomial structural time series: a level, a slope, a random-walk
drift, and a Fourier season. The posterior comes from the nested Laplace approximation, corrected
by importance sampling. The fit is checked before it is returned: ``FitCheck`` lists the reasons
a fit fails, and ``fit_trend`` raises ``FitCheckError`` instead of returning a degraded fit.

References:
    Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian inference for latent
    Gaussian models by using integrated nested Laplace approximations. *Journal of the Royal
    Statistical Society B* 71(2):319-392. https://doi.org/10.1111/j.1467-9868.2008.00700.x.

    Tierney, L., & Kadane, J. B. (1986). Accurate approximations for posterior moments and
    marginal densities. *Journal of the American Statistical Association* 81(393):82-86.
    https://doi.org/10.1080/01621459.1986.10478240.

    Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto smoothed
    importance sampling. *Journal of Machine Learning Research* 25(72):1-58.

    Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed.,
    chapter 4 (filtering, smoothing and forecasting). Oxford University Press.
    https://doi.org/10.1093/acprof:oso/9780199641178.001.0001.

    Gelman, A., Meng, X.-L., & Stern, H. (1996). Posterior predictive assessment of model fitness
    via realized discrepancies. *Statistica Sinica* 6(4):733-760.

    Bayarri, M. J., & Berger, J. O. (2000). P values for composite null models. *Journal of the
    American Statistical Association* 95(452):1127-1142.
    https://doi.org/10.1080/01621459.2000.10474309.

    McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed., section 6.2.3
    (the offset in log-linear models for rates). Chapman and Hall, London.
    https://doi.org/10.1007/978-1-4899-3242-6.

    Cameron, A. C., & Trivedi, P. K. (2013). *Regression Analysis of Count Data*, 2nd ed.,
    chapter 3. Cambridge University Press. https://doi.org/10.1017/CBO9781139013567.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx.errors import StatsxError, UnfittableInput
from statsx.posterior import simultaneous_band

KHAT_CAP = 0.7
"""Largest k-hat accepted; with few draws the limit is lower (see ``khat_limit``)."""

ESS_MIN = 400.0
"""Smallest importance sampling effective sample size accepted."""

EDGE_MASS_MAX = 0.02
"""Largest posterior mass on an outer row or column of the hyperparameter grid."""

MIN_OBSERVED = 4
MIN_DRAWS = 400
"""Fewer draws cannot reach ``ESS_MIN``."""


def khat_limit(n_draws: int) -> float:
    """Return the largest k-hat accepted for ``n_draws`` draws, min(1 - 1/log10(S), 0.7)."""
    return min(1.0 - 1.0 / math.log10(n_draws), KHAT_CAP)


@dataclass(frozen=True, slots=True)
class FitCheck:
    """The numbers behind one fit check, and the reasons it fails.

    ``passed`` is True when no reason is listed.
    """

    khat: float
    khat_limit: float
    ess: float
    ess_min: float
    edge_mass: float
    edge_mass_max: float
    unconverged: int
    not_positive_definite: int
    draw_failures: int
    n_draws: int
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return True when no threshold failed."""
        return not self.reasons

    def require(self) -> None:
        """Raise ``FitCheckError`` when the check failed; return None otherwise."""
        if self.reasons:
            raise FitCheckError(self)


class FitCheckError(StatsxError, RuntimeError):
    """Raised when a fit fails its check; ``check`` holds the numbers and the reasons.

    The fit ran, so a retry with other settings can work (see the reasons).
    """

    def __init__(self, check: FitCheck) -> None:
        super().__init__("fit check failed: " + "; ".join(check.reasons))
        self.check = check


@dataclass(frozen=True, slots=True)
class Band:
    """A credible band: ``lower`` and ``upper`` hold one value per month.

    A pointwise band holds each month with probability ``level``, so the whole curve lies inside
    with less. A simultaneous band (``simultaneous`` is True) holds the whole curve with at least
    ``level``. ``pointwise_level`` is then the share of the draws inside in each single month,
    which is above ``level``. It is None for a pointwise band.
    """

    level: float
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    simultaneous: bool = False
    pointwise_level: float | None = None


def central_band(
    draws: npt.NDArray[np.float64], level: float, *, simultaneous: bool = False
) -> Band:
    """Return the central band of ``draws`` (one row per draw, one column per month)."""
    if simultaneous:
        lower, upper, pointwise = simultaneous_band(draws, level)
        return Band(level, lower, upper, simultaneous=True, pointwise_level=pointwise)
    tail = (1.0 - level) / 2.0
    lower, upper = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    return Band(level, lower, upper)


_ETA_LIMIT = 30.0
"""Same clamp on the log mean as the Rust fit."""

_DISPERSION_FLOOR = 1e-3

BandOf = Literal["counts", "mean", "trend"]
Likelihood = Literal["negative_binomial", "poisson"]


@dataclass(frozen=True, slots=True)
class Buckets:
    """Forecast draws summed into buckets of ``every`` consecutive months (GitLab issue #11).

    Args:
        every: Months per bucket.
        starts: Month position of the first month of each bucket, counted from the first fitted
            month (0), so a bucket is labelled by its first month.
        draws: Draws of the bucket totals, shape (draws, buckets).
    """

    every: int
    starts: npt.NDArray[np.int64]
    draws: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Forecast:
    """Posterior draws for every fitted month and every forecast month (TS-2).

    Each array has shape (draws, fitted months + horizon).

    Args:
        trend: Draws of the log trend (level + slope + drift).
        mean: Draws of the expected count, the exponential of trend plus season.
        counts: Draws of a new count, from the negative binomial given ``mean``.
        n_fitted: Number of fitted months; later columns are forecast months.
        exposure: The exposure of each column (fitted months, then the forecast exposure you
            passed), or None for a model without exposure.
    """

    trend: npt.NDArray[np.float64]
    mean: npt.NDArray[np.float64]
    counts: npt.NDArray[np.float64]
    n_fitted: int
    exposure: npt.NDArray[np.float64] | None = None

    @property
    def rates(self) -> npt.NDArray[np.float64]:
        """Return draws of a new count divided by the exposure it was drawn at (#16).

        Each column is divided by its own exposure, so the alignment of months is done here. The
        band of the rate depends on the exposure: a count is an integer, and the Poisson part of
        its spread shrinks as the exposure grows. Ask with the exposure you expect.

        Raises:
            ValueError: If the model has no exposure.
        """
        if self.exposure is None:
            raise ValueError("the model has no exposure: there is no rate, read counts or mean")
        return self.counts / self.exposure

    @property
    def horizon(self) -> int:
        """Return the number of forecast months."""
        return self.counts.shape[1] - self.n_fitted

    def aggregate(self, every: int, *, of: BandOf = "counts") -> Buckets:
        """Return the forecast months summed into buckets of ``every`` months, draw by draw.

        The months of one draw move together, so the total is summed inside each draw and the
        quantiles are taken afterwards. Summing the bands of the months is wrong: it adds
        quantiles, not variables. Only the forecast months are bucketed, from the first one. A last
        bucket that would be partial is dropped, since a partial total reads like a full one.
        The trend is on the log scale, where months do not add, so it cannot be aggregated.

        Raises:
            ValueError: If ``every`` is below 1, ``of`` is not ``"counts"`` or ``"mean"``, or the
                horizon is shorter than one bucket.
        """
        if every < 1:
            raise ValueError(f"every must be at least 1, got {every}")
        if of not in ("counts", "mean"):
            raise ValueError(f"only counts and the mean add over months, not {of!r}")
        n = self.horizon // every
        if n == 0:
            raise ValueError(f"the horizon of {self.horizon} months is shorter than {every}")
        future = (self.counts if of == "counts" else self.mean)[:, self.n_fitted :]
        total = future[:, : n * every].reshape(future.shape[0], n, every).sum(axis=2)
        starts = self.n_fitted + every * np.arange(n, dtype=np.int64)
        return Buckets(every, starts, total)

    def bands(
        self,
        levels: tuple[float, ...] = (0.5, 0.8, 0.95),
        *,
        of: BandOf = "counts",
        every: int | None = None,
        simultaneous: bool = False,
    ) -> tuple[Band, ...]:
        """Return nested central credible bands, one per level, for every month.

        The bands are pointwise by default: each month holds its draws with probability ``level``.
        With ``simultaneous=True`` each band holds the whole curve of a draw with at least
        ``level`` (see ``simultaneous_band``). It is wider, and the bands are still nested.

        Args:
            levels: Increasing levels in (0, 1). Each band contains the one before it.
            of: ``"counts"`` for a new count (the default), ``"mean"`` for the expected count,
                ``"trend"`` for the log trend.
            every: Months per bucket. The bands are then of the bucket totals over the forecast
                months (see ``aggregate``), one value per bucket.
            simultaneous: Hold the whole curve, not each month alone.

        Raises:
            ValueError: If ``levels`` is empty, not increasing, or outside (0, 1).
        """
        if (
            not levels
            or any(not 0.0 < v < 1.0 for v in levels)
            or list(levels) != sorted(set(levels))
        ):
            raise ValueError(f"levels must increase within (0, 1), got {levels}")
        if every is None:
            draws = {"counts": self.counts, "mean": self.mean, "trend": self.trend}[of]
        else:
            draws = self.aggregate(every, of=of).draws
        return tuple(central_band(draws, level, simultaneous=simultaneous) for level in levels)


@dataclass(frozen=True, slots=True)
class Anomalies:
    """Months whose observed count falls outside the band the model expected for them (TS-4).

    The band is the central posterior predictive band of a new count for that month, given the
    trend and the season. Each array has one value per fitted month.

    Args:
        level: Coverage of the band, for example 0.95.
        observed: The observed counts.
        lower: Lower end of the band.
        upper: Upper end of the band.
        direction: -1 where the count is below the band, 1 where it is above, 0 inside.
    """

    level: float
    observed: npt.NDArray[np.float64]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    direction: npt.NDArray[np.int64]

    @property
    def months(self) -> tuple[int, ...]:
        """Return the indexes (from 0) of the flagged months."""
        return tuple(int(i) for i in np.flatnonzero(self.direction))


@dataclass(frozen=True, slots=True)
class Discrepancy:
    """One posterior predictive check of the model against the observed counts (AS-1).

    The statistic is computed on the observed counts and on counts simulated from the fitted model,
    with the same draw of the parameters. ``p_value`` is the share of simulated values at least as
    large as the observed one, so a small value says the data show more of it than the model does.

    Args:
        name: ``"tails"``, ``"zeros"``, ``"phase"`` or ``"autocorrelation"``.
        what: What the statistic looks for, in words.
        observed: The statistic on the observed counts (posterior mean over the draws).
        simulated: The mean of the statistic on the simulated counts.
        p_value: Posterior predictive p-value, ``P(simulated >= observed)``.
        flagged: True when ``p_value`` is below the level of the check.
    """

    name: str
    what: str
    observed: float
    simulated: float
    p_value: float
    flagged: bool


@dataclass(frozen=True, slots=True)
class ModelCheck:
    """The posterior predictive check of a ``TrendFit``: where the data contradict the model.

    A posterior predictive p-value is not uniform under the model. It is conservative: it sits
    nearer 0.5 than a uniform p-value would (Bayarri & Berger 2000), so a flag is evidence and a
    missing flag is weak evidence. The drift absorbs slow changes of level, and it also absorbs
    some changes of the season, so those are not seen here.

    Args:
        level: A check is flagged when its p-value is below this.
        discrepancies: One entry per check that could be run.
    """

    level: float
    discrepancies: tuple[Discrepancy, ...]
    assumption: str = field(
        default=(
            "The checked model is the TrendFit; a discrepancy that is large means the data "
            "contradict it, and a check that is small does not show the model is right."
        ),
        repr=False,
    )

    @property
    def flagged(self) -> tuple[str, ...]:
        """Return the names of the checks the data contradict."""
        return tuple(d.name for d in self.discrepancies if d.flagged)

    @property
    def contradicted(self) -> bool:
        """Return True when at least one check is flagged."""
        return any(d.flagged for d in self.discrepancies)


@dataclass(frozen=True, slots=True)
class TrendFit:
    """A fit with its check.

    Only ``fit_trend`` builds it. The check passed unless the caller asked for ``require=False``.

    Args:
        latent: Draws of the latent field, shape (draws, columns + months): the fixed effects
            (intercept, slope per ``period`` months, then cosine and sine per harmonic), then the
            random-walk drift for each month.
        hyper: Draws of (log drift sd, log dispersion), shape (draws, 2).
        check: The fit check. ``check.passed`` is False only when ``fit_trend`` ran with
            ``require=False``.
        period: Season length in months. It need not be a whole number: a year of weekly data is
            365.2425 / 7 = 52.1775 weeks, and rounding it to 52 slides the season out of phase by
            about three quarters of a week in four years.
        harmonics: Number of Fourier harmonics.
        counts: The counts the model was fitted to; NaN for a month that was not observed.
        likelihood: ``"negative_binomial"`` or ``"poisson"``.
        regressors: The regressors as fitted, standardized, shape (months, regressors).
        regressor_center: Mean of each regressor before standardizing.
        regressor_scale: Standard deviation of each regressor before standardizing.
        exposure: The exposure of each fitted month, or None. Its log enters the log mean with
            coefficient 1, so the trend and the season are on the log scale of the rate.
    """

    latent: npt.NDArray[np.float64]
    hyper: npt.NDArray[np.float64]
    check: FitCheck
    period: float
    harmonics: int
    counts: npt.NDArray[np.float64]
    likelihood: Likelihood
    regressors: npt.NDArray[np.float64]
    regressor_center: npt.NDArray[np.float64]
    regressor_scale: npt.NDArray[np.float64]
    exposure: npt.NDArray[np.float64] | None = None
    assumption: str = field(
        default=(
            "Counts are negative binomial or Poisson around a log mean made of a level, a slope, "
            "a Fourier season that repeats with the stated period, a random-walk drift and any "
            "regressors; observed months are independent given that mean."
        ),
        repr=False,
    )

    @property
    def n_months(self) -> int:
        """Return the number of months fitted."""
        return self.counts.size

    @property
    def n_observed(self) -> int:
        """Return the number of months with an observed count (the others are NaN)."""
        return int(np.count_nonzero(~np.isnan(self.counts)))

    @property
    def n_regressors(self) -> int:
        """Return the number of regressors."""
        return self.regressors.shape[1]

    @property
    def regressor_coefficients(self) -> npt.NDArray[np.float64]:
        """Return draws of the effect of each regressor on the log mean, per unit of the regressor.

        Shape (draws, regressors).
        """
        start = 2 + 2 * self.harmonics
        return self.latent[:, start : start + self.n_regressors] / self.regressor_scale

    def seasonal_at(self, positions: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Return draws of the seasonal term of the log mean at month ``positions``.

        Positions count months from the first fitted month (0), so the fitted months are
        ``0 .. months - 1`` and later positions are forecast months. They need not be whole.
        Shape (draws, positions). With no harmonics the term is 0.

        The shape can be reused on another series that shares the season, as a column of
        ``regressors`` with ``harmonics=0``. That is complete pooling of the shape with a free
        amplitude, not partial pooling: the other series cannot differ in phase or in shape, and
        its coefficient has a prior centred on zero, not on the amplitude of this fit.
        """
        t = np.asarray(positions, dtype=np.float64).ravel()
        out = np.zeros((self.latent.shape[0], t.size))
        for k in range(1, self.harmonics + 1):
            angle = 2.0 * np.pi * k * t / self.period
            c, s = self.latent[:, [2 * k]], self.latent[:, [2 * k + 1]]
            out += c * np.cos(angle) + s * np.sin(angle)
        return out

    @property
    def seasonal(self) -> npt.NDArray[np.float64]:
        """Return draws of the seasonal term of the log mean for each fitted month.

        Shape (draws, months); see ``seasonal_at`` for other positions and for reuse.
        """
        return self.seasonal_at(np.arange(self.n_months))

    @property
    def slope(self) -> npt.NDArray[np.float64]:
        """Return the draws of the slope of the log trend, per ``period`` months."""
        return self.latent[:, 1]

    @property
    def trend(self) -> npt.NDArray[np.float64]:
        """Return draws of the log trend, shape (draws, months): level + slope + drift.

        With ``exposure`` it is the log of the rate per unit of exposure, not of the count.
        """
        months = self.n_months
        centred = (np.arange(months) - (months - 1) / 2) / self.period
        drift = self.latent[:, -months:]
        return self.latent[:, [0]] + self.latent[:, [1]] * centred + drift

    def band(self, level: float = 0.9, *, simultaneous: bool = False) -> Band:
        """Return the central credible band of the log trend at ``level``.

        The band is pointwise by default. With ``simultaneous=True`` it holds the whole trend
        curve of a draw with at least ``level`` (see ``simultaneous_band``).

        Raises:
            ValueError: If ``level`` is not in (0, 1).
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        return central_band(self.trend, level, simultaneous=simultaneous)

    def forecast(
        self,
        horizon: int,
        *,
        regressors: npt.ArrayLike | None = None,
        exposure: npt.ArrayLike | None = None,
        seed: int = 0,
    ) -> Forecast:
        """Return draws for the fitted months and the next ``horizon`` months.

        Each posterior draw continues its own random walk: the drift gains ``sigma`` times a
        standard normal step per month, so the trend band widens with the horizon. The season
        repeats. New counts are drawn from the negative binomial with that draw's dispersion, or
        from the Poisson.

        Args:
            horizon: Number of months ahead, at least 1.
            regressors: The regressors for the forecast months, shape (horizon, regressors).
                Required when the model has regressors.
            exposure: The exposure of each forecast month, shape (horizon,), above 0. Required
                when the model was fitted with ``exposure``. Future exposure is your assumption,
                not something the fit knows. ``trend`` is the log rate in every case. Ones give
                ``mean`` as a rate per unit of exposure, but then ``counts`` are draws of an
                integer with a tiny mean, nearly all 0, and their band is not a rate interval.
                For a rate band pass the exposure you expect and read ``Forecast.rates`` (#16).
            seed: Seed of the NumPy generator; the same seed gives the same draws.

        Raises:
            ValueError: If ``horizon`` is below 1, or the regressors or the exposure are missing
                or misshaped.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")
        months, draws = self.n_months, self.latent.shape[0]
        columns = 2 + 2 * self.harmonics + self.n_regressors
        future_regressors = self._standardize(regressors, horizon)
        offset = np.concatenate([self._offset(), self._future_offset(exposure, horizon)])
        rng = np.random.default_rng(seed)
        sigma = np.exp(self.hyper[:, [0]])
        fixed, drift = self.latent[:, :columns], self.latent[:, columns:]
        future = np.arange(months, months + horizon, dtype=np.float64)
        design = np.vstack(
            [
                np.hstack([_design(months, self.period, self.harmonics), self.regressors]),
                np.hstack(
                    [
                        _design_rows(future, months, self.period, self.harmonics),
                        future_regressors,
                    ]
                ),
            ]
        )
        drift_future = drift[:, [-1]] + np.cumsum(sigma * rng.standard_normal((draws, horizon)), 1)
        drift_all = np.hstack([drift, drift_future])
        eta = np.clip(fixed @ design.T + offset + drift_all, -_ETA_LIMIT, _ETA_LIMIT)
        trend = fixed[:, [0]] + fixed[:, [1]] * design[:, 1] + drift_all
        mean = np.exp(eta)
        size = self._size()
        if size is None:
            counts = rng.poisson(mean).astype(np.float64)
        else:
            counts = rng.negative_binomial(size, size / (size + mean)).astype(np.float64)
        exposure_all = None if self.exposure is None else np.exp(offset)
        return Forecast(trend, mean, counts, months, exposure_all)

    def _standardize(self, regressors: npt.ArrayLike | None, rows: int) -> npt.NDArray[np.float64]:
        """Return future regressors on the fitted scale, shape (rows, regressors)."""
        if self.n_regressors == 0:
            if regressors is not None:
                raise ValueError("the model has no regressors")
            return np.empty((rows, 0))
        if regressors is None:
            raise ValueError(f"the model has {self.n_regressors} regressors: pass them")
        x = _as_columns(regressors)
        if x.shape != (rows, self.n_regressors):
            raise ValueError(
                f"regressors must have shape {(rows, self.n_regressors)}, got {x.shape}"
            )
        return (x - self.regressor_center) / self.regressor_scale

    def _raw_regressors(self) -> npt.NDArray[np.float64]:
        """Return the fitted regressors on their own scale, shape (months, regressors)."""
        return self.regressors * self.regressor_scale + self.regressor_center

    def _offset(self) -> npt.NDArray[np.float64]:
        """Return the log exposure of each fitted month; zeros without exposure."""
        if self.exposure is None:
            return np.zeros(self.n_months)
        return np.log(self.exposure)

    def _future_offset(self, exposure: npt.ArrayLike | None, rows: int) -> npt.NDArray[np.float64]:
        """Return the log exposure of the forecast months, shape (rows,)."""
        if self.exposure is None:
            if exposure is not None:
                raise ValueError("the model has no exposure")
            return np.zeros(rows)
        if exposure is None:
            raise ValueError("the model was fitted with exposure: pass it for the forecast months")
        return np.log(_check_exposure(exposure, rows))

    def anomalies(self, level: float = 0.95, *, seed: int = 0) -> Anomalies:
        """Return the months whose count is outside the central ``level`` band of a new count.

        The band comes from the draws of ``forecast``, so it is given the trend and the season.
        The fit has already seen these counts: a month far from the trend can pull the trend
        toward it, so the flags are a posterior predictive check, not a test with a p-value.

        Raises:
            ValueError: If ``level`` is not in (0, 1).
        """
        last = None if self.exposure is None else self.exposure[-1:]
        regressors = None if self.n_regressors == 0 else self._raw_regressors()[-1:]
        band = self.forecast(1, regressors=regressors, exposure=last, seed=seed).bands((level,))[0]
        lower, upper = band.lower[: self.n_months], band.upper[: self.n_months]
        direction = np.where(self.counts < lower, -1, np.where(self.counts > upper, 1, 0))
        return Anomalies(level, self.counts, lower, upper, direction.astype(np.int64))

    def predictive_check(self, level: float = 0.05, *, seed: int = 0) -> ModelCheck:
        """Return a posterior predictive check of the model against the observed counts (AS-1).

        For each posterior draw the model simulates a new series with the same means and
        dispersion. Four statistics of the Pearson residuals and the counts are compared between
        the observed and the simulated series (Gelman, Meng & Stern 1996). Each is "larger is
        worse", so a flag means the data show more of it than the model does:

        - ``tails``: the largest absolute residual. Finds an outlier.
        - ``zeros``: the number of zero counts. Finds a surplus of zeros.
        - ``phase``: the squared mean residual in each phase of the season, summed. Finds a season
          whose shape the harmonics cannot hold.
        - ``autocorrelation``: the absolute lag-1 autocorrelation of the residuals. Finds counts
          that alternate from month to month.

        What it does not find. The drift is flexible: it follows a level that changes, a pulse, a
        season whose amplitude or phase changes, and extra spread under the Poisson fit. In
        simulation those passed every check. A check that is not flagged does not show the model is
        right (P-3). The fit has seen these counts, and the p-values are conservative (see
        ``ModelCheck``).

        Args:
            level: A check is flagged when its p-value is below this. Four checks run, so a
                well specified series flags at most about ``4 * level`` of the time. The measured
                rate is lower.
            seed: Seed of the generator that simulates the series.

        Raises:
            ValueError: If ``level`` is not in (0, 1).
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        observed = ~np.isnan(self.counts)
        mean = self._fitted_mean()
        size = self._size()
        rng = np.random.default_rng(seed)
        if size is None:
            simulated = rng.poisson(mean).astype(np.float64)
        else:
            simulated = rng.negative_binomial(size, size / (size + mean)).astype(np.float64)
        seen = np.where(observed, self.counts, 0.0)
        t_seen = _discrepancies(seen[None, :], mean, size, observed, self.period)
        t_new = _discrepancies(simulated, mean, size, observed, self.period)
        found: list[Discrepancy] = []
        for name, seen_t in t_seen.items():
            p_value = float(np.mean(t_new[name] >= seen_t))
            found.append(
                Discrepancy(
                    name,
                    _WHAT[name],
                    float(np.mean(seen_t)),
                    float(np.mean(t_new[name])),
                    p_value,
                    p_value < level,
                )
            )
        return ModelCheck(level, tuple(found))

    def _fitted_mean(self) -> npt.NDArray[np.float64]:
        """Return the draws of the mean count of each fitted month, shape (draws, months)."""
        columns = 2 + 2 * self.harmonics + self.n_regressors
        design = np.hstack([_design(self.n_months, self.period, self.harmonics), self.regressors])
        eta = self.latent[:, :columns] @ design.T + self._offset() + self.latent[:, columns:]
        return np.exp(np.clip(eta, -_ETA_LIMIT, _ETA_LIMIT))

    def _size(self) -> npt.NDArray[np.float64] | None:
        """Return the negative binomial size of each draw, shape (draws, 1); None for Poisson."""
        if self.likelihood == "poisson":
            return None
        return 1.0 / (np.exp(2.0 * self.hyper[:, [1]]) + _DISPERSION_FLOOR)

    def p_increasing(self) -> float:
        """Return the posterior probability that the slope is above 0 (TS-3)."""
        return float(np.mean(self.slope > 0.0))


_WHAT = {
    "tails": "an outlier: the largest absolute residual",
    "zeros": "a surplus of zero counts",
    "phase": "a season shape the harmonics cannot hold: squared mean residual by season phase",
    "autocorrelation": "residuals that follow or alternate: absolute lag-1 autocorrelation",
}

_MAX_PHASES = 12
"""Most season phases the ``phase`` check uses."""


def _discrepancies(
    y: npt.NDArray[np.float64],
    mean: npt.NDArray[np.float64],
    size: npt.NDArray[np.float64] | None,
    observed: npt.NDArray[np.bool_],
    period: float,
) -> dict[str, npt.NDArray[np.float64]]:
    """Return each check statistic for every draw; ``y`` is (1, months) or (draws, months)."""
    variance = mean if size is None else mean + mean**2 / size
    resid = ((y - mean) / np.sqrt(variance))[:, observed]
    out = {
        "tails": np.abs(resid).max(axis=1),
        "zeros": (y[:, observed] == 0.0).sum(axis=1).astype(np.float64),
    }
    phases = min(_MAX_PHASES, int(period))
    if phases >= 2 and observed.sum() >= 2 * phases:  # noqa: PLR2004 (two cycles at least)
        position = np.floor(
            np.mod(np.arange(y.shape[1], dtype=np.float64), period) / period * phases
        )
        phase = position.astype(np.int64)[observed]
        total = np.zeros(resid.shape[0])
        for k in range(phases):
            cell = phase == k
            if cell.any():
                total += resid[:, cell].sum(axis=1) ** 2 / cell.sum()
        out["phase"] = total
    pairs = (observed[1:] & observed[:-1]) if y.shape[1] > 1 else np.zeros(0, dtype=np.bool_)
    if pairs.sum() >= 3:  # noqa: PLR2004 (a correlation needs a few pairs)
        full = (y - mean) / np.sqrt(variance)
        a, b = full[:, 1:][:, pairs], full[:, :-1][:, pairs]
        denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        out["autocorrelation"] = np.abs((a * b).sum(axis=1)) / np.maximum(denom, 1e-12)
    return out


def _design_rows(
    t: npt.NDArray[np.float64], months: int, period: float, harmonics: int
) -> npt.NDArray[np.float64]:
    """Return the fixed-effects design at month indices ``t``; the slope is centred on the fit."""
    columns = [np.ones(t.size), (t - (months - 1) / 2) / period]
    for k in range(1, harmonics + 1):
        angle = 2.0 * np.pi * k * t / period
        columns += [np.cos(angle), np.sin(angle)]
    return np.column_stack(columns)


def _lay_out(counts: npt.NDArray[np.float64], index: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the counts on a dense axis from the first to the last index, NaN where absent."""
    positions = np.asarray(index)
    if positions.ndim != 1 or positions.size != counts.size or counts.ndim != 1:
        raise ValueError("index must be a 1-D array with one whole number per count")
    if not np.issubdtype(positions.dtype, np.integer):
        if not np.all(np.isfinite(positions)) or np.any(positions != np.round(positions)):
            raise ValueError("index must hold whole numbers")
        positions = positions.astype(np.int64)
    if np.any(np.diff(positions) <= 0):
        raise ValueError("index must be strictly increasing")
    dense = np.full(int(positions[-1] - positions[0]) + 1, np.nan)
    dense[positions - positions[0]] = counts
    return dense


def _as_columns(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.all(np.isfinite(x)):  # noqa: PLR2004 (months x regressors)
        raise ValueError("regressors must be finite, shape (months,) or (months, regressors)")
    return x


def _check_exposure(values: npt.ArrayLike, rows: int) -> npt.NDArray[np.float64]:
    """Return the exposure as floats, or raise when it is not ``rows`` finite values above 0."""
    e = np.asarray(values, dtype=np.float64)
    if e.shape != (rows,):
        raise ValueError(f"exposure must have shape {(rows,)}, got {e.shape}")
    if not np.all(np.isfinite(e)) or np.any(e <= 0.0):
        raise ValueError("exposure must be finite and above 0 in every month")
    return e


def _design(months: int, period: float, harmonics: int) -> npt.NDArray[np.float64]:
    return _design_rows(np.arange(months, dtype=np.float64), months, period, harmonics)


def _check(
    diagnostics: tuple[float, float, float, float, float, float, float], n_draws: int
) -> FitCheck:
    khat, ess, edge, unconverged, not_pd, draw_failures, _grid = diagnostics
    limit = khat_limit(n_draws)
    reasons: list[str] = []
    if unconverged > 0:
        reasons.append(
            f"Newton did not converge at {int(unconverged)} grid points: the data and the priors "
            "disagree strongly; check the counts for a unit or outlier error, or lower "
            "drift_scale"
        )
    if not_pd > 0:
        reasons.append(
            f"Hessian not positive definite at {int(not_pd)} grid points: the model is too "
            "flexible for this series; use fewer harmonics or drop a regressor"
        )
    if draw_failures > 0:
        reasons.append(
            f"{int(draw_failures)} draws had no converged Gaussian approximation: the posterior "
            "is hard to sample; use fewer harmonics or a smaller drift_scale"
        )
    if edge > EDGE_MASS_MAX:
        reasons.append(
            f"grid-edge mass {edge:.3f} above {EDGE_MASS_MAX}: the posterior of the drift sd or "
            "of the dispersion reaches the edge of its grid (the Poisson end of the dispersion "
            "does not count). Try drift_scale or dispersion_scale, or fewer harmonics"
        )
    if not khat <= limit:  # also true for NaN
        reasons.append(
            f"k-hat {khat:.2f} above {limit:.2f}: the importance weights are too heavy-tailed "
            "for the Laplace approximation; use more n_draws, fewer harmonics or a smaller "
            "drift_scale"
        )
    if not ess >= ESS_MIN:
        reasons.append(
            f"importance sampling ESS {ess:.0f} below {ESS_MIN:.0f}: too few useful draws; "
            "raise n_draws"
        )
    return FitCheck(
        khat, limit, ess, ESS_MIN, edge, EDGE_MASS_MAX,
        int(unconverged), int(not_pd), int(draw_failures), n_draws, tuple(reasons),
    )  # fmt: skip


def supported_harmonics(n_observed: int, period: float) -> int:
    """Return the most Fourier harmonics that ``n_observed`` observed months can carry.

    With 2 seasons (``2 * period`` months) or more, every harmonic up to ``period // 2`` is
    allowed. With one to two seasons the season is seen once or less than twice, so the model gets
    at most one parameter per two observations: the level, the slope and two terms per harmonic
    use at most ``n_observed / 2``, which gives ``n_observed // 4 - 1`` harmonics. With less than
    one season there is no seasonal shape to learn and the answer is 0.
    """
    if n_observed < period:
        return 0
    if n_observed >= 2 * period:
        return int(period // 2)
    return max(0, min(int(period // 2), n_observed // 4 - 1))


def _check_counts(y: npt.NDArray[np.float64]) -> None:
    if y.ndim != 1:
        raise ValueError("counts must be a 1-D array")
    if np.any(np.isinf(y)):
        raise UnfittableInput("counts must be finite, or NaN for a month that was not observed")
    if np.any(y < 0.0):
        raise UnfittableInput("counts must not be negative")


def _check_shape(n_observed: int, period: float, harmonics: int) -> None:
    if not (math.isfinite(period) and period >= 2):  # noqa: PLR2004
        raise ValueError(f"period must be a finite number of at least 2, got {period}")
    if not 0 <= harmonics <= int(period // 2):
        raise ValueError(
            f"harmonics must be from 0 to period // 2 = {int(period // 2)}, got {harmonics}"
        )
    if n_observed < MIN_OBSERVED:
        raise UnfittableInput(f"need at least {MIN_OBSERVED} observed months, got {n_observed}")
    allowed = supported_harmonics(n_observed, period)
    if harmonics > allowed:
        raise UnfittableInput(
            f"{n_observed} observed months support at most {allowed} harmonics at period "
            f"{period:g}, not {harmonics}. Use harmonics={allowed}"
            + (" or harmonics=0 for a fit without a season" if allowed > 0 else "")
            + f"; {2 * period:g} observed months support every harmonic up to {int(period // 2)}."
        )


def _check_scales(*scales: float) -> None:
    names = (
        "drift_scale",
        "dispersion_scale",
        "intercept_scale",
        "slope_scale",
        "seasonal_scale",
        "regressor_scale",
    )
    for name, value in zip(names, scales, strict=True):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be a positive number, got {value}")


def _resolve_harmonics(
    harmonics: int | str, max_harmonics: int, n_observed: int, period: float
) -> int:
    if not isinstance(harmonics, str):
        return harmonics
    if harmonics != "auto":
        raise ValueError(f"harmonics must be a whole number or 'auto', got {harmonics!r}")
    if max_harmonics < 0:
        raise ValueError(f"max_harmonics must not be negative, got {max_harmonics}")
    return min(max_harmonics, supported_harmonics(n_observed, period))


def fit_trend(  # noqa: PLR0913 (model choices, all keyword-only)
    counts: npt.ArrayLike,
    *,
    period: float = 12,
    harmonics: int | Literal["auto"] = 2,
    max_harmonics: int = 3,
    regressors: npt.ArrayLike | None = None,
    exposure: npt.ArrayLike | None = None,
    likelihood: Likelihood = "negative_binomial",
    n_draws: int = 2000,
    seed: int = 0,
    drift_scale: float = 0.2,
    dispersion_scale: float = 1.0,
    intercept_scale: float = 2.0,
    slope_scale: float = 1.0,
    seasonal_scale: float = 1.0,
    regressor_scale: float = 1.0,
    index: npt.ArrayLike | None = None,
    require: bool = True,
) -> TrendFit:
    """Fit a structural series of counts and return the checked posterior.

    The log mean is a level, a slope, a Fourier season, regressor terms, a random-walk drift and,
    with ``exposure``, the log exposure with coefficient 1. The counts are negative binomial or
    Poisson. The intercept prior is centred on the log of the mean count (per unit of mean
    exposure) with sd ``intercept_scale`` (default 2); the slope (per ``period`` months), each
    Fourier coefficient and each regressor coefficient (regressors are standardized) have normal
    priors with sd ``slope_scale``, ``seasonal_scale`` and ``regressor_scale`` (default 1).
    The drift sd and, for the negative binomial, the dispersion ``phi`` (size = 1 / (phi^2 +
    0.001)) have half-normal priors.

    A month that was not observed is ``NaN`` in ``counts`` (or a position missing from ``index``).
    It adds nothing to the likelihood, while the drift and the season still advance across it, so
    the phase of the season and the elapsed time stay right. A month with no events that you did
    observe is a 0, not a NaN.

    Args:
        counts: Counts, one per month, non-negative, or NaN for a month that was not observed.
            With at least ``2 * period`` observed months every harmonic up to ``period // 2`` can
            be fitted. With ``period`` to ``2 * period - 1`` months, ``supported_harmonics`` says how
            many. With fewer than ``period`` observed months, pass ``harmonics=0``.
        period: Season length in months. It need not be a whole number: a year of weekly data is
            365.2425 / 7 = 52.1775 weeks, and rounding it to 52 slides the season out of phase by
            about three quarters of a week in four years.
        harmonics: Number of Fourier harmonics, from 0 to ``period // 2``. 0 fits a level, a slope
            and the drift, with no season. ``"auto"`` takes as many as the observed length
            supports (``supported_harmonics``), never more than ``max_harmonics``; the number used
            is in ``TrendFit.harmonics``. Use it when one call must serve series of different
            lengths.
        max_harmonics: The ceiling for ``harmonics="auto"``. Ignored for an integer. Default 3.
        regressors: Optional regressor terms, one row per month of the dense series (also the
            months that were not observed), shape (months,) or (months, regressors). None of
            them may be constant. Their effect is in ``TrendFit.regressor_coefficients``, not in
            the trend.
        exposure: Optional exposure of each month (population, person-time, trials, hours),
            one per month of the dense series, finite and above 0. ``log(exposure)`` enters the
            log mean with its coefficient fixed at 1 and is not standardized (an offset,
            McCullagh and Nelder 1989). The trend, the season and ``regressor_coefficients``
            are then on the scale of the log rate. ``forecast`` needs the future exposure.
            None keeps the model without it. To check proportionality instead of assuming it,
            fit ``log(exposure)`` as a column of ``regressors`` and see whether the interval of
            its coefficient holds 1.
        likelihood: ``"negative_binomial"`` or ``"poisson"``.
        n_draws: Number of posterior draws, at least 400.
        seed: Seed of the random number generator; the same seed gives the same draws.
        drift_scale: Scale of the half-normal prior on the drift sd.
        dispersion_scale: Scale of the half-normal prior on ``phi``. The family is fixed: a model
            whose dispersion prior is a Gamma will not match even at the same scale.
        intercept_scale: Sd of the normal prior on the intercept, centred on the log of the mean
            count.
        slope_scale: Sd of the normal prior on the slope per ``period`` months (a slope of
            ``s`` per month is ``s * period`` here; 0.05 per month at period 12 is 0.6).
        seasonal_scale: Sd of the normal prior on each Fourier coefficient.
        regressor_scale: Sd of the normal prior on each coefficient of a standardized regressor.
        index: The month of each count, as whole numbers in increasing order, for counts that
            come from a grouped query with holes. The series is laid out from the first to the
            last index, with NaN at the months that are absent.

        require: True (the default) raises ``FitCheckError`` when the fit check fails. False
            returns the fit anyway, with ``check.passed`` False and the reasons and numbers in
            ``check``, so the caller decides (for example to show a forecast with a caveat). The
            thresholds stay the library's; read how far off the fit was from ``check``.

    Returns:
        The fit. Its ``check`` passed unless ``require`` is False.

    Raises:
        FitCheckError: If the fit check fails and ``require`` is True. It carries the numbers and
            the reasons.
        UnfittableInput: If the series cannot be fitted whatever the settings: fewer than 4
            observed months, a negative count, too few months for ``harmonics``, a constant
            regressor. Both errors derive from ``StatsxError``.
        ValueError: If an argument is out of range, or ``exposure`` is misshaped, not finite or
            not above 0.
    """
    return _fit_trend(
        counts,
        period=period,
        harmonics=harmonics,
        max_harmonics=max_harmonics,
        regressors=regressors,
        exposure=exposure,
        likelihood=likelihood,
        n_draws=n_draws,
        seed=seed,
        scales=(
            drift_scale,
            dispersion_scale,
            intercept_scale,
            slope_scale,
            seasonal_scale,
            regressor_scale,
        ),
        index=index,
        require=require,
        regressor_sd=None,
    )


def _fit_trend(  # noqa: PLR0913 (the arguments of fit_trend, and the sd of each regressor)
    counts: npt.ArrayLike,
    *,
    period: float,
    harmonics: int | Literal["auto"],
    max_harmonics: int,
    regressors: npt.ArrayLike | None,
    exposure: npt.ArrayLike | None,
    likelihood: Likelihood,
    n_draws: int,
    seed: int,
    scales: tuple[float, float, float, float, float, float],
    index: npt.ArrayLike | None,
    require: bool,
    regressor_sd: npt.NDArray[np.float64] | None,
) -> TrendFit:
    """Fit as ``fit_trend`` does, with one prior sd for each standardized regressor if given."""
    drift_scale, dispersion_scale, intercept_scale, slope_scale, seasonal_scale, regressor_scale = (
        scales
    )
    y = np.ascontiguousarray(counts, dtype=np.float64)
    if index is not None:
        y = _lay_out(y, index)
    _check_counts(y)
    n_observed = int(np.count_nonzero(~np.isnan(y)))
    harmonics = _resolve_harmonics(harmonics, max_harmonics, n_observed, period)
    _check_shape(n_observed, period, harmonics)
    _check_scales(
        drift_scale, dispersion_scale, intercept_scale, slope_scale, seasonal_scale, regressor_scale
    )
    if n_draws < MIN_DRAWS:
        raise ValueError(f"n_draws must be at least {MIN_DRAWS}, got {n_draws}")
    if likelihood not in ("negative_binomial", "poisson"):
        raise ValueError(f"likelihood must be 'negative_binomial' or 'poisson', got {likelihood!r}")
    if regressors is None:
        x = np.empty((y.size, 0))
    else:
        x = _as_columns(regressors)
        if x.shape[0] != y.size:
            raise ValueError(f"regressors have {x.shape[0]} rows for {y.size} months")
    e = None if exposure is None else _check_exposure(exposure, y.size)
    offset = np.zeros(y.size) if e is None else np.log(e)
    center, scale = x.mean(axis=0), x.std(axis=0)
    if np.any(scale == 0.0):
        raise UnfittableInput("a regressor is constant")
    standardized = (x - center) / scale
    design = np.ascontiguousarray(np.hstack([_design(y.size, period, harmonics), standardized]))
    columns = design.shape[1]
    prior_mean = np.zeros(columns)
    seen = ~np.isnan(y)
    prior_mean[0] = math.log((float(np.nanmean(y)) + 0.1) / float(np.mean(np.exp(offset[seen]))))
    prior_sd = np.full(columns, regressor_scale)
    if regressor_sd is not None:
        prior_sd[2 + 2 * harmonics :] = regressor_sd
    prior_sd[0], prior_sd[1] = intercept_scale, slope_scale
    prior_sd[2 : 2 + 2 * harmonics] = seasonal_scale
    prior_prec = 1.0 / prior_sd**2
    latent, hyper, diagnostics = _accel.fit_structural(
        y,
        design,
        offset,
        prior_mean,
        prior_prec,
        drift_scale,
        dispersion_scale,
        likelihood,
        n_draws,
        seed,
    )
    check = _check(diagnostics, n_draws)
    if require:
        check.require()
    return TrendFit(
        latent, hyper, check, period, harmonics, y, likelihood, standardized, center, scale, e
    )
