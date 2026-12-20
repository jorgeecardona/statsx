"""The trend of the true count when a record can be missed, with a detection rate that changes.

Use this when the counts come from a classifier or a review step that finds only a share ``p`` of
the true events, and ``p`` changes at dates you know (a new tagging workflow, a new model). The
trend of the observed counts then shows the change of ``p`` as if the true count had changed.

The model. The true count of month ``t`` has the mean ``mu_t`` of ``fit_trend``: a level, a slope, a
Fourier season and a random-walk drift. Each true event is seen with probability ``p_s``, where
``s`` is the segment of month ``t``, and ``p_s`` changes at the dates in ``changepoints``. Seeing
each event by an independent Bernoulli draw thins a Poisson count into a Poisson count with mean
``p_s mu_t``, and a negative binomial count into a negative binomial count with the same size and
mean ``p_s mu_t`` (Royle 2004). So the log mean of the observed count is the log mean of the true
count plus ``log p_s``, which is a step of the log mean at each date. The fit puts a step column
for each date into ``fit_trend``, with a normal prior of sd ``change_sd`` on each log ratio
``log(p_s / p_(s-1))``.

What the data can tell. Only ``p_s mu_t`` is identified. The ratio ``p_s / p_(s-1)`` is identified
because the true count does not jump at the date (the model assumption): the jump of the observed
mean is then the jump of ``p``. The size of ``p_0`` is not identified, so the level of the true
count is the observed level divided by the ``p_0`` that you give as a prior. Doubling the prior
mean of ``p_0`` halves the true count and leaves its shape. Each result reports how much of each
rate comes from the data (``data_share``) and how much from your prior.

What is not modelled: a record that was added by mistake (a false positive). Every observed record
is taken as a true event that was seen. A false-positive rate would add a constant to the mean of
the count, which the log-linear structure of ``fit_trend`` cannot hold. The result says so in
``assumption``.

References:
    Royle, J. A. (2004). N-mixture models for estimating population size from spatially replicated
    counts. *Biometrics* 60(1):108-115. https://doi.org/10.1111/j.0006-341X.2004.00142.x.
    The binomial detection layer. Royle uses repeat visits to identify ``p``; this module has one
    count for each month and takes the prior instead.

    Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed.,
    chapter 4. Oxford University Press. https://doi.org/10.1093/acprof:oso/9780199641178.001.0001.
    The state-space form of the structural trend.
"""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx.conjugate import Beta
from statsx.errors import UnfittableInput
from statsx.prevalence import WeakIdentificationWarning
from statsx.result import Estimate, Interval
from statsx.special import beta_cdf, beta_ppf
from statsx.trend import TrendFit, _fit_trend  # pyright: ignore[reportPrivateUsage]

Floats = npt.NDArray[np.float64]

MIN_SEGMENT = 4
"""The fewest observed months of a segment."""

MIN_ROOM = 0.05
"""The least prior probability that the rates the data need are all at or under 1."""

WEAK_SHARE = 0.2
"""A rate whose ``data_share`` is below this is read as set by the prior."""

_PRIOR_DRAWS = 20_000
_INTERVAL = 0.9


@dataclass(frozen=True, slots=True)
class RateEstimate:
    """One detection rate, or one ratio of two rates, with the shares of data and prior.

    Args:
        name: ``"p_0"`` for the first segment, ``"p_1"`` for the next, and ``"p_1 / p_0"`` for a
            ratio of two segments that follow each other.
        mean: The posterior mean.
        low: The lower end of the central 90% interval.
        high: The upper end.
        prior_mean: The mean of the prior, with the rule that no rate is above 1.
        prior_sd: The sd of that prior.
        data_share: ``1 - Var(posterior) / Var(prior)`` of the log of the rate, at least 0. Near 1
            means the data decide it. Near 0 means the prior decides it.
        prior_share: ``1 - data_share``.
    """

    name: str
    mean: float
    low: float
    high: float
    prior_mean: float
    prior_sd: float
    data_share: float
    prior_share: float


@dataclass(frozen=True, slots=True)
class DetectionTrendFit:
    """The trend of the true count, with the detection rate of each segment.

    Only ``fit_trend_with_detection`` builds it.

    Args:
        fit: The fit of the observed counts with a step at each date. Its ``trend`` is the log of
            ``p_0 mu_t`` (the observed level of the first segment); use ``true_trend`` for the true
            count.
        detection: ``p_0`` and the rate of each later segment.
        ratios: ``p_s / p_(s-1)`` for each date. These are the numbers the data identify.
        detection_draws: Draws of ``p_s``, shape (draws, segments).
        changepoints: The month where each later segment starts.
        effective_draws: The effective number of draws after the rule ``p_s <= 1`` is applied, out
            of ``n_draws``.
        room: The prior probability that ``p_0`` is small enough for every ``p_s`` to be at most 1,
            averaged over the posterior of the ratios. Near 1 means the rule changes little.
    """

    fit: TrendFit
    detection: tuple[RateEstimate, ...]
    ratios: tuple[RateEstimate, ...]
    detection_draws: Floats = field(repr=False)
    changepoints: tuple[int, ...]
    effective_draws: float
    room: float
    assumption: str = field(
        default=(
            "Counts are negative binomial or Poisson around the log mean of the true count plus "
            "the log detection rate; each true event is seen with one probability in a segment, "
            "independent of the others; the true count does not jump at a date; every observed "
            "record is a true event (false positives are not modelled); the size of the first "
            "detection rate comes from the prior you gave."
        ),
        repr=False,
    )

    @property
    def observed_trend(self) -> Floats:
        """Return draws of the log trend of the observed counts, shape (draws, months).

        The level, the slope and the drift of ``p_s mu_t``, without the season. It shows each
        change of the detection rate as a step.
        """
        steps = self.fit.regressors * self.fit.regressor_scale
        return self.fit.trend + self.fit.regressor_coefficients @ steps.T

    @property
    def true_trend(self) -> Floats:
        """Return draws of the log trend of the true count, shape (draws, months).

        The level, the slope and the drift of ``mu_t``, without the season: ``observed_trend``
        minus the log detection rate of each month.
        """
        months = np.arange(self.fit.n_months)
        segment = np.searchsorted(np.asarray(self.changepoints), months, side="right")
        return self.observed_trend - np.log(self.detection_draws[:, segment])


def _check_dates(changepoints: Sequence[int], y: Floats) -> tuple[int, ...]:
    dates = tuple(int(c) for c in changepoints)
    if not dates:
        raise UnfittableInput(
            "no changepoint: without a date where the detection rate changes, the true count and "
            "the detection rate cannot be told apart"
        )
    if any(c != d for c, d in zip(dates, changepoints, strict=True)):
        raise ValueError("changepoints must be whole month positions")
    if any(b <= a for a, b in itertools.pairwise(dates)) or dates[0] < 1:
        raise UnfittableInput("changepoints must be increasing and at least 1")
    if dates[-1] >= y.size:
        raise UnfittableInput(f"a changepoint at {dates[-1]} is outside the {y.size} months")
    edges = (0, *dates, y.size)
    for number, (start, stop) in enumerate(itertools.pairwise(edges)):
        seen = int(np.count_nonzero(~np.isnan(y[start:stop])))
        if seen < MIN_SEGMENT:
            raise UnfittableInput(
                f"segment {number} has {seen} observed months, under {MIN_SEGMENT}: its detection "
                "rate cannot be told from the level"
            )
    return dates


def _fit_steps(  # noqa: PLR0913 (the settings of fit_trend_with_detection)
    y: Floats,
    dates: tuple[int, ...],
    *,
    change_sd: float,
    period: float,
    harmonics: int | Literal["auto"],
    likelihood: Literal["negative_binomial", "poisson"],
    n_draws: int,
    seed: int,
    require: bool,
) -> TrendFit:
    """Fit ``fit_trend`` with one step column for each date and a normal prior on each step."""
    months = np.arange(y.size)
    steps = np.column_stack([(months >= c).astype(np.float64) for c in dates])
    # the prior sd is on the standardized column, so it is the sd of the step times its scale
    return _fit_trend(
        y,
        period=period,
        harmonics=harmonics,
        max_harmonics=3,
        regressors=steps,
        exposure=None,
        likelihood=likelihood,
        n_draws=n_draws,
        seed=seed,
        scales=(0.2, 1.0, 2.0, 1.0, 1.0, 1.0),
        index=None,
        require=require,
        regressor_sd=change_sd * steps.std(axis=0),
    )


def _share(prior: Floats, posterior: Floats) -> float:
    return float(max(0.0, 1.0 - np.var(posterior) / np.var(prior)))


def _estimate(
    name: str, prior: Floats, posterior: Floats, *, log_scale: bool = True
) -> RateEstimate:
    low, high = np.quantile(posterior, [(1.0 - _INTERVAL) / 2.0, (1.0 + _INTERVAL) / 2.0])
    share = _share(
        np.log(prior) if log_scale else prior, np.log(posterior) if log_scale else posterior
    )
    return RateEstimate(
        name,
        float(posterior.mean()),
        float(low),
        float(high),
        float(prior.mean()),
        float(prior.std()),
        share,
        1.0 - share,
    )


def fit_trend_with_detection(  # noqa: PLR0913 (model choices, all keyword-only)
    counts: npt.ArrayLike,
    *,
    changepoints: Sequence[int],
    detection: Beta,
    change_sd: float = 2.0,
    period: float = 12,
    harmonics: int | Literal["auto"] = 2,
    likelihood: Literal["negative_binomial", "poisson"] = "negative_binomial",
    n_draws: int = 2000,
    seed: int = 0,
    require: bool = True,
) -> DetectionTrendFit:
    """Fit the trend of the true count when the detection rate changes at known dates.

    ``changepoints`` and ``detection`` are required. Without a date the true count and the
    detection rate cannot be told apart, and without a prior the level of the true count has no
    scale.

    Args:
        counts: Observed counts, one per month, non-negative, NaN for a month not observed.
        changepoints: The position of the first month of each later segment (the month 0 is the
            start of the first segment). Increasing, each at least 1 and inside the series, with at
            least 4 observed months in every segment.
        detection: The prior of the detection rate ``p_0`` of the first segment, a ``Beta``. The
            level of the true count is the observed level divided by ``p_0``.
        change_sd: The sd of the normal prior on each log ratio ``log(p_s / p_(s-1))``. The default
            2 allows a change of a factor of 50 in either direction at 2 sd.
        period: Season length, as in ``fit_trend``.
        harmonics: Number of Fourier harmonics, as in ``fit_trend``.
        likelihood: ``"negative_binomial"`` or ``"poisson"``, as in ``fit_trend``.
        n_draws: Number of posterior draws, as in ``fit_trend``.
        seed: Seed of the random number generator, as in ``fit_trend``.
        require: True raises ``FitCheckError`` when the fit check fails, as in ``fit_trend``.

    Returns:
        The fit. It warns with ``WeakIdentificationWarning`` when a rate has a ``data_share``
        under 0.2, and names it: for ``p_0`` this is the usual case.

    Raises:
        UnfittableInput: If ``changepoints`` is empty, not increasing or outside the series, a
            segment has fewer than 4 observed months, the prior leaves under 5% probability to rates
            the data allow (the data need a detection rate above 1 under your prior), or
            the series cannot be fitted by ``fit_trend``.
        FitCheckError: If the fit check fails and ``require`` is True.
        ValueError: If the prior or ``change_sd`` is out of range.
    """
    if detection.alpha <= 0.0 or detection.beta <= 0.0:
        raise ValueError("the shapes of the Beta prior must be above 0")
    if not change_sd > 0.0:
        raise ValueError(f"change_sd must be above 0, got {change_sd}")
    y = np.ascontiguousarray(counts, dtype=np.float64)
    dates = _check_dates(changepoints, y)
    fit = _fit_steps(
        y,
        dates,
        change_sd=change_sd,
        period=period,
        harmonics=harmonics,
        likelihood=likelihood,
        n_draws=n_draws,
        seed=seed,
        require=require,
    )
    rng = np.random.default_rng(seed)
    log_ratio = fit.regressor_coefficients
    cumulative = np.cumsum(log_ratio, axis=1)
    room = np.exp(-np.maximum(0.0, cumulative.max(axis=1)))
    mass = beta_cdf(room, detection.alpha, detection.beta)
    if not np.any(mass > 0.0):
        raise UnfittableInput("the prior of p_0 leaves no room for the rates the data need")
    weight = mass / mass.sum()
    effective = float(1.0 / np.sum(weight**2))
    room = float(mass.mean())
    if room < MIN_ROOM:
        raise UnfittableInput(
            f"the ratio of the rates across the dates, which the data fix, needs a detection rate "
            f"above 1 under this prior: the prior of p_0 gives {room:.2g} probability to the "
            f"values of p_0 that keep every rate at or under 1, under {MIN_ROOM}. Move the prior "
            "of p_0 down or check the dates"
        )
    keep = rng.choice(n_draws, size=n_draws, p=weight)
    fit = dataclasses.replace(fit, latent=fit.latent[keep], hyper=fit.hyper[keep])
    log_ratio, cumulative = log_ratio[keep], cumulative[keep]
    p0 = beta_ppf(rng.uniform(size=n_draws) * mass[keep], detection.alpha, detection.beta)
    draws = np.column_stack([p0, p0[:, None] * np.exp(cumulative)])
    result = DetectionTrendFit(fit, (), (), draws, dates, effective, room)
    return _with_shares(result, detection, change_sd, log_ratio, rng)


def _with_shares(
    result: DetectionTrendFit,
    detection: Beta,
    change_sd: float,
    log_ratio: Floats,
    rng: np.random.Generator,
) -> DetectionTrendFit:
    """Return ``result`` with the rate estimates and the data and prior shares filled in."""
    draws = result.detection_draws
    segments = draws.shape[1]
    # the prior of every rate, with the rule that none is above 1, by rejection
    n = _PRIOR_DRAWS * 4
    p0 = beta_ppf(rng.uniform(size=n), detection.alpha, detection.beta)
    steps = rng.normal(0.0, change_sd, size=(n, segments - 1))
    prior = np.column_stack([p0, p0[:, None] * np.exp(np.cumsum(steps, axis=1))])
    prior = prior[np.all(prior <= 1.0, axis=1)]
    rates = tuple(_estimate(f"p_{s}", prior[:, s], draws[:, s]) for s in range(segments))
    ratios = tuple(
        _estimate(
            f"p_{s + 1} / p_{s}",
            np.exp(steps[:, s]),
            np.exp(log_ratio[:, s]),
        )
        for s in range(segments - 1)
    )
    weak = [r.name for r in (*rates, *ratios) if r.data_share < WEAK_SHARE]
    if weak:
        warnings.warn(
            f"the prior decides {', '.join(weak)}: the data share is under {WEAK_SHARE}. The level "
            "of the true count scales with the prior of p_0; read data_share before you quote it",
            WeakIdentificationWarning,
            stacklevel=3,
        )
    return dataclasses.replace(result, detection=rates, ratios=ratios)


@dataclass(frozen=True, slots=True)
class StepFit:
    """The size of a step in the trend at a date you know (TS-22).

    Only ``fit_step`` builds it.

    Args:
        fit: The fit of the counts with a step at ``changepoint``.
        step: The ratio of the mean count after the date to the mean before it, with the same
            season, slope and drift: the posterior median and the central 90% interval. A ratio of
            5 is a step to 5 times the level.
        log_step_draws: Draws of the log of the ratio.
        data_share: ``1 - Var(posterior) / Var(prior)`` of the log ratio, at least 0. Near 0 means
            the prior of ``change_sd`` decides the size.
        changepoint: The first month after the step.
    """

    fit: TrendFit
    step: Estimate
    log_step_draws: Floats = field(repr=False)
    data_share: float
    changepoint: int
    assumption: str = field(
        default=(
            "Counts are negative binomial or Poisson around a log mean with a level, a slope, a "
            "season, a random-walk drift and one step at the date you gave; the step is a change "
            "of the observed level at that date, whatever its cause (a change of the count or of "
            "how much of it is seen); its prior is normal on the log ratio."
        ),
        repr=False,
    )


def fit_step(  # noqa: PLR0913 (model choices, all keyword-only)
    counts: npt.ArrayLike,
    *,
    changepoint: int,
    change_sd: float = 2.0,
    period: float = 12,
    harmonics: int | Literal["auto"] = 2,
    likelihood: Literal["negative_binomial", "poisson"] = "negative_binomial",
    n_draws: int = 2000,
    seed: int = 0,
    require: bool = True,
) -> StepFit:
    """Return the size of the step of a count series at a date you know, with an interval.

    This is the one number that a change of the detection rate leaves identified. It needs no prior
    on a detection rate. It does not say whether the count or the share seen changed: for that you
    need the prior of ``fit_trend_with_detection``.

    Args:
        counts: Observed counts, one per month, non-negative, NaN for a month not observed.
        changepoint: The first month after the step, at least 1, with at least 4 observed months on
            each side.
        change_sd: The sd of the normal prior on the log ratio. The default 2 allows a factor of
            about 50 either way at 2 sd.
        period: Season length, as in ``fit_trend``.
        harmonics: Number of Fourier harmonics, as in ``fit_trend``.
        likelihood: ``"negative_binomial"`` or ``"poisson"``, as in ``fit_trend``.
        n_draws: Number of posterior draws, as in ``fit_trend``.
        seed: Seed of the random number generator, as in ``fit_trend``.
        require: True raises ``FitCheckError`` when the fit check fails, as in ``fit_trend``.

    Raises:
        UnfittableInput: If the date is outside the series or a side has fewer than 4 observed
            months, or the series cannot be fitted by ``fit_trend``.
        FitCheckError: If the fit check fails and ``require`` is True.
        ValueError: If ``change_sd`` is not above 0.
    """
    if not change_sd > 0.0:
        raise ValueError(f"change_sd must be above 0, got {change_sd}")
    y = np.ascontiguousarray(counts, dtype=np.float64)
    dates = _check_dates([changepoint], y)
    fit = _fit_steps(
        y,
        dates,
        change_sd=change_sd,
        period=period,
        harmonics=harmonics,
        likelihood=likelihood,
        n_draws=n_draws,
        seed=seed,
        require=require,
    )
    log_step = fit.regressor_coefficients[:, 0]
    low, high = np.quantile(log_step, [(1.0 - _INTERVAL) / 2.0, (1.0 + _INTERVAL) / 2.0])
    share = float(max(0.0, 1.0 - np.var(log_step) / change_sd**2))
    step = Estimate(
        float(np.exp(np.median(log_step))),
        Interval(float(np.exp(low)), float(np.exp(high)), _INTERVAL),
        fit.n_observed,
        "ratio of the mean count after the date to the mean before it",
    )
    return StepFit(fit, step, log_step, share, dates[0])
