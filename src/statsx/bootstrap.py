"""Bootstrap with a named resample unit and a percentile, basic or BCa interval.

The resample unit is part of the result, so a reader can see what was resampled.
Resample indices come from the Rust core; the statistic runs in Python on NumPy arrays.

References:
    Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of
    Statistics* 7(1):1-26. https://doi.org/10.1214/aos/1176344552.

    Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
    https://doi.org/10.1201/9780429246593. Percentile interval, and the jackknife acceleration of
    the BCa interval (chapter 14).

    Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American
    Statistical Association* 82(397):171-185. https://doi.org/10.1080/01621459.1987.10478410.
    BCa interval.

    Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*,
    chapters 3 and 5. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843.
    Stratified and clustered resampling (chapter 3); the basic interval (chapter 5).

    Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations.
    *Annals of Statistics* 17(3):1217-1241. https://doi.org/10.1214/aos/1176347265.
    Moving block resampling.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx.result import Estimate, Interval


@dataclass(frozen=True, slots=True)
class IID:
    """Resample single observations with replacement."""

    def describe(self) -> str:
        """Return the assumption in words."""
        return "i.i.d. resampling of observations"


@dataclass(frozen=True, slots=True)
class Stratified:
    """Resample observations with replacement within each stratum, keeping stratum sizes."""

    labels: Sequence[int] = field(repr=False)

    def describe(self) -> str:
        """Return the assumption in words."""
        return f"stratified resampling within {len(set(self.labels))} strata"


@dataclass(frozen=True, slots=True)
class Clustered:
    """Resample whole clusters with replacement; observations in a cluster stay together."""

    labels: Sequence[int] = field(repr=False)

    def describe(self) -> str:
        """Return the assumption in words."""
        return f"resampling of {len(set(self.labels))} clusters, observations kept together"


@dataclass(frozen=True, slots=True)
class Block:
    """Moving block resampling of a series: blocks of ``length`` consecutive observations."""

    length: int

    def describe(self) -> str:
        """Return the assumption in words."""
        return f"moving block resampling, block length {self.length}"


ResampleUnit = IID | Stratified | Clustered | Block


IntervalMethod = Literal["percentile", "basic", "bca"]

Statistic = Callable[[npt.NDArray[np.float64]], float | npt.NDArray[np.float64]]
"""Maps observations to a number, or with ``vectorized=True`` a stack of resamples to one
number per resample."""

_CHUNK = 1 << 22
"""Most numbers gathered at a time for a vectorized statistic (32 MB of float64)."""


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """A bootstrap estimate, the resample unit and interval method it used, and the replicates.

    ``replicates`` holds every resample, including the ones whose statistic was not finite;
    ``n_dropped`` counts those, which the interval leaves out.
    """

    estimate: Estimate
    unit: ResampleUnit
    replicates: npt.NDArray[np.float64] = field(repr=False)
    method: IntervalMethod = "percentile"
    n_dropped: int = 0

    @property
    def dropped_note(self) -> str:
        """Return the words that count the dropped replicates, for an ``assumption``; or ``""``."""
        return _dropped_note(self.n_dropped, int(self.replicates.size))


def _dropped_note(dropped: int, total: int) -> str:
    """Return the sentence that says how many replicates were not finite, or ``""`` for none."""
    if dropped == 0:
        return ""
    note = f"; {dropped} of {total} replicates were not finite and were dropped"
    if 2 * (total - dropped) < total:
        note += " (fewer than half were finite, so the interval is undefined)"
    return note


def _kind(unit: ResampleUnit) -> tuple[str, npt.NDArray[np.int64] | None, int]:
    match unit:
        case IID():
            return "iid", None, 0
        case Stratified(labels=labels):
            return "stratified", np.asarray(labels, dtype=np.int64), 0
        case Clustered(labels=labels):
            return "clustered", np.asarray(labels, dtype=np.int64), 0
        case Block(length=length):
            return "block", None, length


def resample_indices(
    n: int, unit: ResampleUnit, n_resamples: int, seed: int
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """Return the resampled row numbers and the offsets of each resample in them.

    Resample ``r`` is ``indices[offsets[r]:offsets[r + 1]]``. The same ``seed`` gives the same
    resamples, and the draw does not depend on the data, so several columns can share it.
    """
    kind, labels, block_length = _kind(unit)
    return _accel.bootstrap_indices(
        n, kind, n_resamples, seed, labels=labels, block_length=block_length
    )


def _in_chunks(
    values: npt.NDArray[np.float64], rows: npt.NDArray[np.intp], statistic: Statistic
) -> npt.NDArray[np.float64]:
    """Return a vectorized ``statistic`` of ``values[rows]``, gathered a chunk of rows at a time."""
    per_resample = max(1, rows.shape[1] * int(np.prod(values.shape[1:], dtype=np.int64)))
    step = max(1, _CHUNK // per_resample)
    parts = [
        np.asarray(statistic(values[rows[start : start + step]]), dtype=np.float64).reshape(-1)
        for start in range(0, rows.shape[0], step)
    ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def bootstrap(  # noqa: PLR0913 (the last five are keyword-only settings)
    data: npt.ArrayLike,
    statistic: Statistic,
    unit: ResampleUnit,
    *,
    n_resamples: int = 2000,
    level: float = 0.95,
    method: IntervalMethod = "percentile",
    seed: int = 0,
    vectorized: bool = False,
) -> BootstrapResult:
    """Return the statistic on ``data`` with a bootstrap interval from the replicates.

    Args:
        data: Observations along the first axis.
        statistic: Maps an array of observations (same layout as ``data``) to a number.
        unit: What is resampled: ``IID()``, ``Stratified(labels)``, ``Clustered(labels)``, or
            ``Block(length)``. It is recorded in the result.
        n_resamples: Number of bootstrap replicates. With 0 there is no interval: it is
            ``Interval(nan, nan, level)``, and the statistic is evaluated once, on ``data``.
        level: Interval coverage in (0, 1).
        method: ``"percentile"``: the quantiles of the replicates. ``"basic"``: the quantiles
            reflected around the estimate, 2 t - q(1 - a/2) to 2 t - q(a/2). ``"bca"``:
            percentiles corrected for bias and skew (acceleration by the jackknife); it needs
            ``IID`` or ``Clustered`` resampling, since the jackknife drops one observation or
            one cluster.
        seed: Seed of the Rust generator; the same seed gives the same result.
        vectorized: When True, ``statistic`` gets a stack of resamples, shape (resamples, n,
            ...), and returns one number per resample. The resamples and the result are the
            same as with False; a statistic written on whole arrays is faster. The stack is
            passed in chunks of at most 32 MB. Not for ``Clustered``, whose resamples differ
            in length.

    A replicate that is not finite (a kappa of a resample with a single category, a ratio with a
    zero denominator) is left out of the interval. The call warns with the count, and the count
    is in ``estimate.assumption`` and ``n_dropped``. When fewer than half of the replicates are
    finite the interval is ``(nan, nan)``. Dropping them keeps the interval of a statistic that
    is bounded and often at its bound (kappa at perfect agreement gives ``(1, 1)``) at that
    bound: it is the limit of the bootstrap, not a measure of the uncertainty.

    Raises:
        ValueError: If ``data`` is empty, ``n_resamples`` is negative, labels do not match the data length, the block length
            is outside [1, n], there are fewer than 2 clusters, ``level`` is not in (0, 1),
            ``method`` is unknown, ``"bca"`` is asked with ``Stratified`` or ``Block``, or
            ``vectorized`` is asked with ``Clustered``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if method not in ("percentile", "basic", "bca"):
        raise ValueError(f"method must be 'percentile', 'basic' or 'bca', got {method!r}")
    if method == "bca" and isinstance(unit, Stratified | Block):
        raise ValueError(
            "bca needs a jackknife over observations or clusters: use IID or Clustered, "
            f"not {type(unit).__name__}"
        )
    if vectorized and isinstance(unit, Clustered):
        raise ValueError("vectorized needs resamples of one length: not Clustered")
    if n_resamples < 0:
        raise ValueError(f"n_resamples must be 0 or more, got {n_resamples}")
    values = np.asarray(data, dtype=np.float64)
    n = values.shape[0] if values.ndim > 0 else 0
    if n_resamples == 0:
        replicates = np.empty(0, dtype=np.float64)
        estimate = float(
            np.asarray(statistic(values[None] if vectorized else values)).reshape(-1)[0]
        )
    else:
        indices, offsets = resample_indices(n, unit, n_resamples, seed)
        if vectorized:
            rows = indices.astype(np.intp).reshape(n_resamples, -1)
            replicates = _in_chunks(values, rows, statistic)
            estimate = float(np.asarray(statistic(values[None])).reshape(-1)[0])
        else:
            replicates = np.array(
                [
                    statistic(values[indices[offsets[r] : offsets[r + 1]]])
                    for r in range(n_resamples)
                ],
                dtype=np.float64,
            )
            estimate = float(statistic(values))
    lower, upper, dropped = _interval(
        replicates,
        estimate,
        level=level,
        method=method,
        values=values,
        statistic=statistic,
        unit=unit,
        vectorized=vectorized,
    )
    note = _dropped_note(dropped, n_resamples)
    if note:
        warnings.warn(f"bootstrap{note}", UserWarning, stacklevel=2)
    return BootstrapResult(
        estimate=Estimate(
            estimate=estimate,
            interval=Interval(lower, upper, level),
            n=n,
            assumption=f"{unit.describe()}; {method} interval{note}",
        ),
        unit=unit,
        replicates=replicates,
        method=method,
        n_dropped=dropped,
    )


def _interval(  # noqa: PLR0913 (all the inputs of one interval, keyword-only)
    replicates: npt.NDArray[np.float64],
    estimate: float,
    *,
    level: float,
    method: IntervalMethod,
    values: npt.NDArray[np.float64],
    statistic: Statistic,
    unit: ResampleUnit,
    vectorized: bool = False,
) -> tuple[float, float, int]:
    """Return the interval and how many replicates were left out for not being finite.

    The interval is ``(nan, nan)`` when there are no replicates or fewer than half are finite.
    """
    finite = replicates[np.isfinite(replicates)]
    dropped = int(replicates.size - finite.size)
    if finite.size == 0 or 2 * finite.size < replicates.size:
        return math.nan, math.nan, dropped
    replicates = finite
    tail = (1.0 - level) / 2.0
    match method:
        case "percentile":
            lower, upper = np.quantile(replicates, [tail, 1.0 - tail])
        case "basic":
            low, high = np.quantile(replicates, [tail, 1.0 - tail])
            lower, upper = 2.0 * estimate - high, 2.0 * estimate - low
        case "bca":
            normal = NormalDist()
            below = (
                np.count_nonzero(replicates < estimate)
                + 0.5 * np.count_nonzero(replicates == estimate)
            ) / replicates.size
            # Keep the proportion inside (0, 1): z0 is infinite when no replicate is on one side.
            half = 0.5 / float(replicates.size)
            z0: float = normal.inv_cdf(min(max(below, half), 1.0 - half))
            a = _acceleration(values, statistic, unit, vectorized=vectorized)
            probs = [
                normal.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z)))
                for z in (normal.inv_cdf(tail), normal.inv_cdf(1.0 - tail))
            ]
            lower, upper = np.quantile(replicates, probs)
    return float(lower), float(upper), dropped


def _acceleration(
    values: npt.NDArray[np.float64],
    statistic: Statistic,
    unit: ResampleUnit,
    *,
    vectorized: bool = False,
) -> float:
    """Return the BCa acceleration from the jackknife, dropping one observation or cluster."""
    n = values.shape[0]
    drops: list[npt.NDArray[np.int64]]
    if isinstance(unit, Clustered):
        labels = np.asarray(unit.labels)
        drops = [np.flatnonzero(labels != c).astype(np.int64) for c in np.unique(labels)]
    else:
        everyone = np.arange(n, dtype=np.int64)
        drops = [np.delete(everyone, i) for i in range(n)]
    if vectorized:
        jack = _in_chunks(values, np.array(drops, dtype=np.intp).reshape(n, -1), statistic)
    else:
        jack = np.array([statistic(values[keep]) for keep in drops], dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    if jack.size < 2:  # noqa: PLR2004 (a spread needs 2 values)
        return 0.0
    centred = jack.mean() - jack
    denominator = 6.0 * math.pow(float(np.sum(centred**2)), 1.5)
    return 0.0 if denominator == 0.0 else float(np.sum(centred**3) / denominator)
