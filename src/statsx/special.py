"""Cdf, survival function and quantile of the normal, beta, Student t and chi-square distributions.

Each function takes an array and returns an array of the same shape. The shape parameters
(``a``, ``b``, ``df``) are numbers. These are the functions statsx uses itself, so a project
that needs one of them does not have to import ``scipy.special``.

- ``norm_cdf``, ``norm_sf``, ``norm_ppf``: the standard normal distribution. The values come from
  ``erfc``, so a tail probability keeps its digits (``NormalDist.cdf`` rounds the far lower
  tail to 0 before Python 3.14). For a normal with mean ``m`` and standard deviation ``s``,
  pass ``(x - m) / s``.
- ``beta_cdf``, ``beta_sf``, ``beta_ppf``: the beta distribution on [0, 1].
- ``t_cdf``, ``t_sf``, ``t_ppf``: Student's t with ``df`` degrees of freedom (any real ``df > 0``).
- ``chi2_cdf``, ``chi2_sf``, ``chi2_ppf``: the chi-square distribution with ``df`` degrees of
  freedom (any real ``df > 0``).

Accuracy. For a shape parameter or ``df`` up to 1000, the relative error of a value is at most
``RELATIVE_ERROR`` (1e-11) for ``cdf`` and ``sf`` in the tail where the value is small, and for
``ppf``. The normal functions have no shape parameter and are better: at most
``NORMAL_RELATIVE_ERROR`` (1e-12) for ``cdf`` and ``sf`` while the value is above 2.3e-308
(the error grows with ``|x|``, to 2e-13 at 37), and about 1e-15 for ``ppf``. The bound was measured against mpmath at 40 digits (``tests/test_special.py`` holds
the values). Outside that range no bound is stated. The survival function is computed
directly, not as ``1 - cdf``, so a tail probability keeps its digits down to the smallest
representable number. A quantile has a relative error larger than this where the density at
the quantile is tiny, for example the quantile of a probability within 1e-15 of 1.

For a Poisson count, ``statsx.proportion.poisson_interval`` is the better answer than
``chi2_ppf``: it returns the Garwood interval, which is two chi-square quantiles.

References:
    Abramowitz, M., & Stegun, I. A. (1964). *Handbook of Mathematical Functions*, sections 6.6
    (incomplete beta), 26.4 (chi-square) and 26.7 (Student t). National Bureau of Standards.

    Wichura, M. J. (1988). Algorithm AS 241: the percentage points of the normal distribution.
    *Applied Statistics* 37(3):477-484. https://doi.org/10.2307/2347330. ``norm_ppf``.

    DLMF, sections 8.17 (incomplete beta) and 8.7 to 8.9 (incomplete gamma).
    https://dlmf.nist.gov/8.

    Wilson, E. B., & Hilferty, M. M. (1931). The distribution of chi-square. *Proceedings of the
    National Academy of Sciences* 17(12):684-688. https://doi.org/10.1073/pnas.17.12.684.
    The starting value of ``chi2_ppf``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from statsx import _accel

RELATIVE_ERROR = 1e-11
"""The stated relative error of the beta, t and chi-square functions, for shapes up to 1000."""

NORMAL_RELATIVE_ERROR = 1e-12
"""The stated relative error of ``norm_cdf`` and ``norm_sf`` while the value is a normal float."""

_SOLVER_STEPS = 200
_SOLVER_TOLERANCE = 1e-13
_HALF = 0.5

Floats = npt.NDArray[np.float64]
Kernel = Callable[[Floats], Sequence[float] | Floats]


def _array(values: npt.ArrayLike) -> Floats:
    return np.asarray(values, dtype=np.float64)


def _positive(value: float, name: str) -> float:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be a positive number, got {value}")
    return float(value)


def _apply(values: Floats, call: Kernel) -> Floats:
    """Return ``call`` of the flattened ``values``, with the shape of ``values`` back."""
    flat = np.ascontiguousarray(values.ravel())
    return np.asarray(call(flat), dtype=np.float64).reshape(values.shape)


_SQRT2 = math.sqrt(2.0)
_STANDARD_NORMAL = NormalDist()


def _erfc_of(values: Floats, scale: float) -> Floats:
    """Return ``0.5 * erfc(scale * v)`` for each ``v``; NaN stays NaN."""
    flat = values.ravel()
    out = np.array([0.5 * math.erfc(scale * v) for v in flat.tolist()], dtype=np.float64)
    return out.reshape(values.shape)


def norm_cdf(x: npt.ArrayLike) -> Floats:
    """Return ``P(Z <= x)`` for a standard normal ``Z``, from ``erfc``; NaN stays NaN."""
    return _erfc_of(_array(x), -1.0 / _SQRT2)


def norm_sf(x: npt.ArrayLike) -> Floats:
    """Return ``P(Z > x)`` for a standard normal ``Z``, from ``erfc``; NaN stays NaN.

    It keeps its digits to the smallest float: ``norm_sf(37.5)`` is about 4.6e-308, where
    one minus ``norm_cdf(37.5)`` is 0.
    """
    return _erfc_of(_array(x), 1.0 / _SQRT2)


def norm_ppf(p: npt.ArrayLike) -> Floats:
    """Return the standard normal quantile at each probability in [0, 1]; NaN stays NaN.

    The quantiles at 0 and 1 are ``-inf`` and ``inf``. It is the algorithm AS 241 of Wichura
    (1988), which ``statistics.NormalDist.inv_cdf`` implements, with a relative error near 1e-16.

    Raises:
        ValueError: If a probability is outside [0, 1].
    """
    return _quantile(
        p, lambda v: [_STANDARD_NORMAL.inv_cdf(float(q)) for q in v.tolist()], -math.inf, math.inf
    )


def beta_cdf(x: npt.ArrayLike, a: float, b: float) -> Floats:
    """Return ``P(X <= x)`` for ``X ~ Beta(a, b)``; 0 below 0 and 1 above 1, NaN stays NaN.

    Raises:
        ValueError: If ``a`` or ``b`` is not a positive number.
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    return _apply(_array(x), lambda v: _accel.beta_cdf(v, a, b))


def beta_sf(x: npt.ArrayLike, a: float, b: float) -> Floats:
    """Return ``P(X > x)`` for ``X ~ Beta(a, b)``, without the loss of ``1 - cdf``.

    Where the cdf is below one half the survival function is ``1 - cdf``, which loses nothing.
    Elsewhere it is small, and it is the cdf of ``1 - X ~ Beta(b, a)`` at ``1 - x``.

    Raises:
        ValueError: If ``a`` or ``b`` is not a positive number.
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    values = _array(x)

    def upper(v: Floats) -> Floats:
        lower_part = np.asarray(_accel.beta_cdf(v, a, b), dtype=np.float64)
        mirrored = np.asarray(_accel.beta_cdf(1.0 - v, b, a), dtype=np.float64)
        return np.where(lower_part < _HALF, 1.0 - lower_part, mirrored)

    return _apply(values, upper)


def _quantile(p: npt.ArrayLike, solve: Kernel, low: float, high: float) -> Floats:
    """Return the quantile of each probability: the ends and NaN here, the rest by ``solve``."""
    q = _array(p)
    if np.any((q < 0.0) | (q > 1.0)):
        raise ValueError("probabilities must be in [0, 1]")
    out = np.full(q.shape, np.nan)
    out[q == 0.0] = low
    out[q == 1.0] = high
    inside = (q > 0.0) & (q < 1.0)
    if np.any(inside):
        out[inside] = np.asarray(solve(np.ascontiguousarray(q[inside])), dtype=np.float64)
    return out


def beta_ppf(p: npt.ArrayLike, a: float, b: float) -> Floats:
    """Return the quantile of ``Beta(a, b)`` at each probability in [0, 1]; NaN stays NaN.

    Raises:
        ValueError: If ``a`` or ``b`` is not a positive number, or a probability is outside
            [0, 1].
    """
    a, b = _positive(a, "a"), _positive(b, "b")
    return _quantile(p, lambda v: _accel.beta_ppf(v, a, b), 0.0, 1.0)


def t_cdf(x: npt.ArrayLike, df: float) -> Floats:
    """Return ``P(T <= x)`` for Student's t with ``df`` degrees of freedom; NaN stays NaN.

    Raises:
        ValueError: If ``df`` is not a positive number.
    """
    df = _positive(df, "df")
    return _apply(_array(x), lambda v: _accel.t_cdf(v, df))


def t_sf(x: npt.ArrayLike, df: float) -> Floats:
    """Return ``P(T > x)`` for Student's t, by symmetry ``t_cdf(-x)``: no loss in the far tail.

    Raises:
        ValueError: If ``df`` is not a positive number.
    """
    df = _positive(df, "df")
    return _apply(_array(x), lambda v: _accel.t_cdf(-v, df))


def t_ppf(p: npt.ArrayLike, df: float) -> Floats:
    """Return the quantile of Student's t at each probability in [0, 1]; NaN stays NaN.

    The quantiles at 0 and 1 are ``-inf`` and ``inf``.

    Raises:
        ValueError: If ``df`` is not a positive number, or a probability is outside [0, 1].
    """
    df = _positive(df, "df")
    return _quantile(p, lambda v: _accel.t_ppf(v, df), -math.inf, math.inf)


def chi2_cdf(x: npt.ArrayLike, df: float) -> Floats:
    """Return ``P(X <= x)`` for the chi-square distribution with ``df`` degrees of freedom.

    Raises:
        ValueError: If ``df`` is not a positive number.
    """
    df = _positive(df, "df")
    return _apply(_array(x), lambda v: _accel.chi2_cdf(v, df))


def chi2_sf(x: npt.ArrayLike, df: float) -> Floats:
    """Return ``P(X > x)`` for the chi-square distribution, from the upper incomplete gamma.

    Raises:
        ValueError: If ``df`` is not a positive number.
    """
    df = _positive(df, "df")
    return _apply(_array(x), lambda v: _accel.chi2_sf(v, df))


def _chi2_log_pdf(x: float, df: float) -> float:
    half = 0.5 * df
    return (half - 1.0) * math.log(x) - 0.5 * x - half * math.log(2.0) - math.lgamma(half)


def _chi2_start(p: float, df: float) -> float:
    """Return the start of the quantile at ``p``: Wilson-Hilferty, or the small-x series."""
    half = 0.5 * df
    scale = 2.0 / (9.0 * df)
    base = 1.0 - scale + NormalDist().inv_cdf(p) * math.sqrt(scale)
    if base > 0.0:
        return max(df * base**3, 1e-300)
    # cdf(x) is about (x / 2)^(df / 2) / Gamma(df / 2 + 1) for small x.
    return max(2.0 * math.exp((math.log(p) + math.lgamma(half + 1.0)) / half), 1e-300)


def _chi2_quantile(p: float, df: float) -> float:
    """Return the quantile at ``p`` in (0, 1): a bracketed Newton solve on the nearer tail.

    Below 0.5 it solves ``cdf(x) = p`` and above it ``sf(x) = 1 - p``, so the quantile of a
    probability near 1 keeps the digits of ``1 - p``. A Newton step that leaves the bracket is
    replaced by the middle of the bracket, or by a doubling while there is no upper end yet.
    """
    lower_tail = p <= _HALF
    target = p if lower_tail else 1.0 - p
    point = np.zeros(1)

    def residual(x: float) -> float:
        point[0] = x
        if lower_tail:
            return float(_accel.chi2_cdf(point, df)[0]) - target
        return target - float(_accel.chi2_sf(point, df)[0])

    x = _chi2_start(p, df)
    low, high = 0.0, math.inf
    for _ in range(_SOLVER_STEPS):
        value = residual(x)
        if value == 0.0:
            return x
        if value < 0.0:
            low = x
        else:
            high = x
        density = math.exp(_chi2_log_pdf(x, df))
        step = x - value / density if density > 0.0 else math.nan
        if not low < step < high:
            step = 0.5 * (low + high) if math.isfinite(high) else 2.0 * x
        collapsed = math.isfinite(high) and high - low <= _SOLVER_TOLERANCE * high
        if abs(step - x) <= _SOLVER_TOLERANCE * step or collapsed:
            return step
        x = step
    return x


def chi2_ppf(p: npt.ArrayLike, df: float) -> Floats:
    """Return the quantile of the chi-square distribution at each probability in [0, 1].

    The quantiles at 0 and 1 are 0 and ``inf``; NaN stays NaN. Each probability is solved on
    its own, so a long array is slower than for ``beta_ppf`` or ``t_ppf``.

    Raises:
        ValueError: If ``df`` is not a positive number, or a probability is outside [0, 1].
    """
    df = _positive(df, "df")
    return _quantile(p, lambda v: [_chi2_quantile(float(q), df) for q in v.tolist()], 0.0, math.inf)
