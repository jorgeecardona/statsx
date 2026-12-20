"""Corrections for many tests: Holm, Benjamini-Hochberg, Storey q-values.

``adjust`` takes the p-values of m tests and returns adjusted values in the input order and which
tests are rejected at level ``alpha``.

- ``"holm"`` controls the family-wise error rate (the chance of any false rejection) under any
  dependence.
- ``"bh"`` (Benjamini-Hochberg) controls the false discovery rate (the expected share of false
  rejections among the rejections) when the tests are independent or positively dependent.
- ``"storey"`` gives q-values: Benjamini-Hochberg scaled by an estimate of the share of true
  nulls, pi0. It rejects more than ``"bh"`` when many tests have a real effect. pi0 is estimated
  at one threshold ``lambda_`` (default 0.5), as p-values above it are mostly nulls; it is capped
  at 1.

``adjusted`` and ``rejected`` come from two computations. ``adjusted`` is the formula above in
floating point. ``rejected`` is the step procedure on the raw p-values, compared exactly: Holm
steps down while ``p_(i) (m - i + 1) <= alpha``, and ``"bh"`` and ``"storey"`` reject the first
``k`` p-values for the largest ``k`` with ``pi0 p_(k) <= k alpha / m`` (``pi0`` is 1 for
``"bh"``). A p-value that sits on the boundary is rejected, as in exact rational arithmetic.

References:
    Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian
    Journal of Statistics* 6(2):65-70.

    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and
    powerful approach to multiple testing. *Journal of the Royal Statistical Society B*
    57(1):289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x.

    Storey, J. D. (2002). A direct approach to false discovery rates. *Journal of the Royal
    Statistical Society B* 64(3):479-498. https://doi.org/10.1111/1467-9868.00346.

    Storey, J. D., & Tibshirani, R. (2003). Statistical significance for genomewide studies.
    *Proceedings of the National Academy of Sciences* 100(16):9440-9445.
    https://doi.org/10.1073/pnas.1530509100.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np
import numpy.typing as npt

Method = Literal["holm", "bh", "storey"]


@dataclass(frozen=True, slots=True)
class Adjustment:
    """The result of a multiple-testing correction, in the order of the input p-values.

    Args:
        method: The correction that was used.
        alpha: The level: the error rate that the method controls.
        adjusted: Adjusted p-values (Holm, Benjamini-Hochberg) or q-values (Storey).
        rejected: True where the step procedure rejects the test, decided on the raw p-values
            by an exact comparison (see the module docstring). A p-value on the boundary is
            rejected: ``[0.05, 0.05, 0.05]`` at ``alpha=0.05`` rejects all three with ``"bh"``.
            It can differ from ``adjusted <= alpha`` by one rounding step at a boundary, where
            the floating-point ``adjusted`` lands a hair above ``alpha``.
        pi0: The estimated share of true nulls (Storey only; None for the other methods).
    """

    method: Method
    alpha: float
    adjusted: npt.NDArray[np.float64]
    rejected: npt.NDArray[np.bool_]
    pi0: float | None
    assumption: str = field(
        default=(
            "The p-values are valid for their hypotheses, and for bh and storey the tests are "
            "independent or positively dependent; the method controls the error rate it names."
        ),
        repr=False,
    )

    @property
    def n_rejected(self) -> int:
        """Return the number of rejected tests."""
        return int(self.rejected.sum())


_ROUNDING = 4.0 * float(np.finfo(np.float64).eps)
_TINY = 1e-300


def _within(
    p: npt.NDArray[np.float64],
    scale: float,
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    alpha: float,
) -> npt.NDArray[np.bool_]:
    """Return ``p * scale * a <= b * alpha`` exactly, on the float values of the inputs.

    The floating-point products are enough unless they land within a few roundings of each
    other; only those cases are decided with ``Fraction``, so a large family stays fast.
    """
    left = p * scale * a
    right = b * alpha
    slack = _ROUNDING * np.maximum(left, right) + _TINY
    ok = np.asarray(left < right - slack, dtype=np.bool_)
    for i in np.flatnonzero(~ok & ~(left > right + slack)):
        ok[i] = Fraction(p[i]) * Fraction(scale) * Fraction(a[i]) <= Fraction(b[i]) * Fraction(
            alpha
        )
    return ok


def adjust(
    pvalues: npt.ArrayLike,
    *,
    method: Method = "bh",
    alpha: float = 0.05,
    lambda_: float = 0.5,
) -> Adjustment:
    """Return adjusted p-values and the rejections of ``len(pvalues)`` tests.

    Args:
        pvalues: One p-value per test, each in [0, 1].
        method: ``"holm"``, ``"bh"`` (default) or ``"storey"``.
        alpha: The error rate to control, in (0, 1).
        lambda_: The threshold of the pi0 estimate, in [0, 1); used by ``"storey"`` only.

    Raises:
        ValueError: If ``pvalues`` is empty or not 1-D, holds a NaN or a value outside [0, 1],
            ``alpha`` is not in (0, 1), the method is unknown, or ``lambda_`` is outside [0, 1).
    """
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("pvalues must be a non-empty 1-D array of numbers in [0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if method not in ("holm", "bh", "storey"):
        raise ValueError(f"method must be 'holm', 'bh' or 'storey', got {method!r}")
    if not 0.0 <= lambda_ < 1.0:
        raise ValueError(f"lambda_ must be in [0, 1), got {lambda_}")
    m = p.size
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    pi0: float | None = None
    if method == "holm":
        # p_(i) * (m - i + 1), made non-decreasing from the smallest p-value up.
        step = np.maximum.accumulate(sorted_p * (m - ranks + 1.0))
    else:
        scale = 1.0
        if method == "storey":
            pi0 = min(1.0, float(np.mean(p > lambda_)) / (1.0 - lambda_))
            scale = pi0
        # scale * p_(i) * m / i, made non-decreasing from the largest p-value down.
        step = np.minimum.accumulate((scale * sorted_p * m / ranks)[::-1])[::-1]
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = np.minimum(step, 1.0)
    if method == "holm":
        ok = _within(sorted_p, 1.0, m - ranks + 1.0, np.ones(m), alpha)
        count = m if bool(ok.all()) else int(np.argmin(ok))
    else:
        ok = _within(sorted_p, 1.0 if pi0 is None else pi0, np.full(m, float(m)), ranks, alpha)
        count = int(np.flatnonzero(ok)[-1]) + 1 if bool(ok.any()) else 0
    rejected = np.zeros(m, dtype=np.bool_)
    rejected[order[:count]] = True
    return Adjustment(method, alpha, adjusted, rejected, pi0)
