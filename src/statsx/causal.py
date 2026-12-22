"""Two causal checks: how strong a hidden confounder must be, and the effect on those who complied.

- ``e_value``: the strength a hidden confounder needs, with the treatment and with the outcome, to
  remove an effect from data that were not randomised (CS-1).
- ``complier_effect``: the effect of a treatment on the units that took it because they were
  assigned to it, when the assignment was random and not every unit complied (CS-2).

Both give a number with its assumption. Neither shows whether the assumption holds.

References:
    VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research:
    introducing the E-value. *Annals of Internal Medicine* 167(4):268-274.
    https://doi.org/10.7326/M16-2607. The E-value and the conversions to a risk ratio.

    Imbens, G. W., & Angrist, J. D. (1994). Identification and estimation of local average
    treatment effects. *Econometrica* 62(2):467-475. https://doi.org/10.2307/2951620. The effect
    on compliers.

    Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single equation in a
    complete system of stochastic equations. *Annals of Mathematical Statistics* 20(1):46-63.
    https://doi.org/10.1214/aoms/1177730090. The test the interval inverts.

    Stock, J. H., & Yogo, M. (2005). Testing for weak instruments in linear IV regression. In
    *Identification and Inference for Econometric Models*, 80-108. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511614491.006. The first-stage F of 10.

    Lee, D. S., McCrary, J., Moreira, M. J., & Porter, J. (2022). Valid t-ratio inference for IV.
    *American Economic Review* 112(10):3260-3290. https://doi.org/10.1257/aer.20211063. A t
    interval of the Wald ratio needs a first-stage F above 104.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx.errors import StatsxError
from statsx.special import norm_ppf

Floats = npt.NDArray[np.float64]
Scale = Literal["risk_ratio", "odds_ratio", "hazard_ratio", "standardised_mean_difference"]
IntervalKind = Literal["interval", "outside", "all"]

MIN_FIRST_STAGE_F = 10.0
MIN_PER_ARM = 10
SMD_TO_LOG_RR = 0.91


class CausalCheckError(StatsxError, ValueError):
    """The data cannot give this number: the assumption it needs is visibly false."""


@dataclass(frozen=True, slots=True)
class EValue:
    """How strong a hidden confounder must be to remove an effect.

    Args:
        risk_ratio: The estimate as a risk ratio, above or below 1.
        risk_ratio_limit: The limit of the interval nearer 1, as a risk ratio. Equal to 1 when the
            interval holds 1.
        e_value: The smallest risk ratio a hidden confounder must have with the treatment, and
            with the outcome, to bring the estimate to 1 (both at once, and above the measured
            covariates).
        e_value_limit: The same for the limit of the interval. 1 when the interval holds 1: a
            confounder of no strength is enough to bring the interval to 1.
        scale: The scale of the effect that was given.
        common_outcome: Whether the outcome is common, for the conversion of an odds ratio or a
            hazard ratio.
        assumption: What the number rests on.
    """

    risk_ratio: float
    risk_ratio_limit: float
    e_value: float
    e_value_limit: float
    scale: Scale
    common_outcome: bool
    assumption: str = field(
        default=(
            "A single hidden confounder acts through the risk ratios stated, the measured "
            "covariates are already adjusted for, and the conversion to a risk ratio is right. "
            "The number does not show whether such a confounder exists."
        ),
        repr=False,
    )


def _risk_ratio(value: float, scale: Scale, *, common: bool) -> float:
    if scale == "risk_ratio":
        return value
    if scale == "odds_ratio":
        return math.sqrt(value) if common else value
    if scale == "hazard_ratio":
        if not common:
            return value
        return (1.0 - 0.5 ** math.sqrt(value)) / (1.0 - 0.5 ** math.sqrt(1.0 / value))
    return math.exp(SMD_TO_LOG_RR * value)


def _e(rr: float) -> float:
    r = 1.0 / rr if rr < 1.0 else rr
    return r + math.sqrt(r * (r - 1.0))


def e_value(
    estimate: float,
    lower: float,
    upper: float,
    *,
    scale: Scale = "risk_ratio",
    common_outcome: bool = False,
) -> EValue:
    """Return how strong a hidden confounder must be to remove an effect (the E-value).

    A risk ratio ``RR`` (taken above 1: a ratio below 1 is inverted) has the E-value
    ``RR + sqrt(RR (RR - 1))`` (VanderWeele and Ding, 2017). A hidden confounder that is
    associated with the treatment and with the outcome each by a risk ratio of at least this
    value can bring the estimate to 1. A weaker one cannot. The same number for the limit of the
    interval nearer 1 says how strong it must be to bring the interval to 1.

    An odds ratio is taken as a risk ratio when the outcome is rare, and as its square root when
    it is common (more than 15% of the units). A hazard ratio is converted the same way, with the
    formula of the paper for a common outcome. A standardised mean difference ``d`` is taken as
    ``exp(0.91 d)``.

    The result says how strong, not whether such a confounder exists.

    Args:
        estimate: The effect on the scale ``scale``. For a ratio scale it must be above 0.
        lower: Lower end of its interval.
        upper: Upper end of its interval.
        scale: ``"risk_ratio"``, ``"odds_ratio"``, ``"hazard_ratio"`` or
            ``"standardised_mean_difference"``.
        common_outcome: True when the outcome is common, for an odds ratio or a hazard ratio.

    Raises:
        ValueError: If a number is not finite, the interval is reversed or does not hold the
            estimate, or a ratio is not above 0.
    """
    if scale not in ("risk_ratio", "odds_ratio", "hazard_ratio", "standardised_mean_difference"):
        raise ValueError(f"scale must be a ratio or 'standardised_mean_difference', got {scale!r}")
    values = (estimate, lower, upper)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("estimate, lower and upper must be finite numbers")
    if not lower <= estimate <= upper:
        raise ValueError(f"need lower <= estimate <= upper, got {lower}, {estimate}, {upper}")
    if scale != "standardised_mean_difference" and lower <= 0.0:
        raise ValueError(f"a {scale} must be above 0, got a lower limit of {lower}")
    rr, rr_lower, rr_upper = (_risk_ratio(v, scale, common=common_outcome) for v in values)
    nearer = rr_lower if rr > 1.0 else rr_upper
    limit = 1.0 if rr_lower <= 1.0 <= rr_upper else nearer
    return EValue(
        risk_ratio=rr,
        risk_ratio_limit=limit,
        e_value=_e(rr),
        e_value_limit=1.0 if limit == 1.0 else _e(limit),
        scale=scale,
        common_outcome=common_outcome,
    )


@dataclass(frozen=True, slots=True)
class ComplierEffect:
    """The effect of a treatment on the units that took it because they were assigned to it.

    Args:
        estimate: The effect on compliers, or None when the first stage is too weak to give a
            point estimate (``reason`` says so).
        lower: Lower end of the set of effects that the data do not reject at ``level``. For
            ``kind="outside"`` the set is everything at or below ``lower`` and at or above
            ``upper``. For ``kind="all"`` it is every value.
        upper: Upper end.
        kind: ``"interval"`` (a bounded interval), ``"outside"`` (two rays) or ``"all"``.
        level: Coverage of the set.
        itt: The effect of the assignment on the outcome.
        first_stage: The effect of the assignment on uptake: the share of compliers when uptake is
            0 or 1.
        first_stage_f: The first stage squared over its variance.
        compliers: Share of compliers, when uptake is 0 or 1. Else None.
        always_takers: Share that took the treatment in the control arm, when uptake is 0 or 1.
        never_takers: Share that did not take it in the treated arm, when uptake is 0 or 1.
        reason: Why ``estimate`` is None. Empty when it is given.
        n_assigned: Units assigned to the treatment.
        n_control: Units assigned to control.
        assumption: What the number rests on.
    """

    estimate: float | None
    lower: float
    upper: float
    kind: IntervalKind
    level: float
    itt: float
    first_stage: float
    first_stage_f: float
    compliers: float | None
    always_takers: float | None
    never_takers: float | None
    reason: str
    n_assigned: int
    n_control: int
    assumption: str = field(
        default=(
            "Units were assigned at random, assignment affects the outcome only through uptake, "
            "and no unit takes the treatment only when it is not assigned to it (no defiers). "
            "The effect is for the compliers and not for every unit."
        ),
        repr=False,
    )


def _binary(values: Floats) -> bool:
    return bool(np.all((values == 0.0) | (values == 1.0)))


def _vector(values: npt.ArrayLike, name: str) -> Floats:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must hold finite values: drop or fill the missing ones first")
    return a


def complier_effect(
    y: npt.ArrayLike,
    assigned: npt.ArrayLike,
    took: npt.ArrayLike,
    *,
    level: float = 0.95,
    min_first_stage_f: float = MIN_FIRST_STAGE_F,
) -> ComplierEffect:
    """Return the effect of a treatment on the units that took it because they were assigned.

    The estimate is the effect of the assignment on the outcome over its effect on uptake (the
    Wald ratio, Imbens and Angrist, 1994). The set of effects is the one that an Anderson and Rubin
    (1949) test does not reject at ``level``, found by solving a quadratic in the effect (Fieller).
    It holds its level however weak the first stage is. When the first stage is weak the set is
    not an interval: it can be two rays, or every value, and the function says so in ``kind``.

    A Wald ratio is a ratio of two noisy numbers. When the assignment barely moves uptake, the ratio
    is huge and unstable, and its usual t interval is wrong. The function gives the point estimate
    only when the first-stage F (the square of the first stage over its variance) is at least
    ``min_first_stage_f``, 10 by default (Stock and Yogo, 2005). A t interval of the ratio would
    need an F above 104 (Lee et al., 2022), which is why the set above is the interval to read.

    Args:
        y: The outcome of each unit.
        assigned: 1 for a unit assigned to the treatment and 0 for control. The assignment must
            have been random.
        took: Uptake of each unit: 1 if it took the treatment, 0 if not (or a number, for a
            dose).
        level: Coverage of the set, in (0, 1).
        min_first_stage_f: The point estimate is given when the first-stage F is at least this.

    Raises:
        CausalCheckError: If the assignment lowers uptake (a negative first stage), which means
            defiers or a mislabelled arm.
        ValueError: If an array has the wrong shape or a missing value, ``assigned`` is not 0 and
            1 with at least 10 units in each arm, or ``level`` is out of range.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    outcome, z, d = _vector(y, "y"), _vector(assigned, "assigned"), _vector(took, "took")
    if not outcome.size == z.size == d.size:
        raise ValueError(
            f"y, assigned and took need one value per unit, got {outcome.size}, {z.size}, {d.size}"
        )
    if not _binary(z):
        raise ValueError("assigned must be 0 (control) and 1 (assigned)")
    on = z == 1.0
    n1, n0 = int(on.sum()), int((~on).sum())
    if min(n1, n0) < MIN_PER_ARM:
        raise ValueError(
            f"each arm needs at least {MIN_PER_ARM} units, got {n1} assigned and {n0} control"
        )
    itt = float(outcome[on].mean() - outcome[~on].mean())
    first = float(d[on].mean() - d[~on].mean())
    var_y = float(outcome[on].var(ddof=1) / n1 + outcome[~on].var(ddof=1) / n0)
    var_d = float(d[on].var(ddof=1) / n1 + d[~on].var(ddof=1) / n0)
    cov = float(
        np.cov(outcome[on], d[on], ddof=1)[0, 1] / n1
        + np.cov(outcome[~on], d[~on], ddof=1)[0, 1] / n0
    )
    f_stat = first**2 / var_d if var_d > 0.0 else math.inf
    if first < 0.0 and f_stat >= min_first_stage_f:
        raise CausalCheckError(
            f"assignment lowers uptake (first stage {first:.3g}): there are defiers, or the arms are "
            "swapped, and the effect on compliers is not identified"
        )
    q = float(norm_ppf((1.0 + level) / 2.0)) ** 2
    a, b, c = first**2 - q * var_d, -2.0 * (itt * first - q * cov), itt**2 - q * var_y
    estimate: float | None = itt / first if first != 0.0 else None
    reason = ""
    if f_stat < min_first_stage_f or first <= 0.0:
        estimate = None
        reason = (
            f"the first stage F is {f_stat:.1f}, below {min_first_stage_f:g}: the assignment barely "
            "moves uptake, so the effect per complier is not pinned down; read the set"
        )
    disc = b * b - 4.0 * a * c
    if a > 0.0 and disc >= 0.0:
        root = math.sqrt(disc)
        lo, hi, kind = (-b - root) / (2.0 * a), (-b + root) / (2.0 * a), "interval"
    elif a < 0.0 and disc >= 0.0:
        root = math.sqrt(disc)
        lo, hi, kind = (-b + root) / (2.0 * a), (-b - root) / (2.0 * a), "outside"
    else:
        lo, hi, kind = -math.inf, math.inf, "all"
    binary = _binary(d)
    return ComplierEffect(
        estimate=estimate,
        lower=lo,
        upper=hi,
        kind=kind,  # type: ignore[arg-type]
        level=level,
        itt=itt,
        first_stage=first,
        first_stage_f=f_stat,
        compliers=first if binary else None,
        always_takers=float(d[~on].mean()) if binary else None,
        never_takers=float(1.0 - d[on].mean()) if binary else None,
        reason=reason,
        n_assigned=n1,
        n_control=n0,
    )
