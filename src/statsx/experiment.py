"""Three checks of an experiment: variance reduction, ratio metrics and the split of units.

- ``adjusted_effect``: the effect of a treatment, adjusted for measures of each unit taken before
  the experiment (regression adjustment, EX-1).
- ``ratio_effect``: the difference of a ratio metric between two arms, with an interval that
  counts the unit and not the row (EX-2).
- ``split_check``: whether the units fell in the arms in the shares the caller set, at one look
  or at every look of a running experiment (EX-3).

Each function refuses input that makes its number wrong, and each result has an ``assumption``.

References:
    Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of
    Applied Statistics* 7(1):295-318. https://doi.org/10.1214/12-AOAS583. One slope per arm, the
    covariates centred at the pooled mean.

    Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the sensitivity of online
    controlled experiments by utilizing pre-experiment data. *WSDM '13*, 123-132.
    https://doi.org/10.1145/2433396.2433413. CUPED, the one-covariate case.

    Deng, A., Knoblich, U., & Lu, J. (2018). Applying the delta method in metric analytics: a
    practical guide with novel ideas. *KDD '18*. https://arxiv.org/abs/1803.06336.

    Fabijan, A., Gupchup, J., Gupta, S., et al. (2019). Diagnosing sample ratio mismatch in
    online controlled experiments. *KDD '19*. https://doi.org/10.1145/3292500.3330722.

    Lindon, M., & Malek, A. (2020). Anytime-valid inference for multinomial count data.
    https://arxiv.org/abs/2011.03567. The mixture likelihood ratio of ``split_check``.

    Nie, K., Zhang, Z., Xu, B., & Yuan, T. (2022). Ensure A/B test quality at scale with
    automated randomization validation and sample ratio mismatch detection.
    https://arxiv.org/abs/2208.07766. A sequential split check on a platform that runs
    hundreds of tests a day.

    Hesterberg, T., & Knight, B. (2024). Power analysis for experiments with clustered data,
    ratio metrics, and regression for covariate adjustment. https://arxiv.org/abs/2406.06834.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx.errors import StatsxError
from statsx.special import chi2_sf, norm_ppf, t_ppf, t_sf

Floats = npt.NDArray[np.float64]

MIN_UNITS_ADJUSTED = 10
MIN_UNITS_RATIO = 30
MIN_DENOMINATOR_Z = 3.0
MIN_EXPECTED_COUNT = 5.0
MIN_ARMS = 2
WARN_BALANCE = 0.05


class ExperimentCheckError(StatsxError, ValueError):
    """The experiment fails a check that makes the number wrong; fix the data, not the call."""


def _levels(level: float, name: str = "level") -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {level}")


def _arms(arm: npt.ArrayLike, n: int) -> npt.NDArray[np.bool_]:
    a = np.asarray(arm)
    if a.ndim != 1 or a.size != n:
        raise ValueError(f"arm must be a 1-D array with one value per row ({n}), got {a.shape}")
    if a.dtype == np.bool_:
        flags = a
    else:
        values = np.unique(a)
        if not set(values.tolist()) <= {0, 1}:
            raise ValueError("arm must be 0 (control) and 1 (treatment), or booleans")
        flags = a.astype(np.bool_)
    if flags.all() or not flags.any():
        raise ValueError("arm must hold both control (0) and treatment (1) units")
    return flags


def _finite(values: npt.ArrayLike, name: str, ndim: int) -> Floats:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D array, got {a.ndim}-D")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must hold finite values: drop or fill the missing ones first")
    return a


def _welch(a: Floats, b: Floats) -> tuple[float, float, float]:
    """Return the difference of means ``a - b``, its standard error and Welch's degrees of freedom."""
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se2 = va + vb
    if se2 == 0.0:
        return float(a.mean() - b.mean()), 0.0, float(a.size + b.size - 2)
    df = se2**2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    return float(a.mean() - b.mean()), math.sqrt(se2), df


def _interval(estimate: float, se: float, df: float, level: float) -> tuple[float, float]:
    q = float(t_ppf((1.0 + level) / 2.0, df))
    return estimate - q * se, estimate + q * se


@dataclass(frozen=True, slots=True)
class AdjustedEffect:
    """The effect of a treatment adjusted for measures taken before it, and what that gained.

    Args:
        effect: Treatment minus control, adjusted.
        lower: Lower end of the interval of ``effect``.
        upper: Upper end.
        level: Coverage of the interval.
        se: Standard error of ``effect``.
        df: Degrees of freedom of the interval (Satterthwaite over the two arms).
        raw_effect: Treatment minus control with no adjustment.
        raw_lower: Lower end of the interval of ``raw_effect``.
        raw_upper: Upper end.
        raw_se: Standard error of ``raw_effect``.
        variance_removed: ``1 - se**2 / raw_se**2``. Zero means the covariates did not help;
            0.5 means the same interval from half the units. Negative means the adjustment cost
            more than it gained.
        correlations: Correlation of each covariate with the outcome, over all units.
        balance_p: Smallest p-value of a test that a covariate has the same mean in both arms,
            times the number of covariates (capped at 1). One correct random assignment in 20
            has a value below 0.05.
        balance_warning: Empty, or a sentence when ``balance_p`` is below 0.05 that says to run
            ``split_check`` and to check when each covariate was measured.
        n_treatment: Treated units.
        n_control: Control units.
        assumption: What the number rests on.
    """

    effect: float
    lower: float
    upper: float
    level: float
    se: float
    df: float
    raw_effect: float
    raw_lower: float
    raw_upper: float
    raw_se: float
    variance_removed: float
    correlations: tuple[float, ...]
    balance_p: float
    balance_warning: str
    n_treatment: int
    n_control: int
    assumption: str = field(
        default=(
            "Units were assigned to the arms at random, every covariate was measured before the "
            "assignment and cannot be changed by the treatment, and the outcome is linear in the "
            "covariates within each arm. It is refused when a covariate has a different mean in the "
            "arms at p below balance_level (0.001 by default)."
        ),
        repr=False,
    )


def _balance(x: Floats, treated: npt.NDArray[np.bool_]) -> float:
    """Return the smallest Welch p-value over the columns of ``x``, times the columns."""
    smallest = 1.0
    for j in range(x.shape[1]):
        a, b = x[treated, j], x[~treated, j]
        diff, se, df = _welch(a, b)
        if se == 0.0:
            p = 1.0 if diff == 0.0 else 0.0
        else:
            p = min(1.0, 2.0 * float(t_sf(abs(diff / se), df)))
        smallest = min(smallest, p)
    return min(1.0, smallest * x.shape[1])


def _arm_fit(y: Floats, x: Floats, centre: Floats) -> tuple[float, float, int]:
    """Return the arm mean at ``centre``, its variance, and the residual degrees of freedom."""
    design = np.column_stack([np.ones(y.size), x - centre])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    df = y.size - design.shape[1]
    s2 = float(resid @ resid) / df
    cov = np.linalg.inv(design.T @ design)
    return float(coef[0]), s2 * float(cov[0, 0]), df


def adjusted_effect(  # noqa: PLR0913 (settings are keyword-only)
    y: npt.ArrayLike,
    arm: npt.ArrayLike,
    covariates: npt.ArrayLike,
    *,
    level: float = 0.95,
    balance_level: float = 0.001,
    require: bool = True,
) -> AdjustedEffect:
    """Return the effect of a treatment, adjusted for measures of each unit taken before it.

    The effect is the treatment mean minus the control mean of ``y``, each taken at the pooled
    mean of the covariates. One slope is fitted in each arm, so the estimate stays valid when the
    covariates act differently in the two arms (Lin, 2013). With one covariate this is CUPED
    (Deng et al., 2013). The interval uses the residual variance of each arm and a t quantile
    with Satterthwaite degrees of freedom. The unadjusted effect and interval are returned next
    to it, and ``variance_removed`` says what the covariates gained.

    The covariates must be measured before the assignment. A covariate the treatment can change
    gives a wrong effect. The function cannot see that, but it can see a covariate whose mean
    differs between the arms, which a random assignment makes unlikely. With ``require=True`` it
    raises ``ExperimentCheckError`` when that difference has a p-value below ``balance_level``
    (times the number of covariates), 0.001 by default: a level of 0.05 would refuse 1 correct
    random assignment in 20. Below 0.05 the result carries a ``balance_warning``. With ``require=False`` it returns the result and the p-value.

    Args:
        y: The outcome of each unit, a 1-D array.
        arm: 1 for a treated unit and 0 for a control unit, or booleans.
        covariates: One measure of each unit taken before the experiment (a 1-D array), or
            several (2-D, one column each).
        level: Coverage of the intervals, in (0, 1).
        balance_level: Level of the check that the covariates have the same mean in both arms.
        require: When True, raise if that check fails.

    Raises:
        ExperimentCheckError: If the balance check fails and ``require`` is True.
        ValueError: If an array has the wrong shape or a missing value, an arm has fewer than
            ``max(10, 2 * columns + 2)`` units, or a covariate does not vary within an arm.
    """
    _levels(level)
    _levels(balance_level, "balance_level")
    outcome = _finite(y, "y", 1)
    treated = _arms(arm, outcome.size)
    x = _finite(covariates, "covariates", 1 if np.ndim(covariates) == 1 else 2)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != outcome.size:
        raise ValueError(f"covariates has {x.shape[0]} rows and y has {outcome.size}")
    k = x.shape[1]
    need = max(MIN_UNITS_ADJUSTED, 2 * k + 2)
    n1, n0 = int(treated.sum()), int((~treated).sum())
    if min(n1, n0) < need:
        raise ValueError(f"each arm needs at least {need} units, got {n1} treated and {n0} control")
    for flag, name in ((treated, "treatment"), (~treated, "control")):
        if np.any(x[flag].std(axis=0) == 0.0):
            raise ValueError(f"a covariate does not vary within the {name} arm")
    balance = _balance(x, treated)
    if require and balance < balance_level:
        raise ExperimentCheckError(
            f"a covariate has a different mean in the two arms (p = {balance:.2g}): it may be "
            "measured after the assignment, or the assignment is not random, and the adjusted "
            "effect is not to be trusted"
        )
    centre = x.mean(axis=0)
    m1, v1, d1 = _arm_fit(outcome[treated], x[treated], centre)
    m0, v0, d0 = _arm_fit(outcome[~treated], x[~treated], centre)
    effect, se2 = m1 - m0, v1 + v0
    df = se2**2 / (v1**2 / d1 + v0**2 / d0) if se2 > 0.0 else float(d1 + d0)
    se = math.sqrt(se2)
    lo, hi = _interval(effect, se, df, level)
    raw, raw_se, raw_df = _welch(outcome[treated], outcome[~treated])
    raw_lo, raw_hi = _interval(raw, raw_se, raw_df, level)
    removed = 1.0 - se2 / raw_se**2 if raw_se > 0.0 else 0.0
    correlations = tuple(
        float(np.corrcoef(x[:, j], outcome)[0, 1]) if outcome.std() > 0.0 else 0.0 for j in range(k)
    )
    return AdjustedEffect(
        effect=effect,
        lower=lo,
        upper=hi,
        level=level,
        se=se,
        df=df,
        raw_effect=raw,
        raw_lower=raw_lo,
        raw_upper=raw_hi,
        raw_se=raw_se,
        variance_removed=removed,
        correlations=correlations,
        balance_p=balance,
        balance_warning=(
            f"a covariate has a different mean in the two arms (p = {balance:.2g}): run split_check "
            "on the counts of the arms, and check that every covariate was measured before the "
            "assignment"
            if balance < WARN_BALANCE
            else ""
        ),
        n_treatment=n1,
        n_control=n0,
    )


@dataclass(frozen=True, slots=True)
class RatioEffect:
    """The difference of a ratio metric between two arms, counted by unit.

    Args:
        effect: Treatment ratio minus control ratio.
        lower: Lower end of the interval.
        upper: Upper end.
        level: Coverage of the interval.
        se: Standard error of ``effect``.
        ratio_treatment: Sum of numerators over sum of denominators in the treatment arm.
        ratio_control: The same in the control arm.
        design_effect: Standard error that counts the unit, over the standard error that counts
            each row as a unit. Above 1 means an interval over rows is too narrow by that
            factor. None when each row is a unit.
        n_treatment: Treated units.
        n_control: Control units.
        assumption: What the number rests on.
    """

    effect: float
    lower: float
    upper: float
    level: float
    se: float
    ratio_treatment: float
    ratio_control: float
    design_effect: float | None
    n_treatment: int
    n_control: int
    assumption: str = field(
        default=(
            "Units are independent of each other and each unit is in one arm, the number of units "
            "is large enough for the delta method (a normal ratio), and the mean denominator is "
            "far from 0."
        ),
        repr=False,
    )


def _codes(labels: npt.NDArray[np.generic]) -> npt.NDArray[np.int64]:
    """Return integer codes of the unit labels: the labels themselves when they are integers."""
    if np.issubdtype(labels.dtype, np.integer):
        return np.ascontiguousarray(labels, dtype=np.int64)
    return np.ascontiguousarray(np.unique(labels, return_inverse=True)[1], dtype=np.int64)


def _by_unit(
    y: Floats, x: Floats, treated: npt.NDArray[np.bool_], unit: npt.ArrayLike
) -> tuple[Floats, Floats, npt.NDArray[np.bool_], Floats]:
    labels = np.asarray(unit)
    if labels.ndim != 1 or labels.size != y.size:
        raise ValueError(f"unit must be a 1-D array with one value per row ({y.size})")
    totals_y, totals_x, in_treatment, rows, moments = _accel.unit_totals(
        _codes(labels), np.ascontiguousarray(y), np.ascontiguousarray(x), treated.astype(np.float64)
    )
    if np.any((in_treatment > 0) & (in_treatment < rows)):
        raise ExperimentCheckError(
            "a unit has rows in both arms: assign by unit, or the interval does not count units"
        )
    return totals_y, totals_x, in_treatment > 0, moments


def _row_variance(moments: Floats) -> float:
    """Return the delta-method variance of a ratio from the raw moments of its rows."""
    n, sx, sy, sxx, sxy, syy = (float(v) for v in moments)
    ratio = sy / sx
    squares = syy - 2.0 * ratio * sxy + ratio * ratio * sxx
    return squares / (n - 1.0) / (n * (sx / n) ** 2)


def _ratio_variance(y: Floats, x: Floats) -> tuple[float, float, float]:
    """Return the ratio of sums, its delta-method variance, and mean(x) over its standard error."""
    n = y.size
    mean_x = float(x.mean())
    if mean_x == 0.0:
        return math.nan, math.nan, 0.0
    ratio = float(y.sum() / x.sum())
    u = y - ratio * x
    var = float(u @ u) / (n - 1) / (n * mean_x**2)
    mean_z = mean_x / (float(x.std(ddof=1)) / math.sqrt(n)) if x.std() > 0.0 else math.inf
    return ratio, var, mean_z


def ratio_effect(  # noqa: PLR0913 (settings are keyword-only)
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    arm: npt.ArrayLike,
    *,
    unit: npt.ArrayLike | None = None,
    level: float = 0.95,
    require: bool = True,
) -> RatioEffect:
    """Return the difference of a ratio metric between two arms, with an interval by unit.

    The metric of an arm is the sum of ``numerator`` over the sum of ``denominator``, for example
    revenue over sessions. With ``unit``, the rows of one unit are summed first, because the
    rows of a unit are not independent: an interval over rows is too narrow. The variance of each
    ratio is the delta method on the unit totals (Deng et al., 2018):
    ``var(y - R x) / (n * mean(x)**2)``. The interval of the difference is normal.

    The function refuses a unit with rows in both arms, a negative denominator, a mean
    denominator less than 3 standard errors from 0 (a ratio of two noisy sums, where the delta
    method breaks), and, with ``require=True``, fewer than 30 units in an arm.

    Args:
        numerator: The numerator of each row, a 1-D array.
        denominator: The denominator of each row, at least 0.
        arm: 1 for a treated row and 0 for a control row, or booleans.
        unit: The unit of each row (any labels). None means each row is a unit.
        level: Coverage of the interval, in (0, 1).
        require: When True, refuse fewer than 30 units in an arm.

    Raises:
        ExperimentCheckError: If a unit is in both arms, or the mean denominator is not far
            enough from 0.
        ValueError: If an array has the wrong shape, a missing value or a negative denominator,
            or an arm has fewer units than needed.
    """
    _levels(level)
    y = _finite(numerator, "numerator", 1)
    x = _finite(denominator, "denominator", 1)
    if x.size != y.size:
        raise ValueError(f"numerator has {y.size} rows and denominator has {x.size}")
    if np.any(x < 0.0):
        raise ValueError("denominator must be at least 0")
    treated = _arms(arm, y.size)
    moments: Floats | None = None
    if unit is None:
        uy, ux, ut = y, x, treated
    else:
        uy, ux, ut, moments = _by_unit(y, x, treated, unit)
    floor = MIN_UNITS_RATIO if require else 2
    n1, n0 = int(ut.sum()), int((~ut).sum())
    if min(n1, n0) < floor:
        raise ValueError(
            f"each arm needs at least {floor} units for the delta method, got {n1} treated and "
            f"{n0} control"
        )
    parts: list[tuple[float, float]] = []
    for flag, name in ((ut, "treatment"), (~ut, "control")):
        ratio, var, z = _ratio_variance(uy[flag], ux[flag])
        if not z >= MIN_DENOMINATOR_Z:
            raise ExperimentCheckError(
                f"the mean denominator of the {name} arm is {z:.1f} standard errors from 0: the "
                "ratio is of two noisy sums and its interval from the delta method is wrong"
            )
        parts.append((ratio, var))
    (r1, v1), (r0, v0) = parts
    se = math.sqrt(v1 + v0)
    z = float(norm_ppf((1.0 + level) / 2.0))
    design: float | None = None
    if moments is not None:
        row_se = math.sqrt(_row_variance(moments[:6]) + _row_variance(moments[6:]))
        design = se / row_se if row_se > 0.0 else 1.0
    return RatioEffect(
        effect=r1 - r0,
        lower=r1 - r0 - z * se,
        upper=r1 - r0 + z * se,
        level=level,
        se=se,
        ratio_treatment=r1,
        ratio_control=r0,
        design_effect=design,
        n_treatment=n1,
        n_control=n0,
    )


@dataclass(frozen=True, slots=True)
class SplitCheck:
    """Whether the units fell in the arms in the shares that were set.

    Args:
        counts: Units in each arm at the last look.
        expected_shares: The shares the caller set.
        level: A split is flagged when a p-value is below this.
        chi2: Pearson's chi-square statistic at the last look.
        df: Its degrees of freedom, arms minus 1.
        p_value: P-value of the chi-square at the last look, for one look at a fixed size. None
            when an expected count is below 5, where the chi-square is not valid.
        always_valid_p: P-value that stays valid however often it is read: the smallest of
            ``1 / ratio`` over every look so far, with ``ratio`` the mixture likelihood ratio.
        log_ratio: Log of the mixture likelihood ratio at the last look.
        p_path: ``always_valid_p`` at each look.
        flagged: True when ``always_valid_p`` is below ``level``.
        assumption: What the number rests on.
    """

    counts: tuple[int, ...]
    expected_shares: tuple[float, ...]
    level: float
    chi2: float
    df: int
    p_value: float | None
    always_valid_p: float
    log_ratio: float
    p_path: Floats
    flagged: bool
    assumption: str = field(
        default=(
            "Each unit falls in one arm with the stated shares, independently of the others, when "
            "the split is right. A unit counted twice or lost after the assignment looks like a "
            "broken split."
        ),
        repr=False,
    )


def split_check(
    counts: npt.ArrayLike,
    expected_shares: npt.ArrayLike,
    *,
    level: float,
    prior_strength: float = 1000.0,
) -> SplitCheck:
    """Return whether the units fell in the arms in the shares that were set (a split check).

    ``counts`` is the number of units in each arm. Two p-values are returned. ``p_value`` is
    Pearson's chi-square test at the last look, valid for one look at a size fixed in advance.
    ``always_valid_p`` is valid at every look: it is ``1 / ratio`` with ``ratio`` the likelihood
    ratio of a Dirichlet mixture centred on the stated shares against those shares. That ratio
    is a martingale when the split is right, so by Ville's inequality the chance it ever reaches
    ``1 / level`` is at most ``level`` (Lindon and Malek, 2020). Pass cumulative counts at each
    look as a 2-D array (one row per look) to follow a running experiment: the p-value is the
    smallest over the looks.

    The function refuses shares that do not sum to 1, a share of 0 or less, and counts that are
    negative or not whole numbers. The chi-square p-value is None when an expected count is
    below 5.

    Args:
        counts: Units in each arm, 1-D, or cumulative counts with one row per look.
        expected_shares: The share set for each arm, summing to 1.
        level: The split is flagged when ``always_valid_p`` is below this, in (0, 1). The
            caller states it: a small value such as 0.001 is usual, because a flag stops an
            experiment.
        prior_strength: Weight of the mixture, in units. A share off by about
            ``1 / sqrt(prior_strength)`` times its own spread is found first. It does not
            change the validity. The default finds a mismatch of 1% to 2% of the units in a
            few tens of thousands of units.

    Raises:
        ValueError: If shares or counts are out of range or of different lengths.
    """
    _levels(level)
    if not prior_strength > 0.0:
        raise ValueError(f"prior_strength must be above 0, got {prior_strength}")
    shares = _finite(expected_shares, "expected_shares", 1)
    if (
        shares.size < MIN_ARMS
        or np.any(shares <= 0.0)
        or not math.isclose(float(shares.sum()), 1.0)
    ):
        raise ValueError("expected_shares must be two or more shares above 0 that sum to 1")
    c = _finite(counts, "counts", 1 if np.ndim(counts) == 1 else 2)
    path = c[None, :] if c.ndim == 1 else c
    if path.shape[1] != shares.size:
        raise ValueError(f"counts has {path.shape[1]} arms and expected_shares {shares.size}")
    if np.any(path < 0.0) or np.any(path != np.round(path)):
        raise ValueError("counts must be whole numbers of at least 0")
    if np.any(path.sum(axis=1) == 0.0):
        raise ValueError("every look needs at least one unit")
    logs = _accel.split_log_ratio(np.ascontiguousarray(path), shares, prior_strength)
    p_path = np.minimum.accumulate(np.minimum(1.0, np.exp(-np.minimum(logs, 700.0))))
    last = path[-1]
    expected = last.sum() * shares
    chi2 = float(((last - expected) ** 2 / expected).sum())
    df = shares.size - 1
    p_value = float(chi2_sf(chi2, df)) if np.all(expected >= MIN_EXPECTED_COUNT) else None
    return SplitCheck(
        counts=tuple(int(v) for v in last),
        expected_shares=tuple(float(s) for s in shares),
        level=level,
        chi2=chi2,
        df=df,
        p_value=p_value,
        always_valid_p=float(p_path[-1]),
        log_ratio=float(logs[-1]),
        p_path=p_path,
        flagged=bool(p_path[-1] < level),
    )
