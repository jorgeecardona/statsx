"""Tests for paired results: McNemar, sign, Wilcoxon signed-rank, and a bootstrap difference.

Paired means each item was measured twice (two systems on the same items, before and after). The
tests look at the differences, so they ignore the spread between items.

- ``mcnemar``: two systems that are right or wrong on the same items. Only the items where they
  disagree count. The exact test is a binomial test on those items; it is the default.
- ``sign_test``: the share of items where A beats B, against one half. It uses the direction of
  each difference only, so outliers do not move it, and it has low power.
- ``paired_t_test``: the paired t test, the one-sample t test of the differences ``a - b``
  against 0, with the t statistic, the degrees of freedom, the p-value by the survival function
  (two-sided or one-sided) and the t interval of the mean difference. It assumes the differences
  are about normal, which the sign test and Wilcoxon do not.
- ``wilcoxon``: the signed-rank test. It uses direction and size of the differences, and is
  stronger than the sign test when the differences are roughly symmetric. Zero differences are
  dropped. For up to 50 non-zero differences the p-value is exact (it handles ties); above that,
  a normal approximation with a tie correction.
- ``bootstrap_difference``: the mean difference with a bootstrap interval, no distribution
  assumed.
- ``bayesian_sign_test``: from the number of pairs whose difference is below, inside and above
  the region of practical equivalence (the rope), the probability that each of the three
  outcomes has the largest share.

References:
    McNemar, Q. (1947). Note on the sampling error of the difference between correlated
    proportions or percentages. *Psychometrika* 12(2):153-157.
    https://doi.org/10.1007/BF02295996.

    Edwards, A. L. (1948). Note on the "correction for continuity" in testing the significance
    of the difference between correlated proportions. *Psychometrika* 13(3):185-187.
    https://doi.org/10.1007/BF02289261.

    Dixon, W. J., & Mood, A. M. (1946). The statistical sign test. *Journal of the American
    Statistical Association* 41(236):557-566. https://doi.org/10.1080/01621459.1946.10501898.

    Student (1908). The probable error of a mean. *Biometrika* 6(1):1-25.
    https://doi.org/10.2307/2331554. The t distribution; ``paired_t_test`` is its test of a mean
    difference.

    Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*
    1(6):80-83. https://doi.org/10.2307/3001968.

    Hollander, M., Wolfe, D. A., & Chicken, E. (2014). *Nonparametric Statistical Methods*,
    3rd ed., chapters 3 and 5. Wiley. https://doi.org/10.1002/9781119196037.

    Benavoli, A., Corani, G., Mangili, F., Zaffalon, M., & Ruggeri, F. (2014). A Bayesian
    Wilcoxon signed-rank test based on the Dirichlet process. *Proceedings of the 31st
    International Conference on Machine Learning* 32:1026-1034.
    https://proceedings.mlr.press/v32/benavoli14.html. The Bayesian sign test and its prior.

    Benavoli, A., Corani, G., Demsar, J., & Zaffalon, M. (2017). Time for a change: a tutorial
    for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning
    Research* 18(77):1-36. https://jmlr.org/papers/v18/16-305.html. The region of practical
    equivalence and the reference implementation (``baycomp.SignTest``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from statsx import _accel
from statsx._ranks import midranks
from statsx.bootstrap import IID, IntervalMethod, bootstrap
from statsx.conjugate import Dirichlet
from statsx.errors import UnfittableInput
from statsx.goodness import NORMALITY_MIN_N, NormalityCheck, normality_check
from statsx.result import Estimate, Interval
from statsx.special import t_ppf, t_sf

EXACT_LIMIT = 50
"""Largest number of non-zero differences for which Wilcoxon's p-value is exact."""


@dataclass(frozen=True, slots=True)
class PairedTest:
    """The result of a test on paired results.

    Args:
        test: The test that was run.
        statistic: The test statistic (see each function).
        p_value: The two-sided p-value.
        n: The number of items that entered the test.
        assumption: The assumption behind the p-value, in words.
    """

    test: str
    statistic: float
    p_value: float
    n: int
    assumption: str


def _binomial_cdf_half(k: int, n: int) -> float:
    """Return P(X <= k) for X ~ Binomial(n, 1/2), from the incomplete beta function."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return _accel.beta_cdf(np.array([0.5]), float(n - k), float(k + 1))[0]


def _two_sided_binomial(k: int, n: int) -> float:
    """Return the exact two-sided p-value of ``k`` successes in ``n`` fair trials.

    Both tails come from the lower cdf: by symmetry ``P(X >= k) = P(X <= n - k)``. ``1 - cdf``
    would round to 0 when every trial succeeds and ``n`` is 54 or more (the true p is 2^(1-n)).
    """
    if n == 0:
        return 1.0
    lower = _binomial_cdf_half(k, n)
    upper = _binomial_cdf_half(n - k, n)
    return min(1.0, 2.0 * min(lower, upper))


def _pair(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size == 0:
        raise ValueError("paired results need two non-empty arrays of the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("paired results must be finite")
    return x - y


def mcnemar(
    a_correct: npt.ArrayLike, b_correct: npt.ArrayLike, *, exact: bool = True
) -> PairedTest:
    """Test whether two systems differ, from whether each is right on each item.

    Let ``b`` be the items only A gets right and ``c`` the items only B gets right. The exact
    test is a two-sided binomial test of ``b`` out of ``b + c`` against one half. With
    ``exact=False`` the statistic is ``(|b - c| - 1)^2 / (b + c)`` (with the continuity
    correction of Edwards 1948) against a chi-square with 1 degree of freedom. ``statistic`` is
    ``b - c`` for the exact test and the chi-square value otherwise.

    Raises:
        ValueError: If the arrays differ in length, are empty, or hold values other than 0 and 1.
    """
    xf = np.asarray(a_correct, dtype=np.float64).ravel()
    yf = np.asarray(b_correct, dtype=np.float64).ravel()
    binary = np.isin(xf, (0.0, 1.0)).all() and np.isin(yf, (0.0, 1.0)).all()
    if xf.size != yf.size or xf.size == 0 or not binary:
        raise ValueError("a_correct and b_correct must be 0/1 arrays of the same length")
    x, y = xf.astype(np.int64), yf.astype(np.int64)
    b = int(np.count_nonzero((x == 1) & (y == 0)))
    c = int(np.count_nonzero((x == 0) & (y == 1)))
    n = b + c
    if exact:
        return PairedTest(
            "mcnemar (exact)",
            float(b - c),
            _two_sided_binomial(b, n),
            n,
            "items are independent; under no difference each disagreement favours A or B with "
            "probability one half",
        )
    if n == 0:
        return PairedTest("mcnemar (chi-square)", 0.0, 1.0, 0, "no disagreements")
    chi2 = (abs(b - c) - 1.0) ** 2 / n if b != c else 0.0
    return PairedTest(
        "mcnemar (chi-square)",
        chi2,
        math.erfc(math.sqrt(chi2 / 2.0)),
        n,
        "items are independent; chi-square with 1 degree of freedom, continuity correction "
        "(needs about 25 or more disagreements)",
    )


def sign_test(a: npt.ArrayLike, b: npt.ArrayLike) -> PairedTest:
    """Test whether A beats B more often than B beats A; ties are dropped.

    ``statistic`` is the number of items where A is above B.

    Raises:
        ValueError: If the arrays differ in length, are empty, or are not finite.
    """
    d = _pair(a, b)
    wins, losses = int(np.sum(d > 0)), int(np.sum(d < 0))
    return PairedTest(
        "sign test",
        float(wins),
        _two_sided_binomial(wins, wins + losses),
        wins + losses,
        "items are independent; ties are dropped; under no difference each item favours A or B "
        "with probability one half",
    )


def _exact_signed_rank_p(doubled_ranks: npt.NDArray[np.int64], observed: int) -> float:
    """Two-sided exact p-value: all 2^n sign assignments counted by dynamic programming.

    ``doubled_ranks`` are twice the mid-ranks, so they are integers even with ties. ``observed``
    is twice the positive rank sum.
    """
    total = int(doubled_ranks.sum())
    counts = np.zeros(total + 1, dtype=np.float64)
    counts[0] = 1.0
    for r in doubled_ranks:
        counts[r:] = counts[r:] + counts[: total + 1 - r].copy()
    probs = counts / counts.sum()
    lower = float(probs[: observed + 1].sum())
    upper = float(probs[observed:].sum())
    return min(1.0, 2.0 * min(lower, upper))


def wilcoxon(a: npt.ArrayLike, b: npt.ArrayLike) -> PairedTest:
    """Wilcoxon signed-rank test that the paired differences are centred on zero.

    ``statistic`` is the sum of the ranks of the positive differences (the ranks are of the
    absolute differences, ties get their mean rank, zero differences are dropped).

    Raises:
        ValueError: If the arrays differ in length, are empty, or are not finite.
    """
    d = _pair(a, b)
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return PairedTest("wilcoxon signed-rank", 0.0, 1.0, 0, "all differences are zero")
    ranks = midranks(np.abs(d))
    positive = float(ranks[d > 0].sum())
    if n <= EXACT_LIMIT:
        doubled = np.rint(2.0 * ranks).astype(np.int64)
        p = _exact_signed_rank_p(doubled, round(2.0 * positive))
        how = "exact distribution of the signed-rank sum, ties included"
    else:
        _, counts = np.unique(np.abs(d), return_counts=True)
        mean = n * (n + 1) / 4.0
        variance = n * (n + 1) * (2 * n + 1) / 24.0 - float(np.sum(counts**3 - counts)) / 48.0
        z = (abs(positive - mean) - 0.5) / math.sqrt(variance)
        p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
        how = "normal approximation with continuity and tie corrections"
    return PairedTest(
        "wilcoxon signed-rank",
        positive,
        p,
        n,
        f"items are independent and the differences are symmetric about their centre; {how}",
    )


@dataclass(frozen=True, slots=True)
class PairedTTest(PairedTest):
    """The result of ``paired_t_test``: a ``PairedTest`` with the t distribution and the interval.

    ``statistic`` is the t statistic, ``p_value`` the p-value of the stated alternative, and ``n``
    the number of pairs.

    Args:
        df: The degrees of freedom, ``n - 1``.
        difference: The mean of ``a - b`` with its t interval. The interval is two-sided for
            ``"two-sided"``, ``(lower, inf)`` for ``"greater"`` and ``(-inf, upper)`` for
            ``"less"``.
        alternative: ``"two-sided"``, ``"greater"`` (the mean of ``a - b`` is above 0) or
            ``"less"``.
        normality: The D'Agostino-Pearson test of the differences (AS-1), or None with fewer than
            20 pairs or when the differences have no skew to test. The t test assumes about normal
            differences; read ``normality.passed`` before you trust a small p-value from few pairs.
    """

    df: float
    difference: Estimate
    alternative: Literal["two-sided", "greater", "less"]
    normality: NormalityCheck | None = field(default=None, repr=False)


def paired_t_test(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    level: float = 0.95,
) -> PairedTTest:
    """Test whether the mean of the paired differences ``a - b`` is 0 (the paired t test).

    It is the one-sample t test of ``d = a - b`` against 0: ``t = mean(d) / (sd(d) / sqrt(n))``
    on ``n - 1`` degrees of freedom, as ``scipy.stats.ttest_rel``. The p-value comes from the
    survival function, so a tiny p-value keeps its digits. It assumes independent pairs and
    differences that are about normal; the sign test and Wilcoxon do not need normality.

    Args:
        a: A measure of each item.
        b: The other measure of the same items; ``b[i]`` is paired with ``a[i]``.
        alternative: ``"two-sided"`` (the mean differs from 0), ``"greater"`` (it is above 0) or
            ``"less"`` (it is below 0).
        level: Coverage of the interval of the mean difference, in (0, 1). For a one-sided
            alternative the interval is one-sided at this level.

    Raises:
        UnfittableInput: If the differences are all equal, so that they have no spread.
        ValueError: If the arrays differ in length, have fewer than 2 pairs, are not finite,
            ``alternative`` is unknown, or ``level`` is not in (0, 1).
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    d = _pair(a, b)
    n = d.size
    if n < 2:  # noqa: PLR2004 (a spread needs 2 values)
        raise ValueError(f"need at least 2 pairs, got {n}")
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        raise UnfittableInput("the differences are all equal: the t test is undefined")
    mean, df = float(d.mean()), float(n - 1)
    se = sd / math.sqrt(n)
    t = mean / se
    if alternative == "two-sided":
        p = min(1.0, 2.0 * float(t_sf(abs(t), df)[()]))
        half = float(t_ppf(0.5 + level / 2.0, df)[()]) * se
        interval = Interval(mean - half, mean + half, level)
    else:
        sign = 1.0 if alternative == "greater" else -1.0
        p = float(t_sf(sign * t, df)[()])
        reach = float(t_ppf(level, df)[()]) * se
        interval = (
            Interval(mean - reach, math.inf, level)
            if alternative == "greater"
            else Interval(-math.inf, mean + reach, level)
        )
    assumption = (
        "pairs are independent and the differences are about normal; one-sample t test of the "
        f"differences against 0, {alternative}"
    )
    return PairedTTest(
        test="paired t test",
        statistic=t,
        p_value=p,
        n=n,
        assumption=assumption,
        df=df,
        difference=Estimate(mean, interval, n, assumption),
        alternative=alternative,
        normality=normality_check(d) if n >= NORMALITY_MIN_N else None,
    )


def bootstrap_difference(  # noqa: PLR0913 (settings are keyword-only)
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    level: float = 0.95,
    method: Literal["percentile", "basic", "bca"] = "percentile",
    n_resamples: int = 2000,
    seed: int = 0,
) -> Estimate:
    """Return the mean paired difference A - B with a bootstrap interval.

    The items are resampled as pairs, so no distribution is assumed.

    Raises:
        ValueError: If the arrays differ in length, are empty, or are not finite.
    """
    d = _pair(a, b)
    interval_method: IntervalMethod = method
    result = bootstrap(
        d, np.mean, IID(), n_resamples=n_resamples, level=level, method=interval_method, seed=seed
    )
    return result.estimate


@dataclass(frozen=True, slots=True)
class SignTestPosterior:
    """The result of the Bayesian sign test: three probabilities that add up to 1.

    The paired difference is ``d = x - y`` and the rope is the region of differences that count
    as practically zero, ``|d| <= rope``. Each probability is the share of Dirichlet draws in
    which that outcome has the largest share, so each has a Monte Carlo error of about
    ``sqrt(p (1 - p) / n_samples)``.

    Args:
        p_negative: The probability that the share of pairs with ``d < -rope`` is the largest.
            In Benavoli et al. (2017) this is the "left" outcome.
        p_rope: The probability that the share of pairs with ``|d| <= rope`` is the largest.
        p_positive: The probability that the share of pairs with ``d > rope`` is the largest.
            In Benavoli et al. (2017) this is the "right" outcome.
        counts: The counts ``(n_negative, n_rope, n_positive)``.
        prior: The Dirichlet prior added to ``counts``, in the same order.
        n_samples: The number of Dirichlet draws.
        assumption: The assumption behind the probabilities, in words.
    """

    p_negative: float
    p_rope: float
    p_positive: float
    counts: tuple[int, int, int]
    prior: tuple[float, float, float]
    n_samples: int
    assumption: str


def bayesian_sign_test(  # noqa: PLR0913 (settings are keyword-only)
    n_negative: int,
    n_rope: int,
    n_positive: int,
    *,
    prior: tuple[float, float, float] = (1e-4, 1.0, 1e-4),
    n_samples: int = 50_000,
    seed: int = 0,
) -> SignTestPosterior:
    """Return the probability that each of negative, rope and positive has the largest share.

    For each pair compute the difference ``d = x - y``. ``n_negative`` counts the pairs with
    ``d < -rope``, ``n_rope`` the pairs with ``|d| <= rope`` (the region of practical
    equivalence, which includes the exact ties), and ``n_positive`` the pairs with ``d > rope``.
    The shares of the three outcomes are ``Dirichlet(counts + prior)``, and the result is the
    share of draws in which each outcome is the largest. The sign convention of ``d`` is yours:
    swap the roles of ``x`` and ``y`` and the two outer probabilities swap.

    The default prior is the one of ``baycomp.SignTest`` (Benavoli et al. 2017): a weight of 1 on
    the rope, which says the two measures are the same until the pairs show otherwise, and 1e-4
    on each outer outcome, which only keeps the draws away from 0. ``baycomp`` also adds its 1e-4
    to the rope (1.0001 against 1 here), a difference far below the Monte Carlo error.

    Args:
        n_negative: Pairs with ``d < -rope``.
        n_rope: Pairs with ``|d| <= rope``.
        n_positive: Pairs with ``d > rope``.
        prior: Dirichlet weights for (negative, rope, positive); all above 0.
        n_samples: Number of Dirichlet draws; the error of each probability is about
            ``0.5 / sqrt(n_samples)`` at most.
        seed: Seed of the draws; the same seed gives the same result.

    Raises:
        ValueError: If a count is not a whole number of at least 0, a prior weight is not above
            0, or ``n_samples`` is below 1.
    """
    counts = (n_negative, n_rope, n_positive)
    if not all(math.isfinite(c) and c >= 0 and c == int(c) for c in counts):
        raise ValueError(f"counts must be whole numbers of at least 0, got {counts}")
    if not all(math.isfinite(w) and w > 0.0 for w in prior):
        raise ValueError(f"every prior weight must be above 0, got {prior}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    whole = (int(n_negative), int(n_rope), int(n_positive))
    alpha = tuple(float(c) + w for c, w in zip(whole, prior, strict=True))
    shares = Dirichlet(alpha).sample(n_samples, seed=seed)
    winners = np.bincount(np.argmax(shares, axis=1), minlength=3) / n_samples
    return SignTestPosterior(
        p_negative=float(winners[0]),
        p_rope=float(winners[1]),
        p_positive=float(winners[2]),
        counts=whole,
        prior=prior,
        n_samples=n_samples,
        assumption=(
            "pairs are independent; the shares of pairs with a difference below, inside and above "
            "the rope are Dirichlet(counts + prior)"
        ),
    )
