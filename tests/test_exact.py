"""Exact references for every function that returns a p-value or a rejection.

The references use only the standard library: ``Fraction`` and ``math.comb`` count outcomes in
whole numbers, so they share no floating-point formula with the code under test. Each test uses
a boundary or a far tail, where ``1 - cdf(...)`` and a rounded ``p * m / k`` give a wrong answer
while the mid-range tests of the other files still pass.
"""

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

from statsx.drift import ks_test
from statsx.equivalence import EquivalenceMargin, tost
from statsx.groupsequential import group_sequential_bounds
from statsx.multiple import adjust
from statsx.paired import PairedTest, mcnemar, sign_test, wilcoxon

REL = 1e-9
Method = Literal["holm", "bh", "storey"]


def _binomial_tails(k: int, n: int) -> tuple[Fraction, Fraction]:
    """Return P(X <= k) and P(X >= k) for X ~ Binomial(n, 1/2), as exact fractions."""
    below = sum(math.comb(n, i) for i in range(k + 1))
    above = sum(math.comb(n, i) for i in range(k, n + 1))
    return Fraction(below, 2**n), Fraction(above, 2**n)


def _two_sided_binomial(k: int, n: int) -> float:
    lower, upper = _binomial_tails(k, n)
    return float(min(Fraction(1), 2 * min(lower, upper)))


def _wins(b: int, c: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return two 0/1 vectors where only A is right on ``b`` items and only B on ``c``."""
    a = np.array([1] * b + [0] * c, dtype=np.int64)
    return a, 1 - a


# --- exact McNemar and sign test --------------------------------------------------------------


@pytest.mark.parametrize(("b", "c"), [(1, 0), (0, 1), (5, 5), (30, 10), (12, 40)])
def test_mcnemar_exact_is_the_binomial_sum_in_the_middle(b: int, c: int) -> None:
    a_ok, b_ok = _wins(b, c)
    result = mcnemar(a_ok, b_ok)
    assert result.p_value == pytest.approx(_two_sided_binomial(b, b + c), rel=REL, abs=0.0)


@pytest.mark.xfail(strict=True, reason="#33: the upper tail is 1 - cdf and rounds to 0")
@pytest.mark.parametrize("n", [54, 80, 120])
def test_mcnemar_exact_is_two_to_the_one_minus_n_when_one_system_wins_every_item(n: int) -> None:
    a_ok, b_ok = _wins(n, 0)
    result = mcnemar(a_ok, b_ok)
    assert result.p_value == pytest.approx(2.0**-n * 2.0, rel=REL, abs=0.0)
    assert result.p_value > 0.0


@pytest.mark.parametrize("n", [20, 54, 80, 120])
def test_mcnemar_exact_with_no_wins_for_a_is_two_to_the_one_minus_n(n: int) -> None:
    a_ok, b_ok = _wins(0, n)
    assert mcnemar(a_ok, b_ok).p_value == pytest.approx(2.0**-n * 2.0, rel=REL, abs=0.0)


@pytest.mark.xfail(strict=True, reason="#33: the upper tail is 1 - cdf and rounds to 0")
@pytest.mark.parametrize(("b", "c"), [(54, 0), (60, 1), (100, 4), (70, 2)])
def test_swapping_a_and_b_gives_the_same_p_value_for_mcnemar_in_the_far_tail(
    b: int, c: int
) -> None:
    forward = mcnemar(*_wins(b, c))
    backward = mcnemar(*_wins(c, b))
    assert forward.p_value == pytest.approx(_two_sided_binomial(b, b + c), rel=REL, abs=0.0)
    assert backward.p_value == pytest.approx(forward.p_value, rel=REL, abs=0.0)


@pytest.mark.xfail(strict=True, reason="#33: the upper tail is 1 - cdf and rounds to 0")
@pytest.mark.parametrize(("wins", "losses", "ties"), [(54, 0, 3), (70, 1, 0), (0, 70, 2)])
def test_sign_test_matches_the_binomial_sum_in_the_far_tail_and_is_symmetric(
    wins: int, losses: int, ties: int
) -> None:
    a = np.array([1.0] * wins + [0.0] * losses + [0.5] * ties)
    b = np.array([0.0] * wins + [1.0] * losses + [0.5] * ties)
    forward, backward = sign_test(a, b), sign_test(b, a)
    assert forward.p_value == pytest.approx(
        _two_sided_binomial(wins, wins + losses), rel=REL, abs=0.0
    )
    assert backward.p_value == pytest.approx(forward.p_value, rel=REL, abs=0.0)


# --- exact Wilcoxon signed-rank ---------------------------------------------------------------


def _signed_rank_p(doubled: list[int], observed: int) -> float:
    """Count every sign assignment with whole numbers: ``doubled`` are twice the mid-ranks."""
    counts = {0: 1}
    for rank in doubled:
        merged = dict(counts)
        for total, ways in counts.items():
            merged[total + rank] = merged.get(total + rank, 0) + ways
        counts = merged
    everything = 2 ** len(doubled)
    lower = Fraction(sum(w for t, w in counts.items() if t <= observed), everything)
    upper = Fraction(sum(w for t, w in counts.items() if t >= observed), everything)
    return float(min(Fraction(1), 2 * min(lower, upper)))


@pytest.mark.parametrize("n", [5, 20, 49, 50])
def test_wilcoxon_is_two_to_the_one_minus_n_when_every_difference_is_positive(n: int) -> None:
    a = np.arange(1.0, n + 1.0)
    result = wilcoxon(a, np.zeros(n))
    assert result.p_value == pytest.approx(2.0 * 2.0**-n, rel=REL, abs=0.0)
    assert wilcoxon(np.zeros(n), a).p_value == pytest.approx(result.p_value, rel=REL, abs=0.0)


def test_wilcoxon_with_tied_ranks_matches_the_whole_number_count() -> None:
    d = [3.0, -1.0, 2.0, 2.0, -2.0, 5.0, 5.0, 0.5, 7.0, 7.0, 7.0, 1.0]
    absolute = np.abs(np.array(d))
    order = np.argsort(absolute)
    ranks = np.empty(len(d))
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and absolute[order[j + 1]] == absolute[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    doubled = [round(2.0 * r) for r in ranks]
    observed = sum(r for r, v in zip(doubled, d, strict=True) if v > 0)
    expected = _signed_rank_p(doubled, observed)
    a = np.array(d)
    assert wilcoxon(a, np.zeros(len(d))).p_value == pytest.approx(expected, rel=REL, abs=0.0)
    assert wilcoxon(np.zeros(len(d)), a).p_value == pytest.approx(
        _signed_rank_p(doubled, sum(doubled) - observed), rel=REL
    )


# --- TOST -------------------------------------------------------------------------------------


def _t2_survival(t: float) -> float:
    """Return P(T > t) for 2 degrees of freedom: ``1 / (sqrt(s) (sqrt(s) + t))``, s = t^2 + 2."""
    root = math.sqrt(t * t + 2.0)
    return 1.0 / (root * (root + t))


def _tost_data(centre: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Return paired differences ``centre + (0, h, -h)`` (exact in binary) and ``1 / se``."""
    h = 2.0**-30
    se = h / math.sqrt(3.0)  # the standard deviation of (0, h, -h) is exactly h
    return centre + np.array([0.0, h, -h]), np.zeros(3), 1.0 / se


@pytest.mark.xfail(strict=True, reason="#33: p_lower is 1 - cdf and rounds to 0 or to noise")
def test_tost_gives_the_survival_probability_in_the_far_tail() -> None:
    # The mean is 0 and the margin (-1, 2): the binding side is the lower one, at t = 1 / se.
    a, b, t = _tost_data(0.0)
    result = tost(a, b, EquivalenceMargin(-1.0, 2.0), paired=True)
    assert result.df == 2.0
    assert result.p_value == pytest.approx(_t2_survival(t), rel=1e-6, abs=0.0)


@pytest.mark.xfail(strict=True, reason="#33: p_lower is 1 - cdf and rounds to 0 or to noise")
def test_swapping_a_and_b_gives_the_same_tost_p_value_with_a_symmetric_margin() -> None:
    centre = 0.125
    a, b, _ = _tost_data(centre)
    forward = tost(a, b, 1.0, paired=True)
    backward = tost(b, a, 1.0, paired=True)
    assert forward.p_value > 0.0
    assert backward.p_value == pytest.approx(forward.p_value, rel=1e-6, abs=0.0)


def test_tost_at_the_edge_of_the_decision_uses_a_strict_inequality() -> None:
    # p < alpha is the rule: a p-value equal to alpha does not show equivalence.
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.0, 1.0, 40), rng.normal(0.0, 1.0, 40)
    result = tost(a, b, 0.5)
    assert result.equivalent == (result.p_value < result.alpha)


# --- group sequential and drift ---------------------------------------------------------------


@pytest.mark.xfail(strict=True, reason="#33: nominal_p is tail * (1 - cdf) and rounds to 0")
@pytest.mark.parametrize("tail", [2.0, 1.0])
def test_group_sequential_nominal_p_is_the_normal_survival_function(tail: float) -> None:
    design = group_sequential_bounds(20, kind="obrien_fleming", two_sided=tail == 2.0)
    expected = [tail * 0.5 * math.erfc(z / math.sqrt(2.0)) for z in design.z_bounds]
    assert min(expected) > 0.0
    assert design.nominal_p == pytest.approx(tuple(expected), rel=REL, abs=0.0)


def _ks_exact_p(x_first: list[bool]) -> float:
    """Return P(D >= observed) for the order of two samples, by counting lattice paths."""
    n, m = x_first.count(True), x_first.count(False)
    i = j = gap = 0
    for from_x in x_first:
        i, j = (i + 1, j) if from_x else (i, j + 1)
        gap = max(gap, abs(i * m - j * n))
    inside = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if abs(i * m - j * n) >= gap:
                continue
            inside[i][j] = (
                1
                if i == j == 0
                else (inside[i - 1][j] if i else 0) + (inside[i][j - 1] if j else 0)
            )
    total = math.comb(n + m, n)
    return float(Fraction(total - inside[n][m], total))


@pytest.mark.xfail(strict=True, reason="#33: the exact KS p-value is 1 - (share inside)")
@pytest.mark.parametrize("n", [20, 30])
def test_ks_exact_p_value_of_disjoint_samples_is_two_over_the_binomial_coefficient(n: int) -> None:
    result = ks_test(np.arange(float(n)), np.arange(float(n)) + n)
    assert result.p_value == pytest.approx(2.0 / math.comb(2 * n, n), rel=REL, abs=0.0)


@pytest.mark.parametrize(("n", "m", "seed"), [(8, 11, 0), (15, 9, 1), (12, 12, 2)])
def test_ks_exact_p_value_matches_the_lattice_path_count_without_ties(
    n: int, m: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    x, y = rng.normal(0.0, 1.0, n), rng.normal(1.0, 1.0, m)
    pooled = sorted([(v, True) for v in x] + [(v, False) for v in y])
    expected = _ks_exact_p([from_x for _, from_x in pooled])
    assert ks_test(x, y).p_value == pytest.approx(expected, rel=1e-9, abs=1e-15)
    assert ks_test(y, x).p_value == pytest.approx(expected, rel=1e-9, abs=1e-15)


# --- multiple testing -------------------------------------------------------------------------


def _exact_rejections(
    p: list[float], alpha: float, method: Method, scale: Fraction = Fraction(1)
) -> list[bool]:
    """Return the rejections of the step procedure, with every comparison done in fractions."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    a = Fraction(alpha)
    rejected = [False] * m
    if method == "holm":
        for rank, i in enumerate(order, start=1):
            if Fraction(p[i]) * (m - rank + 1) > a:
                break
            rejected[i] = True
        return rejected
    best = 0
    for rank, i in enumerate(order, start=1):
        if scale * Fraction(p[i]) * m <= rank * a:
            best = rank
    for i in order[:best]:
        rejected[i] = True
    return rejected


@pytest.mark.xfail(strict=True, reason="#34: rejected is adjusted <= alpha, which rounds")
def test_benjamini_hochberg_rejects_three_ties_on_the_boundary() -> None:
    result = adjust([0.05, 0.05, 0.05], method="bh", alpha=0.05)
    assert result.n_rejected == 3
    assert result.rejected.tolist() == [True, True, True]


def _boundary_families(count: int, seed: int) -> list[tuple[list[float], float]]:
    """Return p-values placed on ``k * alpha / m`` in floating point, some of them tied."""
    rng = np.random.default_rng(seed)
    families: list[tuple[list[float], float]] = []
    for _ in range(count):
        m = int(rng.integers(1, 13))
        alpha = float(rng.choice([0.01, 0.05, 0.1, 0.2]))
        ranks = rng.integers(1, m + 1, size=m)
        p = [min(1.0, int(k) * alpha / m) for k in ranks]
        families.append((p, alpha))
    return families


@pytest.mark.xfail(strict=True, reason="#34: rejected is adjusted <= alpha, which rounds")
@pytest.mark.parametrize("method", ["holm", "bh", "storey"])
def test_rejections_equal_the_exact_rational_procedure_on_the_boundary(method: Method) -> None:
    for p, alpha in _boundary_families(3000, seed=7):
        # lambda_ = 0 makes pi0 = 1 (no p-value is 0), so Storey meets the boundary like BH.
        result = adjust(p, method=method, alpha=alpha, lambda_=0.0)
        scale = Fraction(result.pi0) if result.pi0 is not None else Fraction(1)
        assert result.rejected.tolist() == _exact_rejections(p, alpha, method, scale), (p, alpha)


@pytest.mark.parametrize("method", ["holm", "bh", "storey"])
def test_rejections_equal_the_exact_rational_procedure_for_random_p_values(method: Method) -> None:
    rng = np.random.default_rng(11)
    for _ in range(300):
        m = int(rng.integers(1, 30))
        p = (rng.uniform(size=m) ** 3).tolist()
        result = adjust(p, method=method, alpha=0.05)
        scale = Fraction(result.pi0) if result.pi0 is not None else Fraction(1)
        assert result.rejected.tolist() == _exact_rejections(p, 0.05, method, scale)


@pytest.mark.parametrize("bad", [[], [0.1, float("nan")], [-0.1, 0.2], [0.2, 1.5]])
def test_empty_input_nan_and_values_outside_the_unit_interval_raise(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="pvalues"):
        adjust(bad)


# --- the swap rule, for every paired test ----------------------------------------------------


def _swap_cases() -> list[tuple[str, Callable[[], tuple[PairedTest, PairedTest]]]]:
    rng = np.random.default_rng(5)
    x, y = rng.normal(0.4, 1.0, 30), rng.normal(0.0, 1.0, 30)
    ok_a, ok_b = _wins(9, 4)
    return [
        ("mcnemar exact", lambda: (mcnemar(ok_a, ok_b), mcnemar(ok_b, ok_a))),
        (
            "mcnemar chi-square",
            lambda: (mcnemar(ok_a, ok_b, exact=False), mcnemar(ok_b, ok_a, exact=False)),
        ),
        ("sign test", lambda: (sign_test(x, y), sign_test(y, x))),
        ("wilcoxon", lambda: (wilcoxon(x, y), wilcoxon(y, x))),
    ]


@pytest.mark.parametrize(("name", "run"), _swap_cases(), ids=[c[0] for c in _swap_cases()])
def test_swapping_a_and_b_gives_the_same_p_value_in_the_middle(
    name: str, run: Callable[[], tuple[PairedTest, PairedTest]]
) -> None:
    forward, backward = run()
    assert backward.p_value == pytest.approx(forward.p_value, rel=1e-12, abs=0.0), name
