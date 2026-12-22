"""Variance reduction, ratio metrics and the split check of an experiment (EX-1, EX-2, EX-3)."""

import math

import numpy as np
import numpy.typing as npt
import pytest

from statsx.experiment import (
    ExperimentCheckError,
    adjusted_effect,
    ratio_effect,
    split_check,
)
from statsx.special import chi2_sf

Floats = npt.NDArray[np.float64]


def _experiment(
    rng: np.random.Generator, n: int, rho: float, effect: float = 0.3
) -> tuple[Floats, Floats, Floats]:
    arm = (rng.uniform(size=n) < 0.5).astype(np.float64)
    x = rng.normal(size=n)
    y = effect * arm + rho * x + math.sqrt(1.0 - rho**2) * rng.normal(size=n)
    return y, arm, x


def test_the_adjusted_effect_is_the_treatment_term_of_the_regression_with_arm_slopes() -> None:
    rng = np.random.default_rng(1)
    y, arm, x = _experiment(rng, 400, 0.6)
    x2 = rng.normal(size=400)
    cov = np.column_stack([x, x2])
    got = adjusted_effect(y, arm, cov)
    centred = cov - cov.mean(axis=0)
    design = np.column_stack([np.ones(400), arm, centred, arm[:, None] * centred])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    assert got.effect == pytest.approx(coef[1], abs=1e-10)


def test_variance_removed_is_one_minus_the_squared_correlation() -> None:
    rng = np.random.default_rng(2)
    y, arm, x = _experiment(rng, 40000, 0.8)
    got = adjusted_effect(y, arm, x)
    assert got.variance_removed == pytest.approx(
        1.0 - 0.8**2, abs=0.03
    ) or got.variance_removed == (pytest.approx(0.64, abs=0.03))
    assert got.correlations[0] == pytest.approx(0.8, abs=0.02)
    assert got.upper - got.lower < got.raw_upper - got.raw_lower


def test_a_covariate_that_does_not_help_removes_nothing() -> None:
    rng = np.random.default_rng(3)
    y, arm, _ = _experiment(rng, 20000, 0.0)
    got = adjusted_effect(y, arm, rng.normal(size=20000))
    assert abs(got.variance_removed) < 0.01


def test_the_interval_covers_the_true_effect_and_the_raw_one_is_wider() -> None:
    rng = np.random.default_rng(4)
    hits, narrower = 0, 0
    runs = 400
    for _ in range(runs):
        y, arm, x = _experiment(rng, 150, 0.7, effect=0.5)
        got = adjusted_effect(y, arm, x, level=0.9)
        hits += got.lower <= 0.5 <= got.upper
        narrower += got.se < got.raw_se
    assert hits / runs == pytest.approx(0.9, abs=0.04)
    assert narrower / runs > 0.95


def test_slopes_that_differ_by_arm_leave_the_effect_unbiased() -> None:
    rng = np.random.default_rng(5)
    n = 200000
    arm = (rng.uniform(size=n) < 0.5).astype(np.float64)
    x = rng.normal(size=n) + 3.0
    y = 1.0 + 0.5 * arm + (0.2 + 0.9 * arm) * (x - 3.0) + rng.normal(size=n)
    got = adjusted_effect(y, arm, x)
    assert got.effect == pytest.approx(0.5, abs=0.02)


def test_a_covariate_measured_after_the_treatment_is_refused() -> None:
    rng = np.random.default_rng(6)
    y, arm, x = _experiment(rng, 2000, 0.5)
    after = x + 0.6 * arm
    with pytest.raises(ExperimentCheckError, match="different mean"):
        adjusted_effect(y, arm, after)
    got = adjusted_effect(y, arm, after, require=False)
    assert got.balance_p < 0.001


def test_a_moderate_imbalance_gives_a_warning_and_no_refusal() -> None:
    rng = np.random.default_rng(15)
    n = 400
    arm = (rng.uniform(size=n) < 0.5).astype(np.float64)
    x = rng.normal(size=n) + 0.25 * arm
    y = 0.3 * arm + 0.5 * x + 0.8 * rng.normal(size=n)
    got = adjusted_effect(y, arm, x)
    assert 0.001 < got.balance_p < 0.05
    assert "split_check" in got.balance_warning


def test_a_balanced_experiment_has_no_warning() -> None:
    rng = np.random.default_rng(17)
    n = 400
    arm = (rng.uniform(size=n) < 0.5).astype(np.float64)
    x = rng.normal(size=n)
    got = adjusted_effect(0.3 * arm + 0.5 * x + rng.normal(size=n), arm, x)
    assert got.balance_p > 0.05
    assert got.balance_warning == ""


def test_bad_input_to_the_adjusted_effect_is_refused() -> None:
    rng = np.random.default_rng(7)
    y, arm, x = _experiment(rng, 100, 0.5)
    with pytest.raises(ValueError, match="finite"):
        adjusted_effect(np.append(y[:-1], np.nan), arm, x)
    with pytest.raises(ValueError, match="at least 10"):
        adjusted_effect(y[:15], np.r_[np.ones(5), np.zeros(10)], x[:15])
    with pytest.raises(ValueError, match="does not vary"):
        adjusted_effect(y, arm, np.ones(100))
    with pytest.raises(ValueError, match=r"0 \(control\) and 1"):
        adjusted_effect(y, arm + 1.0, x)
    with pytest.raises(ValueError, match="both control"):
        adjusted_effect(y, np.ones(100), x)
    with pytest.raises(ValueError, match="rows"):
        adjusted_effect(y, arm, x[:50])
    with pytest.raises(ValueError, match="level"):
        adjusted_effect(y, arm, x, level=1.0)


def _units(
    rng: np.random.Generator, n_units: int, rows: int, effect: float
) -> tuple[Floats, Floats, Floats, npt.NDArray[np.int64]]:
    unit = np.repeat(np.arange(n_units), rows)
    arm_of_unit = (np.arange(n_units) % 2).astype(np.float64)
    shared = rng.normal(size=n_units)[unit]
    x = rng.poisson(5.0, size=n_units * rows).astype(np.float64) + 1.0
    y = x * (1.0 + effect * arm_of_unit[unit] + 0.5 * shared) + rng.normal(size=x.size)
    return y, x, arm_of_unit[unit], unit


def test_the_ratio_of_one_denominator_per_unit_is_a_difference_of_means() -> None:
    rng = np.random.default_rng(8)
    y = rng.normal(5.0, 1.0, size=200)
    arm = np.r_[np.ones(100), np.zeros(100)]
    got = ratio_effect(y, np.ones(200), arm)
    assert got.effect == pytest.approx(y[:100].mean() - y[100:].mean())
    se = math.sqrt(y[:100].var(ddof=1) / 100 + y[100:].var(ddof=1) / 100)
    assert got.se == pytest.approx(se, rel=1e-12)
    assert got.design_effect is None


def test_the_delta_method_standard_error_matches_the_spread_of_repeated_experiments() -> None:
    rng = np.random.default_rng(9)
    effects: list[float] = []
    ses: list[float] = []
    for _ in range(600):
        y, x, arm, unit = _units(rng, 100, 1, 0.1)
        got = ratio_effect(y, x, arm, unit=unit)
        effects.append(got.effect)
        ses.append(got.se)
    assert np.mean(ses) == pytest.approx(np.std(effects), rel=0.1)
    assert np.mean(effects) == pytest.approx(0.1, abs=0.02)


def test_an_interval_over_rows_is_too_narrow_and_the_unit_interval_holds_its_level() -> None:
    rng = np.random.default_rng(10)
    hits, row_hits = 0, 0
    designs: list[float | None] = []
    runs = 400
    for _ in range(runs):
        y, x, arm, unit = _units(rng, 60, 8, 0.0)
        got = ratio_effect(y, x, arm, unit=unit)
        hits += got.lower <= 0.0 <= got.upper
        designs.append(got.design_effect)
        rows = ratio_effect(y, x, arm)
        row_hits += rows.lower <= 0.0 <= rows.upper
    assert hits / runs == pytest.approx(0.95, abs=0.04)
    assert row_hits / runs < 0.85
    assert np.mean([d for d in designs if d is not None]) > 1.5


def test_bad_input_to_the_ratio_effect_is_refused() -> None:
    rng = np.random.default_rng(11)
    y, x, arm, unit = _units(rng, 100, 2, 0.1)
    both = arm.copy()
    both[0] = 1.0 - both[0]
    with pytest.raises(ExperimentCheckError, match="both arms"):
        ratio_effect(y, x, both, unit=unit)
    near_zero = rng.choice([0.0, 100.0], p=[0.99, 0.01], size=200)
    with pytest.raises(ExperimentCheckError, match="from 0"):
        ratio_effect(y, near_zero, arm)
    with pytest.raises(ValueError, match="at least 0"):
        ratio_effect(y, x - 100.0, arm)
    with pytest.raises(ValueError, match="at least 30"):
        ratio_effect(y[:40], x[:40], arm[:40], unit=unit[:40])
    assert ratio_effect(y[:40], x[:40], arm[:40], unit=unit[:40], require=False).n_treatment == 10
    with pytest.raises(ValueError, match="denominator has"):
        ratio_effect(y, x[:10], arm)


# Reference values of scipy.stats (scipy 1.x): chisquare, and betabinom.logpmf - binom.logpmf.
def test_the_chi_square_of_the_split_equals_scipy() -> None:
    got = split_check([5100, 4800, 100], [0.5, 0.45, 0.05], level=0.001)
    assert got.chi2 == pytest.approx(342.0, rel=1e-12)
    assert got.p_value == pytest.approx(5.440559879258675e-75, rel=1e-9)
    assert got.df == 2


def test_the_likelihood_ratio_of_two_arms_is_a_beta_binomial_over_a_binomial() -> None:
    got = split_check([530, 470], [0.5, 0.5], level=0.05, prior_strength=10.0)
    assert got.log_ratio == pytest.approx(-0.5472747923073147, abs=1e-9)
    assert got.always_valid_p == pytest.approx(1.0)


def test_a_broken_split_is_flagged_and_a_right_one_is_not() -> None:
    assert split_check([51_000, 49_000], [0.5, 0.5], level=0.001).flagged
    assert not split_check([50_100, 49_900], [0.5, 0.5], level=0.001).flagged
    assert split_check([50_100, 49_900], [0.5, 0.5], level=0.001).p_value is not None


def test_the_always_valid_p_holds_its_level_with_a_look_at_every_step_and_the_chi_square_does_not() -> (
    None
):
    rng = np.random.default_rng(12)
    shares = np.array([0.5, 0.3, 0.2])
    runs, looks = 1000, 60
    always, naive = 0, 0
    for _ in range(runs):
        steps = rng.multinomial(50, shares, size=looks)
        path = np.cumsum(steps, axis=0)
        got = split_check(path, shares, level=0.05)
        always += got.flagged
        expected = path.sum(axis=1)[:, None] * shares
        chi2 = ((path - expected) ** 2 / expected).sum(axis=1)
        naive += bool(np.any(chi2_sf(chi2, 2) < 0.05))
    assert always / runs <= 0.05 + 0.02
    assert naive / runs > 0.2


def test_the_path_of_the_always_valid_p_never_rises_and_finds_a_drift() -> None:
    rng = np.random.default_rng(13)
    path = np.cumsum(rng.multinomial(100, [0.52, 0.48], size=200), axis=0)
    got = split_check(path, [0.5, 0.5], level=0.01)
    assert np.all(np.diff(got.p_path) <= 0.0)
    assert got.p_path.size == 200
    assert got.flagged


def test_the_chi_square_is_withheld_when_a_count_is_expected_below_five() -> None:
    got = split_check([3, 40], [0.05, 0.95], level=0.01)
    assert got.p_value is None
    assert 0.0 <= got.always_valid_p <= 1.0


def test_bad_input_to_the_split_check_is_refused() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        split_check([10, 10], [0.5, 0.4], level=0.01)
    with pytest.raises(ValueError, match="above 0"):
        split_check([10, 10], [1.0, 0.0], level=0.01)
    with pytest.raises(ValueError, match="whole numbers"):
        split_check([10.5, 10], [0.5, 0.5], level=0.01)
    with pytest.raises(ValueError, match="whole numbers"):
        split_check([-1, 10], [0.5, 0.5], level=0.01)
    with pytest.raises(ValueError, match="arms"):
        split_check([10, 10, 10], [0.5, 0.5], level=0.01)
    with pytest.raises(ValueError, match="at least one unit"):
        split_check([0, 0], [0.5, 0.5], level=0.01)
    with pytest.raises(ValueError, match="level"):
        split_check([10, 10], [0.5, 0.5], level=0.0)
    with pytest.raises(ValueError, match="prior_strength"):
        split_check([10, 10], [0.5, 0.5], level=0.01, prior_strength=0.0)


def test_the_compiled_ratio_equals_a_plain_python_sum_of_log_gamma() -> None:
    rng = np.random.default_rng(14)
    shares = np.array([0.4, 0.3, 0.2, 0.1])
    path = np.cumsum(rng.multinomial(5000, shares * [1.02, 0.98, 1.0, 1.0], size=40), axis=0)
    strength = 250.0
    got = split_check(path, shares, level=0.01, prior_strength=strength)
    last = path[-1].astype(float)
    alpha = strength * shares
    expected = (
        math.lgamma(strength)
        - math.lgamma(strength + last.sum())
        + sum(math.lgamma(a + c) - math.lgamma(a) for a, c in zip(alpha, last, strict=True))
        - float(last @ np.log(shares))
    )
    assert got.log_ratio == pytest.approx(expected, abs=1e-8)


def test_unit_labels_can_be_any_integers_or_strings_with_the_same_result() -> None:
    rng = np.random.default_rng(18)
    y, x, arm, unit = _units(rng, 80, 4, 0.1)
    dense = ratio_effect(y, x, arm, unit=unit)
    sparse = ratio_effect(y, x, arm, unit=unit * 10**12 - 5 * 10**15)
    text = ratio_effect(y, x, arm, unit=np.array([f"user-{u}" for u in unit]))
    for other in (sparse, text):
        assert other.effect == pytest.approx(dense.effect, abs=1e-12)
        assert other.se == pytest.approx(dense.se, abs=1e-12)
        assert other.design_effect == pytest.approx(dense.design_effect, abs=1e-12)


def test_the_design_effect_equals_the_ratio_of_the_two_standard_errors_by_the_plain_formula() -> (
    None
):
    rng = np.random.default_rng(19)
    y, x, arm, unit = _units(rng, 60, 5, 0.1)
    got = ratio_effect(y, x, arm, unit=unit)
    row = ratio_effect(y, x, arm)
    assert got.design_effect == pytest.approx(got.se / row.se, rel=1e-9)
