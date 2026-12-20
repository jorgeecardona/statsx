"""Checks that a fit or a test result carries what contradicts its assumption (AS-1)."""

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from statsx.equivalence import tost
from statsx.eta import MIN_CHECKED_RUNS, fit_duration
from statsx.goodness import NormalityCheck, normality_check
from statsx.paired import paired_t_test

Floats = npt.NDArray[np.float64]


def _runs(seed: int = 0, n: int = 60) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(seed)
    files = rng.integers(5, 300, n).astype(np.float64)
    return files, np.exp(0.5 + 0.9 * np.log1p(files) + rng.normal(0.0, 0.2, n))


def _draws(kind: str, seed: int, n: int) -> Floats:
    rng = np.random.default_rng(seed)
    makers: dict[str, Callable[[], Floats]] = {
        "exp": lambda: rng.exponential(size=n),
        "normal": lambda: rng.normal(size=n),
        "t3": lambda: rng.standard_t(3, size=n),
    }
    return makers[kind]()


# Reference values of scipy.stats.normaltest (scipy 1.x) for the draws of _draws.
@pytest.mark.parametrize(
    ("kind", "seed", "n", "k2", "p"),
    [
        ("exp", 1, 40, 44.76076213950533, 1.90688278711942e-10),
        ("normal", 5, 30, 0.9012703160412378, 0.6372232855776669),
        ("t3", 6, 100, 26.20778559449302, 2.037284432870983e-06),
    ],
)
def test_the_normality_check_equals_scipy_normaltest(
    kind: str, seed: int, n: int, k2: float, p: float
) -> None:
    check = normality_check(_draws(kind, seed, n))
    assert check.statistic == pytest.approx(k2, rel=1e-9)
    assert check.p_value == pytest.approx(p, rel=1e-9)
    assert check.passed == (p >= 0.01)


def test_the_normality_check_refuses_few_or_equal_values() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        normality_check(np.arange(19.0))
    with pytest.raises(ValueError, match="equal"):
        normality_check(np.ones(30))
    with pytest.raises(ValueError, match="level"):
        normality_check(np.arange(30.0), level=1.0)


def test_a_duration_model_of_clean_runs_passes_its_check() -> None:
    files, y = _runs()
    check = fit_duration(y, {"files": files}).check()
    assert check.passed
    assert check.reasons == ()
    assert check.residuals.shape == (60,)
    assert check.normality is not None


def test_the_duration_check_finds_one_run_that_the_model_does_not_expect() -> None:
    files, y = _runs()
    y[30] *= 6.0
    check = fit_duration(y, {"files": files}).check()
    assert not check.passed
    assert check.max_abs_residual > 4.0
    assert any("standard deviations" in r for r in check.reasons)


def test_the_duration_check_finds_runs_that_follow_their_predecessors() -> None:
    files, _ = _runs()
    rng = np.random.default_rng(3)
    y = np.exp(0.5 + 0.9 * np.log1p(files) + np.cumsum(rng.normal(0.0, 0.12, 60)))
    check = fit_duration(y, {"files": files}).check()
    assert check.lag1 > 0.5
    assert check.serial_p_value < 0.01
    assert any("predecessors" in r for r in check.reasons)


def test_the_duration_check_residuals_are_the_studentised_residuals() -> None:
    files, y = _runs(n=12)
    model = fit_duration(y, {"files": files})
    check = model.check()
    hat = model.design @ model.coef_cov @ model.design.T
    error = model.log_durations - model.design @ model.coef_mean
    spread = math.sqrt(model.noise_rate / (model.noise_shape - 1.0))
    expected = error / (spread * np.sqrt(1.0 - np.diag(hat)))
    assert check.residuals == pytest.approx(expected, rel=1e-12)
    assert check.normality is None


def test_the_duration_check_refuses_too_few_runs_and_a_bad_level() -> None:
    model = fit_duration([1.0, 2.0, 3.0, 4.0], {})
    assert MIN_CHECKED_RUNS == 5
    with pytest.raises(ValueError, match="at least 5"):
        model.check()
    files, y = _runs(n=10)
    with pytest.raises(ValueError, match="level"):
        fit_duration(y, {"files": files}).check(level=0.0)


def _skewed_pairs(n: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(2)
    b = rng.normal(10.0, 1.0, n)
    return b + rng.exponential(1.0, n), b


def test_the_paired_t_test_carries_the_normality_of_the_differences() -> None:
    a, b = _skewed_pairs(60)
    result = paired_t_test(a, b)
    assert isinstance(result.normality, NormalityCheck)
    assert result.normality == normality_check(a - b)
    assert not result.normality.passed
    rng = np.random.default_rng(4)
    ok = paired_t_test(rng.normal(0.3, 1.0, 60), np.zeros(60))
    assert ok.normality is not None
    assert ok.normality.passed


def test_the_paired_t_test_has_no_normality_check_below_20_pairs() -> None:
    a, b = _skewed_pairs(19)
    assert paired_t_test(a, b).normality is None


def test_tost_of_pairs_carries_the_normality_of_the_differences() -> None:
    a, b = _skewed_pairs(60)
    paired = tost(a, b, 2.0, paired=True)
    assert paired.normality == normality_check(a - b)
    assert paired.normality is not None
    assert not paired.normality.passed
    assert tost(a, b, 2.0).normality is None
    assert tost(a[:19], b[:19], 2.0, paired=True).normality is None
