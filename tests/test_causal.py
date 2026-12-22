"""E-value and the effect on compliers (CS-1, CS-2)."""

import math

import numpy as np
import numpy.typing as npt
import pytest

from statsx.causal import CausalCheckError, ComplierEffect, complier_effect, e_value

Floats = npt.NDArray[np.float64]


def test_the_e_value_of_the_example_of_vanderweele_and_ding() -> None:
    # RR 3.9 (1.8, 8.7): E-value 7.26 for the estimate and 3.0 for the limit (paper, 2017).
    got = e_value(3.9, 1.8, 8.7)
    assert got.e_value == pytest.approx(3.9 + math.sqrt(3.9 * 2.9))
    assert got.e_value == pytest.approx(7.26, abs=0.01)
    assert got.e_value_limit == pytest.approx(3.0, abs=1e-12)
    assert got.risk_ratio_limit == 1.8


def test_a_ratio_below_one_is_inverted_and_the_limit_is_the_upper_end() -> None:
    low = e_value(0.5, 0.2, 0.8)
    high = e_value(2.0, 1.25, 5.0)
    assert low.e_value == pytest.approx(high.e_value)
    assert low.e_value_limit == pytest.approx(high.e_value_limit)
    assert low.risk_ratio_limit == 0.8


def test_an_interval_that_holds_one_needs_no_confounder() -> None:
    got = e_value(1.6, 0.9, 2.8)
    assert got.e_value_limit == 1.0
    assert got.risk_ratio_limit == 1.0
    assert got.e_value > 1.0


def test_no_effect_has_an_e_value_of_one() -> None:
    assert e_value(1.0, 0.8, 1.25).e_value == 1.0


def test_odds_ratios_hazard_ratios_and_mean_differences_become_risk_ratios() -> None:
    assert e_value(4.0, 2.0, 8.0).risk_ratio == 4.0
    assert e_value(4.0, 2.0, 8.0, scale="odds_ratio", common_outcome=True).risk_ratio == 2.0
    assert e_value(4.0, 2.0, 8.0, scale="odds_ratio").risk_ratio == 4.0
    hr = e_value(0.8, 0.7, 0.9, scale="hazard_ratio", common_outcome=True)
    assert hr.risk_ratio == pytest.approx(0.8567725783432878, abs=1e-12)
    d = e_value(0.5, 0.3, 0.7, scale="standardised_mean_difference")
    assert d.risk_ratio == pytest.approx(math.exp(0.91 * 0.5))
    assert d.e_value == pytest.approx(2.529, abs=1e-3)


def test_a_confounder_of_exactly_the_e_value_removes_the_estimate() -> None:
    # Ding and VanderWeele bound: observed RR <= RR_EU * RR_UD / (RR_EU + RR_UD - 1). At the
    # E-value, with both equal, the bound is the observed RR.
    got = e_value(2.5, 1.5, 4.1)
    e = got.e_value
    assert e * e / (2.0 * e - 1.0) == pytest.approx(2.5)


def test_bad_input_to_the_e_value_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        e_value(float("nan"), 1.0, 2.0)
    with pytest.raises(ValueError, match="lower <= estimate <= upper"):
        e_value(3.0, 3.5, 4.0)
    with pytest.raises(ValueError, match="above 0"):
        e_value(1.5, 0.0, 2.0)
    with pytest.raises(ValueError, match="scale"):
        e_value(1.5, 1.0, 2.0, scale="difference")  # type: ignore[arg-type]
    assert e_value(-0.2, -0.5, 0.1, scale="standardised_mean_difference").e_value_limit == 1.0


def _trial(
    rng: np.random.Generator, n: int, compliers: float, effect: float = 2.0
) -> tuple[Floats, Floats, Floats]:
    z = (rng.uniform(size=n) < 0.5).astype(np.float64)
    kind = rng.uniform(size=n)
    always = kind < 0.1
    complier = (kind >= 0.1) & (kind < 0.1 + compliers)
    d = np.where(always, 1.0, np.where(complier, z, 0.0))
    # always-takers have a different effect, so a comparison of takers with the rest is biased
    y = 1.0 + np.where(always, 6.0, np.where(complier, effect, 0.0)) * d + rng.normal(size=n)
    y = y + np.where(always, 2.0, 0.0)
    return y, z, d


def _covers(got: ComplierEffect, value: float) -> bool:
    if got.kind == "all":
        return True
    inside = got.lower <= value <= got.upper
    return inside if got.kind == "interval" else not (got.lower < value < got.upper)


def test_the_estimate_is_the_wald_ratio_and_the_shares_are_the_arm_differences() -> None:
    rng = np.random.default_rng(1)
    y, z, d = _trial(rng, 40000, 0.6)
    got = complier_effect(y, z, d)
    itt = y[z == 1].mean() - y[z == 0].mean()
    first = d[z == 1].mean() - d[z == 0].mean()
    assert got.estimate == pytest.approx(itt / first, rel=1e-12)
    assert got.estimate == pytest.approx(2.0, abs=0.15)
    assert got.compliers == pytest.approx(0.6, abs=0.02)
    assert got.always_takers == pytest.approx(0.1, abs=0.02)
    assert got.never_takers == pytest.approx(0.3, abs=0.02)
    assert got.kind == "interval"
    assert got.lower < 2.0 < got.upper
    assert got.reason == ""


def test_the_comparison_of_takers_with_the_rest_is_biased_where_the_complier_effect_is_not() -> (
    None
):
    rng = np.random.default_rng(2)
    y, z, d = _trial(rng, 80000, 0.6)
    naive = y[d == 1].mean() - y[d == 0].mean()
    assert abs(naive - 2.0) > 1.0
    assert abs(complier_effect(y, z, d).estimate - 2.0) < 0.15  # type: ignore[operator]


def test_the_set_holds_its_level_with_a_strong_first_stage() -> None:
    rng = np.random.default_rng(3)
    runs, hits = 500, 0
    for _ in range(runs):
        y, z, d = _trial(rng, 600, 0.5)
        hits += _covers(complier_effect(y, z, d, level=0.9), 2.0)
    assert hits / runs == pytest.approx(0.9, abs=0.04)


def test_the_set_holds_its_level_when_the_first_stage_is_weak_and_no_point_is_given() -> None:
    rng = np.random.default_rng(4)
    runs, hits, points, unbounded = 600, 0, 0, 0
    for _ in range(runs):
        y, z, d = _trial(rng, 400, 0.04)
        got = complier_effect(y, z, d, level=0.9)
        hits += _covers(got, 2.0)
        points += got.estimate is not None
        unbounded += got.kind != "interval"
    assert hits / runs == pytest.approx(0.9, abs=0.04)
    assert points / runs < 0.2
    assert unbounded / runs > 0.5


def test_a_weak_first_stage_gives_no_point_estimate_and_says_why() -> None:
    rng = np.random.default_rng(5)
    y, z, d = _trial(rng, 300, 0.02)
    got = complier_effect(y, z, d)
    assert got.estimate is None
    assert "first stage F" in got.reason
    assert got.first_stage_f < 10.0
    forced = complier_effect(y, z, d, min_first_stage_f=0.0)
    assert forced.estimate is not None or forced.first_stage == 0.0


def test_a_set_with_two_rays_excludes_the_middle_and_every_value_is_possible_with_no_signal() -> (
    None
):
    rng = np.random.default_rng(6)
    z = np.r_[np.ones(50), np.zeros(50)]
    d = rng.integers(0, 2, 100).astype(np.float64)
    y = rng.normal(size=100)
    got = complier_effect(y, z, d, level=0.99)
    assert got.kind in ("outside", "all")
    assert got.estimate is None
    if got.kind == "outside":
        assert got.lower < got.upper


def test_bad_input_to_the_complier_effect_is_refused() -> None:
    rng = np.random.default_rng(7)
    y, z, d = _trial(rng, 200, 0.5)
    with pytest.raises(ValueError, match="0 \\(control\\) and 1"):
        complier_effect(y, z + 1.0, d)
    with pytest.raises(ValueError, match="at least 10"):
        complier_effect(y[:15], np.r_[np.ones(3), np.zeros(12)], d[:15])
    with pytest.raises(ValueError, match="one value per unit"):
        complier_effect(y, z[:10], d)
    with pytest.raises(ValueError, match="finite"):
        complier_effect(np.append(y[:-1], np.nan), z, d)
    with pytest.raises(ValueError, match="level"):
        complier_effect(y, z, d, level=1.5)
    with pytest.raises(CausalCheckError, match="defiers"):
        complier_effect(y, 1.0 - z, d)
