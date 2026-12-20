import math
import warnings
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

from statsx import prevalence as module
from statsx.errors import UnfittableInput
from statsx.prevalence import (
    PARAMETERS,
    BoundaryEstimateWarning,
    HuiWalterResult,
    TruncatedEstimateWarning,
    TwoTests,
    ValidationSample,
    WeakIdentificationWarning,
    hui_walter,
    rogan_gladen,
)
from statsx.proportion import proportion_interval
from statsx.reliability import SmallSampleWarning

Floats = npt.NDArray[np.float64]
Z95 = NormalDist().inv_cdf(0.975)

# Hui and Walter (1980), table 1: Mantoux (test 1) and Tine (test 2) tuberculin tests in a
# school district and in a sanatorium.
SCHOOL = TwoTests(both_positive=14, first_only=4, second_only=9, both_negative=528)
SANATORIUM = TwoTests(both_positive=887, first_only=31, second_only=37, both_negative=367)
# A pair of tables whose closed solution has a specificity above 1.
EDGE = (TwoTests(30, 0, 5, 165), TwoTests(120, 10, 3, 67))


def _values(result: HuiWalterResult) -> Floats:
    """Return the six estimates in the order of ``PARAMETERS``."""
    return np.array(
        [
            result.sensitivity[0].estimate,
            result.specificity[0].estimate,
            result.sensitivity[1].estimate,
            result.specificity[1].estimate,
            result.prevalence[0].estimate,
            result.prevalence[1].estimate,
        ]
    )


def _cell_chances(theta: Floats) -> Floats:
    """Return the cell chances of both populations, written out cell by cell."""
    se1, sp1, se2, sp2 = (float(v) for v in theta[:4])
    rows = [
        [
            p * se1 * se2 + (1 - p) * (1 - sp1) * (1 - sp2),
            p * se1 * (1 - se2) + (1 - p) * (1 - sp1) * sp2,
            p * (1 - se1) * se2 + (1 - p) * sp1 * (1 - sp2),
            p * (1 - se1) * (1 - se2) + (1 - p) * sp1 * sp2,
        ]
        for p in (float(theta[4]), float(theta[5]))
    ]
    return np.array(rows)


def _log_likelihood(counts: Floats, theta: Floats) -> float:
    chances = _cell_chances(theta)
    with np.errstate(divide="ignore"):
        return float(np.sum(counts[counts > 0] * np.log(chances[counts > 0])))


def _counts(first: TwoTests, second: TwoTests) -> Floats:
    return np.array([first.cells(), second.cells()], dtype=np.float64)


def _table(counts: Sequence[int] | npt.NDArray[np.int64]) -> TwoTests:
    both_positive, first_only, second_only, both_negative = (int(c) for c in counts)
    return TwoTests(both_positive, first_only, second_only, both_negative)


def _sample(theta: Floats, people: tuple[int, int], rng: np.random.Generator) -> list[TwoTests]:
    chances = _cell_chances(theta)
    return [_table(rng.multinomial(n, chances[g])) for g, n in enumerate(people)]


# --- Rogan-Gladen ---------------------------------------------------------------------------


def test_the_corrected_prevalence_matches_a_value_computed_by_hand() -> None:
    # AP = 120/1000 = 0.12, J = 0.90 + 0.95 - 1 = 0.85, P = (0.12 - 0.05) / 0.85 = 0.0823529.
    result = rogan_gladen(120, 1000, sensitivity=0.90, specificity=0.95)
    assert result.prevalence.estimate == pytest.approx(0.0823529, abs=5e-8)
    assert result.raw == result.prevalence.estimate
    assert not result.truncated
    # sqrt(0.12 * 0.88 / 1000) / 0.85 = 0.0120896.
    assert result.standard_error == pytest.approx(0.0120896, abs=5e-8)
    assert (result.sensitivity, result.specificity, result.prevalence.n) == (0.90, 0.95, 1000)


def test_with_known_accuracy_the_interval_is_that_of_the_share_put_through_the_formula() -> None:
    result = rogan_gladen(120, 1000, sensitivity=0.90, specificity=0.95, method="clopper_pearson")
    share = proportion_interval(120, 1000, method="clopper_pearson")
    assert result.apparent == share
    assert result.prevalence.interval.lower == pytest.approx((share.interval.lower - 0.05) / 0.85)
    assert result.prevalence.interval.upper == pytest.approx((share.interval.upper - 0.05) / 0.85)
    assert "taken as known" in result.prevalence.assumption


def test_a_perfect_test_gives_back_the_share_of_positives() -> None:
    result = rogan_gladen(37, 200, sensitivity=1.0, specificity=1.0)
    assert result.prevalence.estimate == pytest.approx(37 / 200)
    assert result.prevalence.interval.lower == pytest.approx(result.apparent.interval.lower)
    assert result.prevalence.interval.upper == pytest.approx(result.apparent.interval.upper)


def test_validation_samples_add_their_variance_computed_by_hand() -> None:
    # By hand, with P 0.0823529, sensitivity 90/100, specificity 190/200 and J 0.85: the
    # three terms are 0.0001056 (share), 0.0000061038 (sensitivity) and 0.00019999
    # (specificity). Their sum over 0.7225 is 0.000431412, and its root is 0.0207705.
    result = rogan_gladen(
        120, 1000, sensitivity=ValidationSample(90, 100), specificity=ValidationSample(190, 200)
    )
    assert result.standard_error == pytest.approx(0.0207705, abs=5e-7)
    interval = result.prevalence.interval
    assert interval.lower == pytest.approx(0.0823529 - Z95 * 0.0207705, abs=5e-6)
    assert interval.upper == pytest.approx(0.0823529 + Z95 * 0.0207705, abs=5e-6)
    assert "validation samples" in result.prevalence.assumption


def test_one_known_value_adds_no_variance() -> None:
    both = rogan_gladen(
        120, 1000, sensitivity=ValidationSample(90, 100), specificity=ValidationSample(190, 200)
    )
    one = rogan_gladen(120, 1000, sensitivity=0.9, specificity=ValidationSample(190, 200))
    p = one.raw
    gap = both.standard_error**2 - one.standard_error**2
    assert gap == pytest.approx(p * p * 0.9 * 0.1 / 100 / 0.85**2)


def test_the_variance_is_the_variance_of_simulated_estimates() -> None:
    rng = np.random.default_rng(3)
    p, se, sp, n, n_se, n_sp = 0.3, 0.85, 0.9, 800, 150, 250
    share = rng.binomial(n, p * se + (1 - p) * (1 - sp), 200_000) / n
    se_hat = rng.binomial(n_se, se, 200_000) / n_se
    sp_hat = rng.binomial(n_sp, sp, 200_000) / n_sp
    simulated = (share + sp_hat - 1) / (se_hat + sp_hat - 1)
    result = rogan_gladen(
        round(n * (p * se + (1 - p) * (1 - sp))),
        n,
        sensitivity=ValidationSample(round(n_se * se), n_se),
        specificity=ValidationSample(n_sp * 9 // 10, n_sp),
    )
    assert float(simulated.std()) == pytest.approx(result.standard_error, rel=0.03)


def test_a_share_below_the_false_positive_rate_gives_zero_and_a_warning() -> None:
    # AP = 0.03 < 1 - Sp = 0.05: the formula gives (0.03 - 0.05) / 0.85 = -0.0235294.
    with pytest.warns(TruncatedEstimateWarning, match="set to 0"):
        result = rogan_gladen(3, 100, sensitivity=0.90, specificity=0.95)
    assert result.raw == pytest.approx(-0.0235294, abs=5e-8)
    assert result.truncated
    assert result.prevalence.estimate == 0.0
    assert result.prevalence.interval.lower == 0.0
    assert result.prevalence.interval.upper == pytest.approx(
        (proportion_interval(3, 100).interval.upper - 0.05) / 0.85
    )


def test_a_share_above_the_sensitivity_gives_one_and_a_warning() -> None:
    with pytest.warns(TruncatedEstimateWarning, match="set to 1"):
        result = rogan_gladen(93, 100, sensitivity=0.90, specificity=0.95)
    assert result.raw == pytest.approx((0.93 - 0.05) / 0.85)
    assert (result.prevalence.estimate, result.prevalence.interval.upper) == (1.0, 1.0)
    assert result.prevalence.interval.lower < 1.0


def test_an_interval_with_no_point_in_the_range_is_refused() -> None:
    # 1% positive of 5000 people cannot come from a test with 5% false positives.
    with pytest.raises(UnfittableInput, match="contradicts"):
        rogan_gladen(50, 5000, sensitivity=0.90, specificity=0.95)
    with pytest.raises(UnfittableInput, match="contradicts"):
        rogan_gladen(
            4990,
            5000,
            sensitivity=ValidationSample(450, 500),
            specificity=ValidationSample(475, 500),
        )


def test_a_test_no_better_than_chance_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="above 1"):
        rogan_gladen(10, 100, sensitivity=0.5, specificity=0.5)
    with pytest.raises(UnfittableInput, match="above 1"):
        rogan_gladen(10, 100, sensitivity=ValidationSample(3, 10), specificity=0.6)


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError, match="sensitivity"):
        rogan_gladen(10, 100, sensitivity=1.2, specificity=0.9)
    with pytest.raises(ValueError, match="specificity"):
        rogan_gladen(10, 100, sensitivity=0.9, specificity=-0.1)
    with pytest.raises(ValueError, match="integer counts"):
        rogan_gladen(101, 100, sensitivity=0.9, specificity=0.9)
    with pytest.raises(ValueError, match="level"):
        rogan_gladen(10, 100, sensitivity=0.9, specificity=0.9, level=1.0)
    with pytest.raises(UnfittableInput):
        ValidationSample(11, 10)
    with pytest.raises(UnfittableInput):
        ValidationSample(0, 0)


def rogan_gladen_coverage(  # noqa: PLR0913 (the settings of one simulation)
    prevalence: float,
    sensitivity: float,
    specificity: float,
    people: tuple[int, int, int],
    *,
    n_samples: int,
    seed: int = 0,
) -> tuple[float, float]:
    """Return the coverage of the interval with validation samples, and the share refused.

    ``people`` is the number tested, then the two validation sample sizes.
    """
    rng = np.random.default_rng(seed)
    n, n_se, n_sp = people
    share = prevalence * sensitivity + (1 - prevalence) * (1 - specificity)
    inside = refused = 0
    for _ in range(n_samples):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = rogan_gladen(
                    int(rng.binomial(n, share)),
                    n,
                    sensitivity=ValidationSample(int(rng.binomial(n_se, sensitivity)), n_se),
                    specificity=ValidationSample(int(rng.binomial(n_sp, specificity)), n_sp),
                )
        except UnfittableInput:
            refused += 1
            continue
        inside += result.prevalence.interval.contains(prevalence)
    return inside / max(1, n_samples - refused), refused / n_samples


def test_the_interval_with_validation_samples_covers_near_its_level_in_large_samples() -> None:
    coverage, refused = rogan_gladen_coverage(0.2, 0.9, 0.95, (1000, 200, 400), n_samples=600)
    assert refused == 0.0
    assert 0.92 <= coverage <= 0.975


def test_with_known_accuracy_the_coverage_is_that_of_the_interval_of_the_share() -> None:
    p, se, sp, n = 0.15, 0.8, 0.9, 300
    share = p * se + (1 - p) * (1 - sp)
    for positives in range(0, n + 1, 7):
        of_share = proportion_interval(positives, n).interval
        low, high = of_share.lower, of_share.upper
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                interval = rogan_gladen(positives, n, sensitivity=se, specificity=sp)
        except UnfittableInput:
            assert not low <= share <= high
            continue
        assert interval.prevalence.interval.contains(p) == (low <= share <= high)


# --- Hui-Walter -----------------------------------------------------------------------------


def test_the_tuberculosis_example_gives_the_published_estimates_and_standard_errors() -> None:
    # Hui and Walter (1980) report error rates: alpha = 1 - specificity, beta = 1 - sensitivity.
    result = hui_walter(SCHOOL, SANATORIUM)
    published = np.array([1 - 0.0339, 1 - 0.0067, 1 - 0.0312, 1 - 0.0159, 0.0268, 0.7168])
    errors = np.array([0.0069, 0.0038, 0.0062, 0.0056, 0.0071, 0.0128])
    assert _values(result) == pytest.approx(published, abs=5e-5)
    assert np.sqrt(np.diag(result.covariance)) == pytest.approx(errors, abs=5e-5)
    assert result.at_boundary == ()
    assert result.identified
    assert result.deviance == pytest.approx(0.0, abs=1e-9)
    assert (result.n_starts, result.iterations) == (1, 0)
    assert (result.sensitivity[0].n, result.prevalence[0].n, result.prevalence[1].n) == (
        1877,
        555,
        1322,
    )


def test_the_intervals_are_the_estimate_plus_and_minus_z_standard_errors() -> None:
    result = hui_walter(SCHOOL, SANATORIUM, level=0.9)
    z = NormalDist().inv_cdf(0.95)
    errors = np.sqrt(np.diag(result.covariance))
    estimate = result.prevalence[1]
    assert estimate.interval.lower == pytest.approx(estimate.estimate - z * errors[5])
    assert estimate.interval.upper == pytest.approx(estimate.estimate + z * errors[5])
    assert estimate.interval.level == 0.9
    # The specificity of test 1 is 0.9933 -/+ 1.645 * 0.0038: the upper end stays at 0.9996.
    assert result.specificity[0].interval.upper <= 1.0


def test_an_interior_estimate_gives_back_the_observed_shares() -> None:
    result = hui_walter(SCHOOL, SANATORIUM)
    counts = _counts(SCHOOL, SANATORIUM)
    assert _cell_chances(_values(result)) == pytest.approx(
        counts / counts.sum(axis=1, keepdims=True), abs=1e-12
    )
    assert result.log_likelihood == pytest.approx(_log_likelihood(counts, _values(result)))


def test_the_mirror_solution_has_the_same_likelihood_and_the_first_test_decides() -> None:
    result = hui_walter(SCHOOL, SANATORIUM)
    theta, mirror = _values(result), np.array(result.mirror)
    assert mirror == pytest.approx(1 - theta[[1, 0, 3, 2, 4, 5]])
    counts = _counts(SCHOOL, SANATORIUM)
    assert _log_likelihood(counts, mirror) == pytest.approx(_log_likelihood(counts, theta))
    assert theta[0] + theta[1] > 1 > mirror[0] + mirror[1]


def test_the_search_from_many_starts_ends_at_the_closed_solution() -> None:
    counts = _counts(SCHOOL, SANATORIUM)
    starts = np.random.default_rng(5).uniform(0.05, 0.95, size=(40, 6))
    near = module._em(counts, starts)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    searches = [module._scoring(counts, row) for row in near]  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert all(ended for _, _, ended in searches)
    ends = module._first_test_informative(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        np.array([end for end, _, _ in searches])
    )
    assert np.abs(ends - _values(hui_walter(SCHOOL, SANATORIUM))).max() < 1e-8


def test_an_em_step_never_lowers_the_likelihood(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_EM_ITERATIONS", 1)
    counts = _counts(*EDGE)
    theta = np.random.default_rng(6).uniform(0.05, 0.95, size=(1, 6))
    previous = -math.inf
    for _ in range(30):
        value = _log_likelihood(counts, theta[0])
        assert value >= previous - 1e-10
        previous = value
        theta = module._em(counts, theta)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


def test_the_standard_errors_match_the_curvature_of_the_log_likelihood() -> None:
    # Second route: the Hessian by central differences of a log-likelihood written cell by cell.
    result = hui_walter(SCHOOL, SANATORIUM)
    counts, theta, h = _counts(SCHOOL, SANATORIUM), _values(result), 1e-4
    hessian = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            total = 0.0
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                moved = theta.copy()
                moved[i] += si * h
                moved[j] += sj * h
                total += si * sj * _log_likelihood(counts, moved)
            hessian[i, j] = total / (4 * h * h)
    assert np.linalg.inv(-hessian) == pytest.approx(result.covariance, rel=2e-3, abs=1e-9)


# scipy.optimize.minimize (L-BFGS-B, bounds [0, 1], best of 40 starts) on the same likelihood.
# scipy is not a dependency: the values are stored here.
SCIPY_EDGE = (0.99128065, 1.0, 0.9375, 0.972, 0.15131941, 0.65571743)
SCIPY_EDGE_LOG_LIKELIHOOD = -286.3797769


def test_a_maximum_on_the_edge_matches_a_bounded_optimiser() -> None:
    with pytest.warns(BoundaryEstimateWarning, match="specificity_1"):
        result = hui_walter(*EDGE)
    assert _values(result) == pytest.approx(np.array(SCIPY_EDGE), abs=2e-6)
    assert result.log_likelihood == pytest.approx(SCIPY_EDGE_LOG_LIKELIHOOD, abs=1e-6)
    assert result.at_boundary == ("specificity_1",)
    assert result.deviance > 1.0
    assert result.n_starts == 51
    assert result.n_starts_at_maximum == result.n_starts


def test_an_estimate_on_the_edge_has_no_interval() -> None:
    with pytest.warns(BoundaryEstimateWarning):
        result = hui_walter(*EDGE)
    assert bool(np.all(np.isnan(result.covariance)))
    for estimate in (*result.sensitivity, *result.specificity, *result.prevalence):
        assert math.isnan(estimate.interval.lower)
        assert math.isnan(estimate.interval.upper)
        assert 0.0 <= estimate.estimate <= 1.0


def test_no_random_point_has_a_higher_likelihood_than_the_estimate() -> None:
    rng = np.random.default_rng(11)
    for tables in ((SCHOOL, SANATORIUM), EDGE):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = hui_walter(*tables)
        counts = _counts(*tables)
        theta = _values(result)
        near = np.clip(theta + rng.normal(0, 0.02, size=(4000, 6)), 0, 1)
        far = rng.uniform(0, 1, size=(4000, 6))
        best = max(_log_likelihood(counts, point) for point in np.vstack([near, far]))
        assert best <= result.log_likelihood + 1e-9


def test_a_large_simulated_sample_gives_back_the_parameters() -> None:
    truth = np.array([0.85, 0.92, 0.75, 0.97, 0.15, 0.6])
    first, second = _sample(truth, (40_000, 40_000), np.random.default_rng(2))
    result = hui_walter(first, second)
    assert _values(result) == pytest.approx(truth, abs=0.015)
    for estimate, value in zip(
        (
            result.sensitivity[0],
            result.specificity[0],
            result.sensitivity[1],
            result.specificity[1],
            *result.prevalence,
        ),
        truth,
        strict=True,
    ):
        assert estimate.interval.contains(float(value))
        assert estimate.interval.upper - estimate.interval.lower < 0.04


def test_expected_counts_give_back_the_parameters_exactly() -> None:
    # Whole counts that are exactly the expected ones for these parameters and 10000 people.
    truth = np.array([0.9, 0.8, 0.7, 0.9, 0.2, 0.5])
    expected = _cell_chances(truth) * 10_000
    assert expected == pytest.approx(np.round(expected), abs=1e-9)
    tables = [_table([round(float(c)) for c in row]) for row in expected]
    assert _values(hui_walter(*tables)) == pytest.approx(truth, abs=1e-10)


def test_swapping_the_populations_or_the_tests_swaps_the_estimates() -> None:
    base = _values(hui_walter(SCHOOL, SANATORIUM))
    assert _values(hui_walter(SANATORIUM, SCHOOL)) == pytest.approx(base[[0, 1, 2, 3, 5, 4]])
    swapped = [TwoTests(t.both_positive, t.second_only, t.first_only, t.both_negative)
               for t in (SCHOOL, SANATORIUM)]  # fmt: skip
    assert _values(hui_walter(*swapped)) == pytest.approx(base[[2, 3, 0, 1, 4, 5]])


def test_a_second_test_with_reversed_results_gets_one_minus_its_accuracy() -> None:
    # Only test 1 decides between the mirror solutions, so test 2 can be below chance.
    reversed_tables = [
        TwoTests(t.first_only, t.both_positive, t.both_negative, t.second_only)
        for t in (SCHOOL, SANATORIUM)
    ]
    base = _values(hui_walter(SCHOOL, SANATORIUM))
    result = _values(hui_walter(*reversed_tables))
    assert result[[0, 1, 4, 5]] == pytest.approx(base[[0, 1, 4, 5]])
    assert result[2:4] == pytest.approx(1 - base[2:4])


def test_nearly_equal_prevalences_give_a_warning_and_wide_intervals() -> None:
    truth = np.array([0.9, 0.9, 0.8, 0.95, 0.30, 0.33])
    first, second = _sample(truth, (500, 500), np.random.default_rng(8))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = hui_walter(first, second)
    kinds = {w.category for w in caught}
    assert kinds & {WeakIdentificationWarning, BoundaryEstimateWarning}
    if not result.at_boundary:
        gap = result.prevalence[0].interval
        assert gap.upper - gap.lower > 0.2


def test_the_same_share_of_positives_in_both_populations_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="test 1 has the same share"):
        hui_walter(TwoTests(20, 10, 5, 65), TwoTests(40, 20, 30, 110))
    with pytest.raises(UnfittableInput, match="same share"):
        hui_walter(TwoTests(20, 10, 5, 65), TwoTests(20, 10, 5, 65))
    with pytest.raises(UnfittableInput, match="test 2 has the same share"):
        hui_walter(TwoTests(20, 10, 5, 65), TwoTests(10, 50, 40, 100))


def test_bad_tables_and_settings_are_refused() -> None:
    with pytest.raises(UnfittableInput, match="whole number"):
        TwoTests(1, 2, -1, 4)
    with pytest.raises(UnfittableInput, match="whole number"):
        TwoTests(1, 2, 2.5, 4)  # pyright: ignore[reportArgumentType]
    with pytest.raises(UnfittableInput, match="at least one person"):
        hui_walter(TwoTests(0, 0, 0, 0), SANATORIUM)
    with pytest.raises(ValueError, match="level"):
        hui_walter(SCHOOL, SANATORIUM, level=0.0)
    with pytest.raises(ValueError, match="n_starts"):
        hui_walter(SCHOOL, SANATORIUM, n_starts=0)


def test_a_small_population_gives_a_warning() -> None:
    with pytest.warns(SmallSampleWarning, match="under 100"):
        hui_walter(TwoTests(8, 3, 2, 47), TwoTests(45, 5, 6, 14))


def test_the_parameter_names_are_in_the_order_of_the_covariance() -> None:
    assert PARAMETERS == (
        "sensitivity_1",
        "specificity_1",
        "sensitivity_2",
        "specificity_2",
        "prevalence_1",
        "prevalence_2",
    )
    assert hui_walter(SCHOOL, SANATORIUM).covariance.shape == (6, 6)


def hui_walter_coverage(
    truth: Floats, people: tuple[int, int], *, n_samples: int, seed: int = 0
) -> tuple[Floats, float, float, float]:
    """Return the coverage of the six intervals over the samples that have one.

    Also the share of samples with an estimate on the edge, the share with a
    ``WeakIdentificationWarning`` and the share refused. Samples on the edge and refused
    samples have no interval and are left out of the coverage.
    """
    rng = np.random.default_rng(seed)
    inside = np.zeros(6)
    with_interval = edge = weak = refused = 0
    for _ in range(n_samples):
        first, second = _sample(truth, people, rng)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = hui_walter(first, second, n_starts=10)
        except UnfittableInput:
            refused += 1
            continue
        weak += any(w.category is WeakIdentificationWarning for w in caught)
        if result.at_boundary or not result.identified:
            edge += bool(result.at_boundary)
            continue
        with_interval += 1
        estimates = (
            result.sensitivity[0],
            result.specificity[0],
            result.sensitivity[1],
            result.specificity[1],
            *result.prevalence,
        )
        inside += [e.interval.contains(float(v)) for e, v in zip(estimates, truth, strict=True)]
    return (
        inside / max(1, with_interval),
        edge / n_samples,
        weak / n_samples,
        refused / n_samples,
    )


def test_the_intervals_cover_near_their_level_with_large_samples_and_apart_prevalences() -> None:
    truth = np.array([0.9, 0.9, 0.8, 0.95, 0.1, 0.6])
    coverage, edge, _, refused = hui_walter_coverage(truth, (1000, 1000), n_samples=300)
    assert refused == 0.0
    assert edge < 0.05
    assert bool(np.all((coverage >= 0.90) & (coverage <= 0.99)))
