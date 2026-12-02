import math
import warnings
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

from statsx import meta as module
from statsx.accuracy import TwoByTwo
from statsx.errors import UnfittableInput
from statsx.meta import (
    FEW_STUDIES,
    BoundaryCovarianceWarning,
    ContinuityCorrectionWarning,
    FewStudiesWarning,
    Method,
    PooledAccuracy,
    pool_accuracy,
)

Floats = npt.NDArray[np.float64]
Z95 = NormalDist().inv_cdf(0.975)
Rows = list[tuple[int, int, int, int]]

# AUDIT-C data of the R package mada (data/AuditC.rda, 14 studies), as TP, FN, FP, TN.
AUDIT_C: Rows = [
    (47, 9, 101, 738),
    (126, 51, 272, 1543),
    (19, 10, 12, 192),
    (36, 3, 78, 276),
    (130, 19, 211, 959),
    (84, 2, 68, 89),
    (68, 0, 112, 423),
    (752, 0, 3226, 2977),
    (59, 5, 55, 136),
    (142, 50, 571, 2788),
    (137, 24, 107, 358),
    (57, 3, 103, 437),
    (34, 1, 21, 56),
    (152, 51, 88, 264),
]
# Five simulated studies whose maximum has a correlation of -1.
EDGE: Rows = [
    (50, 12, 31, 152),
    (36, 2, 21, 165),
    (139, 26, 36, 128),
    (235, 48, 7, 115),
    (194, 35, 5, 45),
]


def _studies(rows: Rows) -> list[TwoByTwo]:
    return [
        TwoByTwo(true_positives=tp, false_negatives=fn, false_positives=fp, true_negatives=tn)
        for tp, fn, fp, tn in rows
    ]


def _quiet(rows: Rows, **settings: object) -> PooledAccuracy:
    """Return the fit with its warnings hidden."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pool_accuracy(_studies(rows), **settings)  # type: ignore[arg-type]


def _logits(rows: Rows, corrected: set[int]) -> tuple[Floats, Floats]:
    """Return the logits and variances, with 0.5 added to the studies in ``corrected``."""
    values: list[list[float]] = []
    variances: list[list[float]] = []
    for position, row in enumerate(rows):
        tp, fn, fp, tn = (cell + (0.5 if position in corrected else 0.0) for cell in row)
        values.append([math.log(tp / fn), math.log(tn / fp)])
        variances.append([1 / tp + 1 / fn, 1 / tn + 1 / fp])
    return np.array(values), np.array(variances)


def _log_likelihood(values: Floats, variances: Floats, between: Floats, method: Method) -> float:
    """Return the log-likelihood with the mean maximised out, written study by study."""
    inverses = [np.linalg.inv(between + np.diag(v)) for v in variances]
    total = np.sum(inverses, axis=0)
    mean = np.linalg.solve(total, np.sum([w @ y for w, y in zip(inverses, values, strict=True)], 0))
    result = -len(values) * math.log(2 * math.pi)
    for inverse, y in zip(inverses, values, strict=True):
        result += 0.5 * math.log(float(np.linalg.det(inverse)))
        result -= 0.5 * float((y - mean) @ inverse @ (y - mean))
    if method == "reml":
        result += math.log(2 * math.pi) - 0.5 * math.log(float(np.linalg.det(total)))
    return result


def _equal_variance_rows() -> Rows:
    """Return 8 studies that all have the same two within-study variances.

    80/20 and 20/80 have the same ``1/a + 1/b``, and so have 90/10 and 10/90.
    """
    high_sens = [True, True, True, False, False, True, True, False]
    high_spec = [True, False, True, True, False, True, True, True]
    return [
        ((80, 20) if a else (20, 80)) + ((10, 90) if b else (90, 10))
        for a, b in zip(high_sens, high_spec, strict=True)
    ]


def test_the_audit_c_example_gives_the_estimates_of_the_mada_vignette() -> None:
    # summary(reitsma(AuditC)) in the mada vignette: REML, 0.5 added to all studies. mada
    # models the false positive rate, so its second mean and its correlation change sign.
    result = _quiet(AUDIT_C, corrected_studies="all_if_any")
    errors = np.sqrt(np.diag(result.logit_covariance))
    assert result.logit_mean[0] == pytest.approx(2.0997, abs=5e-5)
    assert -result.logit_mean[1] == pytest.approx(-1.2637, abs=5e-5)
    assert errors[0] == pytest.approx(0.338, abs=5e-4)
    assert errors[1] == pytest.approx(0.174, abs=5e-4)
    assert result.sensitivity.estimate == pytest.approx(0.891, abs=5e-4)
    assert result.sensitivity.interval.lower == pytest.approx(0.808, abs=5e-4)
    assert result.sensitivity.interval.upper == pytest.approx(0.941, abs=5e-4)
    assert 1 - result.specificity.estimate == pytest.approx(0.220, abs=5e-4)
    assert 1 - result.specificity.interval.upper == pytest.approx(0.167, abs=5e-4)
    assert 1 - result.specificity.interval.lower == pytest.approx(0.285, abs=5e-4)
    assert math.sqrt(result.between.variance_sensitivity) == pytest.approx(1.175, abs=5e-4)
    assert math.sqrt(result.between.variance_specificity) == pytest.approx(0.638, abs=5e-4)
    assert -result.between.correlation == pytest.approx(0.854, abs=5e-4)
    assert result.corrected == tuple(range(14))
    assert result.at_boundary == ()


def test_the_log_likelihood_is_that_of_mada_after_its_change_of_scale() -> None:
    # mada reports the log-likelihood of the proportions: it adds the log of 1 / (p (1 - p))
    # of each observed sensitivity and false positive rate (reitsma.R). The vignette: 31.5640.
    result = _quiet(AUDIT_C, corrected_studies="all_if_any")
    values, _ = _logits(AUDIT_C, set(range(14)))
    shares = 1 / (1 + np.exp(-values))
    change = float(-np.log(shares * (1 - shares)).sum())
    assert result.log_likelihood + change == pytest.approx(31.5640, abs=5e-5)


@pytest.mark.parametrize(("method", "ddof"), [("reml", 1), ("ml", 0)])
def test_equal_within_study_variances_give_the_closed_solution(method: Method, ddof: int) -> None:
    # With the same S in every study the estimate is the covariance of the logits minus S
    # (divisor n - 1 for REML, n for ML), the mean is the plain mean and its covariance is
    # (Sigma + S) / n.
    rows = _equal_variance_rows()
    values, variances = _logits(rows, set())
    within = np.diag(variances[0])
    expected = np.cov(values.T, ddof=ddof) - within
    assert bool(np.all(np.linalg.eigvalsh(expected) > 0))

    result = _quiet(rows, method=method, level=0.9)

    assert result.between.covariance == pytest.approx(expected, abs=1e-8)
    assert result.between.correlation == pytest.approx(
        expected[0, 1] / math.sqrt(expected[0, 0] * expected[1, 1]), abs=1e-8
    )
    assert result.logit_mean == pytest.approx(values.mean(axis=0), abs=1e-10)
    assert result.logit_covariance == pytest.approx((expected + within) / 8, abs=1e-9)
    # 5 high and 3 low sensitivities of logit +/- ln 4: the mean logit is ln(4) / 4.
    centre = math.log(4) / 4
    error = math.sqrt((expected[0, 0] + 1 / 80 + 1 / 20) / 8)
    z90 = NormalDist().inv_cdf(0.95)
    assert result.sensitivity.estimate == pytest.approx(1 / (1 + math.exp(-centre)), abs=1e-10)
    assert result.sensitivity.interval.lower == pytest.approx(
        1 / (1 + math.exp(-(centre - z90 * error))), abs=1e-8
    )
    assert result.sensitivity.interval.level == 0.9
    assert result.sensitivity.n == 8
    assert result.at_boundary == ()


def test_identical_studies_give_no_between_study_variance_and_a_warning() -> None:
    rows: Rows = [(45, 5, 20, 80)] * 12
    with pytest.warns(BoundaryCovarianceWarning, match="variance_sensitivity"):
        result = pool_accuracy(_studies(rows))
    assert result.at_boundary == ("variance_sensitivity", "variance_specificity")
    assert result.between.variance_sensitivity == 0.0
    assert result.between.variance_specificity == 0.0
    assert math.isnan(result.between.correlation)
    # The pooled values are those of one study, and the variance is that of 12 studies.
    assert result.sensitivity.estimate == pytest.approx(0.9)
    assert result.specificity.estimate == pytest.approx(0.8)
    error = math.sqrt((1 / 45 + 1 / 5) / 12)
    upper = 1 / (1 + math.exp(-(math.log(9) + Z95 * error)))
    assert result.sensitivity.interval.upper == pytest.approx(upper, abs=1e-10)
    assert any("on the edge" in text for text in result.cautions)


# scipy.optimize.minimize (Nelder-Mead then BFGS over the factor of the covariance, best of
# 40 starts) on the log-likelihood written study by study. scipy is not a dependency: the
# values are stored here. Log-likelihood, variance 1, variance 2, covariance.
SECOND_OPTIMISER = {
    ("edge", "ml"): (-3.7556578718, 0.00006856, 0.17805967, -0.00349385),
    ("edge", "reml"): (-5.6484225756, 0.00012419, 0.25068286, -0.00557954),
    ("audit", "ml"): (-33.1831313753, 1.40526984, 0.37790519, -0.62253200),
    ("audit", "reml"): (-34.6074859400, 1.58450328, 0.41083728, -0.68374540),
}


@pytest.mark.parametrize(("data", "method"), sorted(SECOND_OPTIMISER))
def test_the_estimate_matches_a_second_optimiser(data: str, method: Method) -> None:
    rows = EDGE if data == "edge" else AUDIT_C
    result = _quiet(rows, method=method)
    likelihood, variance_1, variance_2, covariance = SECOND_OPTIMISER[(data, method)]
    assert result.log_likelihood == pytest.approx(likelihood, abs=1e-9)
    assert result.between.variance_sensitivity == pytest.approx(variance_1, abs=2e-7)
    assert result.between.variance_specificity == pytest.approx(variance_2, abs=2e-7)
    assert result.between.covariance[0, 1] == pytest.approx(covariance, abs=2e-7)


def test_a_correlation_on_the_edge_is_exact_and_gives_a_warning() -> None:
    with (
        pytest.warns(BoundaryCovarianceWarning, match="correlation"),
        pytest.warns(FewStudiesWarning),
    ):
        result = pool_accuracy(_studies(EDGE), method="ml")
    assert result.at_boundary == ("correlation",)
    assert result.between.correlation == -1.0
    assert float(np.linalg.det(result.between.covariance)) == pytest.approx(0.0, abs=1e-18)
    assert not math.isnan(result.sensitivity.interval.lower)


@pytest.mark.parametrize("rows", [AUDIT_C, EDGE], ids=["audit", "edge"])
@pytest.mark.parametrize("method", ["reml", "ml"])
def test_no_other_covariance_has_a_higher_likelihood(rows: Rows, method: Method) -> None:
    result = _quiet(rows, method=method)
    corrected = {i for i, row in enumerate(rows) if 0 in row}
    values, variances = _logits(rows, corrected)
    best = _log_likelihood(values, variances, result.between.covariance, method)
    assert result.log_likelihood == pytest.approx(best, abs=1e-10)

    rng = np.random.default_rng(22)
    values_of, vectors = np.linalg.eigh(result.between.covariance)
    root = vectors * np.sqrt(np.maximum(values_of, 0.0))
    for size in (1.0, 0.1, 0.01, 0.001):
        for _ in range(100):
            factor = root + size * rng.normal(size=(2, 2))
            other = _log_likelihood(values, variances, factor @ factor.T, method)
            assert other <= best + 1e-10


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_the_derivative_matches_differences_of_the_log_likelihood(method: Method) -> None:
    values, variances = _logits(EDGE, set())
    between = np.array([[0.3, -0.1], [-0.1, 0.2]])
    data = module._Logits(values, variances)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    profile = module._profile(data, between, method)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert profile.log_likelihood == pytest.approx(
        _log_likelihood(values, variances, between, method), abs=1e-11
    )
    width = 1e-6
    for (row, column), factor in (((0, 0), 1.0), ((0, 1), 2.0), ((1, 1), 1.0)):
        shift = np.zeros((2, 2))
        shift[row, column] = shift[column, row] = width
        slope = (
            _log_likelihood(values, variances, between + shift, method)
            - _log_likelihood(values, variances, between - shift, method)
        ) / (2 * width)
        assert factor * profile.gradient[row, column] == pytest.approx(slope, rel=1e-6)


def _simulate(  # noqa: PLR0913, PLR0917 (the settings of one simulation)
    rng: np.random.Generator,
    n_studies: int,
    mean: tuple[float, float],
    sd: tuple[float, float],
    correlation: float,
    people: tuple[int, int],
) -> list[TwoByTwo]:
    """Return studies drawn from the model, with binomial counts."""
    off = correlation * sd[0] * sd[1]
    between = np.array([[sd[0] ** 2, off], [off, sd[1] ** 2]])
    shares = 1 / (1 + np.exp(-rng.multivariate_normal(mean, between, size=n_studies)))
    studies: list[TwoByTwo] = []
    for share in shares:
        with_condition, without = (int(v) for v in rng.integers(people[0], people[1] + 1, 2))
        tp = int(rng.binomial(with_condition, share[0]))
        tn = int(rng.binomial(without, share[1]))
        studies.append(
            TwoByTwo(
                true_positives=tp,
                false_negatives=with_condition - tp,
                false_positives=without - tn,
                true_negatives=tn,
            )
        )
    return studies


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_many_large_simulated_studies_give_back_the_parameters(method: Method) -> None:
    rng = np.random.default_rng(5)
    studies = _simulate(rng, 400, (1.5, 2.0), (0.7, 0.8), -0.5, (1000, 3000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ContinuityCorrectionWarning)
        result = pool_accuracy(studies, method=method)
    assert result.logit_mean == pytest.approx((1.5, 2.0), abs=0.12)
    assert result.between.variance_sensitivity == pytest.approx(0.49, abs=0.1)
    assert result.between.variance_specificity == pytest.approx(0.64, abs=0.13)
    assert result.between.correlation == pytest.approx(-0.5, abs=0.1)
    assert result.sensitivity.interval.contains(1 / (1 + math.exp(-1.5)))
    assert result.specificity.interval.contains(1 / (1 + math.exp(-2.0)))


def test_ml_gives_smaller_variances_than_reml() -> None:
    reml, ml = _quiet(AUDIT_C), _quiet(AUDIT_C, method="ml")
    assert ml.between.variance_sensitivity < reml.between.variance_sensitivity
    assert ml.between.variance_specificity < reml.between.variance_specificity
    assert ml.method == "ml"
    assert "REML" in reml.sensitivity.assumption


def test_swapping_the_two_groups_swaps_sensitivity_and_specificity() -> None:
    swapped: Rows = [(tn, fp, fn, tp) for tp, fn, fp, tn in AUDIT_C]
    result, mirror = _quiet(AUDIT_C), _quiet(swapped)
    assert mirror.sensitivity.estimate == pytest.approx(result.specificity.estimate, abs=1e-8)
    assert mirror.specificity.interval.lower == pytest.approx(
        result.sensitivity.interval.lower, abs=1e-8
    )
    assert mirror.between.variance_sensitivity == pytest.approx(
        result.between.variance_specificity, abs=1e-7
    )
    assert mirror.between.correlation == pytest.approx(result.between.correlation, abs=1e-7)


def test_the_correction_goes_to_the_studies_with_a_zero_cell_only() -> None:
    with pytest.warns(ContinuityCorrectionWarning, match="2 of 14"):
        result = pool_accuracy(_studies(AUDIT_C))
    assert result.corrected == (6, 7)
    assert result.correction == 0.5
    values, variances = _logits(AUDIT_C, {6, 7})
    assert result.log_likelihood == pytest.approx(
        _log_likelihood(values, variances, result.between.covariance, "reml"), abs=1e-10
    )
    # A smaller correction gives the two studies a higher logit and a much larger variance,
    # so a smaller weight: the pooled sensitivity goes down here, not up.
    other = _quiet(AUDIT_C, correction=0.1)
    assert other.sensitivity.estimate < result.sensitivity.estimate - 0.01


def test_a_zero_cell_is_refused_without_a_correction() -> None:
    with pytest.raises(UnfittableInput, match="study 6 has a zero cell"):
        pool_accuracy(_studies(AUDIT_C), corrected_studies="none")
    without_zero = [row for row in AUDIT_C if 0 not in row]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = pool_accuracy(_studies(without_zero), corrected_studies="none")
    assert result.corrected == ()
    assert result.cautions == ()


def test_few_studies_give_a_warning() -> None:
    rows = _equal_variance_rows()
    assert len(rows) < FEW_STUDIES
    with pytest.warns(FewStudiesWarning, match="8 studies"):
        pool_accuracy(_studies(rows))


def test_the_regions_are_the_ellipses_of_the_formula() -> None:
    result = _quiet(AUDIT_C)
    # Twice the 95% quantile of F(2, 12), 3.885294 in tables of the F distribution.
    radius_squared = 2 * 3.885294
    mean = np.array(result.logit_mean)
    for region, covariance in (
        (result.confidence_region(), result.logit_covariance),
        (result.prediction_region(), result.logit_covariance + result.between.covariance),
    ):
        logits = np.log(
            np.stack([region.sensitivity, region.specificity])
            / (1 - np.stack([region.sensitivity, region.specificity]))
        )
        offset = logits - mean[:, None]
        distance = np.einsum("in,ij,jn->n", offset, np.linalg.inv(covariance), offset)
        assert distance == pytest.approx(radius_squared, rel=1e-6)
        assert region.sensitivity[0] == pytest.approx(region.sensitivity[-1])
        assert len(region.sensitivity) == 200
    confidence, prediction = result.confidence_region(), result.prediction_region()
    assert confidence.kind == "confidence"
    assert prediction.kind == "prediction"
    assert prediction.sensitivity.min() < confidence.sensitivity.min()
    assert prediction.specificity.max() > confidence.specificity.max()
    # A higher level gives a wider region.
    wide = result.confidence_region(level=0.99, n_points=50)
    assert wide.sensitivity.min() < confidence.sensitivity.min()
    assert wide.level == 0.99


def test_a_region_on_the_edge_is_a_line_and_has_finite_points() -> None:
    result = _quiet(EDGE, method="ml")
    region = result.prediction_region()
    assert bool(np.all(np.isfinite(region.sensitivity)))
    assert bool(np.all((region.specificity > 0) & (region.specificity < 1)))


def test_bad_studies_and_settings_are_refused() -> None:
    studies = _studies(AUDIT_C)
    with pytest.raises(UnfittableInput, match="at least 3 studies"):
        pool_accuracy(studies[:2])
    with pytest.raises(UnfittableInput, match="study 1 has a count that is not a whole number"):
        pool_accuracy([studies[0], TwoByTwo(10.5, 3, 2, 40), studies[2]])
    with pytest.raises(UnfittableInput, match="study 0 has no people"):
        pool_accuracy([TwoByTwo(0, 3, 0, 40), *studies[:3]])
    with pytest.raises(ValueError, match="level"):
        pool_accuracy(studies, level=1.0)
    with pytest.raises(ValueError, match="correction must be above 0"):
        pool_accuracy(studies, correction=0.0)
    with pytest.raises(ValueError, match="method"):
        pool_accuracy(studies, method="mm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="corrected_studies"):
        pool_accuracy(studies, corrected_studies="single")  # type: ignore[arg-type]
    result = _quiet(AUDIT_C)
    with pytest.raises(ValueError, match="level"):
        result.confidence_region(level=0.0)
    with pytest.raises(ValueError, match="n_points"):
        result.prediction_region(n_points=3)


def pooling_coverage(
    n_studies: int, method: Method, *, n_samples: int, seed: int = 22
) -> tuple[float, float, float, float]:
    """Return the coverage of both intervals and of the confidence region, and the share on the edge.

    Each sample is a meta-analysis drawn from the model: mean sensitivity 0.80 and specificity
    0.90, between-study standard deviations 0.5 and 0.6 on the logit scale, correlation -0.4,
    30 to 300 people per group. The table of the module notes uses ``n_samples=400``.
    """
    truth = (math.log(0.8 / 0.2), math.log(0.9 / 0.1))
    rng = np.random.default_rng(seed)
    hits = np.zeros(3)
    edge = 0
    for _ in range(n_samples):
        studies = _simulate(rng, n_studies, truth, (0.5, 0.6), -0.4, (30, 300))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = pool_accuracy(studies, method=method)
        offset = np.array(result.logit_mean) - np.array(truth)
        distance = float(offset @ np.linalg.solve(result.logit_covariance, offset))
        spare = n_studies - 2
        hits += [
            result.sensitivity.interval.contains(0.8),
            result.specificity.interval.contains(0.9),
            distance <= spare * (0.05 ** (-2 / spare) - 1),
        ]
        edge += bool(result.at_boundary)
    sensitivity, specificity, region = (float(h) / n_samples for h in hits)
    return sensitivity, specificity, region, edge / n_samples


def test_the_intervals_cover_near_their_level_with_many_studies() -> None:
    sensitivity, specificity, region, edge = pooling_coverage(30, "reml", n_samples=60)
    assert 0.85 <= sensitivity <= 1.0
    assert 0.85 <= specificity <= 1.0
    assert 0.85 <= region <= 1.0
    assert edge <= 0.1
