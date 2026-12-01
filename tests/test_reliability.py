import math
import warnings
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from statsx.bootstrap import IID, bootstrap
from statsx.errors import StatsxError, UnfittableInput
from statsx.reliability import (
    HEYWOOD_FLOOR,
    SMALL_SAMPLE,
    HeywoodWarning,
    ItemDirectionWarning,
    OmegaResult,
    OneFactorFitError,
    SmallSampleWarning,
    cronbach_alpha,
    fit_one_factor,
    mcdonald_omega,
)

Floats = npt.NDArray[np.float64]


def one_factor(loadings: Floats, uniquenesses: Floats) -> Floats:
    """The covariance matrix of a one-factor model."""
    return np.outer(loadings, loadings) + np.diag(uniquenesses)


def omega_of(loadings: Floats, uniquenesses: Floats) -> float:
    """Omega by its definition (McDonald 1999): common variance of the sum over its variance."""
    common = float(np.sum(loadings)) ** 2
    return common / (common + float(np.sum(uniquenesses)))


def alpha_of(covariance: Floats) -> float:
    """Alpha by its definition (Cronbach 1951), from a covariance matrix."""
    k = covariance.shape[0]
    return k / (k - 1) * (1.0 - float(np.trace(covariance)) / float(np.sum(covariance)))


def people_with(covariance: Floats, n: int, seed: int) -> Floats:
    """``n`` people whose sample covariance matrix is exactly ``covariance``."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, covariance.shape[0]))
    z -= z.mean(axis=0)
    white = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z, rowvar=False))).T
    return white @ np.linalg.cholesky(covariance).T


def simulated(n: int, loadings: Floats, rng: np.random.Generator) -> Floats:
    """``n`` people from a one-factor model with normal items of variance 1."""
    factor = rng.normal(size=(n, 1))
    return factor * loadings + rng.normal(size=(n, loadings.size)) * np.sqrt(1.0 - loadings**2)


def quiet(call: Callable[[], object]) -> object:
    """Run ``call`` without the warnings of small samples, item direction and Heywood cases."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return call()


def test_alpha_matches_a_value_computed_by_hand() -> None:
    # Four people, three items. Item variances (divisor 3): 5/3, 4/3 and 9/3, sum 6.
    # Sum scores 5, 7, 10, 14: mean 9, squares 16 + 4 + 1 + 25 = 46, variance 46/3.
    # alpha = 3/2 * (1 - 6 / (46/3)) = 3/2 * 28/46 = 21/23.
    # Each person six times: every variance is multiplied by the same number (6 * 3 / 23), so
    # alpha is the same, and no resample has only one person.
    items = [[1, 2, 2], [2, 2, 3], [3, 4, 3], [4, 4, 6]] * 6
    with pytest.warns(SmallSampleWarning):
        result = cronbach_alpha(items, n_resamples=50)
    assert result.estimate == pytest.approx(21 / 23)
    assert result.n == 24
    assert result.interval.lower < 21 / 23 < result.interval.upper


def test_alpha_of_yes_no_items_is_formula_20_of_kuder_and_richardson() -> None:
    rng = np.random.default_rng(5)
    ability = rng.normal(size=(300, 1))
    answers = (ability + rng.normal(size=(300, 8)) > np.linspace(-1, 1, 8)).astype(np.float64)
    share = answers.mean(axis=0)
    total_variance = float(np.var(answers.sum(axis=1)))  # divisor n, as the shares p * q
    kr20 = 8 / 7 * (1.0 - float(np.sum(share * (1.0 - share))) / total_variance)
    assert cronbach_alpha(answers, n_resamples=50).estimate == pytest.approx(kr20)


def test_alpha_of_parallel_items_is_the_spearman_brown_formula() -> None:
    # k items of variance 1 that all correlate rho: alpha = k rho / (1 + (k - 1) rho).
    k, rho = 5, 0.3
    covariance = np.full((k, k), rho) + (1.0 - rho) * np.eye(k)
    result = cronbach_alpha(people_with(covariance, 150, seed=1), n_resamples=50)
    assert result.estimate == pytest.approx(k * rho / (1.0 + (k - 1) * rho))


def test_the_fit_recovers_an_exact_one_factor_matrix_and_its_omega() -> None:
    loadings = np.array([1.8, 0.7, 0.5, 2.4, 0.3])
    uniquenesses = np.array([1.0, 0.51, 0.75, 3.0, 0.2])
    fit = fit_one_factor(one_factor(loadings, uniquenesses))
    assert fit.loadings == pytest.approx(loadings, abs=1e-7)
    assert fit.uniquenesses == pytest.approx(uniquenesses, abs=1e-7)
    assert fit.omega == pytest.approx(omega_of(loadings, uniquenesses))
    assert fit.rmsr == pytest.approx(0.0, abs=1e-8)
    assert fit.heywood == ()
    assert fit.standardized_loadings == pytest.approx(
        loadings / np.sqrt(loadings**2 + uniquenesses)
    )


@pytest.mark.parametrize("seed", range(4))
def test_with_three_items_the_loadings_have_a_closed_form(seed: int) -> None:
    # Three items leave no spare degrees of freedom: the model reproduces the three
    # correlations, so l1^2 = r12 * r13 / r23, and the same for the other two.
    r12, r13, r23 = np.random.default_rng(seed).uniform(0.35, 0.6, size=3)
    correlation = np.array([[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]])
    expected = np.sqrt([r12 * r13 / r23, r12 * r23 / r13, r13 * r23 / r12])
    fit = fit_one_factor(correlation)
    assert fit.loadings == pytest.approx(expected, abs=1e-7)
    assert fit.uniquenesses == pytest.approx(1.0 - expected**2, abs=1e-7)


def em_fit(r: Floats, iterations: int = 20000) -> tuple[Floats, Floats]:
    """One-factor maximum likelihood by the EM algorithm of Rubin and Thayer (1982)."""
    lam, psi = np.full(r.shape[0], 0.5), np.full(r.shape[0], 0.75)
    for _ in range(iterations):
        beta = (lam / psi) / (1.0 + float(lam @ (lam / psi)))
        rb = r @ beta
        lam = rb / (1.0 - float(beta @ lam) + float(beta @ rb))
        psi = 1.0 - lam * rb
    return lam, psi


@pytest.mark.parametrize("seed", range(3))
def test_the_fit_is_the_maximum_likelihood_fit(seed: int) -> None:
    x = simulated(250, np.array([0.8, 0.7, 0.6, 0.5, 0.75]), np.random.default_rng(seed))
    covariance = np.cov(x, rowvar=False)
    fit = fit_one_factor(covariance)
    # Another algorithm reaches the same loadings (on the correlation matrix).
    deviation = np.sqrt(np.diagonal(covariance))
    lam, psi = em_fit(covariance / np.outer(deviation, deviation))
    assert fit.loadings / deviation == pytest.approx(lam, abs=1e-6)
    assert fit.uniquenesses / deviation**2 == pytest.approx(psi, abs=1e-6)
    # The likelihood equations hold: the model has the observed variances, and
    # Sigma^-1 (S - Sigma) Sigma^-1 l = 0.
    sigma = one_factor(fit.loadings, fit.uniquenesses)
    assert np.diagonal(sigma) == pytest.approx(np.diagonal(covariance))
    inverse = np.linalg.inv(sigma)
    assert inverse @ (covariance - sigma) @ inverse @ fit.loadings == pytest.approx(0.0, abs=1e-6)
    assert fit.rmsr > 0.0


def test_omega_does_not_depend_on_the_units_of_the_items() -> None:
    x = simulated(300, np.array([0.8, 0.7, 0.6, 0.5]), np.random.default_rng(8))
    units = np.array([1.0, 10.0, 0.1, 3.0])
    plain, scaled = (
        fit_one_factor(np.cov(x, rowvar=False)),
        fit_one_factor(np.cov(x * units, rowvar=False)),
    )
    assert scaled.loadings == pytest.approx(plain.loadings * units, rel=1e-6)
    assert scaled.standardized_loadings == pytest.approx(plain.standardized_loadings, abs=1e-7)
    same = fit_one_factor(np.cov(x * 7.0, rowvar=False))
    assert same.omega == pytest.approx(plain.omega, abs=1e-9)


def test_omega_and_alpha_are_near_their_true_values_in_a_large_simulated_sample() -> None:
    loadings = np.linspace(0.3, 0.9, 6)
    x = simulated(20000, loadings, np.random.default_rng(11))
    true_omega = omega_of(loadings, 1.0 - loadings**2)
    true_alpha = alpha_of(one_factor(loadings, 1.0 - loadings**2))
    result = mcdonald_omega(x, n_resamples=20)
    alpha = cronbach_alpha(x, n_resamples=20)
    assert isinstance(result, OmegaResult)
    assert result.omega.estimate == pytest.approx(true_omega, abs=0.01)
    assert alpha.estimate == pytest.approx(true_alpha, abs=0.01)
    assert result.fit.loadings == pytest.approx(loadings, abs=0.03)
    # Unequal loadings: alpha is below the reliability of the sum score.
    assert true_alpha < true_omega - 0.01
    assert alpha.estimate < result.omega.estimate
    assert result.omega.n == 20000


def test_alpha_equals_omega_when_all_loadings_are_equal() -> None:
    covariance = one_factor(np.full(4, 0.7), np.array([0.3, 0.5, 0.8, 1.1]))
    x = people_with(covariance, 200, seed=2)
    omega = mcdonald_omega(x, n_resamples=20).omega.estimate
    assert omega == pytest.approx(
        omega_of(np.full(4, 0.7), np.array([0.3, 0.5, 0.8, 1.1])), abs=1e-7
    )
    assert cronbach_alpha(x, n_resamples=20).estimate == pytest.approx(omega, abs=1e-7)


def test_the_observed_total_variance_differs_only_when_one_factor_does_not_fit() -> None:
    loadings, uniquenesses = (
        np.array([0.8, 0.7, 0.6, 0.5, 0.6]),
        np.array([0.36, 0.51, 0.64, 0.75, 0.64]),
    )
    fitting = people_with(one_factor(loadings, uniquenesses), 200, seed=3)
    model = mcdonald_omega(fitting, n_resamples=20)
    observed = mcdonald_omega(fitting, total_variance="observed", n_resamples=20)
    assert observed.omega.estimate == pytest.approx(model.omega.estimate, abs=1e-7)
    assert (model.total_variance, observed.total_variance) == ("model", "observed")

    correlated = one_factor(loadings, uniquenesses)
    correlated[0, 1] += 0.2  # two items share more than the factor
    correlated[1, 0] += 0.2
    misfitting = people_with(correlated, 200, seed=3)
    model = mcdonald_omega(misfitting, n_resamples=20)
    observed = mcdonald_omega(misfitting, total_variance="observed", n_resamples=20)
    common = float(np.sum(model.fit.loadings)) ** 2
    assert observed.omega.estimate == pytest.approx(common / float(np.sum(correlated)))
    assert model.omega.estimate == pytest.approx(model.fit.omega)
    assert abs(observed.omega.estimate - model.omega.estimate) > 1e-3
    assert model.fit.rmsr > 0.01


def test_a_heywood_case_is_kept_at_the_bound_listed_and_warned_about() -> None:
    # r12 * r13 / r23 = 0.8 * 0.8 / 0.3 > 1: no loading of item 0 reproduces the correlations.
    correlation = np.array([[1.0, 0.8, 0.8], [0.8, 1.0, 0.3], [0.8, 0.3, 1.0]])
    fit = fit_one_factor(4.0 * correlation)
    assert fit.heywood == (0,)
    assert fit.uniquenesses[0] == pytest.approx(4.0 * HEYWOOD_FLOOR)
    assert np.all(fit.uniquenesses[1:] > 4.0 * HEYWOOD_FLOOR)
    with pytest.warns(HeywoodWarning, match=r"items \[0\]"):
        result = mcdonald_omega(people_with(correlation, 400, seed=4), n_resamples=50)
    assert result.fit.heywood == (0,)
    assert 0.0 < result.omega.estimate < 1.0


def test_the_fit_does_not_stop_at_a_saddle_point() -> None:
    # In samples of 12 people a Newton method can end where the derivatives are 0 and the
    # discrepancy still goes down in one direction. The fit must not be worse than EM.
    rng = np.random.default_rng(3)
    for _ in range(30):
        covariance = np.cov(simulated(12, rng.uniform(0.4, 0.8, 6), rng), rowvar=False)
        deviation = np.sqrt(np.diagonal(covariance))
        r = covariance / np.outer(deviation, deviation)
        fit = fit_one_factor(covariance)
        sigma = one_factor(fit.loadings / deviation, fit.uniquenesses / deviation**2)
        free = np.concatenate(
            [np.ones(6, dtype=np.bool_), fit.uniquenesses / deviation**2 > HEYWOOD_FLOOR]
        )
        assert (
            np.min(
                np.linalg.eigvalsh(hessian(r, sigma, fit.loadings / deviation)[np.ix_(free, free)])
            )
            > -1e-5
        )


def discrepancy(r: Floats, parameters: Floats) -> float:
    """``log det(Sigma) + tr(R Sigma^-1)`` at loadings then unique variances."""
    p = r.shape[0]
    sigma = one_factor(parameters[:p], parameters[p:])
    return float(np.linalg.slogdet(sigma)[1] + np.trace(r @ np.linalg.inv(sigma)))


def hessian(r: Floats, sigma: Floats, loadings: Floats, h: float = 1e-4) -> Floats:
    """Second derivatives of the discrepancy by central differences."""
    p = r.shape[0]
    at = np.concatenate([loadings, np.diagonal(sigma) - loadings**2])
    out = np.zeros((2 * p, 2 * p))
    for i in range(2 * p):
        for j in range(2 * p):
            ei, ej = np.zeros(2 * p), np.zeros(2 * p)
            ei[i], ej[j] = h, h
            out[i, j] = (
                discrepancy(r, at + ei + ej)
                - discrepancy(r, at + ei - ej)
                - discrepancy(r, at - ei + ej)
                + discrepancy(r, at - ei - ej)
            ) / (4.0 * h * h)
    return out


def test_an_item_that_goes_against_the_others_warns_and_reverse_undoes_it() -> None:
    x = simulated(200, np.array([0.8, 0.7, 0.6, 0.7]), np.random.default_rng(6))
    keyed = x.copy()
    keyed[:, 2] = 6.0 - keyed[:, 2]  # a negatively keyed item on a 1 to 5 scale
    with pytest.warns(ItemDirectionWarning, match=r"items \[2\]"):
        low_alpha = cronbach_alpha(keyed, n_resamples=100)
    with pytest.warns(ItemDirectionWarning, match=r"items \[2\]"):
        low_omega = mcdonald_omega(keyed, n_resamples=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha = cronbach_alpha(keyed, reverse=[2], n_resamples=100)
        omega = mcdonald_omega(keyed, reverse=[2], n_resamples=100)
        plain_alpha = cronbach_alpha(x, n_resamples=100)
        plain_omega = mcdonald_omega(x, n_resamples=100)
    assert low_alpha.estimate < alpha.estimate - 0.2
    assert low_omega.omega.estimate < omega.omega.estimate - 0.2
    assert low_omega.fit.loadings[2] < 0.0
    assert alpha.estimate == pytest.approx(plain_alpha.estimate)
    assert alpha.interval.lower == pytest.approx(plain_alpha.interval.lower)
    assert omega.omega.estimate == pytest.approx(plain_omega.omega.estimate)
    assert omega.omega.interval.upper == pytest.approx(plain_omega.omega.interval.upper)


def test_a_missing_value_is_refused_unless_listwise_is_asked() -> None:
    x = simulated(150, np.array([0.8, 0.7, 0.6, 0.7]), np.random.default_rng(7))
    holes = x.copy()
    holes[[3, 40, 41], [0, 2, 3]] = np.nan
    complete = np.delete(x, [3, 40, 41], axis=0)
    with pytest.raises(ValueError, match="3 of 150 people have a missing value"):
        cronbach_alpha(holes)
    with pytest.raises(ValueError, match="missing value"):
        mcdonald_omega(holes)
    alpha = cronbach_alpha(holes, missing="listwise", n_resamples=100)
    omega = mcdonald_omega(holes, missing="listwise", n_resamples=100)
    assert alpha.n == omega.omega.n == 147
    assert alpha.estimate == pytest.approx(cronbach_alpha(complete, n_resamples=100).estimate)
    assert omega.omega.interval == mcdonald_omega(complete, n_resamples=100).omega.interval


def test_the_interval_is_the_bootstrap_over_people_of_the_same_statistic() -> None:
    x = simulated(120, np.array([0.8, 0.7, 0.6, 0.5, 0.7]), np.random.default_rng(9))

    def alpha(sample: Floats) -> float:
        return alpha_of(np.cov(sample, rowvar=False))

    def omega(sample: Floats) -> float:
        return fit_one_factor(np.cov(sample, rowvar=False)).omega

    for method in ("percentile", "bca"):
        ours = cronbach_alpha(x, n_resamples=300, seed=4, method=method)
        direct = bootstrap(x, alpha, IID(), n_resamples=300, seed=4, method=method).estimate
        assert ours.estimate == pytest.approx(direct.estimate)
        assert ours.interval.lower == pytest.approx(direct.interval.lower)
        assert ours.interval.upper == pytest.approx(direct.interval.upper)
        assert ours.interval.contains(ours.estimate)
    fitted = mcdonald_omega(x, n_resamples=300, seed=4, level=0.9).omega
    direct = bootstrap(x, omega, IID(), n_resamples=300, seed=4, level=0.9).estimate
    assert fitted.estimate == pytest.approx(direct.estimate, abs=1e-7)
    assert fitted.interval.lower == pytest.approx(direct.interval.lower, abs=1e-6)
    assert fitted.interval.upper == pytest.approx(direct.interval.upper, abs=1e-6)
    assert fitted.interval.level == 0.9
    assert "bootstrap over people" in fitted.assumption


def test_an_item_that_is_constant_in_a_resample_adds_no_variance() -> None:
    rng = np.random.default_rng(12)
    x = simulated(120, np.array([0.8, 0.7, 0.6, 0.7, 0.6]), rng)
    x[:, 4] = 0.0
    x[:2, 4] = 1.0  # two people of 120: constant in about one resample in eight
    rows = rng.integers(0, 120, size=(400, 120))
    assert np.any(np.ptp(x[rows][:, :, 4], axis=1) == 0.0)
    alpha = cronbach_alpha(x, n_resamples=400, seed=1)
    omega = mcdonald_omega(x, n_resamples=400, seed=1).omega
    assert math.isfinite(alpha.interval.lower) and math.isfinite(omega.interval.lower)
    assert omega.interval.contains(omega.estimate)


def test_fewer_people_than_small_sample_warn_and_more_do_not() -> None:
    loadings = np.array([0.8, 0.7, 0.6, 0.7])
    few = simulated(SMALL_SAMPLE - 1, loadings, np.random.default_rng(13))
    enough = simulated(SMALL_SAMPLE, loadings, np.random.default_rng(13))
    with pytest.warns(SmallSampleWarning):
        cronbach_alpha(few, n_resamples=50)
    with pytest.warns(SmallSampleWarning):
        mcdonald_omega(few, n_resamples=50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cronbach_alpha(enough, n_resamples=50)
        mcdonald_omega(enough, n_resamples=50)


GOOD = simulated(60, np.array([0.8, 0.7, 0.6, 0.7]), np.random.default_rng(14))


@pytest.mark.parametrize(
    "call",
    [
        lambda: cronbach_alpha(GOOD[:, :1]),
        lambda: mcdonald_omega(GOOD[:, :2]),
        lambda: mcdonald_omega(GOOD[:4]),
        lambda: cronbach_alpha(np.column_stack([GOOD, np.ones(60)])),
        lambda: mcdonald_omega(np.column_stack([GOOD, np.ones(60)])),
        lambda: cronbach_alpha(np.column_stack([GOOD[:, 0], -GOOD[:, 0]])),
        lambda: cronbach_alpha(GOOD[:2]),
        lambda: fit_one_factor(np.eye(2)),
        lambda: fit_one_factor(np.diag([1.0, 0.0, 1.0])),
    ],
)
def test_data_with_no_answer_is_refused(call: Callable[[], object]) -> None:
    with pytest.raises(UnfittableInput):
        quiet(call)


@pytest.mark.parametrize(
    "call",
    [
        lambda: cronbach_alpha(GOOD[:, 0]),
        lambda: cronbach_alpha(GOOD, level=1.0),
        lambda: cronbach_alpha(GOOD, method="normal"),  # pyright: ignore[reportArgumentType]
        lambda: cronbach_alpha(GOOD, missing="pairwise"),  # pyright: ignore[reportArgumentType]
        lambda: cronbach_alpha(GOOD, reverse=[4]),
        lambda: cronbach_alpha(GOOD, reverse=[1, 1]),
        lambda: cronbach_alpha(np.where(GOOD > 2.0, np.inf, GOOD)),
        lambda: mcdonald_omega(GOOD, total_variance="sample"),  # pyright: ignore[reportArgumentType]
        lambda: mcdonald_omega(GOOD, level=0.0),
        lambda: fit_one_factor(np.ones((3, 4))),
        lambda: fit_one_factor(np.array([[1.0, 0.5, 0.2], [0.1, 1.0, 0.3], [0.2, 0.3, 1.0]])),
        lambda: fit_one_factor(np.diag([1.0, -1.0, 1.0])),
    ],
)
def test_a_bad_argument_is_a_value_error(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError) as caught:  # noqa: PT011 (each call has its own message)
        quiet(call)
    assert not isinstance(caught.value, UnfittableInput)


def test_the_fit_error_is_a_statsx_error() -> None:
    assert issubclass(OneFactorFitError, StatsxError)
    assert issubclass(OneFactorFitError, RuntimeError)


def coverage(n: int, k: int, samples: int, n_resamples: int) -> tuple[float, float, float, float]:
    """Coverage in percent of the 95% percentile intervals, and the share with no omega.

    The order is alpha, omega with the model variance, omega with the observed variance. The
    samples come from a one-factor model with normal items and loadings spread evenly from
    0.4 to 0.8. Each interval is checked against the true value of its own quantity.
    """
    loadings = np.linspace(0.4, 0.8, k)
    sigma = one_factor(loadings, 1.0 - loadings**2)
    true_alpha, true_omega = alpha_of(sigma), omega_of(loadings, 1.0 - loadings**2)
    rng = np.random.default_rng(2411)
    covered, none = [0, 0, 0], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for sample in range(samples):
            x = simulated(n, loadings, rng)
            covered[0] += cronbach_alpha(x, n_resamples=n_resamples, seed=sample).interval.contains(
                true_alpha
            )
            try:
                model = mcdonald_omega(x, n_resamples=n_resamples, seed=sample)
                observed = mcdonald_omega(
                    x, total_variance="observed", n_resamples=n_resamples, seed=sample
                )
            except StatsxError:
                none += 1
                continue
            covered[1] += model.omega.interval.contains(true_omega)
            covered[2] += observed.omega.interval.contains(true_omega)
    fitted = samples - none
    return (
        100.0 * covered[0] / samples,
        100.0 * covered[1] / fitted,
        100.0 * covered[2] / fitted,
        100.0 * none / samples,
    )


def test_the_intervals_hold_the_true_value_at_about_their_level_with_100_people() -> None:
    # A smaller run of the simulation behind the coverage table of the docs (500 samples
    # and 400 resamples per row there).
    alpha, model, observed, none = coverage(100, 6, samples=100, n_resamples=200)
    assert none == 0.0
    for value in (alpha, model, observed):
        assert 89.0 <= value <= 99.0


if __name__ == "__main__":  # the coverage table of docs/methods/reliability.md
    for people, items in ((30, 6), (50, 6), (100, 6), (200, 6), (50, 3)):
        row = coverage(people, items, samples=500, n_resamples=400)
        print(people, items, " ".join(f"{value:.1f}" for value in row), flush=True)  # noqa: T201
