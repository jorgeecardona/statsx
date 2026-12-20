"""The trend of the true count under a detection rate that changes (TS-20)."""

import warnings

import numpy as np
import numpy.typing as npt
import pytest

from statsx import _accel
from statsx.conjugate import Beta
from statsx.detection import DetectionTrendFit, fit_step, fit_trend_with_detection
from statsx.errors import UnfittableInput
from statsx.prevalence import WeakIdentificationWarning

Floats = npt.NDArray[np.float64]
WEEKS = 104
STEP = 52


def _series(seed: int, *, truth: float = 100.0, first: float = 0.2, later: float = 1.0) -> Floats:
    """Weekly counts of a flat true count seen with ``first`` and then ``later`` (a 5x step)."""
    rng = np.random.default_rng(seed)
    p = np.where(np.arange(WEEKS) < STEP, first, later)
    return rng.poisson(p * truth * np.exp(rng.normal(0.0, 0.05, WEEKS))).astype(np.float64)


def _fit(y: Floats, prior: Beta | None = None, **kwargs: object) -> DetectionTrendFit:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeakIdentificationWarning)
        return fit_trend_with_detection(
            y,
            changepoints=[STEP],
            detection=prior or Beta(8.0, 32.0),
            harmonics=0,
            n_draws=2000,
            **kwargs,  # type: ignore[arg-type]
        )


def _level(fit: DetectionTrendFit, month: int) -> Floats:
    return np.exp(fit.true_trend[:, month])


def test_the_observed_trend_shows_the_step_and_the_true_trend_does_not() -> None:
    fit = _fit(_series(1))
    observed = fit.observed_trend
    jump = np.exp(observed[:, STEP + 10] - observed[:, STEP - 10])
    assert np.quantile(jump, 0.05) > 3.0
    true = fit.true_trend
    change = true[:, STEP + 10] - true[:, STEP - 10]
    low, high = np.quantile(change, [0.05, 0.95])
    assert low < 0.0 < high


def test_the_true_level_interval_holds_the_truth_in_most_series() -> None:
    # the later rate is 0.8, inside (0, 1): at 1 the rule p <= 1 pulls p_0 down and the level up
    covered = 0
    runs = 30
    for seed in range(runs):
        fit = _fit(_series(seed, first=0.16, later=0.8))
        for month in (20, 80):
            low, high = np.quantile(_level(fit, month), [0.05, 0.95])
            covered += int(low <= 100.0 <= high)
    assert covered / (2 * runs) >= 0.85


def test_the_ratio_of_the_rates_is_set_by_the_data() -> None:
    fit = _fit(_series(2))
    ratio = fit.ratios[0]
    assert ratio.name == "p_1 / p_0"
    assert ratio.low < 5.0 < ratio.high * 1.05
    assert ratio.data_share > 0.8
    assert ratio.prior_share == pytest.approx(1.0 - ratio.data_share)


def test_the_size_of_p0_is_set_by_the_prior() -> None:
    y = _series(3)
    wide = _fit(y, Beta(4.0, 36.0))
    narrow = _fit(y, Beta(2.0, 38.0))
    # a prior mean of 0.1 against 0.05: the true count doubles and keeps its shape
    ratio = np.median(_level(wide, 20)) / np.median(_level(narrow, 20))
    assert ratio == pytest.approx(0.5, rel=0.15)
    shape = np.median(_level(narrow, 80)) / np.median(_level(narrow, 20))
    assert shape == pytest.approx(
        np.median(_level(wide, 80)) / np.median(_level(wide, 20)), rel=0.1
    )
    assert narrow.detection[0].data_share < 0.2


def test_a_rate_that_the_prior_decides_warns() -> None:
    with pytest.warns(WeakIdentificationWarning, match="p_0"):
        fit_trend_with_detection(
            _series(4),
            changepoints=[STEP],
            detection=Beta(2.0, 38.0),
            harmonics=0,
            n_draws=2000,
        )


def test_a_rate_that_the_data_decide_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", WeakIdentificationWarning)
        fit_trend_with_detection(
            _series(5),
            changepoints=[STEP],
            detection=Beta(8.0, 32.0),
            harmonics=0,
            n_draws=2000,
        )


def test_a_true_jump_at_the_date_is_read_as_a_change_of_the_rate() -> None:
    # the limit of the model, stated on the page: the date cannot tell the two apart
    rng = np.random.default_rng(6)
    mean = np.where(np.arange(WEEKS) < STEP, 20.0, 100.0)
    y = rng.poisson(0.2 * mean).astype(np.float64)
    y = np.where(np.arange(WEEKS) < STEP, y, rng.poisson(0.2 * mean))
    fit = _fit(y.astype(np.float64) * 5.0)
    assert fit.ratios[0].mean > 3.0


def test_thinning_a_negative_binomial_count_keeps_its_size() -> None:
    # the identity the module rests on: Binomial(N, p) of NB(size, mean) is NB(size, p mean)
    rng = np.random.default_rng(7)
    size, mean, p = 4.0, 30.0, 0.3
    n = rng.negative_binomial(size, size / (size + mean), 2_000_000)
    seen = rng.binomial(n, p)
    assert seen.mean() == pytest.approx(p * mean, rel=0.01)
    assert seen.var() == pytest.approx(p * mean + (p * mean) ** 2 / size, rel=0.02)


def test_without_dates_a_prior_or_a_valid_segment_the_fit_is_refused() -> None:
    y = _series(8)
    with pytest.raises(UnfittableInput, match="no changepoint"):
        fit_trend_with_detection(y, changepoints=[], detection=Beta(8.0, 32.0))
    with pytest.raises(TypeError):
        fit_trend_with_detection(y, changepoints=[STEP])  # type: ignore[call-arg]
    with pytest.raises(UnfittableInput, match="increasing"):
        fit_trend_with_detection(y, changepoints=[60, 40], detection=Beta(8.0, 32.0))
    with pytest.raises(UnfittableInput, match="outside"):
        fit_trend_with_detection(y, changepoints=[WEEKS], detection=Beta(8.0, 32.0))
    with pytest.raises(UnfittableInput, match="segment 1 has 3"):
        fit_trend_with_detection(y, changepoints=[WEEKS - 3], detection=Beta(8.0, 32.0))
    with pytest.raises(ValueError, match="shapes"):
        fit_trend_with_detection(y, changepoints=[STEP], detection=Beta(0.0, 1.0))
    with pytest.raises(ValueError, match="change_sd"):
        fit_trend_with_detection(y, changepoints=[STEP], detection=Beta(8.0, 32.0), change_sd=0.0)


def test_a_prior_that_needs_a_rate_above_one_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="above 1"):
        _fit(_series(9), Beta(18.0, 2.0))


def test_the_result_states_its_assumption() -> None:
    fit = _fit(_series(10))
    assert "false positives are not modelled" in fit.assumption
    assert len(fit.detection) == 2
    assert fit.detection_draws.shape == (2000, 2)
    assert np.all(fit.detection_draws <= 1.0)


def test_a_step_at_a_known_date_has_its_size_and_an_interval() -> None:
    result = fit_step(_series(1, first=0.16, later=0.8), changepoint=STEP, harmonics=0)
    assert result.step.interval.lower < 5.0 < result.step.interval.upper
    assert result.step.interval.level == 0.9
    assert result.data_share > 0.9
    assert result.changepoint == STEP
    assert "whatever its cause" in result.assumption


def test_the_size_of_the_step_is_the_ratio_of_fit_trend_with_detection() -> None:
    y = _series(2)
    step = fit_step(y, changepoint=STEP, harmonics=0)
    detection = _fit(y)
    assert step.step.estimate == pytest.approx(np.median(np.exp(step.log_step_draws)))
    # the same step column and the same prior: the two fits agree on the log ratio
    assert step.log_step_draws.mean() == pytest.approx(np.log(detection.ratios[0].mean), abs=0.25)


def test_the_step_covers_the_truth_in_most_series() -> None:
    covered = 0
    for seed in range(30):
        result = fit_step(_series(seed, first=0.16, later=0.8), changepoint=STEP, harmonics=0)
        covered += int(result.step.interval.lower <= 5.0 <= result.step.interval.upper)
    assert covered >= 25


def test_a_step_without_a_valid_date_is_refused() -> None:
    y = _series(3)
    with pytest.raises(UnfittableInput, match="outside"):
        fit_step(y, changepoint=WEEKS)
    with pytest.raises(UnfittableInput, match="segment 0 has 2"):
        fit_step(y, changepoint=2)
    with pytest.raises(ValueError, match="change_sd"):
        fit_step(y, changepoint=STEP, change_sd=-1.0)


def test_the_compiled_fit_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = _accel.fit_structural

    def spy(*args: object) -> object:
        calls.append(1)
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(_accel, "fit_structural", spy)
    _fit(_series(4))
    fit_step(_series(4), changepoint=STEP, harmonics=0)
    assert len(calls) == 2
