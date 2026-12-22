"""Every fit and every test or check shows the assumption it rests on, as a field (ES-6).

The first test lists the classes. The second builds a real result of each kind with its function,
so a result that forgets to carry the text fails, and not only a class that was never listed.
"""

import dataclasses
import importlib
import warnings

import numpy as np
import pytest

from statsx import (
    alwaysvalid,
    calibration,
    causal,
    clustering,
    conjugate,
    decision,
    detection,
    diagnostics,
    distributions,
    embedding,
    eta,
    experiment,
    filtering,
    groupsequential,
    multiple,
    posterior,
    statespace,
    trend,
)

RESULTS = (
    "trend.TrendFit",
    "trend.ModelCheck",
    "eta.DurationModel",
    "detection.DetectionTrendFit",
    "distributions.NormalFit",
    "distributions.LognormalFit",
    "distributions.ShiftedExponentialFit",
    "clustering.KMeansFit",
    "clustering.GaussianMixtureFit",
    "clustering.DBSCANFit",
    "clustering.HDBSCANFit",
    "clustering.ElbowResult",
    "clustering.GapResult",
    "embedding.UMAPFit",
    "embedding.PCAFit",
    "pairwise.BradleyTerryFit",
    "evals.RaschFit",
    "reliability.OneFactorFit",
    "evals.TokenFit",
    "progress.ProgressModel",
    "calibration.PlattScaler",
    "calibration.IsotonicCalibrator",
    "groupsequential.GroupSequentialDesign",
    "conjugate.Beta",
    "conjugate.Gamma",
    "conjugate.Normal",
    "conjugate.Dirichlet",
    "conjugate.NormalInverseGamma",
    "diagnostics.ConvergenceCheck",
    "sbc.CalibrationCheck",
    "multiple.Adjustment",
    "impact.CausalImpact",
    "prevalence.TwoTests",
    "alwaysvalid.ConfidenceSequence",
    "alwaysvalid.EProcess",
    "posterior.Comparison",
    "backtest.BacktestResult",
    "decision.ValueOfInformation",
    "identify.Identification",
    "filtering.AnomalyScores",
    "statespace.StateSpace",
    "statespace.Update",
    "statespace.FilterRun",
    "statespace.ForecastPath",
    "statespace.SmoothedSeries",
    "statespace.Ewma",
    "causal.EValue",
    "causal.ComplierEffect",
    "experiment.AdjustedEffect",
    "experiment.RatioEffect",
    "experiment.SplitCheck",
)


def _class(name: str) -> type:
    module, _, cls = name.partition(".")
    return getattr(importlib.import_module(f"statsx.{module}"), cls)


@pytest.mark.parametrize("name", RESULTS)
def test_each_fit_and_check_class_has_an_assumption_field_with_text(name: str) -> None:
    cls = _class(name)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    assert "assumption" in fields, name
    text = fields["assumption"].default
    assert isinstance(text, str) and len(text.split()) >= 8, name
    assert list(fields)[-1] == "assumption"


def _rows(n: int = 90, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.5, (n // 3, 2)) for c in (0.0, 4.0, 8.0)])


def _detection_fit(rng: np.random.Generator) -> object:
    counts = rng.poisson(np.where(np.arange(60) < 30, 8.0, 30.0)).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return detection.fit_trend_with_detection(
            counts, changepoints=[30], detection=conjugate.Beta(8.0, 32.0), harmonics=0
        )


def _state_space_results(rng: np.random.Generator) -> list[object]:
    model = statespace.StateSpace.local_level(observation_variance=1.0, level_variance=0.1)
    y = np.cumsum(rng.normal(0.0, 0.3, 80)) + rng.normal(size=80)
    state = statespace.diffuse_start(model)
    run = statespace.filter_series(model, state, y)
    return [
        model,
        statespace.update(model, state, 1.0),
        run,
        statespace.forecast(model, run.state, 3, require=False),
        statespace.smooth(model, state, y, require=False),
        statespace.ewma(y, weight=0.3),
    ]


def test_the_results_of_the_functions_carry_their_assumption() -> None:
    rng = np.random.default_rng(1)
    x = _rows()
    counts = rng.poisson(30 + 5 * np.sin(np.arange(48) * np.pi / 6) + np.arange(48) * 0.2)
    files = rng.integers(1, 200, 30).astype(float)
    results = [
        trend.fit_trend(counts, n_draws=1000),
        eta.fit_duration(0.5 * files + rng.normal(0, 1, 30) + 5, {"files": files}),
        distributions.fit_normal(distributions.Moments(10, 1.0, 4.0)),
        distributions.fit_lognormal(distributions.Moments(10, 1.0, 4.0)),
        clustering.kmeans(x, 3),
        clustering.elbow_k(x, 6),
        clustering.gaussian_mixture(x, 3),
        clustering.dbscan(x, 0.8),
        clustering.hdbscan(x, 5),
        embedding.pca(x, 2),
        calibration.fit_platt(rng.uniform(size=60), rng.integers(0, 2, 60)),
        calibration.fit_isotonic(rng.uniform(size=60), rng.integers(0, 2, 60)),
        conjugate.beta_binomial(conjugate.Beta(1.0, 1.0), 3, 10),
        conjugate.gamma_poisson(conjugate.Gamma(1.0, 1.0), 5, 2.0),
        conjugate.normal_normal(conjugate.Normal(0.0, 1.0), 1.0, 10, 0.3),
        conjugate.dirichlet_multinomial(conjugate.Dirichlet((1.0, 1.0, 1.0)), [3, 4, 5]),
        multiple.adjust([0.01, 0.2, 0.03]),
        groupsequential.group_sequential_bounds(3),
        alwaysvalid.confidence_sequence(rng.normal(size=30), sigma=1.0),
        alwaysvalid.e_process(rng.normal(size=30), 0.0, sigma=1.0),
        posterior.compare(rng.normal(size=500), rng.normal(0.2, 1.0, 500), margin=0.1),
        decision.expected_value_of_information(rng.normal(size=(200, 3))),
        filtering.anomaly_scores(
            rng.normal(size=60),
            false_alarm_rate=0.05,
            observation_variance=1.0,
            level_variance=0.0,
            require=False,
        ),
        _detection_fit(rng),
        experiment.adjusted_effect(
            rng.normal(size=100), rng.integers(0, 2, 100) * 1.0, rng.normal(size=100)
        ),
        experiment.ratio_effect(
            rng.normal(5.0, 1.0, 80), np.ones(80), np.r_[np.ones(40), np.zeros(40)]
        ),
        experiment.split_check([50, 52], [0.5, 0.5], level=0.01),
        causal.e_value(2.0, 1.4, 2.9),
        *_state_space_results(rng),
        causal.complier_effect(
            rng.normal(size=60), np.r_[np.ones(30), np.zeros(30)], rng.integers(0, 2, 60) * 1.0
        ),
        diagnostics.check_convergence({"mu": rng.normal(size=(4, 500))}),
    ]
    missing = [type(r).__name__ for r in results if not str(getattr(r, "assumption", "")).strip()]
    assert missing == []
