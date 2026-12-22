<h1 align="center">statsx</h1>

<p align="center"><strong>Statistics for experiments, model evaluations and forecasts, where every method has a page that states what it assumes.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/statsx/"><img alt="PyPI" src="https://img.shields.io/pypi/v/statsx?style=flat-square"></a>
  <a href="https://pypi.org/project/statsx/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/statsx?style=flat-square"></a>
  <a href="https://cardona-oss.gitlab.io/statsx/"><img alt="Docs" src="https://img.shields.io/badge/docs-cardona--oss.gitlab.io%2Fstatsx-blue?style=flat-square"></a>
  <a href="https://gitlab.com/cardona-oss/statsx/-/pipelines"><img alt="Pipeline" src="https://img.shields.io/gitlab/pipeline-status/cardona-oss%2Fstatsx?branch=main&style=flat-square"></a>
  <a href="https://gitlab.com/cardona-oss/statsx/-/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://cardona-oss.gitlab.io/statsx/choose/">Which method do I use?</a> ·
  <a href="https://cardona-oss.gitlab.io/statsx/api/">API reference</a> ·
  <a href="https://gitlab.com/cardona-oss/statsx/-/blob/main/CHANGELOG.md">Changelog</a>
</p>

---

## Overview

statsx covers intervals, Bayesian updates, tests, sequential tests, experiment design, model
comparison and forecasting of count series. Each method has a methods page with the model, the
formulas and what it assumes. Part of the numerical code is a Rust extension inside the wheel,
and NumPy is the only dependency.

Status: beta.

## Install

```bash
pip install statsx
```

Requires Python 3.12 or newer. Wheels for Linux and macOS; other platforms build from source with
a Rust toolchain. NumPy is the only run-time dependency.

## Quickstart

An interval for a proportion, 7 successes in 40 trials:

```python
from statsx.proportion import proportion_interval

result = proportion_interval(7, 40, method="wilson")
print(result.estimate)
print(result.interval)
print(result.n)
print(result.assumption)
```

```text
0.175
Interval(lower=0.0874541374603592, upper=0.3194999033178771, level=0.95)
40
independent trials with one success probability; Wilson score interval
```

A function that returns an `Estimate`, such as this one, gives the estimate, the interval, the
sample size and an `assumption` field. Fitted models (`fit_trend`, `fit_bradley_terry`) and
functions that return a bare `Interval` do not have that field: their methods pages state what
they assume.

## Why statsx

Each methods page says what the method assumes, part of the numerical code runs in Rust, and
NumPy is the only dependency.

`scipy.stats` covers many of the same point tests and intervals. Use it when you need a stable,
widely-deployed package, or when you need tests that statsx does not have.

statsx adds what scipy does not have:

- Sequential and always-valid inference: confidence sequences and e-values that hold at every
  stopping time, not only at a fixed sample size.
- The `assumption` field on every `Estimate`, so the method's assumptions travel with the result.
- Model comparison on shared tasks via Rasch abilities and token-ratio scoring.
- A Bradley-Terry fit with per-judge models for ranking from pairwise outcomes.
- Forecasting of count series: trend with anomaly detection and causal impact.

## Speed

Compared with `fastumap` on 1024 columns and 4 threads (one run each, 2026-12-16). statsx is
faster on some calls and slower on others:

| Call | fastumap | statsx |
|---|---|---|
| UMAP, 5,000 rows | 14 s | 4.7 s |
| Mini-batch k-means (k=40), 250,000 rows | 25 s, 4.4 GB | 4.3 s, 1.1 GB |
| HDBSCAN, 5,000 rows | 1.0 s | 3.0 s |

The two libraries do not do the same work in every call. Machine, method and all rows are in
[Move from fastumap to statsx](https://cardona-oss.gitlab.io/statsx/migrate-from-fastumap/). To
repeat one row: `uv run python scripts/compare_fastumap.py statsx kmeans 100000 --threads 4`.

## Key features

The module docstring and the references of each methods page list the sources of a method, say
which of them were read, and mark what is an extension of a paper. The
[methods pages](https://cardona-oss.gitlab.io/statsx/methods/intervals/) state the model,
the formulas and the guarantee.

Of the 50 method modules, 25 import the Rust extension `statsx._accel`, 19 import it through
another statsx module, and 6 are Python and NumPy only (`allocation`, `alwaysvalid`,
`groupsequential`, `identify`, `multiple`, `rating`).

- Forecasting: trend with forecast and anomalies, causal impact, rolling-origin backtest.
- Duration models: estimated time to finish, from past durations and from progress.
- Intervals: proportions, bootstrap (percentile, basic, BCa), effect sizes, credible intervals.
- Bayes: conjugate updates, lognormal prior from an expert interval, P(A > B).
- Tests: multiple testing, equivalence (TOST), paired tests, agreement (kappa, alpha), simultaneous
  intervals for many differences against one reference.
- Decisions: Monte Carlo cost, expected value of information, break-even.
- Calibration: reliability, Brier decomposition, Platt scaling, isotonic regression.
- Accuracy of a yes/no test from a 2x2 table: sensitivity, specificity, likelihood ratios,
  predictive values, post-test probability over a range of pre-test probabilities.
- Accuracy of a score: likelihood ratios per band, with an option that keeps them monotone, ROC
  points, area under the curve (AUC) with an interval, paired comparison of two AUCs.
- Reliability of a sum score: Cronbach's alpha and McDonald's omega from a people-by-items array,
  with bootstrap intervals over people.
- Correlation of ordinal items: polychoric correlation of two items and the matrix for many, with
  bootstrap intervals over people.
- No perfect reference: prevalence corrected for the error of a test (Rogan-Gladen), and the
  accuracy of two tests from two populations (Hui-Walter), with intervals.
- Several accuracy studies: pooled sensitivity and specificity by the bivariate random-effects
  model (Reitsma), with intervals and regions.
- Item response theory: Samejima's graded response model for ordered answers, with item
  parameters, the level of each person, and their errors.
- Person fit: lz, lz* and Guttman errors for the answers of each person under the graded response
  model, with a normal or a simulated p-value.
- Scale linking: the levels of two questionnaires on one scale, from common items or common
  people, with the error of the link.
- Design: power, sample size, minimum detectable effect, group sequential bounds.
- Sequential: confidence sequences, e-values, Thompson sampling, best-arm identification.
- Distributions: fits from sufficient statistics, goodness of fit at an effective sample size.
- Model comparison: Rasch abilities of models on shared tasks, token ratios, cost per pass.
- Ranking: Bradley-Terry with ties, a fit per judge, Elo, Glicko-2.
- Drift: Kolmogorov-Smirnov, MMD, classifier two-sample test, PSI.
- MCMC checks: convergence, effective sample size, Monte Carlo standard error, simulation-based
  calibration.

## Limits

- Status is beta. The API can change between releases.
- Python 3.12 or newer. The wheel contains a compiled Rust extension.
- Pre-built wheels for Linux and macOS. Other platforms need a Rust toolchain and a C compiler to
  build from source.

## Links

- Documentation: <https://cardona-oss.gitlab.io/statsx/>
- Recipes: <https://cardona-oss.gitlab.io/statsx/recipes/compare-timings/>
- Source: https://gitlab.com/cardona-oss/statsx
- Issues: https://gitlab.com/cardona-oss/statsx/-/issues
- PyPI: https://pypi.org/project/statsx/
- Changelog: [CHANGELOG.md](https://gitlab.com/cardona-oss/statsx/-/blob/main/CHANGELOG.md)

## Contributing

Developer setup, the dev loop and the release process are in
[CONTRIBUTING.md](https://gitlab.com/cardona-oss/statsx/-/blob/main/CONTRIBUTING.md).
In short: `uv sync && make install-hooks`, then `make check` runs lint, format check, typecheck
and tests.

## License

MIT © 2026 Jorge Cardona (see [LICENSE](https://gitlab.com/cardona-oss/statsx/-/blob/main/LICENSE)).
