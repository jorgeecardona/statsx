# Speed of the filter and the step fit against statsmodels

Use this page to see how long `anomaly_scores`, `fit_step` and `fit_trend_with_detection` take next to
`statsmodels`, and where `statsmodels` is faster.

The filter and the Laplace fit run in Rust. Python only checks the arguments and builds the result.

## What was measured

Both libraries ran in one run, one after the other, on one machine.

| | |
|---|---|
| Machine | Intel Core Ultra 9 386H, 16 CPUs, 4 threads set for NumPy and for `statsx` |
| Date | 2026-12-20 |
| `statsx` | the development version after 0.1.118 |
| `statsmodels` | 0.15.0, `UnobservedComponents` |
| Python, NumPy | 3.14.11, 2.5.5 |

Each time is the best of 5 runs after one warm-up run. To repeat it:

```bash
uv run --with statsmodels python scripts/compare_statsmodels.py
```

## Filter: same numbers, about 10 times faster

`statsx` time is the whole `anomaly_scores` call: the filter, the Ljung-Box check and the scale
check. `statsmodels` time is `UnobservedComponents(y, "local level").filter(...)` with the same two
variances. The two give the same standardised errors: the largest gap after the first 5 values is
2.6e-8, which is the approximate diffuse start of `statsmodels` against the exact one of `statsx`.

| Values | statsx | statsmodels |
|---|---|---|
| 1,000 | 0.13 ms | 1.5 ms |
| 100,000 | 8.9 ms | 115 ms |
| 1,000,000 | 105 ms | 1.0 s |

## Step fit: statsmodels is faster

The two do not fit the same model, so the times are not a like-for-like race.

- `statsmodels` fits a Gaussian local level model with a step column by maximum likelihood. It returns
  one estimate for each parameter.
- `fit_step` and `fit_trend_with_detection` fit a negative binomial structural model with a season
  and a drift, and return 2,000 posterior draws and a fit check.

| Weeks | fit_step | fit_trend_with_detection | statsmodels with a step |
|---|---|---|---|
| 104 | 0.10 s | 0.28 s | 0.018 s |
| 520 | 0.45 s | 0.63 s | 0.066 s |
| 2,600 | 2.4 s | 2.6 s | 0.29 s |

`fit_step` takes 5 to 8 times as long as `statsmodels` here. The time grows with the number of weeks,
about 5 times for 5 times the weeks. If you need one point estimate of a step in a Gaussian series
and no draws, `statsmodels` is faster.

## What was not measured

- `pymc` and a hand-written N-mixture model. They need a sampler, and their time depends on its
  settings. A comparison would need the same model and the same number of effective draws.
- A series with a false-positive rate. `statsx` does not model it.
