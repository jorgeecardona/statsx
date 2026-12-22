# Speed against statsmodels and pandas

Use this page to see how long `anomaly_scores`, `fit_step`, `fit_trend_with_detection`, the experiment
checks and the state-space filter take next to `statsmodels` and `pandas`, and where they are faster.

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

## Experiment checks: about the same for the adjusted effect, 3 times faster for the ratio

Second run, on 2026-12-22, same machine and settings as above. `statsmodels` and `pandas` 0.15.0 and 3.1.2.
To repeat it:

```bash
uv run --with statsmodels --with pandas python scripts/compare_experiment.py
```

`adjusted_effect` has 3 covariates and one slope per arm. The `statsmodels` time is an OLS fit of the outcome
on the arm, the centred covariates and their products with the arm, with the robust (HC1) covariance. The
two effects are equal to 3e-16. The intervals differ: `statsx` uses the residual variance of each arm and a
t quantile, `statsmodels` the robust covariance.

`ratio_effect` has 5 rows per unit on average. The other time is what a user writes: `pandas` sum by unit,
then the delta method of each arm in NumPy. The two effects are equal.

| Units or rows | adjusted_effect | OLS in statsmodels | ratio_effect | pandas and NumPy |
|---|---|---|---|---|
| 10,000 | 1.8 ms | 1.8 ms | 0.22 ms | 1.1 ms |
| 100,000 | 16 ms | 22 ms | 1.7 ms | 4.2 ms |
| 1,000,000 | 209 ms | 249 ms | 20 ms | 63 ms |

`adjusted_effect` is 1.2 times faster at a million rows. Its time is the least squares of NumPy, so it
is not worth moving to Rust. `ratio_effect` sums by unit in Rust, in one pass without a sort.

`split_check` was not timed against another library. No library has the always-valid p-value. The
likelihood ratio of 100,000 looks takes 9 ms.

## State-space filter, smoother and weighted mean

`filter_series` and `smooth` run a local linear trend with the Joseph form in Rust. The `statsmodels` time
is `UnobservedComponents(y, "local linear trend")` with `.filter` or `.smooth` and the same three
variances. The standardised errors agree to 1.8e-7 after the first 10 values (the approximate diffuse start
of both).

| Values | filter | in statsmodels | smoother | in statsmodels |
|---|---|---|---|---|
| 10,000 | 3.5 ms | 18 ms | 7.5 ms | 30 ms |
| 100,000 | 33 ms | 169 ms | 74 ms | 320 ms |
| 1,000,000 | 330 ms | 1.7 s | 740 ms | 3.0 s |

The filter is about 5 times faster and the smoother about 4 times. `anomaly_scores` is faster than
`filter_series` (105 ms for a million values of a local level) because its two models are written out and
`filter_series` takes any model.

One observation at a time, after 10,000 observations, 10 calls to `update` take 0.38 ms. Ten calls to
`extend` of `statsmodels` results take 3.7 ms, 10 times as long.

`ewma` is 2 times faster than `pandas.Series.ewm(alpha=w, adjust=False).mean()`: 3.1 ms against 6.7 ms
for a million values.

## What was not measured

- `pymc` and a hand-written N-mixture model. They need a sampler, and their time depends on its
  settings. A comparison would need the same model and the same number of effective draws.
- A series with a false-positive rate. `statsx` does not model it.
- `e_value` and `complier_effect`. Each is a closed form or one pass of sums, and no other library has them.
