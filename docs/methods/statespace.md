# Filter, smooth and forecast with a state-space model

Use `statsx.statespace` when a series is the noisy reading of a state that moves, and you want one of
three things: the state after each new observation (`update`, `filter_series`), the state at each past
date from all the data (`smooth`), or a forecast several steps ahead with an interval (`forecast`).

The model is `y_t = Z a_t + e_t` and `a_(t+1) = T a_t + w_t`. One observation per step. You state `T`, `Z`,
the covariance `Q` of the random step, and the noise variance `H`. `StateSpace.local_level` and
`StateSpace.local_linear_trend` build the two usual models.

For an alarm on a new value, use [`anomaly_scores`](filtering.md). A smoothed value uses the future, so it
is not for an alarm.

## Update the state with each observation

`update` takes the state and one observation. It returns the next state, the standardised one-step error
of that observation, and the forecast of the next one with an interval. A missing observation (NaN) is
skipped: the state is predicted and not updated.

```python
import numpy as np
from statsx.statespace import StateSpace, diffuse_start, update

model = StateSpace.local_level(observation_variance=1.0, level_variance=0.09)
state = diffuse_start(model)
rng = np.random.default_rng(0)
y = np.cumsum(rng.normal(0.0, 0.3, 120)) + rng.normal(size=120)
for value in y[:60]:
    step = update(model, state, float(value))
    state = step.state
print(f"{step.error:.2f}", f"{step.forecast.mean:.2f} [{step.forecast.lower:.2f}, {step.forecast.upper:.2f}]")
```

```text
-0.12 1.26 [-1.02, 3.53]
```

`filter_series` does the same for many observations in one call. It is the same result, much faster.
`diffuse_start` knows nothing about the state: a large covariance. Use `start(model, mean, cov)` when you
know the state.

The covariance update is the Joseph form, kept symmetric. It stays positive semi-definite where the
shorter form `P = (I - KZ) P` does not.

## Smooth the whole series

`smooth` gives the state at each date from all the data. It also returns two standardised residuals.

- `observation_residual` is large at one bad value. `outliers(threshold)` lists those steps.
- `state_residual` is large at a lasting shift, and it is large over a few steps around the date, because the
  smoother spreads the shift. `breaks(threshold)` lists those steps.

The default threshold is 3. At 3, a series of a hundred values has a false step now and then. The example
uses 3.5.

```python
from statsx.statespace import smooth

y_bad = y.copy()
y_bad[30] += 8.0
y_bad[80:] += 5.0
smoothed = smooth(model, diffuse_start(model), y_bad, require=False)
print(smoothed.outliers(3.5), smoothed.breaks(3.5))
```

```text
[30] [77 78 79 80 81 82]
```

`uses_future` is True on every smoothed result.

## Forecast

`forecast` gives the mean and the interval for each of the next steps. The variance at step `h` is
`Z P_h Z' + H`, with `P_h = T P_(h-1) T' + Q` from the filtered covariance.

```python
from statsx.statespace import filter_series, forecast

state = filter_series(model, diffuse_start(model), y).state
path = forecast(model, state, 3)
print(np.round(path.mean, 2), np.round(path.upper - path.lower, 2))
```

```text
[1.01 1.01 1.01] [4.55 4.7  4.85]
```

## The exponentially weighted mean is a local level model

An exponentially weighted mean with weight `w` is the filtered level of a local level model, once the
filter has settled. The model has `level_variance / observation_variance = w**2 / (1 - w)`. So the mean is
optimal for that model, and the weight comes from two variances:

`w = (-q + sqrt(q**2 + 4 q)) / 2`, with `q = level_variance / observation_variance`.

```python
from statsx.statespace import ewma, ewma_variance_ratio

fit = ewma(y, observation_variance=1.0, level_variance=0.09)
print(round(fit.weight, 3), round(ewma_variance_ratio(fit.weight), 3), round(fit.level[-1], 2))
```

```text
0.258 0.09 1.01
```

The equivalence holds only for constant variances and no missing value. A variance that changes by step, or
a gap, changes the gain of the filter. `ewma` refuses both and says why.

## What it assumes

- The series is the observation of a state that follows the model you state.
- The variances you state are the true ones. The interval takes them as known, so it is too narrow when
  they were estimated.
- The model does not change after the last observation.
- For `ewma`: the variances are constant and there is no missing value.

## What the library checks and does not check

It checks:

- The model: shapes, finite values, `Q` symmetric and positive semi-definite, `H` above 0. A wrong one
  raises `StateSpaceError`.
- The errors of the filter, for `forecast` and `smooth`: they must look like independent noise (Ljung-Box)
  of variance 1. When a check fails, both raise `FilterCheckError`. `require=False` returns the result with
  the failed check.
- A missing value (NaN) is skipped. The first `m` errors after an approximate diffuse start are not logged.

It does not check:

- That the model is the right one. White errors of variance 1 do not show it.
- That an estimated variance is close to the true one.
- That the state does not shift after the last observation.
- The approximate diffuse start: its error is about `1 / scale` of the scale of the data.

## References

Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed. Oxford University
Press. Chapter 4 (filter, smoother, forecast) and section 2.7 (the exponentially weighted mean).

Muth, J. F. (1960). Optimal properties of exponentially weighted forecasts. *Journal of the American
Statistical Association* 55(290):299-306. https://doi.org/10.1080/01621459.1960.10482064

Bucy, R. S., & Joseph, P. D. (1968). *Filtering for Stochastic Processes with Applications to Guidance*.
Interscience.

Harvey, A. C., & Koopman, S. J. (1992). Diagnostic checking of unobserved-components time series models.
*Journal of Business & Economic Statistics* 10(4):377-389.

Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*
65(2):297-303.
