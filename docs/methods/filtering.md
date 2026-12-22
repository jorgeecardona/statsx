# Flag an unusual observation at a stated false-alarm rate

Use `anomaly_scores` to ask how surprising each new value of a series is, and to flag the values that
are beyond a false-alarm rate you state. The module is `statsx.filtering`.

This is a statistical tool, not a medical device. Do not use it as the only basis of a decision about
the health or safety of a person.

## The model

The series is a level plus noise. The level moves by a random step each time (the local level model).
With `slope_variance` the level also has a slope that moves by a random step (the local linear trend).
You state the three variances. A Kalman filter forecasts each value from the ones before it, and the
error is the distance of the value from its forecast, in standard deviations of the forecast.

When the model is right, the errors are independent standard normal. An error is flagged when it is
beyond the limit of `false_alarm_rate`.

```python
import numpy as np
from statsx.filtering import anomaly_scores

rng = np.random.default_rng(0)
y = np.cumsum(rng.normal(0.0, 0.3, 300)) + rng.normal(0.0, 1.0, 300)
y[250] += 8.0

scores = anomaly_scores(
    y, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09, train=200
)
print(np.flatnonzero(scores.flagged), round(scores.threshold, 3))
print(round(scores.errors[250], 1), scores.check.passed)
```

```text
[  3  48 113 178 239 250] 2.576
7.5 True
```

Six values are flagged: the anomaly at 250 (7.5 standard deviations) and five others. At a rate of 0.01,
300 observations give about 3 false alarms, so a flag is a value to look at, not proof.

`train=200` means the checks below use the first 200 observations, and the rest are scored by the
same filter. Without it the checks use every observation, and an anomaly in the series makes them fail.

## What it assumes

- The series is a level plus Gaussian noise, with a Gaussian random walk for the level (and for the
  slope, if you give `slope_variance`).
- The three variances are known. They are your numbers. A later release will estimate them.
- The first observation of a level model, or the first two of a trend model, start the filter. They have no
  error, and they must not be missing.
- The false-alarm rate is per observation. Over `n` observations the chance of at least one false alarm is
  `1 - (1 - rate) ** n`. For 300 observations at 0.01 that is 0.95.

## What the library checks and does not check

Before it returns a flag, it checks the errors of the first `train` observations at `check_level`
(default 0.01). Both checks must pass.

- **Whiteness.** The Ljung and Box (1978) test that the errors are not correlated with their own past, on
  `lags` lags (default the smaller of 10 and `n / 5`). Serial correlation inflates false alarms: a large
  error is followed by another, the flags come in runs, and the real rate is above the stated one.
- **Scale.** The sum of the squared errors is chi-square when the errors have variance 1. Variances that
  are too small give errors that are too large, and many false alarms, even if the errors are white.

When a check fails it raises `FilterCheckError`. The error holds the numbers (`error.check`) and a reason
for each failed check. With `require=False` it returns the flags and the failed check; do not trust the flags.

```python
x = np.zeros(1000)
for t in range(1, 1000):
    x[t] = 0.9 * x[t - 1] + rng.normal()

returned = anomaly_scores(
    x, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.1, require=False
)
print(returned.check.passed, returned.check.whiteness.passed, returned.check.scale.passed)
print(round(returned.flagged.mean(), 3))
```

```text
False False False
0.024
```

The series `x` follows its own past, so the errors do too. The stated rate is 0.01, and 0.024 of the
observations were flagged.

The checks do not find a model that is wrong in a way that leaves the errors white with variance 1. They
have a false-refusal rate of about `2 * check_level` when the model is right.

## Missing values and one-sided flags

A NaN is a missing observation. It has no error and is not flagged, and the filter goes on without it:
the next forecast is less certain. `alternative="greater"` flags only high values, and `"less"` only
low values, each with the whole rate on that side.

```python
y_gap = y.copy()
y_gap[100:103] = np.nan
high = anomaly_scores(
    y_gap, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09,
    alternative="greater", train=200,
)
print(high.n_missing, np.flatnonzero(high.flagged), round(high.threshold, 3))
```

```text
3 [ 48 173 250] 2.326
```

## A variance for each step

Give `observation_variance` as an array when the noise is known at each step. The log of a ratio of
two counts `a` and `b` has variance about `1 / a + 1 / b`, which is far larger in a week of few
counts than in a week of many. One value for all weeks flags too often in the first and too rarely in
the second. The array has one value for each observation. Where `y` is missing its value is not used.

``python
rng = np.random.default_rng(3)
a = rng.choice([8.0, 800.0], size=2000)
noise = 2.0 / a
log_ratio = rng.normal(size=2000) * np.sqrt(noise)
each = anomaly_scores(
    log_ratio, false_alarm_rate=0.05, observation_variance=noise, level_variance=0.0
)
few = noise > 0.1
print(round(each.flagged[few].mean(), 2), round(each.flagged[~few].mean(), 2))
``

``text
0.05 0.05
``

Counts that vary more than Poisson give errors with scale above 1, and the scale check fails.
`observation_scale` multiplies every variance. Set it to the scale you measured, or leave it at 1 and
read the check as a sign that the variances are too small.

## Keep a flagged value out of the state

A bad value moves the level. The next values then look less surprising, and a second bad value can go
unflagged. With `skip_flagged=True` a flagged value is treated as missing: it does not update the state.

At the moment a value arrives, one outlier and the first value of a lasting shift look alike. You decide
which it is with `max_skipped`. After more than that many flagged values in a row, the next value is used
by the filter and `anomaly_scores` raises `FilterShiftError`. There is no default for `max_skipped`.

```python
y_two = y.copy()
y_two[100] += 8.0
y_two[101] += 8.0
kept = anomaly_scores(
    y_two, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09,
    skip_flagged=True, max_skipped=3, train=90,
)
plain = anomaly_scores(
    y_two, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09, train=90
)
print(round(plain.errors[101], 1), round(kept.errors[101], 1), kept.skipped[99:103])
```

```text
5.6 7.0 [False  True  True False]
```

A shift of the level raises the error:

```python
from statsx.filtering import FilterShiftError

y_shift = y.copy()
y_shift[150:] += 8.0
try:
    anomaly_scores(
        y_shift, false_alarm_rate=0.01, observation_variance=1.0, level_variance=0.09,
        skip_flagged=True, max_skipped=3, train=100,
    )
except FilterShiftError as error:
    print(error.index)
```

```text
153
```

With `require=False` the result has `shift_at`, the same position, and `skipped`, the values kept out.

## References

Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed. Oxford University
Press. Chapter 2 (the local level model, with its diagnostic tests of the forecast errors in section 2.12),
chapter 4 (the Kalman filter) and chapter 5 (the exact diffuse start).

Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*
65(2):297-303.
