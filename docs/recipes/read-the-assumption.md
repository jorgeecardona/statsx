# Every result shows its assumption

Use this page before you act on a number from `statsx`. Read the `assumption` field of the result,
then run the check that goes with it.

## Read the assumption

Every fit, test and check that a public function returns has an `assumption` field. It says in one
or two sentences what the number rests on. It is plain text, so you can log it next to the number.

```python
import numpy as np

from statsx.eta import fit_duration

rng = np.random.default_rng(0)
files = rng.integers(5, 300, 60).astype(float)
seconds = np.exp(0.5 + 0.9 * np.log1p(files) + rng.normal(0.0, 0.2, 60))
model = fit_duration(seconds, {"files": files})
print(model.assumption)
```

```text
log(duration) is linear in log(1 + parameter) with independent normal noise of constant variance, and a Normal-Inverse-Gamma prior; a new run comes from the same process as the past runs.
```

The text says what the data must be like. It does not say the data are like that. The check does.

## Run the check

A check looks at your data for what contradicts the assumption. It does not show that the model is
right. With few values it finds only a large departure.

| Result | Check | What it finds |
|---|---|---|
| `TrendFit` | `fit.predictive_check()` | tails, season phase, zeros, autocorrelation |
| `DurationModel` | `model.check()` | a far run, runs that follow each other, a non-normal shape |
| `paired_t_test`, paired `tost` | `result.normality` | skewed or heavy-tailed differences (20 or more pairs) |
| `anomaly_scores` | `scores.check` | errors that are not white, or a wrong noise level |

`anomaly_scores` refuses to return flags when its check fails (`FilterCheckError`). Pass
`require=False` to get the scores and read `scores.check` yourself.

Here one run of the data above takes six times too long:

```python
seconds[30] *= 6.0
check = fit_duration(seconds, {"files": files}).check()
print(check.passed)
for reason in check.reasons:
    print(reason)
```

```text
False
one run is 5.3 standard deviations from the fit (p = 9.3e-05): a run the model does not expect, or noise with heavier tails
the residuals are not normal (p = 1.3e-14, skewness 2.80): the interval assumes normal noise
```

An empty `reasons` and `passed` equal to True mean that no check failed.

Paired differences carry their shape test:

```python
from statsx.paired import paired_t_test

before = rng.normal(10.0, 1.0, 60)
after = before + rng.exponential(1.0, 60)
result = paired_t_test(after, before)
print(result.normality.passed, round(result.normality.skewness, 2))
```

```text
False 1.42
```

A small p-value from the t test on skewed differences is not exact. Use `sign_test` or `wilcoxon`
then. See [Tests for paired results](../methods/tests.md).
