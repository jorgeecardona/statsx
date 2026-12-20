# Trend of the true count when records can be missed

Use `fit_trend_with_detection` when your counts come from a classifier or a review step that finds
only a share of the true events, and that share changed on a date you know. The module is
`statsx.detection`.

The trend of the observed counts shows a change of the share as if the true count had changed. This
function separates the two, with a prior that you give.

## The model

The true count of month \(t\) has the mean \(\mu_t\) of `fit_trend`: a level, a slope, a season and a
random-walk drift. Each true event is seen with probability \(p_s\), where \(s\) is the segment of month
\(t\). The segments are cut at the dates in `changepoints`.

Seeing each event by an independent draw thins the count. A Poisson count with mean \(\mu_t\) becomes a
Poisson count with mean \(p_s \mu_t\). A negative binomial count of size \(r\) becomes a negative
binomial count of the same size \(r\) with mean \(p_s \mu_t\) (Royle 2004). So the log mean of the
observed count is

\[
\log(p_s \mu_t) = \log \mu_t + \log p_s,
\]

a step of the log mean at each date. The fit adds one step column for each date to `fit_trend`. The
prior of each log ratio \(\log(p_s / p_{s-1})\) is normal with sd `change_sd`. The prior of \(p_0\) is the
`Beta` you pass. Every \(p_s\) is at most 1, and the fit applies that rule.

```python
import warnings

import numpy as np

from statsx.conjugate import Beta
from statsx.detection import fit_trend_with_detection

rng = np.random.default_rng(1)
weeks = np.arange(104)
seen = np.where(weeks < 52, 0.16, 0.8)  # the share seen: it grows 5 times at week 52
counts = rng.poisson(seen * 100 * np.exp(rng.normal(0.0, 0.05, 104))).astype(float)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = fit_trend_with_detection(
        counts, changepoints=[52], detection=Beta(8, 32), harmonics=0
    )
for rate in (*fit.detection, *fit.ratios):
    print(f"{rate.name:9} {rate.mean:5.2f}  data share {rate.data_share:.2f}")
observed = np.exp(fit.observed_trend[:, [10, 90]]).mean(axis=0)
true = np.exp(fit.true_trend[:, [10, 90]]).mean(axis=0)
print("observed trend, week 10 and 90:", observed.round(0))
print("true trend, week 10 and 90:    ", true.round(0))
```

```text
p_0        0.17  data share 0.34
p_1        0.72  data share 0.97
p_1 / p_0  4.25  data share 1.00
observed trend, week 10 and 90: [16. 77.]
true trend, week 10 and 90:     [ 99. 115.]
```

The observed trend rises by a factor of 5 (16 to 77). The true trend stays between 99 and 115, near the
100 of the data.

## What the data tell and what the prior tells

Only \(p_s \mu_t\) is identified. Two numbers follow.

- The ratio \(p_s / p_{s-1}\) is set by the data. The jump of the observed mean at the date is the jump of
  the rate, because the model says the true count does not jump there. `data_share` of a ratio is near 1.
- The size of \(p_0\) is set by your prior. The true count is the observed level divided by \(p_0\), so a
  prior mean of 0.1 gives twice the count of a prior mean of 0.2. The shape of the trend does not change.

Each `RateEstimate` has `data_share` and `prior_share`. The data share is \(1 - \mathrm{Var}(\text{posterior}) /
\mathrm{Var}(\text{prior})\) of the log of the rate, at least 0 (the posterior contraction of Betancourt
2018). Near 0 means the prior decides. The function warns with `WeakIdentificationWarning` for each rate
with a data share under 0.2, and says which.

## What it assumes

- The true count does not jump at a date. If it did, the step is read as a change of the rate. The two
  cannot be told apart with one series and a date.
- Each true event is seen with one probability in a segment, independent of the others and of the count.
- Every observed record is a true event. A record added by mistake (a false positive) is not modelled.
  A false-positive rate adds a constant to the mean, which the log-linear structure cannot hold.
- The prior of \(p_0\) and `change_sd` are statements you make. The result depends on them as the data
  share says.
- The rest of the assumptions of `fit_trend`: a season that repeats, a level that moves smoothly, counts
  independent given the mean.

## What the library checks and does not check

Checked: at least one date, dates increasing, whole and inside the series, at least 4 observed months in
every segment, a prior with positive shapes, and `change_sd` above 0. The fit check of `fit_trend` runs
as usual. The fit is refused when the prior of \(p_0\) leaves under 5% probability to the rates the data
allow, which means the data need a detection rate above 1 under your prior.

Not checked:

- That the dates are the dates the rate changed. A date a month late splits the change in two.
- That the true count did not jump with the rate.
- That the prior of \(p_0\) is right. When the later rate is close to 1, the rule \(p_s \le 1\) pulls
  \(p_0\) down and the true count up, by a fifth to a quarter when the later rate is 1 and the first is 0.2.

## Checked in the tests

- The observed trend shows the step and the true trend does not, with a 90% interval of the change that
  holds 0.
- Over 30 simulated series the 90% interval of the true level holds the truth at least 85% of the time.
- The interval of the ratio holds the true ratio and its data share is above 0.8.
- A prior mean of 0.1 against 0.05 halves the true level and keeps the shape.
- A rate set by the prior warns; a rate set by the data does not.
- A true jump at the date is read as a change of the rate, as this page says.
- Binomial thinning of a negative binomial count keeps its size (the identity the module uses).
- A fit without a date, a prior, a valid segment or a prior that needs a rate above 1 is refused.

## References

Royle, J. A. (2004). N-mixture models for estimating population size from spatially replicated counts.
*Biometrics* 60(1):108-115. <https://doi.org/10.1111/j.0006-341X.2004.00142.x>. The binomial detection
layer. Royle uses repeat visits to identify the rate. This module has one count for each month and takes
the prior instead.

Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods*, 2nd ed. Oxford
University Press. Chapter 4.

Betancourt, M. (2018). Towards a principled Bayesian workflow. Case study. The posterior contraction.
