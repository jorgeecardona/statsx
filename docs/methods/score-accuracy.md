# Accuracy of a score against a reference

Use this when a test gives a score, such as the total of a questionnaire, and a reference standard
says who has the condition. `band_likelihood_ratios(ScoreBands(...))` returns one likelihood ratio
per band of the score, each with an interval. The module is `statsx.scorebands`.

`statsx.roc` works on one score per person: `roc_curve` returns the ROC points, `auc` the area under
the curve with an interval, and `compare_auc` the test of two areas measured on the same people.

For a test that gives yes or no, see
[Accuracy of a yes/no test against a reference](accuracy.md).

## The bands

`ScoreBands` holds two rows of counts, lowest scores first:

| | Band 1 | Band 2 | ... | Band k | Total |
|---|---|---|---|---|---|
| `with_condition` | \(a_1\) | \(a_2\) | ... | \(a_k\) | \(n_1\) |
| `without_condition` | \(b_1\) | \(b_2\) | ... | \(b_k\) | \(n_0\) |

`ScoreBands.from_scores(scores, condition, cuts)` counts them from one score per person. A score equal
to a cut goes to the band above it. With cuts 5 and 10 the bands are `< 5`, `5 to < 10` and `>= 10`.

## Likelihood ratio of a band

\[
LR_j = \frac{a_j / n_1}{b_j / n_0}, \qquad
SE(\ln LR_j) = \sqrt{\frac{1}{a_j} - \frac{1}{n_1} + \frac{1}{b_j} - \frac{1}{n_0}} .
\]

The interval is the log method: \(\exp(\ln LR_j \pm z \cdot SE)\). \(LR_j\) is the likelihood ratio of a
positive result of the yes/no test "the score is in band \(j\)". So the formula and its coverage are
those of `lr_positive` in `statsx.accuracy`. \(LR_j\) is also the slope of the segment of the ROC
curve for that band.

Use a band ratio as any likelihood ratio: `post_test_probability(result.ratios[j], pre_test)` gives the
probability of the condition for a person whose score is in band \(j\).

Each interval is for its own band. With several bands, the chance that all intervals hold their true
value at once is lower than the level.

## Zero counts, small counts and empty bands

- A band with \(a_j = 0\) or \(b_j = 0\) has a ratio of 0 or no ratio, and no standard error. The
  function adds 0.5 to the four cells of the table "band \(j\) or another band": \(a_j\), \(b_j\),
  \(n_1 - a_j\) and \(n_0 - b_j\). Only that band changes. `added_to_cells` has 0.5 for that band, and
  `cautions` has a line. Read the ratio as "very small" or "very large", not as a measurement.
- A count under 5 gives a `SmallCellWarning` and a line in `cautions`. With `small_cells="refuse"` it
  raises `UnfittableInput`. 5 is a convention. The coverage table of
  [the 2x2 page](accuracy.md#small-cells) shows how far the log method can be off.
- A band with nobody in it has no likelihood ratio. The function raises `UnfittableInput`. Merge the
  band with a neighbour.
- A count that is not a whole number is taken as a weighted count and gives a
  `WeightedCountWarning`, as in `diagnostic_accuracy`.

## Monotone ratios

The observed ratios can go down between two bands where the score goes up. Often that is noise. Pass
`monotone="increasing"` when a higher score means the condition is more likely, or
`monotone="decreasing"` when it means less likely.

The function then pools neighbouring bands until no ratio goes the wrong way. It uses the
pool-adjacent-violators algorithm on the share with the condition in each band,
\(a_j / (a_j + b_j)\), weighted by \(a_j + b_j\). The ratio of a pooled group is the ratio of its summed
counts. The pooled groups are the segments of the convex hull of the ROC curve (Fawcett and
Niculescu-Mizil 2007).

The result has two more fields:

- `monotone_ratios`: one value per band. Bands of one pooled group share one value.
- `pooled`: the groups, as tuples of band positions from 0.

The monotone ratios have no interval. The data choose which bands are pooled. An interval computed
from the pooled counts takes that choice as fixed in advance, so it is too narrow. statsx knows no
standard interval that is valid after the pooling, and gives none. The intervals in `ratios` are those
of the bands before pooling.

A monotone ratio gets no 0.5, so it can be 0 or infinite. A ratio of 0 means that nobody with the
condition was in the group. It does not mean that the condition is ruled out.

## ROC points

`roc_curve(scores, condition)` returns a `RocCurve`. Point \(k\) is the yes/no test "positive when the
score is at least `thresholds[k]`". There is one point per distinct score, from the highest to the
lowest, after a first point with an infinite threshold and nobody positive. People with the same score
are on one point, so ties need no rule.

- `true_positives` and `false_positives` are the counts at each point.
- `sensitivity` and `specificity` are the shares.
- `area` is the area under the points joined by straight lines.
- `table(threshold)` is the `TwoByTwo` of that cut. Pass it to `diagnostic_accuracy` for sensitivity,
  specificity and likelihood ratios with intervals.

A higher score must mean that the condition is more likely. If your score goes the other way, pass
`-scores`. A cut chosen from the same data because it gives the best numbers gives numbers that are
too good.

## Area under the curve

`auc(scores, condition)` returns the area as an `Estimate`. With \(X_i\) the scores of the \(m\) people
with the condition and \(Y_j\) the scores of the \(n\) people without it:

\[
\hat\theta = \frac{1}{mn} \sum_{i} \sum_{j} \psi(X_i, Y_j), \qquad
\psi(X, Y) = 1 \text{ if } X > Y, \; \tfrac12 \text{ if } X = Y, \; 0 \text{ if } X < Y .
\]

It estimates the chance that a person with the condition has the higher score, with a tie counted as a
half. It is the Mann-Whitney statistic divided by \(mn\), and it equals `RocCurve.area`.

The variance is that of DeLong, DeLong and Clarke-Pearson (1988). Let \(V_{10}(X_i)\) be the mean of
\(\psi(X_i, Y_j)\) over \(j\), and \(V_{01}(Y_j)\) the mean over \(i\). With \(S_{10}\) the sample
variance of the \(V_{10}\) (divisor \(m - 1\)) and \(S_{01}\) that of the \(V_{01}\) (divisor \(n - 1\)):

\[
\widehat{\mathrm{var}}(\hat\theta) = \frac{S_{10}}{m} + \frac{S_{01}}{n} .
\]

statsx computes the \(V_{10}\) and \(V_{01}\) from midranks, as Sun and Xu (2014) do, so the cost grows
as \(N \log N\) and not as \(mn\).

Two intervals, with \(se\) the square root of the variance:

- `method="logit"` (default):
  \(\operatorname{logit}\hat\theta \pm z \cdot se / (\hat\theta (1 - \hat\theta))\), transformed back. It
  stays inside (0, 1).
- `method="wald"`: \(\hat\theta \pm z \cdot se\), cut to [0, 1]. This is the interval of DeLong et al.

## Where the interval of the area is poor

Coverage in 4,000 simulated samples from two normal distributions with equal spread, at 95% (a test
checks each number). "No interval" is the share of samples where the two groups did not overlap. The
coverage is among the other samples.

| With the condition | Without | True area | logit | wald | No interval |
|---|---|---|---|---|---|
| 50 | 50 | 0.80 | 95.3% | 94.0% | 0.0% |
| 20 | 20 | 0.80 | 95.8% | 92.4% | 0.0% |
| 20 | 20 | 0.95 | 96.4% | 85.8% | 1.8% |
| 10 | 10 | 0.90 | 97.7% | 86.2% | 5.0% |

- No overlap. When every person with the condition scores above every person without it, the area is
  1 and the variance estimate is 0. Neither method has an interval then. `auc` raises
  `UnfittableInput`. It never returns an interval of zero width. `roc_curve(...).area` still gives the
  area. The same holds for an area of 0.
- Small groups. The variance is a large-sample estimate. A group under 10 people gives a
  `SmallGroupWarning`. 10 is a convention and not a proven limit. A group of one person raises
  `UnfittableInput`.
- Area near 1. The Wald interval holds the true area too rarely: 86% in the table. The logit interval
  is wider than it needs to be.
- Other distributions. The table is for normal scores. It is not a guarantee for your scores.

## Two areas on the same people

`compare_auc(scores_a, scores_b, condition)` tests whether two scores have the same area. Row \(i\) of
the three arrays is one person. For two scores, \(S_{10}\) and \(S_{01}\) are 2x2 covariance matrices
of the \(V_{10}\) and \(V_{01}\) of the two scores, and

\[
S = \frac{S_{10}}{m} + \frac{S_{01}}{n}, \qquad
z = \frac{\hat\theta_a - \hat\theta_b}{\sqrt{S_{aa} + S_{bb} - 2 S_{ab}}} .
\]

The p-value is two-sided, from the normal distribution. The result has `area_a`, `area_b`,
`difference` (an `Estimate` with the interval \(\text{difference} \pm z \cdot se\)), `statistic` and
`p_value`.

- The test uses the covariance of the two areas. It is not valid for two scores measured on different
  people.
- When the variance of the difference is 0, there is no test and the function raises
  `UnfittableInput`. This happens when both scores put everyone in the same order.
- The test compares areas. Two curves that cross can have the same area.

## What it assumes

- The reference standard is right.
- People are independent. All people with the condition share one chance of each band, and all people
  without it share another.
- The cuts were chosen before looking at the counts. Cuts chosen to make a ratio large give a ratio
  that is too large.
- The results hold only for people like those of the study. Every `Estimate` says this in its
  `assumption`.
- The counts are large enough for the log method.
- With `monotone=`: the true likelihood ratio never goes the other way along the score. The pooling
  does not test this.
- For `statsx.roc`: a higher score means the condition is more likely, and the groups are large enough
  for the variance of DeLong et al.
- For `compare_auc`: both scores come from the same people, and each person has both.

## What the library checks and does not check

Checked: each count is finite and at least 0, there are at least 2 bands, both groups have at least
one person, no band is empty, the cuts are strictly increasing, each score is finite, and the condition
is 0 or 1. A zero count, a count under 5 and a weighted count each give a warning and a line in
`cautions`. In `statsx.roc`: both groups have people, each has at least 2 for an interval, a group
under 10 warns, and an area of 0 or 1 or a difference with zero variance raises.

Not checked:

- That the reference is right, or that everyone got it.
- That the bands are in the order of the score.
- That the true ratios are monotone when you ask for monotone ratios.
- That the intervals hold all at once.
- That a higher score means the condition is more likely. An area under 0.5 is returned as it is.
- That the interval of the area has its stated coverage for your scores.

## Example

The counts are made up: a questionnaire in five bands, 98 people with the condition and 900 without.

```python
from statsx.accuracy import post_test_probability
from statsx.scorebands import ScoreBands, band_likelihood_ratios

bands = ScoreBands(
    with_condition=(6, 12, 5, 30, 45),
    without_condition=(400, 250, 120, 80, 50),
    labels=("0-4", "5-9", "10-14", "15-19", "20-27"),
)
r = band_likelihood_ratios(bands, monotone="increasing")
assert r.monotone_ratios is not None
for label, e, m in zip(bands.labels, r.ratios, r.monotone_ratios):
    print(f"{label:6s} {e.estimate:6.3f} [{e.interval.lower:.3f}, {e.interval.upper:.3f}]  monotone {m:6.3f}")
print(r.pooled)
after = post_test_probability(r.ratios[4], [0.05, 0.2])
print([f"{p:.3f} [{lo:.3f}, {hi:.3f}]" for p, lo, hi in zip(after.post_test, after.lower, after.upper)])
```

```text
0-4     0.138 [0.063, 0.300]  monotone  0.138
5-9     0.441 [0.257, 0.757]  monotone  0.422
10-14   0.383 [0.160, 0.913]  monotone  0.422
15-19   3.444 [2.393, 4.957]  monotone  3.444
20-27   8.265 [5.856, 11.666]  monotone  8.265
((0,), (1, 2), (3,), (4,))
['0.303 [0.236, 0.380]', '0.674 [0.594, 0.745]']
```

The ratio of band `10-14` is below the ratio of band `5-9`, so the two bands are pooled. A score of 20
or more moves a pre-test probability of 5% to about 30%.

The ROC points, the area and a paired comparison, on made-up scores of 12 people:

```python
import warnings
from statsx.roc import auc, compare_auc, roc_curve

condition = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
long_form = [9, 8, 8, 6, 5, 3, 7, 5, 4, 3, 2, 1]
short_form = [4, 3, 2, 3, 1, 2, 3, 2, 1, 2, 0, 1]

curve = roc_curve(long_form, condition)
for t, se, sp in zip(curve.thresholds, curve.sensitivity, curve.specificity):
    print(f"score >= {t:3g}  sensitivity {se:.2f}  specificity {sp:.2f}")
print(curve.table(5))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # 6 people per group: SmallGroupWarning
    a = auc(long_form, condition)
    c = compare_auc(long_form, short_form, condition)
print(f"area {a.estimate:.3f} [{a.interval.lower:.3f}, {a.interval.upper:.3f}]")
d = c.difference
print(f"areas {c.area_a:.3f} and {c.area_b:.3f}")
print(f"difference {d.estimate:.3f} [{d.interval.lower:.3f}, {d.interval.upper:.3f}]  z {c.statistic:.2f}  p {c.p_value:.2f}")
```

```text
score >= inf  sensitivity 0.00  specificity 1.00
score >=   9  sensitivity 0.17  specificity 1.00
score >=   8  sensitivity 0.50  specificity 1.00
score >=   7  sensitivity 0.50  specificity 0.83
score >=   6  sensitivity 0.67  specificity 0.83
score >=   5  sensitivity 0.83  specificity 0.67
score >=   4  sensitivity 0.83  specificity 0.50
score >=   3  sensitivity 1.00  specificity 0.33
score >=   2  sensitivity 1.00  specificity 0.17
score >=   1  sensitivity 1.00  specificity 0.00
TwoByTwo(true_positives=5, false_positives=2, false_negatives=1, true_negatives=4)
area 0.833 [0.473, 0.965]
areas 0.833 and 0.750
difference 0.083 [-0.140, 0.306]  z 0.73  p 0.46
```

With 6 people per group the interval of the area is very wide, and the function warns.

## Checked in the tests

- Each ratio and interval equals `lr_positive` of the 2x2 table "in the band or not", and one interval
  matches a value computed by hand.
- With two bands, the two ratios are `lr_negative` and `lr_positive` of the 2x2 table.
- A zero count adds 0.5 to the four cells of that band only. A count under 5 warns, or raises with
  `small_cells="refuse"`. An empty band and a missing group raise.
- The monotone ratios match `fit_isotonic` of `statsx.calibration` (another implementation of pool
  adjacent violators) on 8 random tables, and `"decreasing"` is `"increasing"` on the reversed bands.
- `from_scores` puts a score equal to a cut in the band above.
- The area, its variance and the covariance of two areas match the formulas of DeLong et al. computed
  from all \(m \cdot n\) pairs, on 6 samples with many ties. One area matches a count by hand.
- The paired test rejects about 5% of the time when the two true areas are equal.
- `table(threshold)` is the 2x2 table counted directly, and the slope of each ROC segment is the
  likelihood ratio of that band.
- Groups that do not overlap, a group of one, and two scores with the same order raise.
- The coverage numbers in the table above are the simulated coverage.

## References

- Simel, D. L., Samsa, G. P., and Matchar, D. B. (1991). Likelihood ratios with confidence: sample
  size estimation for diagnostic test studies. *Journal of Clinical Epidemiology* 44(8):763-770.
  <https://doi.org/10.1016/0895-4356(91)90128-V>
- Peirce, J. C., and Cornell, R. G. (1993). Integrating stratum-specific likelihood ratios with the
  analysis of ROC curves. *Medical Decision Making* 13(2):141-151.
  <https://doi.org/10.1177/0272989X9301300208>
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or
  more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*
  44(3):837-845. <https://doi.org/10.2307/2531595>
- Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under
  correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*
  21(11):1389-1393. <https://doi.org/10.1109/LSP.2014.2337313>
- Qin, G., and Hotilovac, L. (2008). Comparison of non-parametric confidence intervals for the area
  under the ROC curve of a continuous-scale diagnostic test. *Statistical Methods in Medical Research*
  17(2):207-221. <https://doi.org/10.1177/0962280207087173>
- Ayer, M., Brunk, H. D., Ewing, G. M., Reid, W. T., and Silverman, E. (1955). An empirical
  distribution function for sampling with incomplete information. *Annals of Mathematical Statistics*
  26(4):641-647. <https://doi.org/10.1214/aoms/1177728423>
- Fawcett, T., and Niculescu-Mizil, A. (2007). PAV and the ROC convex hull. *Machine Learning*
  68(1):97-106. <https://doi.org/10.1007/s10994-007-5011-0>
