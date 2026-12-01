# Accuracy of a score against a reference

Use this when a test gives a score, such as the total of a questionnaire, and a reference standard
says who has the condition. `band_likelihood_ratios(ScoreBands(...))` returns one likelihood ratio
per band of the score, each with an interval. The module is `statsx.scorebands`.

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

## What the library checks and does not check

Checked: each count is finite and at least 0, there are at least 2 bands, both groups have at least
one person, no band is empty, the cuts are strictly increasing, each score is finite, and the condition
is 0 or 1. A zero count, a count under 5 and a weighted count each give a warning and a line in
`cautions`.

Not checked:

- That the reference is right, or that everyone got it.
- That the bands are in the order of the score.
- That the true ratios are monotone when you ask for monotone ratios.
- That the intervals hold all at once.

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

## Checked in the tests

- Each ratio and interval equals `lr_positive` of the 2x2 table "in the band or not", and one interval
  matches a value computed by hand.
- With two bands, the two ratios are `lr_negative` and `lr_positive` of the 2x2 table.
- A zero count adds 0.5 to the four cells of that band only. A count under 5 warns, or raises with
  `small_cells="refuse"`. An empty band and a missing group raise.
- The monotone ratios match `fit_isotonic` of `statsx.calibration` (another implementation of pool
  adjacent violators) on 8 random tables, and `"decreasing"` is `"increasing"` on the reversed bands.
- `from_scores` puts a score equal to a cut in the band above.

## References

- Simel, D. L., Samsa, G. P., and Matchar, D. B. (1991). Likelihood ratios with confidence: sample
  size estimation for diagnostic test studies. *Journal of Clinical Epidemiology* 44(8):763-770.
  <https://doi.org/10.1016/0895-4356(91)90128-V>
- Peirce, J. C., and Cornell, R. G. (1993). Integrating stratum-specific likelihood ratios with the
  analysis of ROC curves. *Medical Decision Making* 13(2):141-151.
  <https://doi.org/10.1177/0272989X9301300208>
- Ayer, M., Brunk, H. D., Ewing, G. M., Reid, W. T., and Silverman, E. (1955). An empirical
  distribution function for sampling with incomplete information. *Annals of Mathematical Statistics*
  26(4):641-647. <https://doi.org/10.1214/aoms/1177728423>
- Fawcett, T., and Niculescu-Mizil, A. (2007). PAV and the ROC convex hull. *Machine Learning*
  68(1):97-106. <https://doi.org/10.1007/s10994-007-5011-0>
