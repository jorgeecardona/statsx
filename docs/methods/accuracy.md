# Accuracy of a yes/no test against a reference

Use this when a test gives yes or no, a reference standard says who has the condition, and you have
the four counts. `diagnostic_accuracy(TwoByTwo(...))` returns sensitivity, specificity, both
likelihood ratios and the diagnostic odds ratio, each with an interval.
`post_test_probability(likelihood_ratio, pre_test)` returns the probability of the condition after a
test result, over the pre-test probabilities you give, with a band. The module is `statsx.accuracy`.

## The table

`TwoByTwo` holds the four counts:

| | Condition present | Condition absent |
|---|---|---|
| Test positive | `true_positives` (TP) | `false_positives` (FP) |
| Test negative | `false_negatives` (FN) | `true_negatives` (TN) |

Below, \(n_1 = TP + FN\) is the number of people with the condition and \(n_0 = FP + TN\) the number
without it.

## What it returns

| Field | Formula | Interval |
|---|---|---|
| `sensitivity` | \(TP / n_1\) | `proportion_interval`, Wilson by default |
| `specificity` | \(TN / n_0\) | `proportion_interval`, Wilson by default |
| `lr_positive` | sensitivity / (1 - specificity) | log method |
| `lr_negative` | (1 - sensitivity) / specificity | log method |
| `diagnostic_odds_ratio` | \(TP \cdot TN / (FP \cdot FN)\) | log method |
| `ppv`, `npv` | Bayes' rule at the prevalence you give | logit method |

The log method takes the normal interval of the logarithm and transforms it back:
\(\exp(\ln LR \pm z \cdot SE)\), with

\[
SE(\ln LR^+) = \sqrt{\frac{1}{TP} - \frac{1}{n_1} + \frac{1}{FP} - \frac{1}{n_0}}, \qquad
SE(\ln LR^-) = \sqrt{\frac{1}{FN} - \frac{1}{n_1} + \frac{1}{TN} - \frac{1}{n_0}},
\]

\[
SE(\ln DOR) = \sqrt{\frac{1}{TP} + \frac{1}{FP} + \frac{1}{FN} + \frac{1}{TN}} .
\]

## Predictive values need a prevalence

`ppv` and `npv` are None unless you pass `prevalence=...`. There is no default. The share of people
with the condition in the table is a prevalence only when the study sampled people without looking at
the reference. A case-control study fixes that share by design.

With a prevalence \(p\), the post-test odds are the pre-test odds times the likelihood ratio:

\[
\frac{PPV}{1 - PPV} = \frac{p}{1 - p} \, LR^+, \qquad
\frac{1 - NPV}{NPV} = \frac{p}{1 - p} \, LR^- .
\]

The interval is the interval of the likelihood ratio put through the same formula. This is the
standard logit interval of Mercaldo, Lau and Zhou (2007). The prevalence is taken as known, so the
interval has no part for its uncertainty.

In a study that did sample people without looking at the reference, the PPV is also the proportion
\(TP / (TP + FP)\): use `proportion_interval(TP, TP + FP)`.

## Post-test probability over a range of pre-test probabilities

Call `post_test_probability(likelihood_ratio, pre_test)` once per test result:

- `r.lr_positive` gives the probability of the condition after a positive result.
- `r.lr_negative` gives the probability of the condition after a negative result. This is
  \(1 - NPV\), not the NPV.

`pre_test` is one probability or an array of them, each in (0, 1). There is no default. For each
pre-test probability \(p\) and likelihood ratio \(LR\):

\[
\text{post-test odds} = \frac{p}{1 - p} \, LR, \qquad
\text{post-test probability} = \frac{p \, LR}{p \, LR + 1 - p} .
\]

The result is a `PostTestCurve` with the arrays `pre_test`, `post_test`, `lower` and `upper`. The band
at \(p\) is the interval of the likelihood ratio put through the same formula.

What the band covers. The formula rises with \(LR\) at every \(p\). So the band holds the whole true
curve exactly when the interval holds the true likelihood ratio. The band has the coverage of that
interval for all pre-test probabilities at once, and it is as good or as poor as that interval (see
the coverage table below).

What the band leaves out. Only the sampling error of the likelihood ratio is in it. The band is too
narrow when:

- The pre-test probability is itself an estimate. The function takes it as known.
- The likelihood ratio differs between the people of the study and the people you test.

The function takes any likelihood ratio that is an `Estimate`, not only one from a 2x2 table. An end
of 0 gives a probability of 0, and an infinite end gives 1.

## Zero cells

With a zero cell, a likelihood ratio or the odds ratio is 0 or not defined, and the log method has no
standard error. The function then adds 0.5 to all four cells. It computes the likelihood ratios, the
odds ratio and the predictive values from that table, estimate and interval both. Sensitivity and
specificity keep the counts as given.

The result says so: `added_to_cells` is 0.5, `cautions` has a line, and you get a `SmallCellWarning`.
So with no false positives, `specificity` is 1 and `lr_positive` is a finite number. That number
depends on the 0.5. Read it as "large", not as a measurement.

## Small cells

The log method is a large-sample approximation. A cell under 5 gives a `SmallCellWarning` and a line
in `cautions`. With `small_cells="refuse"` it raises `UnfittableInput` instead. 5 is a convention and
not a proven limit.

Coverage is the share of samples whose interval holds the true value. These numbers are exact from the
two binomial distributions, at 95% (a test checks each one):

| With the condition | Without | Sensitivity | Specificity | LR+ | LR- | Odds ratio |
|---|---|---|---|---|---|---|
| 73 | 892 | 0.90 | 0.80 | 95.0% | 96.5% | 96.2% |
| 20 | 20 | 0.90 | 0.80 | 96.1% | 95.6% | 97.9% |
| 20 | 200 | 0.95 | 0.99 | 94.8% | 92.5% | 98.3% |
| 10 | 10 | 0.95 | 0.95 | 91.4% | 91.4% | 98.5% |

The smallest expected cell is 7.3 in the first row, 2 in the second, 1 in the third and 0.5 in the
last, where most samples have a zero cell. With small or zero cells the interval of a likelihood ratio
can hold the true value less often than 95%.

## Weighted counts

A cell that is not a whole number is taken as a weighted count, and you get a
`WeightedCountWarning`. The estimates are the weighted estimates. The intervals use the same formulas
with the weighted counts in place of the counts.

That is correct only when each weighted total is the effective sample size of its group, and it is an
approximation even then. In any other case the interval is wrong. It is too narrow when the weights
sum to more than the effective sample size. The function cannot tell which case it is. For a survey
with a complex design, resample the sampling units with `statsx.bootstrap`.

## What it assumes

- The reference standard is right. An error in the reference moves every number here. With no
  perfect reference, see [Prevalence and accuracy without a perfect reference](prevalence.md).
- One study. For several studies of the same test, see
  [Pooled sensitivity and specificity of several studies](meta-accuracy.md).
- People are independent. All people with the condition share one chance of a positive test, and all
  people without it share another.
- The results hold only for people like those of the study. Sensitivity, specificity, the likelihood
  ratios and the odds ratio change with the spectrum of the condition and with the tests done before
  this one. Every `Estimate` says this in its `assumption`.
- Everyone who was tested also got the reference. If only some did, and the test result decided who,
  the counts are biased.
- The prevalence you give for `ppv` and `npv` is the prevalence where the test will be used, and it is
  known.
- Each pre-test probability you give to `post_test_probability` is known, and the likelihood ratio of
  the study holds for the person tested.
- The samples are large enough for the log method. See the coverage table above.

## What the library checks and does not check

Checked: each cell is finite and at least 0, there is at least one person with the condition and one
without, the level and the prevalence are in (0, 1), and the method is known. A zero cell, a cell
under 5 and a weighted count each give a warning and a line in `cautions`. In
`post_test_probability`, each pre-test probability is in (0, 1) and the likelihood ratio and the ends
of its interval are at least 0.

Not checked:

- That the reference is right, or that everyone got it.
- That the people of the study are like the people you will test.
- That weighted totals are effective sample sizes.
- That an interval has its stated coverage for your counts.
- That the `Estimate` you pass to `post_test_probability` is a likelihood ratio.
- That a pre-test probability is right. The band has no part for its error.

## Example

The counts are rebuilt from Spitzer et al. (2006), a questionnaire for generalized anxiety disorder at
a cut-off of 10: sensitivity 65 of 73, specificity 731 of 892. The second part has no false positive.

```python
import warnings
from statsx.accuracy import TwoByTwo, diagnostic_accuracy

table = TwoByTwo(true_positives=65, false_positives=161, false_negatives=8, true_negatives=731)
r = diagnostic_accuracy(table, prevalence=0.05)
for name in ("sensitivity", "specificity", "lr_positive", "lr_negative", "diagnostic_odds_ratio",
             "ppv", "npv"):
    e = getattr(r, name)
    print(f"{name:21s} {e.estimate:6.3f} [{e.interval.lower:.3f}, {e.interval.upper:.3f}]")
print(r.lr_positive.assumption)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    z = diagnostic_accuracy(
        TwoByTwo(true_positives=20, false_positives=0, false_negatives=10, true_negatives=40)
    )
e = z.lr_positive
print(f"added to cells {z.added_to_cells}, LR+ {e.estimate:.1f} [{e.interval.lower:.1f}, {e.interval.upper:.1f}]")
for line in z.cautions:
    print(line)
```

```text
sensitivity            0.890 [0.798, 0.943]
specificity            0.820 [0.793, 0.843]
lr_positive            4.933 [4.198, 5.797]
lr_negative            0.134 [0.069, 0.257]
diagnostic_odds_ratio 36.891 [17.358, 78.404]
ppv                    0.206 [0.181, 0.234]
npv                    0.993 [0.987, 0.996]
people are independent; one chance of a positive test with the condition and one without; log method, large samples; holds only for people like those of the study
added to cells 0.5, LR+ 54.2 [3.4, 862.2]
zero cell (false_positives): 0.5 was added to all four cells for the likelihood ratios, the odds ratio and the predictive values
cell under 5 (false_positives): the log-method intervals are large-sample approximations and can miss their level
```

With a likelihood ratio of 4.9, a positive result at a prevalence of 5% gives a predictive value of
about 21%. In the second table the interval of LR+ is very wide: one false positive more or less
changes it a lot.

The post-test probability over five pre-test probabilities, for each result:

```python
from statsx.accuracy import post_test_probability

grid = [0.01, 0.05, 0.2, 0.5, 0.8]
positive = post_test_probability(r.lr_positive, grid)
negative = post_test_probability(r.lr_negative, grid)
print("pre-test  after a positive result  after a negative result")
for i, p in enumerate(grid):
    print(
        f"{p:8.2f}  {positive.post_test[i]:.3f} [{positive.lower[i]:.3f}, {positive.upper[i]:.3f}]"
        f"     {negative.post_test[i]:.3f} [{negative.lower[i]:.3f}, {negative.upper[i]:.3f}]"
    )
print(positive.assumption)
```

```text
pre-test  after a positive result  after a negative result
    0.01  0.047 [0.041, 0.055]     0.001 [0.001, 0.003]
    0.05  0.206 [0.181, 0.234]     0.007 [0.004, 0.013]
    0.20  0.552 [0.512, 0.592]     0.032 [0.017, 0.060]
    0.50  0.831 [0.808, 0.853]     0.118 [0.065, 0.205]
    0.80  0.952 [0.944, 0.959]     0.348 [0.218, 0.507]
pre-test probability taken as known; band from the interval of the likelihood ratio only; people are independent; one chance of a positive test with the condition and one without; log method, large samples; holds only for people like those of the study
```

## Checked in the tests

- The worked example gives LR+ about 4.9 and LR- about 0.13, and the three log-method intervals match
  values computed by hand.
- Sensitivity and specificity have the interval of `proportion_interval`.
- The predictive values follow Bayes' rule, and their intervals match the logit formulas of Mercaldo,
  Lau and Zhou (2007).
- The post-test probability follows Bayes' rule written with sensitivity and specificity, and its band
  at each pre-test probability is the interval of the predictive value there.
- On 300 simulated tables, the band holds the true curve exactly when the interval holds the true
  likelihood ratio.
- A zero cell adds 0.5 to every cell and says so. A cell under 5 warns, or raises with
  `small_cells="refuse"`.
- Weighted counts give the weighted estimates and a warning.
- The coverage numbers in the table above are the exact coverage.

## References

- Simel, D. L., Samsa, G. P., and Matchar, D. B. (1991). Likelihood ratios with confidence: sample
  size estimation for diagnostic test studies. *Journal of Clinical Epidemiology* 44(8):763-770.
  <https://doi.org/10.1016/0895-4356(91)90128-V>
- Glas, A. S., Lijmer, J. G., Prins, M. H., Bonsel, G. J., and Bossuyt, P. M. M. (2003). The diagnostic
  odds ratio: a single indicator of test performance. *Journal of Clinical Epidemiology*
  56(11):1129-1135. <https://doi.org/10.1016/S0895-4356(03)00177-X>
- Mercaldo, N. D., Lau, K. F., and Zhou, X. H. (2007). Confidence intervals for predictive values with
  an emphasis to case-control studies. *Statistics in Medicine* 26(10):2170-2183.
  <https://doi.org/10.1002/sim.2677>
- Spitzer, R. L., Kroenke, K., Williams, J. B. W., and Lowe, B. (2006). A brief measure for assessing
  generalized anxiety disorder: the GAD-7. *Archives of Internal Medicine* 166(10):1092-1097.
  <https://doi.org/10.1001/archinte.166.10.1092>
