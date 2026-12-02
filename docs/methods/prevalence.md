# Prevalence and accuracy without a perfect reference

Use this when no reference standard says who has the condition. The module is `statsx.prevalence`.

- `rogan_gladen(positives, tested, sensitivity=..., specificity=...)`: you know the sensitivity and
  specificity of a test, and you want the prevalence in a population where you only have the test.
- `hui_walter(first, second)`: you have two yes/no tests on the same people, in two populations, and
  you know the accuracy of neither test. It returns the sensitivity and specificity of both tests
  and the prevalence of both populations.

With a reference standard, use [Accuracy of a yes/no test against a reference](accuracy.md).

## Prevalence corrected for the error of a test

The share of positive tests (apparent prevalence, \(AP\)) is not the prevalence \(P\). With
sensitivity \(Se\) and specificity \(Sp\):

\[
AP = P \cdot Se + (1 - P)(1 - Sp).
\]

Solved for \(P\), this is the estimate of Rogan and Gladen (1978), with \(J = Se + Sp - 1\):

\[
\hat P = \frac{AP + Sp - 1}{J}.
\]

`rogan_gladen` returns a `CorrectedPrevalence`:

- `prevalence`: the `Estimate`, inside \([0, 1]\), with its interval.
- `apparent`: the share of positives with its interval.
- `raw`: the number the formula gives, before any cut.
- `truncated`: True when `raw` was outside \([0, 1]\).
- `sensitivity`, `specificity`, `standard_error`.

### An estimate below 0 or above 1

A true \(AP\) lies between \(1 - Sp\) (nobody has the condition) and \(Se\) (everybody has it). An
observed \(AP\) can be outside that range by chance, or because \(Se\) and \(Sp\) are not those of
the test in this population. The formula then gives a number below 0 or above 1.

- The function sets `prevalence` to 0 or 1, keeps the number in `raw`, sets `truncated` and gives a
  `TruncatedEstimateWarning`.
- When the whole interval is below 0 or above 1, the function raises `UnfittableInput`. The data
  then contradict the sensitivity and specificity given, and no prevalence fits both.

Example: 3 positives of 100 with \(Sp = 0.95\). The test alone gives 5% positives among people
without the condition, so \(\hat P = (0.03 - 0.05) / 0.85 = -0.024\). The result is 0, with a
warning.

### The interval

There are two cases.

**Sensitivity and specificity given as numbers.** They are taken as known. The interval of \(AP\)
from [`proportion_interval`](intervals.md) (`method="wilson"` by default) is put through the
formula, and the ends are cut to \([0, 1]\). The formula rises with \(AP\), so the interval holds
the true \(P\) exactly when the interval of \(AP\) holds the true \(AP\): the coverage is that of
the interval of the proportion. `epi.prev` of the R package epiR computes its Wilson and Blaker
intervals the same way. This interval is too narrow when \(Se\) and \(Sp\) are estimates.

**A `ValidationSample`.** `ValidationSample(correct, total)` is a sensitivity estimated on `total`
people with the condition, or a specificity estimated on `total` people without it. The interval is
\(\hat P \pm z \cdot SE\), cut to \([0, 1]\), with the variance attributed to Rogan and Gladen
(1978):

\[
\widehat{Var}(\hat P) = \frac{1}{J^2}\left[\frac{AP(1 - AP)}{n}
+ \hat P^2 \frac{Se(1 - Se)}{n_{Se}} + (1 - \hat P)^2 \frac{Sp(1 - Sp)}{n_{Sp}}\right].
\]

It is the delta method on the formula with three independent binomial samples. The term of a value
given as a number is 0.

Coverage of this interval at 95%, 4000 simulated samples per row. Each number has a simulation error
of about 0.4 points. No sample was refused.

| Prevalence | \(Se\) | \(Sp\) | Tested | \(n_{Se}\) | \(n_{Sp}\) | Coverage |
|---|---|---|---|---|---|---|
| 0.20 | 0.90 | 0.95 | 1000 | 200 | 400 | 95.1% |
| 0.20 | 0.90 | 0.95 | 300 | 50 | 50 | 94.6% |
| 0.05 | 0.90 | 0.95 | 1000 | 200 | 400 | 94.8% |
| 0.05 | 0.90 | 0.95 | 300 | 50 | 50 | 91.2% |
| 0.02 | 0.90 | 0.99 | 1000 | 100 | 300 | 94.4% |
| 0.50 | 0.70 | 0.80 | 300 | 50 | 50 | 97.3% |
| 0.30 | 0.95 | 0.98 | 500 | 30 | 30 | 96.4% |

Where it is poor:

- A low prevalence with small validation samples: 91.2% in the table.
- A validation sample with no error (`correct == total`). Its term of the variance is 0, as if the
  value were known. The interval is then too narrow.

Reiczigel, Földi and Ózsvári (2010) and Lang and Reiczigel (2014) give other intervals for this
problem. statsx does not compute them.

### Example

```python
from statsx.prevalence import ValidationSample, rogan_gladen

known = rogan_gladen(120, 1000, sensitivity=0.90, specificity=0.95)
p = known.prevalence
print(f"apparent  {known.apparent.estimate:.3f}")
print(f"corrected {p.estimate:.3f} [{p.interval.lower:.3f}, {p.interval.upper:.3f}]")

estimated = rogan_gladen(
    120,
    1000,
    sensitivity=ValidationSample(correct=90, total=100),
    specificity=ValidationSample(correct=190, total=200),
)
p = estimated.prevalence
print(f"corrected {p.estimate:.3f} [{p.interval.lower:.3f}, {p.interval.upper:.3f}]")
print(f"standard error {estimated.standard_error:.4f}")
```

```text
apparent  0.120
corrected 0.082 [0.060, 0.108]
corrected 0.082 [0.042, 0.123]
standard error 0.0208
```

By hand: \(J = 0.90 + 0.95 - 1 = 0.85\) and \(\hat P = (0.12 - 0.05) / 0.85 = 0.0824\). The second
interval is wider because it has the error of the two validation samples.

## Two tests in two populations

`TwoTests` holds the counts of one population:

| | Test 2 positive | Test 2 negative |
|---|---|---|
| Test 1 positive | `both_positive` | `first_only` |
| Test 1 negative | `second_only` | `both_negative` |

`hui_walter(first, second)` takes one `TwoTests` per population.

### The model

The model of Hui and Walter (1980):

- A person of population \(g\) has the condition with chance \(p_g\), the prevalence.
- Test \(k\) is positive with chance \(Se_k\) for a person with the condition and \(1 - Sp_k\) for a
  person without it.
- Given the true state of the person, the two tests are independent.
- \(Se_k\) and \(Sp_k\) are the same in both populations.

The chance that test 1 gives \(a\) and test 2 gives \(b\) (1 positive, 0 negative) in population
\(g\) is

\[
\pi_g(a, b) = p_g \, Se_1^{a}(1 - Se_1)^{1-a} \, Se_2^{b}(1 - Se_2)^{1-b}
+ (1 - p_g)(1 - Sp_1)^{a} Sp_1^{1-a} (1 - Sp_2)^{b} Sp_2^{1-b}.
\]

The four counts \(n_g(a, b)\) of a population are multinomial with these chances, so the
log-likelihood is \(\sum_g \sum_{a,b} n_g(a, b) \ln \pi_g(a, b)\).

### Six shares for six parameters

Each population has 4 cells whose shares sum to 1, so it gives 3 free shares. Two populations give
6. The model has 6 parameters: \(Se_1, Sp_1, Se_2, Sp_2, p_1, p_2\). Hui and Walter (1980) call the
model saturated. The consequences:

- There are no spare degrees of freedom. No test can say whether the model fits.
- One population is not enough: 3 shares for 5 parameters.
- The two prevalences must differ. With \(p_1 = p_2\) the two populations have the same cell
  chances, so they give 3 shares for 5 parameters, and many sets of values fit equally well.

### The estimate

The six equations "chance of a cell = share of the cell" have a closed solution (Hui and Walter
1980). statsx computes it from the share of positives of each test, \(a_g\) and \(b_g\), and the
covariance of the two tests, \(c_g\), in each population. Under the model, with
\(D = p_1 - p_2\) and \(J_k = Se_k + Sp_k - 1\):

\[
a_1 - a_2 = D J_1, \qquad b_1 - b_2 = D J_2, \qquad c_g = p_g (1 - p_g) J_1 J_2 .
\]

- When all six numbers of the solution are inside \([0, 1]\), it is the maximum likelihood estimate.
  The fitted chances equal the observed shares, and no model for the tables has a higher likelihood.
  `deviance` is 0.
- Otherwise no point inside the range fits the tables exactly. The maximum is then on the edge of
  the range (a parameter at 0 or 1) or at a point where the model is not identified. Hui and
  Walter (1980) say to maximise the likelihood numerically then.
- The search. statsx searches from `n_starts` random starting points (50 by default) and from the
  closed solution cut to the range. Each search is up to 200 steps of the EM algorithm and then
  Fisher scoring with the parameters at 0 or 1 held there. The estimate is the end point with the
  highest likelihood. `n_starts_at_maximum` says how many starts ended there.

The EM steps. With \(w_g(a, b)\) the chance that a person in cell \((a, b)\) of population \(g\) has
the condition, given the current values (the first term of \(\pi_g(a, b)\) over \(\pi_g(a, b)\)):

\[
p_g = \frac{\sum_{a,b} n_g w_g}{n_g}, \qquad
Se_1 = \frac{\sum_g \sum_{a,b} a \, n_g w_g}{\sum_g \sum_{a,b} n_g w_g}, \qquad
Sp_1 = \frac{\sum_g \sum_{a,b} (1 - a) \, n_g (1 - w_g)}{\sum_g \sum_{a,b} n_g (1 - w_g)},
\]

and the same for test 2 with \(b\). These are the usual steps for a mixture of two classes. They
were derived for this model and not taken from a paper.

### The mirror solution

The likelihood does not change when every person changes true state:

\[
Se_k \to 1 - Sp_k, \qquad Sp_k \to 1 - Se_k, \qquad p_g \to 1 - p_g .
\]

So there are always two solutions, and the data cannot say which is true. `hui_walter` returns the
one with \(Se_1 + Sp_1 > 1\): test 1 is positive more often with the condition than without it. Hui
and Walter (1980) use the same rule. The other solution is in `mirror`, in the order of
`PARAMETERS`. If test 1 is in fact worse than chance, the mirror is the true one.

Only test 1 decides. Test 2 can come out with \(Se_2 + Sp_2 < 1\). With \(Se_1 + Sp_1 = 1\) exactly,
the rule uses test 2.

### Intervals

Each interval is the estimate \(\pm z \cdot SE\), cut to \([0, 1]\). The standard errors come from
the inverse of the Fisher information of the two multinomials at the estimate. `covariance` holds
that matrix, in the order of `PARAMETERS`. The intervals are large-sample approximations.

### An estimate on the edge

When a parameter is 0 or 1:

- `at_boundary` names it, and you get a `BoundaryEstimateWarning`.
- No interval is given: both ends of every interval are NaN, and `covariance` is NaN. The
  large-sample theory does not hold on the edge.
- `deviance` is above 0 when the model does not fit the tables exactly. That is the usual case on
  the edge.

This happens by chance with small samples, with tests near perfect, and with prevalences close to
each other. It also happens when the model is wrong for the data.

### Equal or close prevalences

- A test with exactly the same share of positives in both populations is refused with
  `UnfittableInput`. The difference of the two shares estimates \((p_1 - p_2) J_k\). At 0 the six
  equations have no single solution.
- When the interval of \(p_1 - p_2\) holds 0, you get a `WeakIdentificationWarning`. The estimates
  are then unstable and the intervals very wide.
- When the information matrix cannot be inverted, or two starts end at different estimates with the
  same likelihood, `identified` is False, you get the same warning, and no interval is given.

### Where the intervals are poor

Coverage at 95%. 2000 simulated samples per row from the model, with \(Se_1 = Sp_1 = 0.9\),
\(Se_2 = 0.8\), \(Sp_2 = 0.95\) unless stated. The coverage is over the samples that have an
interval, and the range is over the six parameters. Each number has a simulation error of about 0.5
points.

| Prevalences | People per population | Coverage | Estimate on the edge |
|---|---|---|---|
| 0.1, 0.6 | 1000 | 94.6% to 95.2% | 0.0% |
| 0.1, 0.6 | 300 | 93.5% to 94.9% | 0.2% |
| 0.1, 0.6 | 100 | 93.3% to 96.8% | 10.5% |
| 0.1, 0.6, tests 0.7/0.8 and 0.6/0.85 | 1000 | 94.0% to 95.4% | 0.1% |
| 0.05, 0.5, tests 0.95/0.99 and 0.9/0.98 | 1000 | 94.2% to 96.1% | 0.6% |
| 0.2, 0.4 | 1000 | 95.4% to 97.3% | 3.0% |
| 0.2, 0.4 | 300 | 95.9% to 99.9% | 28.1% |
| 0.30, 0.33 (400 samples) | 1000 | 100% | 84.2% |

- Prevalences far apart: the intervals hold the true value near 95% of the time.
- Prevalences close to each other: many samples have an estimate on the edge and no interval. The
  intervals of the others are wider than their level needs.
- The table is for data from the model. It says nothing about tests that are not independent given
  the true state.

A population under 100 people gives a `SmallSampleWarning` (the class of `statsx.reliability`). 100
is a convention.

### Example

The data of Hui and Walter (1980): the Mantoux test (test 1) and the Tine test (test 2) for
tuberculosis, in a school district and in a sanatorium.

```python
from statsx.prevalence import TwoTests, hui_walter

school = TwoTests(both_positive=14, first_only=4, second_only=9, both_negative=528)
sanatorium = TwoTests(both_positive=887, first_only=31, second_only=37, both_negative=367)
result = hui_walter(school, sanatorium)

def show(name, e):
    print(f"{name} {e.estimate:.4f} [{e.interval.lower:.4f}, {e.interval.upper:.4f}]")

show("sensitivity, Mantoux   ", result.sensitivity[0])
show("specificity, Mantoux   ", result.specificity[0])
show("sensitivity, Tine      ", result.sensitivity[1])
show("specificity, Tine      ", result.specificity[1])
show("prevalence, school     ", result.prevalence[0])
show("prevalence, sanatorium ", result.prevalence[1])
print("on the edge", result.at_boundary, "deviance", round(result.deviance, 6))
print("mirror", [round(v, 4) for v in result.mirror])
```

```text
sensitivity, Mantoux    0.9661 [0.9525, 0.9797]
specificity, Mantoux    0.9933 [0.9859, 1.0000]
sensitivity, Tine       0.9688 [0.9566, 0.9810]
specificity, Tine       0.9841 [0.9731, 0.9951]
prevalence, school      0.0268 [0.0129, 0.0408]
prevalence, sanatorium  0.7168 [0.6917, 0.7419]
on the edge () deviance 0.0
mirror [0.0067, 0.0339, 0.0159, 0.0312, 0.9732, 0.2832]
```

Hui and Walter (1980) report the error rates \(1 - Sp\) and \(1 - Se\): 0.0067 and 0.0339 for
Mantoux, 0.0159 and 0.0312 for Tine, and prevalences 0.0268 and 0.7168. The numbers above are the
same.

## What it assumes

`rogan_gladen`:

- The people tested are a simple random sample of the population. For a survey with weights or
  clusters the interval is wrong.
- The sensitivity and specificity are those of the test in this population. Both change with the
  spectrum of the condition, so values from a study of hospital patients can be wrong for a
  screening population.
- Given as numbers, the sensitivity and specificity have no error.
- Given as validation samples, the two samples are independent of each other and of the people
  tested.

`hui_walter`:

- Conditional independence. Given the true state of a person, the result of one test says nothing
  about the result of the other. Two tests that measure the same thing (two antibody tests) often
  fail this: they make the same errors on the same people. The estimates of sensitivity and
  specificity are then too high.
- Constant accuracy. Each test has the same sensitivity and the same specificity in both
  populations. This fails when the condition is more advanced in one population.
- Different prevalences. The further apart, the more precise the estimates.
- Test 1 is better than chance: \(Se_1 + Sp_1 > 1\). The data cannot check this.
- People are independent, and each population is a simple random sample.

## What the library checks and does not check

Checked:

- The counts are whole numbers and not negative, and no population is empty.
- `rogan_gladen`: \(Se + Sp > 1\), an estimate outside \([0, 1]\) (warning), an interval with no
  point in \([0, 1]\) (refused).
- `hui_walter`: a test with the same share of positives in both populations (refused), an estimate
  on the edge (warning, no interval), an interval of \(p_1 - p_2\) that holds 0 (warning), an
  information matrix that cannot be inverted (warning, no interval), starts that end at different
  estimates with the same likelihood (warning, no interval), a population under 100 people
  (warning).
- Each search ends where the derivative of the log-likelihood is 0 for the free parameters and
  points out of the range for the parameters at 0 or 1. If no search ends, the function raises
  `HuiWalterFitError`.

Not checked:

- Conditional independence and constant accuracy. With two tests and two populations the data cannot
  check them: the model has no spare degrees of freedom.
- Which of the two mirror solutions is true.
- That the sensitivity and specificity given to `rogan_gladen` hold in your population.
- That the random starts found the highest maximum on the edge. More starts (`n_starts`) lower the
  risk.
- That the intervals have their stated coverage for your data.

## Checked in the tests

- The corrected prevalence, its standard error and both intervals equal values computed by hand.
- The Rogan-Gladen variance equals the variance of 200,000 simulated estimates, within 3%.
- With known accuracy, the interval holds the true prevalence exactly when the interval of the
  share holds the true share.
- The tuberculosis example gives the six estimates and the six standard errors that Hui and Walter
  (1980) published, to 4 decimals.
- The standard errors equal those from the second derivatives of the log-likelihood, computed by
  finite differences on a likelihood written a second time, cell by cell.
- The search from 40 random starts ends at the closed solution.
- An estimate on the edge equals the result of `scipy.optimize.minimize` (L-BFGS-B with bounds, the
  best of 40 starts) to 6 decimals. scipy is not a dependency: the values are stored in the test.
- No point of 8000 random points has a higher likelihood than the estimate, for an interior estimate
  and for one on the edge.
- Counts that are exactly the expected ones give back the parameters. A sample of 80,000 people
  gives them back within 0.015.
- Swapping the populations or the tests swaps the estimates. Reversing the results of test 2 gives
  one minus its sensitivity and specificity.
- A smaller run of each coverage simulation. The tables above are from longer runs of the same
  functions, `rogan_gladen_coverage` and `hui_walter_coverage` in `tests/test_prevalence.py`.

Not checked:

- Rogan and Gladen (1978) was not read. The formula is as quoted by Reiczigel, Földi and Ózsvári
  (2010). The variance is as given by Rosin, Shook-Sa, Cole and Hudgens (2021, equation 1), who
  attribute it to Rogan and Gladen, and it was derived again by the delta method.
- Lang and Reiczigel (2014) was not read.
- The closed solution in the code was derived from the three relations above. It was not compared
  term by term with the formulas printed in Hui and Walter (1980). It gives their published numbers.
- Not checked against R. The source of `epiR::epi.prev` was read on 2026-12-02 to confirm how it
  computes its intervals. No value of an R package was computed.

## References

- Rogan, W. J., & Gladen, B. (1978). Estimating prevalence from the results of a screening test.
  *American Journal of Epidemiology* 107(1):71-76.
  <https://doi.org/10.1093/oxfordjournals.aje.a112510>
- Hui, S. L., & Walter, S. D. (1980). Estimating the error rates of diagnostic tests. *Biometrics*
  36(1):167-171. <https://doi.org/10.2307/2530508>
- Reiczigel, J., Földi, J., & Ózsvári, L. (2010). Exact confidence limits for prevalence of a
  disease with an imperfect diagnostic test. *Epidemiology and Infection* 138(11):1674-1678.
  <https://doi.org/10.1017/S0950268810000385>
- Lang, Z., & Reiczigel, J. (2014). Confidence limits for prevalence of disease adjusted for
  estimated sensitivity and specificity. *Preventive Veterinary Medicine* 113(1):13-22.
  <https://doi.org/10.1016/j.prevetmed.2013.09.015>
- Rosin, S. P., Shook-Sa, B. E., Cole, S. R., & Hudgens, M. G. (2021). Estimating SARS-CoV-2
  seroprevalence. <https://arxiv.org/abs/2111.02910>
- Stevenson, M., et al. epiR: Tools for the Analysis of Epidemiological Data. R package.
  <https://CRAN.R-project.org/package=epiR>
