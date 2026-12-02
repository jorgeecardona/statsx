# Pooled sensitivity and specificity of several studies

Use this when several studies each report a 2x2 table of the same yes/no test against a reference,
and you want one sensitivity and one specificity for all of them. The module is `statsx.meta`.

- `pool_accuracy(studies)`: the pooled sensitivity and specificity with intervals, the
  between-study variances and correlation, and a confidence and a prediction region.

For one study, use [Accuracy of a yes/no test against a reference](accuracy.md).

## The example

The AUDIT-C data of the R package mada: 14 studies of a short alcohol questionnaire. Two studies
have no false negative.

```python
import warnings

from statsx.accuracy import TwoByTwo
from statsx.meta import pool_accuracy

rows = [  # TP, FN, FP, TN
    (47, 9, 101, 738), (126, 51, 272, 1543), (19, 10, 12, 192), (36, 3, 78, 276),
    (130, 19, 211, 959), (84, 2, 68, 89), (68, 0, 112, 423), (752, 0, 3226, 2977),
    (59, 5, 55, 136), (142, 50, 571, 2788), (137, 24, 107, 358), (57, 3, 103, 437),
    (34, 1, 21, 56), (152, 51, 88, 264),
]
studies = [
    TwoByTwo(true_positives=tp, false_negatives=fn, false_positives=fp, true_negatives=tn)
    for tp, fn, fp, tn in rows
]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = pool_accuracy(studies, corrected_studies="all_if_any")

def show(name, e):
    print(f"{name} {e.estimate:.3f} [{e.interval.lower:.3f}, {e.interval.upper:.3f}]")

show("sensitivity", result.sensitivity)
show("specificity", result.specificity)
b = result.between
print(f"between-study SD {b.variance_sensitivity ** 0.5:.3f} {b.variance_specificity ** 0.5:.3f}")
print(f"correlation {b.correlation:.3f}")
print("on the edge", result.at_boundary)
print([w.category.__name__ for w in caught])
region = result.confidence_region()
print(f"region: sensitivity {region.sensitivity.min():.3f} to {region.sensitivity.max():.3f}")
```

```text
sensitivity 0.891 [0.808, 0.941]
specificity 0.780 [0.715, 0.833]
between-study SD 1.175 0.638
correlation -0.854
on the edge ()
['ContinuityCorrectionWarning']
region: sensitivity 0.761 to 0.954
```

`summary(reitsma(AuditC))` in the mada vignette prints sensitivity 0.891 (0.808 to 0.941), false
positive rate 0.220 (0.167 to 0.285), standard deviations 1.175 and 0.638, and correlation 0.854.
mada models the false positive rate, so its correlation has the opposite sign, and
\(1 - 0.220 = 0.780\). `corrected_studies="all_if_any"` is the default of mada, and it is not the
default here (see [Zero cells](#zero-cells)).

## The model

Study \(i\) has \(TP_i\), \(FN_i\), \(FP_i\), \(TN_i\). Its observed logits and their variances
are:

\[
y_i = \begin{pmatrix} \ln(TP_i / FN_i) \\ \ln(TN_i / FP_i) \end{pmatrix},
\qquad
S_i = \begin{pmatrix} 1/TP_i + 1/FN_i & 0 \\ 0 & 1/TN_i + 1/FP_i \end{pmatrix}.
\]

The first entry of \(y_i\) is the logit of the sensitivity, the second the logit of the
specificity. \(S_i\) is the delta-method variance of a logit, and it is taken as known. The model
has two levels:

\[
y_i \mid \theta_i \sim N(\theta_i, S_i), \qquad \theta_i \sim N(\mu, \Sigma),
\qquad\text{so}\qquad y_i \sim N(\mu, \Sigma + S_i).
\]

- \(\theta_i\): the true logit sensitivity and logit specificity of study \(i\).
- \(\mu\): their means over studies. The pooled sensitivity is \(\mathrm{expit}(\mu_1)\). It is the
  median sensitivity over studies, not the mean.
- \(\Sigma\): the between-study covariance, two variances and a correlation. Studies that use a
  stricter threshold have a lower sensitivity and a higher specificity, so the correlation is often
  negative.

This is the bivariate model of Reitsma et al. (2005), in the form that the mada vignette states and
`mada::reitsma` fits. Harbord et al. (2007) show that, with no covariates, it is the hierarchical
summary ROC model of Rutter and Gatsonis written with other parameters (their abstract says so; the
paper was not read).

## Zero cells

A zero cell gives an infinite logit. `corrected_studies` sets what happens:

- `"zero_cell"` (default): `correction` (0.5) is added to the four cells of each study that has a
  zero cell. The other studies keep their counts.
- `"all_if_any"`: when one study has a zero cell, the correction is added to every study. This is
  the default of mada (`correction.control = "all"`).
- `"none"`: a study with a zero cell is refused.

A corrected study gives a `ContinuityCorrectionWarning`, and `PooledAccuracy.corrected` lists the
studies. The pooled values change with the number added. On the example, with `"zero_cell"`, the
pooled sensitivity is 0.899 with 0.5 and 0.882 with 0.1: a smaller number gives the two studies a
higher logit and a much larger variance, so a smaller weight.

The correction exists only because of the normal approximation. A model with the binomial
likelihood for the counts (Chu and Cole 2006) needs none. statsx does not have that model. When
many studies are small or have zero cells, use it (`metandi` in Stata, `glmer` in R).

## The fit

`method="reml"` (default) maximises the restricted likelihood, `method="ml"` the full likelihood.
With \(W_i = (\Sigma + S_i)^{-1}\), the mean at a given \(\Sigma\) is the weighted mean

\[
\hat\mu(\Sigma) = \Big(\sum_i W_i\Big)^{-1} \sum_i W_i y_i ,
\]

and with \(r_i = y_i - \hat\mu\) and \(n\) studies:

\[
\ell_{ML}(\Sigma) = -n \ln(2\pi) - \tfrac12 \sum_i \ln\det(\Sigma + S_i) - \tfrac12 \sum_i r_i^\top W_i r_i,
\]

\[
\ell_{REML}(\Sigma) = \ell_{ML}(\Sigma) + \ln(2\pi) - \tfrac12 \ln\det\Big(\sum_i W_i\Big).
\]

The REML form is the one in `remlprof.fn` of the R package mvmeta, which mada calls.

Why REML is the default:

- It is the default of mada.
- ML does not count the two estimated means, so its variances are smaller. On the example the
  between-study standard deviations are 1.11 and 0.61 by ML and 1.17 and 0.64 by REML.
- In the simulation below its intervals hold the true value more often.

Stata's `metandi` uses ML, with the binomial likelihood.

The search:

1. \(\Sigma = L L^\top\) with \(L\) lower triangular, so every step gives an allowed matrix.
2. A step is a Newton step with Levenberg-Marquardt damping. It is taken only when the likelihood
   does not go down.
3. The search runs from 5 starts over full matrices and from 3 starts over matrices of rank 1
   (a correlation of -1 or 1). The zero matrix is also a candidate.
4. A candidate is kept only when it passes the first-order condition for a maximum over the allowed
   matrices: with \(G = \partial \ell / \partial \Sigma\), \(G\) has no positive eigenvalue and
   \(G \Sigma = 0\). Inside the range this is \(G = 0\).
5. The estimate is the kept candidate with the highest likelihood. Of two with the same likelihood,
   the one of lower rank is taken, so an estimate on the edge is exactly on the edge.

When no candidate passes, the function raises `PoolingFitError`. The search was written for statsx
and is not taken from a paper.

## Intervals

The covariance of the two estimated means is \(C = (\sum_i W_i)^{-1}\) at the estimated \(\Sigma\)
(`PooledAccuracy.logit_covariance`). Each interval is \(\hat\mu_k \pm z \sqrt{C_{kk}}\) on the
logit scale, put through the inverse logit. mada does the same.

\(\Sigma\) is taken as known. With few studies it is poorly estimated and the interval is too
narrow. No interval is given for the between-study variances and correlation.

Coverage at 95%. 400 simulated meta-analyses per row from the model with binomial counts: mean
sensitivity 0.80 and specificity 0.90, between-study standard deviations 0.5 and 0.6 on the logit
scale, correlation -0.4, 30 to 300 people per group. Each number has a simulation error of about
1.5 points. No fit failed.

| Studies | Method | Sensitivity | Specificity | Confidence region | Estimate on the edge |
|---|---|---|---|---|---|
| 5 | REML | 86.3% | 85.8% | 95.5% | 38.0% |
| 5 | ML | 82.8% | 84.3% | 92.8% | 52.3% |
| 10 | REML | 90.3% | 92.3% | 92.5% | 8.0% |
| 10 | ML | 88.0% | 90.0% | 90.3% | 10.8% |
| 30 | REML | 94.3% | 92.8% | 93.8% | 0.0% |
| 30 | ML | 93.5% | 92.5% | 93.0% | 0.0% |

- With 5 or 10 studies the intervals hold the true value less often than 95%.
- ML is worse than REML in every row.
- With 5 studies, 38% to 52% of the estimates of \(\Sigma\) are on the edge.

## Regions

A ROC plot shows \(1 - \) specificity on x and sensitivity on y. The pooled point is
`(1 - result.specificity.estimate, result.sensitivity.estimate)`.

- `result.confidence_region()`: where the pooled point can be. The edge of the ellipse
  \((m - \hat\mu)^\top C^{-1} (m - \hat\mu) = c\) on the logit scale, put through the inverse logit.
- `result.prediction_region()`: where the true sensitivity and specificity of one new study can be.
  The same ellipse with \(C + \hat\Sigma\) in place of \(C\). It is not a region for the values a
  new study observes: those also have the sampling error of that study.

Both return a `Region` with the arrays `sensitivity` and `specificity`.

\(c = 2 F_{2,\,n-2}\), twice the `level` quantile of the F distribution with 2 and \(n - 2\) degrees
of freedom. This is what `metandiplot` of Stata's metandi computes. In closed form:

\[
c = (n - 2)\left[(1 - \text{level})^{-2/(n-2)} - 1\right].
\]

mada draws its confidence region with the chi-square quantile \(-2\ln(1 - \text{level})\). It is
the limit of \(c\) for many studies and it is smaller: 5.99 against 7.77 at 95% with 14 studies.
mada has no prediction region.

No summary ROC curve is returned. mada and metandi each draw one from the same estimates, by
different formulas, and neither was checked here.

## On the edge

The estimate of \(\Sigma\) can be on the edge of its range:

- A correlation of exactly -1 or 1 (`at_boundary` holds `"correlation"`).
- A variance of 0 (`"variance_sensitivity"` or `"variance_specificity"`). The correlation is then
  NaN.

The function gives a `BoundaryCovarianceWarning`. The pooled values, the intervals and the regions
are still returned. They take \(\Sigma\) as known, and here the data did not fix it, so they are
likely too narrow. This is common with few studies (38% of the samples with 5 studies above).

Studies with identical tables give both variances 0. The pooled values are then those of one study,
with the variance divided by the number of studies.

## What it assumes

- The true logit sensitivity and logit specificity of the studies follow one bivariate normal
  distribution. A second group of studies (another threshold, another population) breaks this.
- The observed logits are normal with known variances. This is poor for small studies and for a
  sensitivity or specificity near 0 or 1. The exact binomial model does not need it.
- Studies are independent. Two tables from the same people are not.
- Each study has a correct reference standard, as in [accuracy](accuracy.md).
- The studies are all the studies. Studies that were not published because of their result move
  the pooled values.
- The intervals and regions need many studies.

## What the library checks and does not check

Checked:

- At least 3 studies. Whole counts. Each study has people with the condition and people without it.
- A zero cell: corrected with a warning, or refused with `corrected_studies="none"`.
- Fewer than 10 studies: a `FewStudiesWarning`. 10 is a convention and not a proven limit.
- An estimate on the edge: a `BoundaryCovarianceWarning`.
- Each kept candidate passes the first-order condition for a maximum.

Not checked:

- That the studies used the same threshold. Studies with different thresholds are pooled as if they
  were one test, and the pooled point then has no clear meaning.
- That the kept candidate is the highest maximum. The first-order condition also holds at a lower
  maximum. `n_starts_at_maximum` says how many of the `n_starts` searches ended at the estimate.
- Normality of the true logits, outliers, and publication bias.
- That the intervals have their stated coverage for your data.

## Checked in the tests

- The AUDIT-C example gives the numbers of `summary(reitsma(AuditC))` printed in the mada vignette,
  to the 3 or 4 decimals printed: both means, both standard errors, both intervals, both
  between-study standard deviations and the correlation. The log-likelihood equals the printed
  31.5640 after adding the change of scale that `reitsma.R` adds.
- With the same within-study variances in every study, the estimate equals the closed solution
  (covariance of the logits minus \(S\)), for REML and ML, and the interval equals a value computed
  by hand.
- Identical studies give both variances 0, a warning, and the interval computed by hand.
- The estimate equals the result of `scipy.optimize.minimize` (Nelder-Mead then BFGS, the best of
  40 starts) on a likelihood written a second time, study by study: for AUDIT-C and for a data set
  with a correlation of -1, for REML and ML. scipy is not a dependency: the values are stored in
  the test.
- No point of 400 random matrices around the estimate has a higher likelihood, for the same four
  cases.
- The derivative \(G\) equals finite differences of the likelihood written a second time.
- 400 large simulated studies give back the means, variances and correlation.
- Swapping the two groups swaps sensitivity and specificity.
- The points of both regions satisfy the equation of the ellipse, with the tabled value
  \(F_{2,12} = 3.885\).
- A smaller run of the coverage simulation. The table above is from a longer run of the same
  function, `pooling_coverage` in `tests/test_meta.py`.

Not checked:

- Reitsma et al. (2005) was not read past its abstract. The model is the one the mada vignette
  states and attributes to that paper. The example data of the paper were not used.
- Chu and Cole (2006) and the article of Harbord and Whiting (2009) were not read. The file
  `metandiplot.ado` was read for the two regions.
- No value of R or Stata was computed here. The mada numbers are those printed in its vignette. The
  counts are from `data/AuditC.rda` of the package, read on 2026-12-02.
- The prediction region was not compared with numbers from metandi, only with its formula.

## References

- Reitsma, J. B., Glas, A. S., Rutjes, A. W. S., Scholten, R. J. P. M., Bossuyt, P. M., &
  Zwinderman, A. H. (2005). Bivariate analysis of sensitivity and specificity produces informative
  summary measures in diagnostic reviews. *Journal of Clinical Epidemiology* 58(10):982-990.
  <https://doi.org/10.1016/j.jclinepi.2005.02.022>
- Doebler, P., & Holling, H. Meta-analysis of diagnostic accuracy with mada. Vignette of the R
  package mada. <https://CRAN.R-project.org/package=mada>
- Gasparrini, A., Armstrong, B., & Kenward, M. G. mvmeta: multivariate and univariate meta-analysis
  and meta-regression. R package. <https://CRAN.R-project.org/package=mvmeta>
- Harbord, R. M., Deeks, J. J., Egger, M., Whiting, P., & Sterne, J. A. C. (2007). A unification of
  models for meta-analysis of diagnostic accuracy studies. *Biostatistics* 8(2):239-251.
  <https://doi.org/10.1093/biostatistics/kxl004>
- Harbord, R. M., & Whiting, P. (2009). metandi: meta-analysis of diagnostic accuracy using
  hierarchical logistic regression. *Stata Journal* 9(2):211-229.
- Chu, H., & Cole, S. R. (2006). Bivariate meta-analysis of sensitivity and specificity with sparse
  data: a generalized linear mixed model approach. *Journal of Clinical Epidemiology*
  59(12):1331-1332. <https://doi.org/10.1016/j.jclinepi.2006.06.011>
