# Reliability of a sum score: alpha and omega

Use this when a questionnaire or a test has several items and you report their sum. Pass an array with
one row per person and one column per item. `cronbach_alpha(items)` returns Cronbach's alpha.
`mcdonald_omega(items)` returns McDonald's omega. Each has a bootstrap interval that resamples people.
The module is `statsx.reliability`.

Reliability is the share of the variance of the sum score that is not measurement error.

This is not agreement between raters. `krippendorff_alpha` in
[Agreement between raters](agreement.md) is another quantity with the same Greek letter. It is also
not the reliability diagram of [Calibration](calibration.md).

## Alpha

With \(k\) items, \(S\) their sample covariance matrix, \(\operatorname{tr}(S)\) the sum of the item
variances and \(\mathbf{1}'S\mathbf{1}\) the variance of the sum score (Cronbach 1951):

\[
\hat\alpha = \frac{k}{k-1}\left(1 - \frac{\operatorname{tr}(S)}{\mathbf{1}'S\mathbf{1}}\right) .
\]

- Alpha equals the reliability when the errors are uncorrelated and all items have the same loading
  on one factor (essential tau-equivalence).
- With uncorrelated errors and unequal loadings, alpha is below the reliability.
- With correlated errors, alpha can be above the reliability.
- Alpha can be negative when items go against each other.
- For 0/1 items it is formula 20 of Kuder and Richardson (1937).

`cronbach_alpha` returns an `Estimate`.

## Omega

The one-factor model is \(\Sigma = \lambda\lambda' + \operatorname{diag}(\psi)\), with \(\lambda_i\)
the loading of item \(i\) and \(\psi_i\) its unique variance. statsx computes omega total under one
factor (McDonald 1999, p. 89). It does not compute omega hierarchical, which needs a model with group
factors.

\[
\hat\omega = \frac{\left(\sum_i \hat\lambda_i\right)^2}
                  {\left(\sum_i \hat\lambda_i\right)^2 + \sum_i \hat\psi_i}
\qquad \text{or} \qquad
\hat\omega_{\text{observed}} = \frac{\left(\sum_i \hat\lambda_i\right)^2}{\mathbf{1}'S\mathbf{1}} .
\]

- `total_variance="model"` (default) is the first form. The denominator is the variance of the sum
  score that the model implies. This is coefficient omega of McDonald (1999).
- `total_variance="observed"` is the second form. The denominator is the observed variance of the sum
  score. Kelley and Pornprasertmanit (2016) recommend it when one factor does not fit exactly. They
  call it hierarchical omega. It can be above 1 when the model fits badly.

The two forms are equal when the model reproduces the covariances. `psych::omega` in R by default fits
the correlation matrix by minres and not by maximum likelihood, so its numbers differ from both.

`mcdonald_omega` returns an `OmegaResult`:

- `omega`: the `Estimate`.
- `fit`: a `OneFactorFit` with `loadings`, `uniquenesses`, `standardized_loadings`, `heywood`, `rmsr`
  and `iterations`.
- `total_variance`: the form you asked for.

`fit_one_factor(covariance)` fits the model to a covariance or correlation matrix you already have.
`OneFactorFit.omega` is then omega with the model variance.

## How the model is fitted

- Estimator. Maximum likelihood under normal items (Jöreskog 1967). The model is fitted to the
  correlation matrix \(R\). The loadings are then multiplied by the standard deviations of the items.
  Maximum likelihood gives the same omega on any scale of the items.
- Algorithm. A damped Newton method on the loadings and unique variances together. It minimises
  \(F = \ln\det\Sigma + \operatorname{tr}(R\Sigma^{-1})\). A step is taken only when it lowers \(F\).
  The start is that of Jöreskog (1967): unique variances from the diagonal of \(R^{-1}\).
- Convergence. The fit ends when every derivative of \(F\) is below \(10^{-8}\) in size, for each
  loading and each unique variance that is not at its lower bound. It is a check of the first-order
  conditions, not of the step size. At that point the second derivatives are checked too. If \(F\)
  still goes down in one direction (a saddle point), the fit moves that way and goes on.
- No convergence. A fit that does not end in 200 iterations raises `OneFactorFitError`. A resample
  that does not converge counts as a resample with no value (see below).
- Local minima. One start is used. Another local minimum is not searched for. While this was built, a
  better minimum than the one found was seen only with Heywood cases in samples of 12 to 50 people.

## Heywood cases

A Heywood case is a fit where a unique variance wants to be 0 or negative. statsx keeps each
standardized unique variance at or above `HEYWOOD_FLOOR`, 0.005, the default lower bound of
`factanal` in R.

- An item at the bound is listed in `OneFactorFit.heywood`.
- `mcdonald_omega` gives a `HeywoodWarning`. Omega is then the estimate under that bound.
- Heywood cases are frequent with 3 items, with few people, and with one loading near 1.

## What is refused and what warns

Refused with `UnfittableInput`:

- Fewer than 2 items for alpha, fewer than 3 for omega. With 2 items the model has more parameters
  than the covariance matrix has entries.
- For omega, no more people than items. The covariance matrix is then singular.
- A constant item. Its correlations do not exist. Drop it.
- A sum score with no variance.
- A bootstrap resample with no value. With very few people, some resamples have no variance or too
  few items that vary. The function then gives no interval and no estimate.

Refused with `ValueError`: a missing value (NaN), unless you pass `missing="listwise"`. That drops
every person with a missing value, and `n` in the result is the number of people left. There is no
pairwise option.

Warnings:

- `ItemDirectionWarning`: an item goes against the others. For alpha, its covariance with the sum of
  the other items is negative. For omega, its loading is negative. Such an item lowers both numbers. If
  the item is negatively keyed, name it in `reverse=[...]`. It is then scored as \(-x\), which changes
  the covariances as \(\max + \min - x\) does. The functions never reverse an item on their own.
- `SmallSampleWarning`: fewer than `SMALL_SAMPLE` people, 100.
- `HeywoodWarning`: see above.

In a resample, an item can be constant when it is not constant in the data. It then has variance 0
and adds nothing to the sum score. Alpha is computed as it is. Omega is fitted on the other items.

## Where the interval is poor

Coverage of the percentile interval at 95%. 500 simulated samples per row from a one-factor model
with normal items and loadings spread evenly from 0.4 to 0.8, 400 resamples per sample. Each interval
is checked against the true value of its own quantity. Each number has a simulation error of about
1 point. No sample was refused.

| People | Items | alpha | omega, model | omega, observed |
|---|---|---|---|---|
| 30 | 6 | 90.6% | 92.0% | 95.0% |
| 50 | 6 | 92.6% | 94.0% | 95.4% |
| 100 | 6 | 93.0% | 94.2% | 94.2% |
| 200 | 6 | 91.6% | 92.8% | 92.6% |
| 50 | 3 | 92.8% | 91.2% | 90.0% |

- Every row. The interval holds the true value in 91% to 95% of the samples, not in 95%. It is lowest
  for alpha with 30 people.
- Few people. The warning under 100 people is a convention. The table shows no sharp limit.
- Three items. The model has no spare degrees of freedom and Heywood cases are frequent.
- A model that does not fit. Kelley and Pornprasertmanit (2016) report poor coverage of the
  interval of omega with the model variance when one factor does not fit, most of all with few people
  and high reliability. The table is for a model that fits.
- Items with few categories. The model is for continuous items. For 0/1 and short ordinal items,
  loadings from product-moment correlations are too low. `polychoric_matrix` of
  [Polychoric correlation of ordinal items](polychoric.md) gives the matrix to fit instead, with
  `fit_one_factor`.
- Other distributions. The table is for normal items. It is not a guarantee for your items.

`method="bca"` and `method="basic"` are the other intervals of [the bootstrap](intervals.md). statsx
has not measured their coverage for these statistics.

For the parameters of each item and the level of each person, see
[Graded response model for ordered answers](graded-response.md).

## What it assumes

- People are independent, and they are a sample of the people you care about.
- The sum score is the plain sum of the items, with no weights.
- Alpha as reliability: uncorrelated errors and equal loadings on one factor.
- Omega: one factor, uncorrelated errors, and continuous items. The fit also assumes normal items.
  The bootstrap interval does not.
- Each item is keyed in the same direction, after `reverse`.
- With `missing="listwise"`: the people with a missing value do not differ from the others.

## What the library checks and does not check

Checked: the array is 2-D, no value is infinite, a missing value is refused or the person dropped,
there are enough items and people, no item is constant, the sum score has variance, the fit reaches
its first-order conditions at a point that is not a saddle point, and every resample has a value. An
item against the others, fewer than 100 people and a Heywood case each give a warning.

Not checked:

- That one factor fits. `fit.rmsr` is the root mean square of the residual correlations. The two forms
  of omega differ when it is large. There is no test of fit.
- That the errors are uncorrelated.
- That the items are continuous or normal.
- That the fit is the global minimum.
- That a warned item is negatively keyed. It can also be a bad item.
- That the interval has its stated coverage for your items and sample size.

## Example

Made-up answers of 300 people to five items on a scale from 1 to 5. Item 4 is negatively keyed.

```python
import numpy as np
from statsx.reliability import cronbach_alpha, mcdonald_omega

rng = np.random.default_rng(7)
trait = rng.normal(size=(300, 1))
loadings = np.array([0.8, 0.7, 0.6, 0.5, 0.4])
noise = rng.normal(size=(300, 5)) * np.sqrt(1 - loadings**2)
answers = np.clip(np.round(3 + trait * loadings + noise), 1, 5)
answers[:, 4] = 6 - answers[:, 4]

alpha = cronbach_alpha(answers, reverse=[4])
result = mcdonald_omega(answers, reverse=[4])
omega = result.omega
print(f"alpha {alpha.estimate:.3f} [{alpha.interval.lower:.3f}, {alpha.interval.upper:.3f}]")
print(f"omega {omega.estimate:.3f} [{omega.interval.lower:.3f}, {omega.interval.upper:.3f}]")
print("standardized loadings", np.round(result.fit.standardized_loadings, 2))
print("Heywood items", result.fit.heywood, "rmsr", round(result.fit.rmsr, 3))
```

```text
alpha 0.710 [0.650, 0.756]
omega 0.718 [0.662, 0.764]
standardized loadings [0.74 0.68 0.59 0.48 0.4 ]
Heywood items () rmsr 0.023
```

Omega is above alpha because the loadings are not equal. Without `reverse=[4]` both functions give
an `ItemDirectionWarning` that names item 4, and both numbers are lower.

## Checked in the tests

- Alpha equals a value computed by hand, formula 20 of Kuder and Richardson on 0/1 items, and the
  Spearman-Brown formula on items with equal correlations.
- The fit recovers the loadings of an exact one-factor covariance matrix, and omega is then the value
  of the formula.
- With three items the loadings equal their closed form, \(\lambda_1^2 = r_{12} r_{13} / r_{23}\).
- On simulated samples the loadings equal those of another algorithm (EM, Rubin and Thayer 1982), and
  the likelihood equations hold.
- In samples of 12 people the fit never ends at a saddle point: second derivatives computed by
  differences have no negative direction.
- In a simulated sample of 20,000 people from a known model, alpha and omega are within 0.01 of their
  true values.
- Alpha equals omega when all loadings are equal. The two forms of omega are equal when the model
  fits and differ when two items share extra covariance.
- Omega is the same when the items change units.
- A Heywood case is kept at the bound, listed and warned about.
- A negatively keyed item warns, and `reverse` gives the result of the data keyed the right way.
- A missing value raises, and `missing="listwise"` gives the result of the complete rows.
- The interval is the bootstrap over people of the same statistic, computed one resample at a time.
- A smaller run of the coverage simulation (100 samples of 100 people, 200 resamples) gives coverage
  between 89% and 99% for the three intervals. The table above is from a longer run of the same
  function, `coverage` in `tests/test_reliability.py`. The tests do not repeat that run.

## References

- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*
  16(3):297-334. <https://doi.org/10.1007/BF02310555>
- Kuder, G. F., and Richardson, M. W. (1937). The theory of the estimation of test reliability.
  *Psychometrika* 2(3):151-160. <https://doi.org/10.1007/BF02288391>
- McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Lawrence Erlbaum Associates.
- Jöreskog, K. G. (1967). Some contributions to maximum likelihood factor analysis. *Psychometrika*
  32(4):443-482. <https://doi.org/10.1007/BF02289658>
- Kelley, K., and Pornprasertmanit, S. (2016). Confidence intervals for population reliability
  coefficients: evaluation of methods, recommendations, and software for composite measures.
  *Psychological Methods* 21(1):69-92. <https://doi.org/10.1037/a0040086>
- Dunn, T. J., Baguley, T., and Brunsden, V. (2014). From alpha to omega: a practical solution to the
  pervasive problem of internal consistency estimation. *British Journal of Psychology*
  105(3):399-412. <https://doi.org/10.1111/bjop.12046>
- Rubin, D. B., and Thayer, D. T. (1982). EM algorithms for ML factor analysis. *Psychometrika*
  47(1):69-76. <https://doi.org/10.1007/BF02293851>
