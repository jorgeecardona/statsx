# Polychoric correlation of ordinal items

Use this when the items of a questionnaire have a few ordered answers, such as 1 to 5 or yes/no, and
you need their correlations. `polychoric(x, y)` returns the polychoric correlation of two items.
`polychoric_table(table)` does the same from a table of counts. `polychoric_matrix(items)` returns the
matrix for an array with one row per person and one column per item. Each has a bootstrap interval
that resamples people. The module is `statsx.correlation`.

The product-moment (Pearson) correlation of the category numbers is closer to 0 than the correlation
of what the items measure. The fewer the categories and the more uneven the answers, the larger the
gap. The polychoric correlation estimates the second one, under the model below.

## The model

Each item is a continuous variable that is seen only in classes. A person has two hidden values
\((X, Y)\), standard normal with correlation \(\rho\). Item \(x\) shows category \(i\) when
\(a_{i-1} < X \le a_i\). Item \(y\) shows category \(j\) when \(b_{j-1} < Y \le b_j\). The \(a_i\) and
\(b_j\) are the thresholds, with \(a_0 = b_0 = -\infty\) and the last ones \(+\infty\).

The polychoric correlation is \(\rho\). With two categories per item it is the tetrachoric
correlation. The probability of a cell is

\[
P_{ij}(\rho) = \Phi_2(a_i, b_j) - \Phi_2(a_{i-1}, b_j) - \Phi_2(a_i, b_{j-1}) + \Phi_2(a_{i-1}, b_{j-1}),
\]

with \(\Phi_2(h, k) = \Pr(X \le h, Y \le k)\) at correlation \(\rho\).

## The estimate

statsx computes the two-step estimate of Olsson (1979):

1. Thresholds from the margins. With \(n\) people and \(c_i\) of them at or below category \(i\),
   \(\hat a_i = \Phi^{-1}(c_i / n)\). The same for \(\hat b_j\).
2. \(\rho\) by maximum likelihood with the thresholds held at those values. With \(n_{ij}\) the count
   of a cell, the function maximises \(\sum_{ij} n_{ij} \ln P_{ij}(\rho)\).

This is not the joint maximum likelihood estimate of \(\rho\) and the thresholds, which Olsson (1979)
also gives. statsx does not compute that one.

Other software:

- `polychor` of the R package polycor computes the same two steps by default (`ML=FALSE`).
- `polychoric` of the R package psych computes them with `correct=0` and `global=FALSE`. Its defaults
  differ: see zero cells and the matrix below.

`polychoric` and `polychoric_table` return a `PolychoricResult`:

- `correlation`: the `Estimate`, with the interval.
- `table`, `row_categories`, `column_categories`: the counts, and the value of each category.
- `row_thresholds`, `column_thresholds`: the thresholds of step 1.
- `zero_cells`, `at_bound`, `resamples_at_bound`: see below.

## How it is computed

- Cell probabilities. \(\Phi_2(h, k) = \Phi(h)\Phi(k) + \int_0^\rho \varphi_2(h, k; r)\,dr\), with
  \(\varphi_2\) the bivariate normal density (Genz 2004 reviews this form). With \(r = \sin t\) the
  integral has no singular factor. It is computed with 20 Gauss-Legendre points up to
  \(|\rho| = 0.9\) and with 64 above. Measured against an adaptive rule, its error is near
  \(10^{-16}\) up to \(|\rho| = 0.99\) and below \(10^{-10}\) up to the bound.
- Search. Newton's method on the derivative of the log-likelihood, inside a bracket that holds a
  change of sign. The search ends where the step is below \(10^{-10}\) and the second derivative is
  negative, or at the bound.
- Accuracy check. The derivatives are used only where every cell with a count has a probability of
  \(10^{-9}\) or more. A search that finds no maximum there raises `PolychoricFitError`.
- Local maxima. Only one maximum is searched for.

## The bound, zero cells and empty categories

- The bound. \(\hat\rho\) is kept in \([-0.9999, 0.9999]\) (`MAX_CORRELATION`, the default `maxcor`
  of polycor). When the likelihood still rises at the bound, the estimate is the bound,
  `at_bound` is True and the function gives a `BoundaryWarning`. This happens when the zero cells
  of the table are those that a correlation of 1 or -1 forbids. A 2x2 table with a zero cell is
  always such a table.
- Zero cells. A cell with count 0 adds nothing to the likelihood. statsx adds no number to it.
  `zero_cells` is their count. `psych::polychoric` by default replaces a zero count by 0.5, so its
  numbers differ on tables with zero cells.
- Empty categories. The categories of an item are the distinct values seen. A category that no person
  chose is not seen by the function. Its threshold cannot be estimated, and \(\hat\rho\) is the same
  with or without it. `polychoric_table` drops a row or column of zeros for the same reason, and
  `row_categories` and `column_categories` hold the positions that were kept.
- Resamples at the bound. `resamples_at_bound` is the number of bootstrap resamples whose estimate is
  at the bound. When they are so many that an end of the interval is the bound, the function gives a
  `BoundaryWarning`.

## The matrix

`polychoric_matrix(items)` estimates each pair on its own, as `polychoric` does with the same `seed`.
All pairs use the same resamples of the people. It returns a `PolychoricMatrix`:

- `correlation`, `lower`, `upper`: three matrices, with 1 on the diagonal. `level` is the coverage of
  each interval. The intervals are not joint.
- `pair(i, j)`: the `Estimate` of one pair.
- `categories`, `thresholds`: one array per item.
- `zero_cells`: the number of zero cells in the table of each pair.
- `at_bound`: the pairs whose estimate is at the bound.
- `smallest_eigenvalue` and `positive_definite`.

Not positive definite. Each correlation comes from its own pair of items, so the matrix can have an
eigenvalue at or below 0. It is then not the correlation matrix of any set of variables. The function
gives a `NotPositiveDefiniteWarning` and returns the matrix as estimated. It does not smooth it:
a smoothed matrix holds other numbers than the estimates. `psych::polychoric` smooths by default
(`smooth=TRUE`). This happens most with few people, items with two categories and pairs near the
bound.

`fit_one_factor(matrix.correlation)` of [Reliability of a sum score](reliability.md) fits one factor
to the matrix. The loadings are then those of the hidden variables. statsx has not measured the
intervals of an omega computed this way, and `mcdonald_omega` does not use this matrix.

## What is refused and what warns

Refused with `UnfittableInput`:

- An item with one category only. It has no correlation. Drop it.
- An item with more than `max_categories` distinct values (default 10). It is likely a continuous
  score. Group the values, or raise `max_categories`.
- Fewer than 2 people, or fewer than 2 items for the matrix.
- A bootstrap resample with no value: an item is constant in it. The function then gives no estimate
  and no interval. This happens with few people and a category that nearly everyone chose.

Refused with `ValueError`: a missing value (NaN), unless you pass `missing="listwise"`. That drops
every person with a missing value, and `n` in the result is the number of people left. There is no
pairwise option, so every correlation of a matrix is from the same people.

Warnings:

- `BoundaryWarning`: the estimate is at the bound, or an end of the interval is.
- `NotPositiveDefiniteWarning`: see the matrix.
- `SmallSampleWarning` (the class of `statsx.reliability`): fewer than `SMALL_SAMPLE` people, 100.

## Where the interval is poor

Coverage of the percentile interval at 95%, and the mean of the estimate. 1000 simulated samples per
row from the model, 500 resamples per sample. Both items have the same shares of answers per
category. Each coverage has a simulation error of about 0.7 points. A sample is refused when an item
is constant in one of its resamples. The mean and the coverage are over the samples that are not
refused.

| People | Shares per category | \(\rho\) | Mean estimate | Coverage | At the bound | Refused |
|---|---|---|---|---|---|---|
| 30 | 10, 20, 40, 20, 10% | 0.5 | 0.495 | 92.6% | 0% | 0% |
| 50 | 10, 20, 40, 20, 10% | 0.5 | 0.498 | 93.8% | 0% | 0% |
| 100 | 10, 20, 40, 20, 10% | 0.5 | 0.500 | 95.5% | 0% | 0% |
| 200 | 10, 20, 40, 20, 10% | 0.5 | 0.503 | 95.2% | 0% | 0% |
| 500 | 10, 20, 40, 20, 10% | 0.5 | 0.502 | 95.0% | 0% | 0% |
| 200 | 10, 20, 40, 20, 10% | 0.2 | 0.200 | 94.5% | 0% | 0% |
| 50 | 10, 20, 40, 20, 10% | 0.8 | 0.804 | 92.1% | 0% | 0% |
| 200 | 10, 20, 40, 20, 10% | 0.8 | 0.801 | 94.5% | 0% | 0% |
| 100 | 50, 25, 15, 7, 3% | 0.5 | 0.501 | 94.8% | 0% | 0% |
| 200 | 50, 25, 15, 7, 3% | 0.5 | 0.501 | 94.3% | 0% | 0% |
| 100 | 50, 50% | 0.5 | 0.495 | 95.4% | 0% | 0% |
| 200 | 50, 50% | 0.5 | 0.498 | 94.8% | 0% | 0% |
| 50 | 85, 15% | 0.5 | 0.462 | 92.2% | 1.4% | 51.5% |
| 100 | 85, 15% | 0.5 | 0.489 | 95.4% | 0% | 2.3% |
| 200 | 85, 15% | 0.5 | 0.492 | 93.6% | 0% | 0% |
| 500 | 85, 15% | 0.5 | 0.499 | 95.2% | 0% | 0% |

- Under 100 people. With 30 to 50 people the interval holds the true value in 92% to 94% of the
  samples. The warning under 100 people is a convention.
- Two categories with uneven answers. With 50 people and 15% of them in one category, half of the
  samples are refused, and the estimates of the others are too low on average (0.462 for 0.5).
- Hidden variables that are not normal. The table is for data from the model. With skewed hidden
  variables the estimate is biased, and statsx has not measured by how much.
- Tables near the bound. An interval that ends at the bound says only that the resamples had zero
  cells.

`method="bca"` and `method="basic"` are the other intervals of [the bootstrap](intervals.md). statsx
has not measured their coverage for this statistic. A `basic` interval can go outside \([-1, 1]\).

## What it assumes

- People are independent, and they are a sample of the people you care about.
- Each item cuts a hidden continuous variable at fixed thresholds, the same for every person.
- Each pair of hidden variables is bivariate normal. \(\hat\rho\) is the correlation of the hidden
  variables only under this assumption.
- The categories are ordered, and their numeric values give the order. The distances between the
  values are not used.
- With `missing="listwise"`: the people with a missing value do not differ from the others.

## What the library checks and does not check

Checked: the shapes, no value is infinite, a missing value is refused or the person dropped, the
counts of a table are whole and not negative, each item has at least 2 and at most `max_categories`
categories, the search ends at a maximum or at the bound, every cell with a count has a probability
that is computed accurately there, and every resample has a value. An estimate or an interval at the
bound, a matrix that is not positive definite and fewer than 100 people each give a warning.

Not checked:

- That the hidden variables are bivariate normal. There is no test of fit. With two categories per
  item the model fits every table, so no test is possible.
- That the thresholds are the same for every person.
- That the values are ordinal. Category labels with no order give a number with no meaning.
- That the maximum found is the global one.
- That the interval has its stated coverage for your items and sample size.

## Example

Made-up answers of 300 people to five items on a scale from 1 to 5.

```python
import numpy as np
from statsx.correlation import polychoric, polychoric_matrix
from statsx.reliability import fit_one_factor

rng = np.random.default_rng(7)
trait = rng.normal(size=(300, 1))
loadings = np.array([0.8, 0.7, 0.6, 0.5, 0.4])
noise = rng.normal(size=(300, 5)) * np.sqrt(1 - loadings**2)
answers = np.clip(np.round(3 + trait * loadings + noise), 1, 5)

result = polychoric(answers[:, 0], answers[:, 1])
rho = result.correlation
print(f"polychoric {rho.estimate:.3f} [{rho.interval.lower:.3f}, {rho.interval.upper:.3f}]")
print(f"pearson    {np.corrcoef(answers[:, 0], answers[:, 1])[0, 1]:.3f}, true value 0.560")
print("thresholds of item 0", np.round(result.row_thresholds, 2))
print("zero cells", result.zero_cells, "at the bound", result.at_bound)

matrix = polychoric_matrix(answers)
print(np.round(matrix.correlation, 2))
print("positive definite", matrix.positive_definite)
polychoric_loadings = fit_one_factor(matrix.correlation).standardized_loadings
pearson_loadings = fit_one_factor(np.corrcoef(answers, rowvar=False)).standardized_loadings
print("loadings from polychoric", np.round(polychoric_loadings, 2))
print("loadings from pearson   ", np.round(pearson_loadings, 2))
```

```text
polychoric 0.559 [0.467, 0.646]
pearson    0.507, true value 0.560
thresholds of item 0 [-1.41 -0.38  0.69  1.71]
zero cells 4 at the bound False
[[1.   0.56 0.46 0.4  0.37]
 [0.56 1.   0.46 0.35 0.29]
 [0.46 0.46 1.   0.35 0.25]
 [0.4  0.35 0.35 1.   0.17]
 [0.37 0.29 0.25 0.17 1.  ]]
positive definite True
loadings from polychoric [0.78 0.72 0.62 0.51 0.43]
loadings from pearson    [0.74 0.68 0.59 0.48 0.4 ]
```

The hidden variables of items 0 and 1 have correlation \(0.8 \times 0.7 = 0.56\). The loadings from
the polychoric matrix are closer to 0.8, 0.7, 0.6, 0.5 and 0.4 than those from the Pearson
correlations.

## Checked in the tests

- The estimate equals that of an implementation with `scipy.stats.multivariate_normal.cdf` and
  `scipy.optimize.minimize_scalar` on five tables, to 7 decimals. scipy is not a dependency: the
  values are stored in the test.
- The estimate maximises a likelihood whose cell probabilities come from another integral.
- On random tables of 15 to 400 people, many with zero cells, no point of a grid has a higher
  likelihood than the estimate.
- The thresholds are the normal quantiles of the cumulative shares.
- With two categories per item the model gives back the table.
- A sample of 20,000 people from the model gives back the correlation within 0.02 and the thresholds.
- The estimate is the same from the answers and from their table, with the items swapped, and with
  other values in the same order. It changes sign when one item is reversed.
- A row of zeros changes nothing. Zero cells are counted, and no number is added to them.
- A table that a correlation of 1 explains gives the bound and a warning.
- The search ends at the same point from six starts, and a first step that goes past the maximum
  does not end it at the bound.
- The interval is the bootstrap over people of the same statistic, computed one resample at a time.
- Each entry of the matrix is the result of `polychoric` on that pair.
- A matrix that is not positive definite is returned as estimated, with a warning.
- One factor fitted to the matrix of 20,000 people gives back the loadings of the hidden items.
- A smaller run of the coverage simulation (150 samples of 200 people, 200 resamples) gives coverage
  between 90% and 99%. The table above is from a longer run of the same function, `coverage` in
  `tests/test_correlation.py`. The tests do not repeat that run.

Not checked against R. The values of polycor and psych were not computed: R is not installed where
statsx is built. The source of `polycor::polychor` and of `psych::polychoric` was read on
2026-12-01 to confirm the steps and the defaults named on this page.

## References

- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient.
  *Psychometrika* 44(4):443-460. <https://doi.org/10.1007/BF02296207>
- Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and t
  probabilities. *Statistics and Computing* 14(3):251-260.
  <https://doi.org/10.1023/B:STCO.0000035304.20635.31>
- Fox, J. polycor: Polychoric and Polyserial Correlations. R package.
  <https://CRAN.R-project.org/package=polycor>
- Revelle, W. psych: Procedures for Psychological, Psychometric, and Personality Research. R package.
  <https://CRAN.R-project.org/package=psych>
