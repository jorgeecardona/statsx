# Pearson and Spearman correlation, sign agreement and a line

Use this when two real-valued measures are taken on the same items and you want to know how they
move together. The module is `statsx.correlation`. It also holds the polychoric correlation for
ordinal items, which has [its own page](polychoric.md).

The items are the unit. For normal data the intervals hold their level from 10 items on (see the
simulation below). Below 10 items, nothing is checked.

| You want | Function | Interval |
|---|---|---|
| Linear association | `pearson(x, y)` | Fisher z, and the p-value of a zero correlation |
| Monotone association, robust to outliers | `spearman(x, y)` | Fisher z with the Bonett and Wright variance, or a bootstrap over items; p-value by the t approximation |
| How often the two measures point the same way | `sign_agreement(x, y)` | Wilson |
| The line of `y` on `x` | `fit_line(x, y)` | Student t on `n - 2` degrees of freedom; standard error and p-value of the slope |

## Formulas

The p-value of `pearson` and of `spearman` is two-sided, from the t test of a zero correlation on
\(n - 2\) degrees of freedom, with \(t = r\sqrt{(n-2)/(1-r^2)}\). It is the p-value of
`scipy.stats.pearsonr` and `scipy.stats.spearmanr`. For Spearman it is an approximation. It is not the
exact permutation p-value, and the two differ for small \(n\): on the 9 pairs of the example below the
exact p-value is 0.0968 and the t approximation is 0.0876. Do not rely on it below about 10 items.
`fit_line` reports the p-value of the slope from the same kind of test, \(t = b / \mathrm{se}(b)\), which
equals the p-value of Pearson's \(r\) of the same data.

Pearson's \(r\) has the interval \(\tanh\!\big(\operatorname{atanh} r \pm z_{1-\alpha/2} / \sqrt{n-3}\big)\).

Spearman's \(\rho\) is Pearson's \(r\) of the midranks (tied values share their mean rank). Its interval
is the same, with the variance of \(\operatorname{atanh}\rho\) set to

\[
\frac{1 + \rho^2/2}{n - 3}
\]

(Bonett and Wright 2000). The older value is \(1.06/(n-3)\) (Fieller, Hartley and Pearson 1957). The
new one grows with \(|\rho|\), so it is wider for a strong correlation.

`sign_agreement` is the share of items where `x` and `y` have the same sign, where 0 is its own sign.
Use it on measures centred on a meaningful zero, for example the difference of two systems on two
metrics. It is not corrected for chance: for a chance-corrected agreement of labels, see
[Agreement between raters](agreement.md).

`fit_line` returns the slope and the intercept, each with a t interval, and \(R^2\), the residual
standard deviation, the degrees of freedom, and the standard error and p-value of the slope. The standard errors are
\(s/\sqrt{S_{xx}}\) for the slope and \(s\sqrt{1/n + \bar x^2/S_{xx}}\) for the intercept.

## Example

The data are the example of `?cor.test` in R: nine pairs of measures.

```python
from statsx.correlation import fit_line, pearson, sign_agreement, spearman

x = [44.4, 45.9, 41.9, 53.3, 44.7, 44.1, 50.7, 45.2, 60.1]
y = [2.6, 3.1, 2.5, 5.0, 3.6, 4.0, 5.2, 2.8, 3.8]

r = pearson(x, y)
print(f"Pearson {r.estimate:.3f} ({r.interval.lower:.3f}, {r.interval.upper:.3f}), p = {r.p_value:.3f}")
rho = spearman(x, y)
print(f"Spearman {rho.estimate:.3f} ({rho.interval.lower:.3f}, {rho.interval.upper:.3f}), p = {rho.p_value:.3f}")
line = fit_line(x, y)
print(f"slope {line.slope.estimate:.3f} ({line.slope.interval.lower:.3f}, {line.slope.interval.upper:.3f}), se {line.slope_se:.3f}, p = {line.slope_p_value:.3f}")
same = sign_agreement([v - 46 for v in x], [v - 3.5 for v in y])
print(f"same sign {same.estimate:.2f} ({same.interval.lower:.2f}, {same.interval.upper:.2f})")
```

```text
Pearson 0.571 (-0.150, 0.896), p = 0.108
Spearman 0.600 (-0.174, 0.916), p = 0.088
slope 0.097 (-0.028, 0.222), se 0.053, p = 0.108
same sign 0.78 (0.45, 0.94)
```

With 9 items the intervals are wide. The Pearson line matches R's `cor.test`.

## Which interval for 10 to 20 items

Use the defaults: Fisher for `pearson`, and the Fisher interval with the Bonett and Wright variance for
`spearman`. Do not use the bootstrap interval of `spearman` below 20 items.

The numbers come from `scripts/correlation_coverage.py`: 3000 samples of \(n\) pairs from a bivariate normal
with correlation \(\rho\), 95% intervals, and a bootstrap of 1000 resamples. Each coverage has a simulation
error of about 0.4 points. "Ties" means both measures were rounded to a grid of 0.75 standard deviations
(about 7 distinct values). The true value is \(\rho\) for Pearson. For Spearman it is
\(\tfrac{6}{\pi}\arcsin(\rho/2)\) without ties, and the value of the rounded pair with ties.

- **Pearson, Fisher.** Coverage is 94.3% to 95.8% in all 24 settings. At \(n = 10\) without ties the
  width is 1.16 at \(\rho = 0\) and 0.36 at \(\rho = 0.9\).
- **Pearson, bootstrap.** Coverage is 89.7% to 92.2%. It is too narrow at every size. Do not use it for
  these \(n\).
- **Spearman, Bonett and Wright (the default).** Coverage is 94.8% to 96.6%, so it is slightly
  conservative. It is wider than the Fisher interval with variance \(1/(n-3)\) by 0% to 21%, more for large
  \(|\rho|\).
- **Spearman, Fisher with \(1/(n-3)\).** Coverage falls to 91.2% to 93.5% at \(\rho = 0.9\). This is why the
  default is not this one.
- **Spearman, bootstrap.** Coverage is 97% to 99% at \(\rho = 0.9\) without ties, and 92.4% to 94.2% with
  ties at \(\rho \le 0.5\). It does not hold its level in either direction. Without ties it is the widest of the three.
- **The tests of a zero correlation.** The 5% test of `pearson` and of `spearman` rejects in 4.5% to 5.9% of
  samples at \(\rho = 0\), for \(n\) from 10 to 20, with and without ties. The t approximation of the
  Spearman p-value keeps its size here. It is not the exact permutation p-value, and the power was not
  measured.

These are normal data. Outliers, a heavy tail, or a pair that is not about normal can change every
number. Nothing was run below 10 items, so no warning is given there.

### Pearson

| n | Ties | rho | Fisher cover | Fisher width | Bootstrap cover | Bootstrap width |
|---|---|---|---|---|---|---|
| 10 | no | 0.0 | 94.6% | 1.16 | 91.6% | 1.18 |
| 10 | no | 0.5 | 95.1% | 0.98 | 90.8% | 0.97 |
| 10 | no | 0.9 | 95.7% | 0.36 | 91.0% | 0.33 |
| 12 | no | 0.0 | 95.0% | 1.07 | 90.8% | 1.07 |
| 12 | no | 0.5 | 94.9% | 0.89 | 90.8% | 0.87 |
| 12 | no | 0.9 | 95.8% | 0.30 | 91.0% | 0.27 |
| 15 | no | 0.0 | 94.8% | 0.97 | 91.6% | 0.95 |
| 15 | no | 0.5 | 94.9% | 0.78 | 91.7% | 0.76 |
| 15 | no | 0.9 | 95.7% | 0.25 | 90.7% | 0.23 |
| 20 | no | 0.0 | 94.4% | 0.85 | 91.5% | 0.83 |
| 20 | no | 0.5 | 94.7% | 0.68 | 92.0% | 0.65 |
| 20 | no | 0.9 | 94.5% | 0.20 | 91.4% | 0.19 |
| 10 | yes | 0.0 | 94.3% | 1.16 | 89.9% | 1.18 |
| 10 | yes | 0.5 | 95.1% | 0.99 | 91.0% | 0.98 |
| 10 | yes | 0.9 | 95.2% | 0.46 | 91.7% | 0.43 |
| 12 | yes | 0.0 | 94.9% | 1.07 | 90.8% | 1.06 |
| 12 | yes | 0.5 | 94.5% | 0.90 | 89.7% | 0.88 |
| 12 | yes | 0.9 | 94.6% | 0.40 | 91.1% | 0.37 |
| 15 | yes | 0.0 | 95.4% | 0.97 | 92.1% | 0.95 |
| 15 | yes | 0.5 | 94.6% | 0.80 | 90.7% | 0.78 |
| 15 | yes | 0.9 | 95.4% | 0.33 | 92.0% | 0.31 |
| 20 | yes | 0.0 | 94.9% | 0.85 | 91.3% | 0.83 |
| 20 | yes | 0.5 | 94.6% | 0.69 | 92.2% | 0.67 |
| 20 | yes | 0.9 | 94.9% | 0.27 | 92.0% | 0.25 |

### Spearman

| n | Ties | rho | Fisher cover | Fisher width | Bonett-Wright cover | Bonett-Wright width | Bootstrap cover | Bootstrap width |
|---|---|---|---|---|---|---|---|---|
| 10 | no | 0.0 | 94.5% | 1.16 | 96.6% | 1.19 | 95.3% | 1.31 |
| 10 | no | 0.5 | 93.7% | 1.00 | 96.2% | 1.06 | 96.3% | 1.13 |
| 10 | no | 0.9 | 91.8% | 0.47 | 95.4% | 0.56 | 98.8% | 0.58 |
| 12 | no | 0.0 | 94.3% | 1.07 | 96.2% | 1.09 | 94.9% | 1.18 |
| 12 | no | 0.5 | 94.4% | 0.91 | 95.7% | 0.96 | 95.8% | 1.01 |
| 12 | no | 0.9 | 92.3% | 0.38 | 95.6% | 0.46 | 98.6% | 0.49 |
| 15 | no | 0.0 | 95.2% | 0.97 | 96.6% | 0.98 | 95.9% | 1.05 |
| 15 | no | 0.5 | 94.6% | 0.80 | 96.0% | 0.85 | 96.1% | 0.88 |
| 15 | no | 0.9 | 91.2% | 0.32 | 94.8% | 0.38 | 98.2% | 0.41 |
| 20 | no | 0.0 | 94.6% | 0.85 | 95.5% | 0.86 | 94.9% | 0.90 |
| 20 | no | 0.5 | 94.2% | 0.69 | 95.6% | 0.73 | 95.5% | 0.75 |
| 20 | no | 0.9 | 92.1% | 0.25 | 95.4% | 0.30 | 97.2% | 0.32 |
| 10 | yes | 0.0 | 94.0% | 1.16 | 96.1% | 1.19 | 92.4% | 1.25 |
| 10 | yes | 0.5 | 94.7% | 1.00 | 96.4% | 1.06 | 93.2% | 1.06 |
| 10 | yes | 0.9 | 93.3% | 0.50 | 95.8% | 0.59 | 95.7% | 0.51 |
| 12 | yes | 0.0 | 94.8% | 1.07 | 95.9% | 1.09 | 93.2% | 1.14 |
| 12 | yes | 0.5 | 93.6% | 0.91 | 95.7% | 0.96 | 93.0% | 0.96 |
| 12 | yes | 0.9 | 92.8% | 0.43 | 95.2% | 0.50 | 94.5% | 0.45 |
| 15 | yes | 0.0 | 95.2% | 0.97 | 96.4% | 0.98 | 94.2% | 1.02 |
| 15 | yes | 0.5 | 93.7% | 0.81 | 95.8% | 0.85 | 92.9% | 0.85 |
| 15 | yes | 0.9 | 93.5% | 0.36 | 96.6% | 0.42 | 95.6% | 0.38 |
| 20 | yes | 0.0 | 94.7% | 0.85 | 95.8% | 0.85 | 93.5% | 0.88 |
| 20 | yes | 0.5 | 94.2% | 0.70 | 95.7% | 0.74 | 94.1% | 0.73 |
| 20 | yes | 0.9 | 92.7% | 0.29 | 95.9% | 0.35 | 95.0% | 0.32 |

### Size of the 5% tests (rho = 0)

| n | Ties | Pearson test size | Spearman test size |
|---|---|---|---|
| 10 | no | 5.3% | 5.5% |
| 12 | no | 4.8% | 5.7% |
| 15 | no | 5.2% | 4.8% |
| 20 | no | 5.4% | 5.2% |
| 10 | yes | 5.6% | 5.9% |
| 12 | yes | 5.0% | 5.2% |
| 15 | yes | 4.5% | 4.8% |
| 20 | yes | 5.0% | 5.3% |

## What it assumes

- The items are independent. Two rows from one user, prompt or session break every interval here.
- `pearson`: the pair is about bivariate normal, and the sample is large enough for the Fisher z interval.
- `spearman`: the association is monotone. The variance of Bonett and Wright is for continuous data
  without ties. With ties the midranks give an estimate, and the interval is an approximation.
- `sign_agreement`: the items are independent. Each item counts once.
- `fit_line`: the mean of `y` is linear in `x`, the error variance is constant, and the errors are
  about normal.

## What the library checks and does not check

Checked: both vectors are 1-D, of one length, finite, with at least 4 items (3 for `fit_line`, 1 for
`sign_agreement`); a measure that is constant is refused (`UnfittableInput`); `level` is in (0, 1).

Not checked:

- That the pair is normal, or that the relation is linear.
- That the items are independent.
- That there are enough items. The code needs 4, and the simulation below starts at 10.
- Outliers. Pearson and the line move with them; Spearman and `sign_agreement` do not.

## Checked in the tests

- Pearson matches the example of `?cor.test` in R (r = 0.5711816, interval -0.1497426 to 0.8955795), and the
  exact `Fraction` computation.
- Spearman is Pearson's \(r\) of the midranks, checked by hand with ties, and equals 0.6 on the R example.
- The variance of \(\operatorname{atanh}\rho\) over 3000 simulated samples is within 7% of
  \((1 + \rho^2/2)/(n-3)\). The 95% interval covers the true value in 95% of 2000 samples (n = 30).
- `sign_agreement` is the Wilson interval of the count of matching signs.
- The p-values of `pearson` and `spearman`, and the p-value and the standard error of the slope, match
  `scipy.stats.pearsonr`, `spearmanr` and `linregress` on four data sets, to a relative 1e-9, down to
  p = 3e-29. With 4 items the p-value of \(r\) is exactly \(1 - |r|\). The Spearman approximation is
  compared with the exact permutation p-value for 7 items.
- The slope and the intercept equal the exact `Fraction` solution, use the Student t quantile on `n - 2`
  degrees of freedom, and cover the truth in 95% of 2000 samples.

## References

- Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from a small
  sample. *Metron* 1:3-32.
- Bonett, D. G., & Wright, T. A. (2000). Sample size requirements for estimating Pearson, Kendall and
  Spearman correlations. *Psychometrika* 65(1):23-28. <https://doi.org/10.1007/BF02294183>.
- Fieller, E. C., Hartley, H. O., & Pearson, E. S. (1957). Tests for rank correlation coefficients I.
  *Biometrika* 44(3-4):470-481. <https://doi.org/10.1093/biomet/44.3-4.470>.
