# Pearson and Spearman correlation, sign agreement and a line

Use this when two real-valued measures are taken on the same items and you want to know how they
move together. The module is `statsx.correlation`. It also holds the polychoric correlation for
ordinal items, which has [its own page](polychoric.md).

The items are the unit. Use 20 items or more.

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
- That there are enough items. 20 or more is advice, not a rule the code enforces.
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
