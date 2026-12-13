# Beta, t and chi-square functions

Use this to get the cdf, the survival function or a quantile of a normal, beta, Student t or chi-square
distribution without importing `scipy.special`. The module is `statsx.special`.

Each function takes an array and returns an array of the same shape. The shape parameters (`a`,
`b`, `df`) are numbers.

| Distribution | cdf | Survival function | Quantile |
|---|---|---|---|
| Standard normal | `norm_cdf(x)` | `norm_sf(x)` | `norm_ppf(p)` |
| Beta(a, b) | `beta_cdf(x, a, b)` | `beta_sf(x, a, b)` | `beta_ppf(p, a, b)` |
| Student t, `df` | `t_cdf(x, df)` | `t_sf(x, df)` | `t_ppf(p, df)` |
| Chi-square, `df` | `chi2_cdf(x, df)` | `chi2_sf(x, df)` | `chi2_ppf(p, df)` |

## Accuracy

For a shape parameter or `df` up to 1000, the relative error is at most `1e-11` (`special.RELATIVE_ERROR`).
It holds for `cdf` and `sf` where the value is small, and for `ppf`. Outside that range no bound is stated.

The normal functions have no shape parameter and are better. `norm_cdf` and `norm_sf` have a relative
error of at most `special.NORMAL_RELATIVE_ERROR` (1e-12) while the value is a normal float (above 2.3e-308).
The error grows with \(|x|\) because `erfc` of a large argument is a difference of rounded numbers: it is
2e-13 at \(|x| = 37\), and near 1e-16 for \(|x| < 8\). `norm_ppf` has an error near 1e-15. For a normal with
mean `m` and standard deviation `s`, pass `(x - m) / s`.

The bound comes from two checks against mpmath at 40 digits:

- `tests/test_special.py` holds 125 reference values and fails above the bound.
- A random sweep of 150 draws per beta, t and chi-square function gave a worst relative error of 2.8e-12
  (`beta_ppf`). A sweep of 400 normal values and 300 normal quantiles gave 2.0e-13 (`norm_cdf` at \(x = -36.6\)) and 5.3e-16.

Use `sf` for a tail probability. It does not compute `1 - cdf`, so it keeps its digits where `1 - cdf`
rounds to 0.

A quantile at a probability within `1e-15` of 1 has a larger error, because the density there is tiny.

## Poisson counts

For the rate of a Poisson count, use `statsx.proportion.poisson_interval`. It returns the Garwood
(exact) interval, which is two `chi2_ppf` values, and its coverage is at least the level you ask for.

```python
from statsx.proportion import poisson_interval
from statsx.special import chi2_sf, norm_ppf, t_sf

rate = poisson_interval(10, exposure=2.0)
print(f"{rate.estimate:.2f} per unit, {rate.interval.lower:.3f} to {rate.interval.upper:.3f}")
print(f"P(chi2_1 > 400) = {float(chi2_sf(400.0, 1.0)):.3e}")
print(f"P(t_4 > 1e6) = {float(t_sf(1e6, 4.0)):.3e}")
print(f"97.5th percentile of the normal = {float(norm_ppf(0.975)):.6f}")
```

```text
5.00 per unit, 2.398 to 9.195
P(chi2_1 > 400) = 5.507e-89
P(t_4 > 1e6) = 3.000e-24
97.5th percentile of the normal = 1.959964
```

## What it assumes

- `a`, `b` and `df` are positive finite numbers.
- A probability for `ppf` is in [0, 1]. The quantiles at 0 and 1 are the ends of the support.
- NaN in gives NaN out.

## What the library checks and does not check

Checked: `a`, `b` and `df` are positive and finite; a probability for `ppf` is in [0, 1].

Not checked:

- That the result is accurate for a shape above 1000. No bound is stated there.
- That `x` is inside the support. A beta cdf is 0 below 0 and 1 above 1, and a chi-square cdf is 0 below 0.

## Checked in the tests

- Beta, t and chi-square values match mpmath at 40 digits, in the middle and in the tails.
- `chi2_ppf` inverts `chi2_cdf` (below 0.5) and `chi2_sf` (above 0.5).
- The Garwood interval matches mpmath, and scales with the exposure.
- The normal tails keep their digits: `norm_sf(12)` is 1.78e-33 where `1 - norm_cdf(12)` is 0, and
  `norm_cdf(-10)` is above 0 where `NormalDist.cdf` gives 0 before Python 3.14.
- A shape that is not positive, and a probability outside [0, 1], raise.

## References

- Abramowitz, M., & Stegun, I. A. (1964). *Handbook of Mathematical Functions*. National Bureau of
  Standards. Sections 6.6, 26.4 and 26.7.
- Garwood, F. (1936). Fiducial limits for the Poisson distribution. *Biometrika* 28(3-4):437-442.
  <https://doi.org/10.1093/biomet/28.3-4.437>.
- NIST Digital Library of Mathematical Functions, sections 8.7 to 8.9 and 8.17. <https://dlmf.nist.gov/8>.
