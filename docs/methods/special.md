# Beta, t and chi-square functions

Use this to get the cdf, the survival function or a quantile of a beta, Student t or chi-square
distribution without importing `scipy.special`. The module is `statsx.special`.

Each function takes an array and returns an array of the same shape. The shape parameters (`a`,
`b`, `df`) are numbers.

| Distribution | cdf | Survival function | Quantile |
|---|---|---|---|
| Beta(a, b) | `beta_cdf(x, a, b)` | `beta_sf(x, a, b)` | `beta_ppf(p, a, b)` |
| Student t, `df` | `t_cdf(x, df)` | `t_sf(x, df)` | `t_ppf(p, df)` |
| Chi-square, `df` | `chi2_cdf(x, df)` | `chi2_sf(x, df)` | `chi2_ppf(p, df)` |

## Accuracy

For a shape parameter or `df` up to 1000, the relative error is at most `1e-11` (`special.RELATIVE_ERROR`).
It holds for `cdf` and `sf` where the value is small, and for `ppf`. Outside that range no bound is stated.

The bound comes from two checks against mpmath at 40 digits:

- `tests/test_special.py` holds 100 reference values and fails above the bound.
- A random sweep of 150 draws per function gave a worst relative error of 2.8e-12 (`beta_ppf`).

Use `sf` for a tail probability. It does not compute `1 - cdf`, so it keeps its digits where `1 - cdf`
rounds to 0.

A quantile at a probability within `1e-15` of 1 has a larger error, because the density there is tiny.

## Poisson counts

For the rate of a Poisson count, use `statsx.proportion.poisson_interval`. It returns the Garwood
(exact) interval, which is two `chi2_ppf` values, and its coverage is at least the level you ask for.

```python
from statsx.proportion import poisson_interval
from statsx.special import chi2_sf, t_sf

rate = poisson_interval(10, exposure=2.0)
print(f"{rate.estimate:.2f} per unit, {rate.interval.lower:.3f} to {rate.interval.upper:.3f}")
print(f"P(chi2_1 > 400) = {float(chi2_sf(400.0, 1.0)):.3e}")
print(f"P(t_4 > 1e6) = {float(t_sf(1e6, 4.0)):.3e}")
```

```text
5.00 per unit, 2.398 to 9.195
P(chi2_1 > 400) = 5.507e-89
P(t_4 > 1e6) = 3.000e-24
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
- A shape that is not positive, and a probability outside [0, 1], raise.

## References

- Abramowitz, M., & Stegun, I. A. (1964). *Handbook of Mathematical Functions*. National Bureau of
  Standards. Sections 6.6, 26.4 and 26.7.
- Garwood, F. (1936). Fiducial limits for the Poisson distribution. *Biometrika* 28(3-4):437-442.
  <https://doi.org/10.1093/biomet/28.3-4.437>.
- NIST Digital Library of Mathematical Functions, sections 8.7 to 8.9 and 8.17. <https://dlmf.nist.gov/8>.
