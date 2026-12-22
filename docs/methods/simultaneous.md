# Intervals that hold together for many differences

Use this when you compare many candidates with one reference on the same items, and you want one
interval per candidate such that all intervals hold together. The module is `statsx.simultaneous`.

## Why one interval per candidate is not enough

Each difference against the reference contains the same reference noise, so any two differences are
correlated (1/2 when the variances are equal). An interval at level 0.9 holds with probability 0.9.
All of K intervals hold together less often. In 300 simulated studies with 200 items and no true
difference, all intervals held together in 42% of the studies with K = 11 and 28% with K = 22.

Holm in `statsx.multiple.adjust` corrects p-values. It gives no intervals and ignores the
correlation.

## The function

`simultaneous_differences(differences)` takes an items x K matrix, one column per comparison. Build
it from scores with `scores[:, 1:] - scores[:, [0]]` when column 0 is the reference. To compare
several measures, put the columns of every measure in one matrix: they are one family.

Each resample draws the items once for all columns, so the correlation between columns is kept. The
statistic of a resample is the largest of `|mean* - mean| / se` over the columns. With B =
`n_resamples`, the multiplier `c` is the `ceil(level * (B + 1))`-th smallest of these values, and
each interval is `mean +/- c * se`. The adjusted p-value of a column is
`(1 + #{resamples whose largest value >= |mean| / se}) / (1 + B)`. It is never below `1 / (1 + B)`:
with the default B = 2000 the smallest value is 0.0005, which prints as 0.000.

Defaults: `level=0.95`, `n_resamples=2000`, `seed=0`.

```python
from statistics import NormalDist

import numpy as np
from statsx.simultaneous import simultaneous_differences

rng = np.random.default_rng(0)
item_effect = rng.normal(size=(200, 1))  # some items are easy for every system
scores = item_effect + rng.normal(size=(200, 12))
scores[:, 3] += 0.5  # candidate 3 is better than the reference by 0.5
differences = scores[:, 1:] - scores[:, [0]]

result = simultaneous_differences(differences, level=0.9, seed=0)
bonferroni = NormalDist().inv_cdf(1 - 0.1 / 2 / differences.shape[1])
print(f"c = {result.critical_value:.2f} (pointwise 1.64, Bonferroni {bonferroni:.2f})")
for k in np.flatnonzero(result.p_adjusted < 0.2):
    print(
        f"candidate {k + 1}: {result.estimate[k]:+.2f} "
        f"[{result.lower[k]:+.2f}, {result.upper[k]:+.2f}] p = {result.p_adjusted[k]:.3f}"
    )
```

```text
c = 2.50 (pointwise 1.64, Bonferroni 2.61)
candidate 3: +0.43 [+0.18, +0.69] p = 0.000
```

## Which side

`p_greater` and `p_less` are one-sided adjusted p-values, from the largest of the signed
studentised shifts in the same resamples. A small `p_greater` says the difference is above 0 by more
than the K comparisons explain. They are p-values, not the probability that the difference lies on
one side. To report "better, not told apart, worse", use `p_greater` and `p_less` against your
alpha. Each p-value controls the error of one direction. Using both against the same alpha lets the
family-wise error of the two-sided statement reach 2 alpha. Alpha = 0.05 per side matches the
intervals at `level=0.9`.

```python
side = np.where(
    result.p_greater < 0.05, "better", np.where(result.p_less < 0.05, "worse", "not told apart")
)
print({name: int((side == name).sum()) for name in ("better", "not told apart", "worse")})
```

```text
{'better': 1, 'not told apart': 10, 'worse': 0}
```

## A ratio of sums

Many rates are not means over items. A rate such as codes missed over codes expected is the ratio of
two sums over items. Give `simultaneous_intervals` the estimate of each comparison and the influence
of each item on it. `ratio_of_sums(numerator, denominator)` returns both for one ratio, and the
difference of two ratios is the difference of their estimates and of their influences.

```python
from statsx.simultaneous import ratio_of_sums, simultaneous_intervals

expected = rng.integers(1, 6, size=300)  # codes expected per item
reference = ratio_of_sums(rng.binomial(expected, 0.30), expected)
candidates = [ratio_of_sums(rng.binomial(expected, p), expected) for p in (0.30, 0.22, 0.30)]

estimates = [c.estimate - reference.estimate for c in candidates]
influences = np.column_stack([c.values - reference.values for c in candidates])
ratios = simultaneous_intervals(estimates, influences, level=0.9, seed=0)
for k in range(3):
    print(
        f"candidate {k + 1}: {ratios.estimate[k]:+.3f} "
        f"[{ratios.lower[k]:+.3f}, {ratios.upper[k]:+.3f}] p less = {ratios.p_less[k]:.3f}"
    )
```

```text
candidate 1: +0.001 [-0.042, +0.045] p less = 0.758
candidate 2: -0.093 [-0.138, -0.049] p less = 0.000
candidate 3: +0.006 [-0.041, +0.052] p less = 0.821
```

- `result.se` is the bootstrap standard deviation of each mean. It only scales the columns: any
  positive scale gives the same joint coverage.
- `result.unit` and `result.n_resamples` say what was resampled and how often.
- With `unit=Clustered(labels)` the items of one cluster are resampled together. Use it when several
  rows come from one person or one prompt.
- A column that does not vary is left out of the maximum. Its interval is one point.

## What it assumes

- The items are independent draws, or independent clusters, from one population. The same items are
  scored for every candidate and the reference. The function uses complete cases: keep only the items
  that every one of them has.
- For a ratio of sums, the influence is the first-order (linearised) change of the ratio. It is close
  for many items and a denominator that does not vary much.
- The scale `se` is fixed, so the method is first-order correct. It is not a bootstrap-t. The joint
  coverage is a little under the level for few items: in the simulation above it was 0.86 for K = 11
  and 0.89 for K = 22 at level 0.9, with 200 items.
- With one column the result is the symmetric percentile interval `mean +/- q(|mean* - mean|)`.

## What the library checks and does not check

- It raises on a missing or infinite value, fewer than 2 items, no column, all columns constant,
  a level outside (0, 1), and too few resamples for the level.
- It does not check that the items are independent or that the differences are on one scale. A
  column in other units changes only its `se`, not `c`.
- The intervals are for the means of the columns, not for ranks. A rank set needs the differences of
  every pair of candidates, not only against one reference.

## References

Romano, J. P., & Wolf, M. (2005). Exact and approximate stepdown methods for multiple hypothesis
testing. *Journal of the American Statistical Association* 100(469):94-108.
https://doi.org/10.1198/016214504000000539.

Westfall, P. H., & Young, S. S. (1993). *Resampling-Based Multiple Testing*. Wiley.

Mogstad, M., Romano, J. P., Shaikh, A. M., & Wilhelm, D. (2024). Inference for ranks with
applications to mobility across neighbourhoods and academic achievement across countries. *Review of
Economic Studies* 91(1):476-518. https://doi.org/10.1093/restud/rdad006.
