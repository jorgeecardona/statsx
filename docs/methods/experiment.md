# Read an experiment: variance reduction, ratio metrics and the split of units

Use `statsx.experiment` for three checks of a randomised experiment: a tighter effect from measures taken
before it (`adjusted_effect`), an interval for a ratio metric that counts the unit and not the row
(`ratio_effect`), and a check that the units fell in the arms in the shares you set (`split_check`).

Run `split_check` first. If the split is broken, every other number of the experiment is wrong.

## Check the split of units

`split_check` takes the number of units in each arm and the shares you set. It returns two p-values.

- `p_value` is Pearson's chi-square test. It is valid for one look, at a size fixed in advance.
- `always_valid_p` stays valid however often you read it. Use it while the experiment runs.

Pass cumulative counts at each look, one row per look, to follow a running experiment. The p-value is the
smallest over the looks.

```python
import numpy as np
from statsx.experiment import split_check

rng = np.random.default_rng(0)
looks = np.cumsum(rng.multinomial(2_000, [0.51, 0.49], size=30), axis=0)
check = split_check(looks, [0.5, 0.5], level=0.001)
print(check.counts, check.flagged, f"{check.always_valid_p:.2g}", f"{check.p_value:.2g}")
```

```text
(30517, 29483) False 0.0012 2.4e-05
```

You state `level`. A flag stops an experiment, so a small value such as 0.001 is usual.

The always-valid p-value is larger than the chi-square p-value of the same counts. That is the price of
reading it at every look. In the example the chi-square test would flag the split and the always-valid one
would not yet.

## Get a tighter effect from measures taken before

`adjusted_effect` takes the outcome, the arm (1 treated, 0 control) and one or more measures of each unit
taken before the experiment. It fits one slope per arm and returns the effect at the mean of the measures.
With one measure this is CUPED.

`variance_removed` is `1 - se^2 / raw_se^2`. A value of 0.5 means the same interval from half the units.

```python
from statsx.experiment import adjusted_effect

n = 4_000
arm = (rng.uniform(size=n) < 0.5).astype(float)
before = rng.normal(size=n)
outcome = 0.1 * arm + 0.8 * before + 0.6 * rng.normal(size=n)
fit = adjusted_effect(outcome, arm, before)
print(f"{fit.effect:.3f} [{fit.lower:.3f}, {fit.upper:.3f}] raw [{fit.raw_lower:.3f}, {fit.raw_upper:.3f}]")
print(f"variance removed {fit.variance_removed:.2f}")
```

```text
0.090 [0.053, 0.126] raw [0.015, 0.140]
variance removed 0.65
```

## Count the unit, not the row

`ratio_effect` takes a numerator, a denominator, the arm and, if one unit gives many rows, the unit. The
rows of a unit are summed first. The variance of each ratio is the delta method on the unit totals.

`design_effect` is the standard error by unit over the standard error by row. A value of 2 means an
interval over rows is half as wide as it should be.

```python
from statsx.experiment import ratio_effect

units = np.repeat(np.arange(300), 6)
unit_arm = (np.arange(300) % 2).astype(float)
shared = rng.normal(size=300)[units]
sessions = rng.poisson(4.0, size=units.size) + 1.0
revenue = sessions * (2.0 + 0.2 * unit_arm[units] + 0.5 * shared) + rng.normal(size=units.size)
result = ratio_effect(revenue, sessions, unit_arm[units], unit=units)
print(f"{result.effect:.3f} [{result.lower:.3f}, {result.upper:.3f}] design effect {result.design_effect:.2f}")
```

```text
0.179 [0.072, 0.286] design effect 2.17
```

## What it assumes

- `adjusted_effect`: units were assigned at random, every measure was taken before the assignment and
  cannot be changed by the treatment, and the outcome is linear in the measures within each arm.
- `ratio_effect`: units are independent of each other, each unit is in one arm, there are enough units for
  a normal ratio (at least 30 per arm), and the mean denominator is far from 0.
- `split_check`: each unit falls in one arm with the shares you set, independently of the others, when the
  split is right.

## What the library checks and does not check

It checks:

- A measure whose mean differs between the arms. A random assignment makes that unlikely, so it points to
  a measure taken after the assignment or a broken split. `adjusted_effect` raises
  `ExperimentCheckError`. The level is `balance_level`, 0.001 by default.
- A unit with rows in both arms, a negative denominator, and a mean denominator less than 3 standard errors
  from 0. `ratio_effect` refuses all three.
- Fewer than 30 units in an arm for `ratio_effect`, and fewer than 10 for `adjusted_effect`.
- Shares that do not sum to 1, and counts that are negative or not whole numbers.
- A chi-square with an expected count below 5: `p_value` is then None and only `always_valid_p` is given.

It does not check:

- That a measure was taken before the assignment. Only you know that.
- That the outcome is linear in the measures. A curved relation keeps the effect right and removes less
  variance than a better model would.
- That units do not affect each other (a shared server, a marketplace). Then the arms are not independent.
- Why a split is broken. The flag says the counts do not fit the shares, not whether the cause is the
  assignment, a bot filter or a logging loss.

## References

Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics*
7(1):295-318. https://doi.org/10.1214/12-AOAS583

Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the sensitivity of online controlled experiments
by utilizing pre-experiment data. *WSDM '13*, 123-132. https://doi.org/10.1145/2433396.2433413

Deng, A., Knoblich, U., & Lu, J. (2018). Applying the delta method in metric analytics: a practical guide with
novel ideas. *KDD '18*. https://arxiv.org/abs/1803.06336

Hesterberg, T., & Knight, B. (2024). Power analysis for experiments with clustered data, ratio metrics, and
regression for covariate adjustment. https://arxiv.org/abs/2406.06834

Lindon, M., & Malek, A. (2020). Anytime-valid inference for multinomial count data.
https://arxiv.org/abs/2011.03567

Nie, K., Zhang, Z., Xu, B., & Yuan, T. (2022). Ensure A/B test quality at scale with automated randomization
validation and sample ratio mismatch detection. https://arxiv.org/abs/2208.07766
