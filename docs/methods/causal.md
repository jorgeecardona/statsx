# Hidden confounders and the effect on compliers

Use `statsx.causal` for two checks of a causal effect: how strong a hidden confounder must be to remove an
effect from data that were not randomised (`e_value`), and the effect on the units that took a treatment
because they were assigned to it (`complier_effect`).

Neither function shows that its assumption is true. Each says what must hold for the number to be right.

## How strong must a hidden confounder be

`e_value` takes an effect, its interval and its scale. It returns the E-value: the smallest risk ratio a
hidden confounder must have with the treatment, and with the outcome, to bring the estimate to no effect.

A weaker confounder cannot do it. A stronger one can. The result does not say whether such a confounder
exists.

```python
from statsx.causal import e_value

result = e_value(3.9, 1.8, 8.7)
print(f"{result.e_value:.2f} {result.e_value_limit:.2f}")
```

```text
7.26 3.00
```

`e_value` is for the estimate. `e_value_limit` is for the limit of the interval nearer to no effect. It is 1
when the interval holds no effect, because then a confounder of no strength is enough.

Other scales are turned into a risk ratio first. An odds ratio is taken as it is for a rare outcome and as
its square root for a common one (`common_outcome=True`). A standardised mean difference `d` is taken as
`exp(0.91 d)`.

## The effect on those who complied

`complier_effect` takes the outcome, the random assignment (1 or 0) and what each unit did (took the
treatment or not). The estimate is the effect of the assignment on the outcome over its effect on uptake.
The share of compliers is that second number.

The interval is the set of effects that an Anderson and Rubin test does not reject. It holds its level
however weak the first stage is. When the first stage is weak the set is not an interval: it can be two
rays, or every value. `kind` says which.

```python
import numpy as np
from statsx.causal import complier_effect

rng = np.random.default_rng(0)
n = 20_000
assigned = (rng.uniform(size=n) < 0.5).astype(float)
kind = rng.uniform(size=n)
always = kind < 0.1
complier = (kind >= 0.1) & (kind < 0.7)
took = np.where(always, 1.0, np.where(complier, assigned, 0.0))
y = 1.0 + np.where(always, 8.0, np.where(complier, 2.0, 0.0)) * took + rng.normal(size=n)
effect = complier_effect(y, assigned, took)
print(f"{effect.estimate:.2f} [{effect.lower:.2f}, {effect.upper:.2f}] share {effect.compliers:.2f}")
```

```text
1.93 [1.83, 2.03] share 0.59
```

The point estimate is None when the first stage F is below 10. Then the assignment barely moves uptake and
the ratio is a huge, unstable number. Read the set, or get a stronger assignment. `reason` says why.

## What it assumes

- `e_value`: one hidden confounder acts through the risk ratios stated, the measured covariates are already
  adjusted for, and the conversion to a risk ratio is right.
- `complier_effect`: units were assigned at random, assignment affects the outcome only through uptake
  (exclusion), and no unit takes the treatment only when it is not assigned to it (no defiers). The effect is
  for compliers. It says nothing about always-takers or never-takers.

## What the library checks and does not check

It checks:

- An interval that does not hold its estimate, a reversed interval, and a ratio at or below 0.
- A first stage F below 10: no point estimate.
- A first stage that is clearly negative: the assignment lowers uptake, so there are defiers or the arms are
  swapped. `complier_effect` raises `CausalCheckError`.
- Fewer than 10 units in an arm, an assignment that is not 0 and 1, and missing values.

It does not check:

- That a hidden confounder does or does not exist. The E-value only measures how strong it must be.
- That the assignment was random, or that exclusion holds. A first stage far from 0 does not show it.
- That there are no defiers. Only a negative first stage hints at them.
- The effect on units that did not comply. It is not identified.

A t interval of the ratio of two estimates needs a first-stage F above 104 (Lee et al., 2022). The set the
function returns does not.

## References

VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research: introducing the
E-value. *Annals of Internal Medicine* 167(4):268-274. https://doi.org/10.7326/M16-2607

Imbens, G. W., & Angrist, J. D. (1994). Identification and estimation of local average treatment effects.
*Econometrica* 62(2):467-475. https://doi.org/10.2307/2951620

Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system
of stochastic equations. *Annals of Mathematical Statistics* 20(1):46-63. https://doi.org/10.1214/aoms/1177730090

Stock, J. H., & Yogo, M. (2005). Testing for weak instruments in linear IV regression. In *Identification and
Inference for Econometric Models*, 80-108. Cambridge University Press. https://doi.org/10.1017/CBO9780511614491.006

Lee, D. S., McCrary, J., Moreira, M. J., & Porter, J. (2022). Valid t-ratio inference for IV. *American
Economic Review* 112(10):3260-3290. https://doi.org/10.1257/aer.20211063
