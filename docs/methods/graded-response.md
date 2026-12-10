# Graded response model for ordered answers

Use this when people answered the items of a questionnaire on a few ordered categories, such as 0 to
3, and you want the parameters of each item and the level of each person on one scale, with errors.
The module is `statsx.irt`.

- `fit_graded_response(answers)`: the discrimination and the thresholds of each item with standard
  errors and their covariance, the level of each person with its error, the log-likelihood, AIC and
  BIC.
- `score_graded_response(items, answers)`: the levels of other people from item parameters that are
  known.

For yes/no results of models on tasks with a prior, see `fit_rasch` in `statsx.evals`. For the
reliability of the sum score, see [Reliability of a sum score](reliability.md). For people whose
answers do not follow the model, see [Person fit](person-fit.md).

## The example

500 simulated people answer 5 items with 4 categories. About 5% of the answers are missing.

```python
import numpy as np

from statsx.irt import fit_graded_response, score_graded_response

rng = np.random.default_rng(0)
a = np.array([0.8, 1.2, 1.6, 2.0, 1.0])
b = np.array([-1.2, 0.0, 1.2]) + np.array([-0.4, -0.2, 0.0, 0.2, 0.4])[:, None]
theta = rng.standard_normal(500)
at_least = 1 / (1 + np.exp(-a[None, :, None] * (theta[:, None, None] - b[None, :, :])))
answers = (rng.random((500, 5, 1)) < at_least).sum(axis=2).astype(float)
answers[rng.random(answers.shape) < 0.05] = np.nan
answers = answers[~np.isnan(answers).all(axis=1)]

fit = fit_graded_response(answers)
for i in range(5):
    cuts = "  ".join(
        f"{c:5.2f} ({s:.2f})" for c, s in zip(fit.items.thresholds[i], fit.thresholds_se[i])
    )
    print(f"item {i}: a {fit.items.discrimination[i]:.2f} ({fit.discrimination_se[i]:.2f})  b {cuts}")
print(f"log-likelihood {fit.log_likelihood:.1f}  AIC {fit.aic:.1f}  BIC {fit.bic:.1f}")
print(f"people {fit.n_people}, missing answers {fit.n_missing}")
print(f"EM steps {fit.n_iterations}, Newton steps {fit.n_newton_steps}")
print("warnings:", fit.cautions)
```

```text
item 0: a 1.03 (0.14)  b -1.39 (0.19)  -0.48 (0.12)   0.57 (0.13)
item 1: a 1.09 (0.14)  b -1.60 (0.20)  -0.30 (0.11)   1.10 (0.15)
item 2: a 1.72 (0.22)  b -1.19 (0.12)   0.07 (0.08)   1.12 (0.12)
item 3: a 1.56 (0.19)  b -1.16 (0.13)   0.19 (0.08)   1.59 (0.16)
item 4: a 1.12 (0.15)  b -0.78 (0.13)   0.27 (0.10)   1.39 (0.18)
log-likelihood -3074.1  AIC 6188.3  BIC 6272.6
people 500, missing answers 119
EM steps 15, Newton steps 2
warnings: ()
```

The true discriminations are 0.8, 1.2, 1.6, 2.0 and 1.0. The true thresholds of item 0 are -1.6,
-0.4 and 0.8, and each next item is 0.2 higher.

The levels of people, an interval, and the curves of an item:

```python
people = fit.people
for p in range(3):
    print(f"person {p}: answers {answers[p]}  level {people.level[p]:.2f} ({people.se[p]:.2f})")

new = np.array([[3, 3, 2, 3, 3], [0, 0, 0, 0, 0], [1, np.nan, 2, 1, np.nan]])
for method in ("eap", "map", "ml"):
    levels = score_graded_response(fit.items, new, method=method)
    print(method, np.round(levels.level, 2), np.round(levels.se, 2))

estimate = fit.discrimination_estimate(3)
print(f"a of item 3: {estimate.estimate:.2f} [{estimate.interval.lower:.2f}, {estimate.interval.upper:.2f}]")
print("P(category) of item 3 at level 0:", np.round(fit.items.category_probabilities(3, 0.0)[0], 3))
```

```text
person 0: answers [0. 1. 2. 0. 1.]  level -0.61 (0.54)
person 1: answers [0. 2. 2. 2. 1.]  level 0.16 (0.50)
person 2: answers [3. 3. 2. 1. 1.]  level 0.40 (0.51)
eap [ 1.4  -1.95 -0.07] [0.56 0.63 0.56]
map [ 1.37 -1.88 -0.06] [0.55 0.6  0.59]
ml [ 2.03  -inf -0.08] [0.78  inf 0.73]
a of item 3: 1.56 [1.19, 1.94]
P(category) of item 3 at level 0: [0.139 0.434 0.35  0.077]
```

## The model

Person \(p\) has one level \(\theta_p\). Item \(i\) has \(K_i\) ordered categories
\(0, \dots, K_i - 1\), a discrimination \(a_i\) and thresholds \(b_{i1} < \dots < b_{i,K_i-1}\):

\[
P^*_{ik}(\theta) = \Pr(\text{answer} \ge k \mid \theta) = \frac{1}{1 + e^{-a_i(\theta - b_{ik})}},
\qquad k = 1, \dots, K_i - 1,
\]

\[
P_{ik}(\theta) = \Pr(\text{answer} = k \mid \theta) = P^*_{ik}(\theta) - P^*_{i,k+1}(\theta),
\qquad P^*_{i0} = 1, \quad P^*_{iK_i} = 0 .
\]

- \(b_{ik}\): the level at which the answer is \(k\) or higher with probability one half.
- \(a_i\): how fast that probability rises with the level. An item with a higher \(a\) tells people
  near its thresholds apart better.
- There is no constant 1.7 in the exponent. \(a\) is on the logistic scale, as in the R packages ltm
  and mirt.
- Given the level, the answers of a person to different items are independent.
- \(K\) may differ between items. With two categories the model is the two-parameter logistic model.

This is the logistic graded response model of Samejima (1969), as the help page of `ltm::grm` states
it. The monograph itself was not read.

`fit.items` is a `GradedItems`. It gives the curves at any level:

- `category_probabilities(item, theta)`: \(P_{ik}(\theta)\), one row per level.
- `cumulative_probabilities(item, theta)`: \(P^*_{ik}(\theta)\) for \(k \ge 1\).
- `expected_answers(theta)`: the expected answer value of each item.
- `information(theta)`: the Fisher information of each item about the level.

## The scale

The levels of the people are standard normal: mean 0 and standard deviation 1. This fixes the origin
and the unit of \(\theta\), \(a\) and \(b\). A threshold of 1 is one standard deviation above the
mean of the people who were fitted.

The model with every \(\theta\), \(a\) and \(b\) negated is the same model. The sign is set so that
the sum of the discriminations is not negative.

Two fits on two groups of people are each on the scale of their own group. They are not comparable
until the scales are linked: see [Scale linking](scale-linking.md).

## The fit

The estimate is the marginal maximum likelihood estimate of Bock and Aitkin (1981). The level is
integrated out of the likelihood of each person, and the item parameters maximise the product:

\[
L = \prod_p \int \prod_{i \in \text{answered}_p} P_{i,x_{pi}}(\theta)\, \varphi(\theta)\, d\theta .
\]

The integral. A sum over `n_quadrature` (121) equally spaced levels from -6 to 6, with weights
proportional to the normal density. mirt uses the same kind of grid with 61 points (its help page).
The error of the log-likelihood, against adaptive integration on 60 people and 4 items:

| Largest discrimination | 61 points | 121 points |
|---|---|---|
| 2 | 1e-8 | 2e-8 |
| 6 | 2e-6 | 3e-10 |
| 10 | 0.02 | 2e-6 |

The default is 121 so that the error stays small up to the bound of 10.

The search:

1. A start that depends only on the data. The discrimination of an item comes from its correlation
   with the mean of the other items. The thresholds come from the shares of answers.
2. EM steps (Bock and Aitkin 1981) until no parameter changes by more than 0.001. The M-step of an
   item takes two Fisher scoring steps.
3. Newton steps on the marginal log-likelihood, with its exact second derivatives on the grid, until
   the step is below \(10^{-8}\). A step is halved until the likelihood does not go down.
4. The search ends only at a point where the second derivatives are negative definite. If it does
   not, the function raises `GradedResponseFitError`.

One start is used. `fit.max_gradient` is the largest derivative left at the estimate, and
`n_iterations` and `n_newton_steps` count the steps. mirt stops at a tolerance on the EM steps
(its help page); the Newton steps here are an addition, so that the end point is a checked
maximum.

`fit.log_likelihood` is \(\ln L\). `fit.aic` is \(-2 \ln L + 2m\) and `fit.bic` is
\(-2 \ln L + m \ln n\), with \(m\) the number of parameters (one per category of each item) and
\(n\) the number of people.

## Standard errors of the item parameters

The covariance of the estimates is the inverse of the observed information: the negative second
derivatives of \(\ln L\) at the estimate. For one person, with \(s(\theta)\) the derivative of the
log-likelihood of the answers with the level known:

\[
\frac{\partial^2 \ln L_p}{\partial \xi\, \partial \xi^\top}
= E_p\!\left[\frac{\partial s}{\partial \xi^\top}\right] + \operatorname{Cov}_p(s),
\]

where the mean and the covariance are over the posterior of the level of that person (Louis 1982).
On the grid this is exact for the likelihood that the grid computes. The tests check it against
central differences of the gradient.

- The search works with \(a_i\) and \(-a_i b_{ik}\). The covariance of \(a\) and \(b\) follows by
  the delta method.
- `fit.covariance` holds all parameters, item by item: the discrimination of an item, then its
  thresholds. `fit.parameter_names` names them.
- `fit.discrimination_estimate(item)` and `fit.threshold_estimate(item, k)` return an `Estimate`
  with the interval \(\text{estimate} \pm z \cdot \text{se}\).

Why the observed information: it is the curvature of the likelihood that was maximised, and it is
exact here at the cost of one more pass. The cross-product of the scores of the people is an
approximation of it that needs more people. mirt computes the same matrix by the method of Oakes
by default (its help page); ltm takes it from numerical differences.

The errors assume the model holds, standard normal levels included.

## Levels of people

`fit.people` holds the level of each person in the data by EAP. `score_graded_response(items,
answers, method=...)` scores any answers with item parameters that are known:

| `method` | Level | Error |
|---|---|---|
| `"eap"` (default) | Mean of the posterior of the person, on the grid | Posterior standard deviation |
| `"map"` | Mode of the posterior | \(1 / \sqrt{I(\hat\theta) + 1}\) |
| `"ml"` | Maximum of the likelihood of the person | \(1 / \sqrt{I(\hat\theta)}\) |

- \(I(\theta) = \sum_i \sum_k P'_{ik}(\theta)^2 / P_{ik}(\theta)\) over the items the person
  answered: the expected information, as `GradedItems.information` returns it.
- `"eap"` and `"map"` use the standard normal distribution of the people. `"ml"` uses none.
- With `"ml"`, a person whose answers are all at the end that a high level favours gets `inf`, all
  at the other end `-inf`, and the error is `inf`. That end is the highest category of an item with
  a positive discrimination and the lowest of an item with a negative one. mirt returns `Inf` and
  `-Inf` the same way (its help page). A person with no answer gets NaN, and a level beyond 60 in
  size is returned as infinite.
- The derivative of \(\ln P_{ik}\) by the level is \(a_i (1 - P^*_{ik} - P^*_{i,k+1})\). It goes
  down as the level goes up, so each person has one mode. It is found by bisection.
- EAP levels are pulled toward 0. Their variance over people is below 1, and a regression on them
  is biased.
- Every error of a level takes the item parameters as known. With few people in the fit, the true
  error is larger.

## Missing answers

NaN marks a missing answer. The likelihood of a person is the product over the items that person
answered, and `fit.n_missing` counts the answers skipped.

This is right when answers are missing at random: whether an answer is missing may depend on the
answers that are seen, and not on the missing answer or on the level beyond them. It is wrong when people skip the items
they would answer low, or stop when the test gets hard. The function cannot check this.

A person with no answer is refused.

## Categories

The categories of an item are the answer values seen, in ascending order, as in
`statsx.correlation`. Values 1 to 5 and 0 to 4 give the same fit. `fit.items.categories` holds the
values and `fit.counts` the number of answers in each.

A value inside the range of an item that nobody chose has no threshold of its own. The rule:

- The item is fitted with the values seen. An item with answers 0, 1 and 3 has three categories and
  two thresholds.
- The function gives an `EmptyCategoryWarning`, and `fit.empty_categories` lists the
  `(item, value)` pairs.
- The second threshold of that item is between 1 and 3. It is not comparable with a fit where 2 was
  chosen.

A value below the lowest or above the highest value seen cannot be noticed. `score_graded_response`
refuses an answer that is not among the categories of its item.

## At the bound

- A discrimination that reaches `MAX_DISCRIMINATION` (10) in size is held there when the likelihood
  still rises. This happens when an item splits the people with almost no error, for example two
  copies of one item. The function gives an `ItemBoundaryWarning`. The item is in
  `fit.discrimination_at_bound`, its standard errors are NaN, and the errors of the other items take
  it as known.
- A threshold beyond `MAX_THRESHOLD` (6) in size gives the same warning, and the item is in
  `fit.thresholds_out_of_range`. The cause is a category with very few answers or a discrimination
  near 0. The standard error is given, and it is large.
- A negative discrimination gives an `ItemDirectionWarning`: higher answers go with a lower level.
  The thresholds of that item are in descending order. Reverse the answers of a negatively keyed
  item before the fit.

## Recovery of known parameters

Simulated answers from the model: 5 items with 4 categories, discriminations 0.8, 1.2, 1.6, 2.0 and
1.0, thresholds from -1.6 to 1.6, standard normal levels, no missing answer. 300 samples per row.
Coverage is the share of the 95% intervals that hold the true value.

| People | Largest bias, discrimination | Largest bias, threshold | Coverage, discriminations | Coverage, thresholds | Coverage, level (EAP) | Not used |
|---|---|---|---|---|---|---|
| 100 | 0.18 | 0.22 | 96.5% | 94.8% | 92.3% | 1.3% |
| 250 | 0.08 | 0.05 | 95.1% | 95.4% | 93.8% | 0% |
| 500 | 0.04 | 0.03 | 94.8% | 95.4% | 94.5% | 0% |
| 1000 | 0.01 | 0.02 | 95.0% | 95.1% | 94.7% | 0% |

- Largest bias: the largest size, over the parameters of the kind, of the mean estimate minus the
  true value.
- Coverage of the level: the share of people whose true level is within 1.96 errors of the EAP.
- Not used: samples with a category that nobody chose. No fit failed and none ended at the bound.

The function is `recovery` in `tests/test_irt.py`. The tests run it with 30 samples of 300 people.

## What it assumes

- One level per person explains the answers: the items measure one thing. A second dimension
  breaks this.
- The curves are logistic with one discrimination per item.
- Given the level, the answers of a person to different items are independent. Items that share a
  text or repeat a question break this, and their discriminations come out too high.
- The levels of the people are normal. The distribution is not estimated.
- People are independent and share the same item parameters. Groups for whom an item works
  differently break this.
- Missing answers are missing at random.
- The standard errors and intervals need many people.

## What the library checks and does not check

Checked:

- At least 3 items. Two items do not fix two discriminations.
- Each item has at least 2 answer values among the people, and at most `max_categories` (10).
- Answers are whole numbers or NaN. Every person has an answer.
- At least as many people as parameters. Fewer than 200 people give a `SmallSampleWarning`; 200 is
  a convention and not a proven limit.
- A value inside the range of an item that nobody chose: an `EmptyCategoryWarning`.
- A discrimination at the bound, a threshold out of range, a negative discrimination: a warning.
- The end of the search: the Newton step is below \(10^{-8}\) and the second derivatives are
  negative definite. If not, `GradedResponseFitError`.

Not checked:

- That the model fits. No test of fit and no item fit is returned. For the fit of each person,
  see [Person fit](person-fit.md).
- That there is one dimension, and that answers are independent given the level.
- That the levels are normal, and that missing answers are missing at random.
- That the maximum found is the highest one. One start is used.
- That a category with few answers has a stable threshold. Look at `fit.counts` and at the standard
  errors.
- That the intervals have their stated coverage for your data.

## Checked in the tests

- The log-likelihood on the grid equals `scipy.integrate.quad` over the level, person by person, on
  60 people with missing answers: to \(5 \times 10^{-6}\) with 121 points for discriminations up to
  10 and for an item with a negative discrimination. scipy is not a dependency: the values are
  stored in the test.
- The estimate equals the result of `scipy.optimize.minimize` (BFGS, then Nelder-Mead, 3 starts) on
  a likelihood written a second time with 161 Gauss-Hermite points, on 399 people with 148 missing
  answers: every parameter to \(2 \times 10^{-5}\), the log-likelihood to \(10^{-6}\).
- No point of 60 random points around the estimate has a higher likelihood, by a likelihood written
  a second time in the test, one person at a time, with Gauss-Hermite points.
- The gradient equals central differences of the log-likelihood. The second derivatives equal
  central differences of the gradient. The scores of the people sum to the gradient.
- The covariance equals the inverse of the curvature of the second likelihood, by second
  differences.
- With two categories, the log-likelihood equals that of the two-parameter logistic model written
  in the test, and moving any parameter lowers it.
- On yes/no answers with equal discriminations, \(a_i b_i\) has a correlation above 0.99 with the
  difficulties of `fit_rasch`. The two are not equal: `fit_rasch` estimates one ability per person
  with a prior.
- 4000 simulated people give back the parameters within 4 standard errors, with and without a
  quarter of the answers missing.
- EAP, MAP and ML levels equal a search over 18001 levels, and their errors equal the formulas.
- A missing answer scores like a test without that item.
- A reversed item gives the mirror parameters and the same likelihood. Reversing every item gives
  the same discriminations and the negated levels.
- The answer values and the order of the people do not change the fit.
- Thresholds are in order, category probabilities are positive and sum to 1.
- The refusals and the warnings above.
- A smaller run of the recovery simulation.

Not checked:

- No number of ltm, mirt or another program was reproduced. No printed output of `grm` could be
  read online, and R was not run.
- Samejima (1969) was not read (paywall). Of Bock and Aitkin (1981) and Pratt (1981) only the
  abstracts were read. Of Bock and Mislevy (1982) and Louis (1982) only the records were read; the
  second derivatives were derived again and checked against differences.
- The coverage of the intervals for levels that are not normal, for other numbers of items and
  categories, and with missing answers.
- More than one start.

## References

- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores.
  *Psychometrika Monograph Supplement* 34. <https://doi.org/10.1007/BF03372160>
- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters:
  application of an EM algorithm. *Psychometrika* 46(4):443-459.
  <https://doi.org/10.1007/BF02293801>
- Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a microcomputer
  environment. *Applied Psychological Measurement* 6(4):431-444.
  <https://doi.org/10.1177/014662168200600405>
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm.
  *Journal of the Royal Statistical Society B* 44(2):226-233.
  <https://doi.org/10.1111/j.2517-6161.1982.tb01203.x>
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical
  Association* 76(373):103-106.
- Chalmers, R. P. (2012). mirt: a multidimensional item response theory package for the R
  environment. *Journal of Statistical Software* 48(6). <https://doi.org/10.18637/jss.v048.i06>
- Rizopoulos, D. (2006). ltm: an R package for latent variable modelling and item response theory
  analyses. *Journal of Statistical Software* 17(5). <https://doi.org/10.18637/jss.v017.i05>
- Reise, S. P., & Yu, J. (1990). Parameter recovery in the graded response model using MULTILOG.
  *Journal of Educational Measurement* 27(2):133-144.
  <https://doi.org/10.1111/j.1745-3984.1990.tb00738.x>. Not read: later papers cite it for about
  500 people as the least for good estimates.
