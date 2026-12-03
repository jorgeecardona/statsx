# Person fit: answers that do not follow the model

Use this when you have the item parameters of a questionnaire and want to find the people whose
answers the model finds unlikely: random answers, copied answers, a reversed item read the wrong
way. The module is `statsx.personfit`. It builds on the
[graded response model](graded-response.md).

- `person_fit_lz(items, answers, levels)`: lz, the standardised log-likelihood of the answers. For
  a level that is known.
- `person_fit_lz_star(items, answers, levels)`: lz*, the same with a correction for a level
  estimated from the same answers by `"ml"` or `"map"`.
- `person_fit_bootstrap(items, answers, levels)`: the p-value of lz or lz* from answers simulated
  from the model. For short tests and for `"eap"` levels.
- `guttman_errors(answers)`: the number of Guttman errors and its normed form. It uses no item
  response model and has no p-value.
- `simulate_answers(items, levels)`: answers drawn from the model.

Which one:

| You have | Use |
|---|---|
| Levels by `"ml"` or `"map"`, 20 items or more | `person_fit_lz_star` |
| Levels by `"eap"`, or fewer than 20 items | `person_fit_bootstrap` |
| The true levels (a simulation) | `person_fit_lz` |
| No item parameters | `guttman_errors`, with a cut from simulated or clean answers |

A low lz or lz* means misfit. A high number of Guttman errors means misfit.

## The example

500 simulated people answer 20 items with 5 categories. Person 0 answers at random. Person 1 reads
the last 10 items on the reversed scale. Person 2 skips 3 items.

```python
import warnings

import numpy as np

from statsx.irt import GradedItems, score_graded_response
from statsx.personfit import (
    ItemSteps,
    guttman_errors,
    person_fit_bootstrap,
    person_fit_lz,
    person_fit_lz_star,
    simulate_answers,
)

rng = np.random.default_rng(0)
n_items = 20
items = GradedItems(
    discrimination=rng.uniform(0.8, 2.0, n_items),
    thresholds=tuple(np.linspace(-1.5, 1.5, 4) + rng.uniform(-0.7, 0.7) for _ in range(n_items)),
    categories=tuple(np.arange(5.0) for _ in range(n_items)),
)
theta = rng.standard_normal(500)
answers = simulate_answers(items, theta, seed=1)
answers[0] = rng.integers(0, 5, n_items)
answers[1, 10:] = 4 - answers[1, 10:]
answers[2, :3] = np.nan

levels = score_graded_response(items, answers, method="ml")
fit = person_fit_lz_star(items, answers, levels)
for p in range(4):
    print(
        f"person {p}: level {fit.level[p]:5.2f}  lz* {fit.statistic[p]:6.2f}  "
        f"p {fit.p_value[p]:.4f}  answered {fit.n_answered[p]}"
    )
print(f"flagged at 5%: {int(fit.flagged().sum())} of {fit.n_people}")
print(f"no level: {int(fit.no_level.sum())}, all at one end: {int(fit.all_extreme.sum())}")
```

```text
person 0: level  0.23  lz*  -1.96  p 0.0248  answered 20
person 1: level  0.11  lz*  -4.54  p 0.0000  answered 20
person 2: level  1.34  lz*  -0.35  p 0.3629  answered 17
person 3: level  0.77  lz*  -0.72  p 0.2351  answered 20
flagged at 5%: 29 of 500
no level: 1, all at one end: 1
```

About 25 of 500 people from the model are flagged at 5% by chance. A flag is a reason to look at
the answers of a person. It is not proof.

The bootstrap p-value with `"eap"` levels, and the Guttman errors with a cut from simulated answers:

```python
by_eap = score_graded_response(items, answers[:4])
simulated = person_fit_bootstrap(items, answers[:4], by_eap, n_replicates=2000, seed=2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    plain = person_fit_lz(items, answers[:4], by_eap)
print("lz at the EAP level:", np.round(simulated.statistic, 2))
print("normal p-value:     ", np.round(plain.p_value, 4))
print("bootstrap p-value:  ", np.round(simulated.p_value, 4))

steps = ItemSteps.from_answers(answers)
counted = guttman_errors(answers, steps)
finite = np.isfinite(levels.level)
reference = guttman_errors(simulate_answers(items, levels.level[finite], seed=3), steps)
cut = np.nanquantile(reference.normed, 0.95)
print("Guttman errors:", counted.errors[:4], "of at most", counted.max_errors[:4])
print("normed:", np.round(counted.normed[:4], 3), f" cut {cut:.3f}")
print(f"above the cut: {int(np.sum(counted.normed > cut))} of {fit.n_people}")
```

```text
lz at the EAP level: [-1.95 -4.54 -0.07 -0.58]
normal p-value:      [0.0255 0.     0.473  0.2811]
bootstrap p-value:   [0.0275 0.0005 0.2894 0.1904]
Guttman errors: [333 502 102 255] of at most [1002 1027  533  956]
normed: [0.332 0.489 0.191 0.267]  cut 0.394
above the cut: 25 of 500
```

The normal p-value of lz at an estimated level is too large (persons 2 and 3). The normed Guttman
errors of person 0, who answers at random, are below the cut: see the detection rates below.

## lz

Person \(p\) has the level \(\theta\). \(P_{ik}(\theta)\) is the probability of category \(k\) of
item \(i\) under the graded response model and \(x_i\) is the answer. The sums are over the items
the person answered:

\[
l_0 = \sum_i \ln P_{i x_i}(\theta), \qquad
E = \sum_i \sum_k P_{ik} \ln P_{ik}, \qquad
V = \sum_i \Big[ \sum_k P_{ik} (\ln P_{ik})^2 - \Big( \sum_k P_{ik} \ln P_{ik} \Big)^2 \Big],
\]

\[
l_z = \frac{l_0 - E}{\sqrt{V}} .
\]

- \(E\) and \(V\) are the mean and the variance of \(l_0\) when the answers come from the model at
  \(\theta\) and are independent given the level.
- The result has `log_likelihood` (\(l_0\)), `null_mean` (\(E\)), `null_variance` (\(V\)) and
  `statistic`.
- `p_value` is \(\Phi(l_z)\): the lower tail of the standard normal distribution. Misfit gives a
  low \(l_z\), so the test is one-sided.
- With two categories, \(V = \sum_i P_i Q_i (\ln (P_i / Q_i))^2\): the lz of yes/no items.

This is the standardised index of Drasgow, Levine and Williams (1985) for items with several
categories. The paper was not read (paywall). The formulas are those of `lzpoly` in the R package
PerFit, which cites it. PerFit writes the variance as
\(\sum_i \sum_j \sum_h P_{ij} P_{ih} \ln P_{ij} \ln (P_{ij} / P_{ih})\), which is equal.

When the normal p-value is poor:

- The level was estimated from the same answers. The estimate moves toward the answers, so
  \(l_0\) varies less than \(V\) says. The variance of lz is below 1 and too few people are flagged:
  about 2% in place of 5% in the table below. `person_fit_lz` gives an `EstimatedLevelWarning`.
- The test is short. \(l_0\) is a sum over items, and the normal distribution is its limit for
  many items. With 3 items the normal p-value of the least likely pattern is under half of the
  exact one (a test checks this).
- The level is far from the thresholds. Almost all the probability is then on one category of each
  item, and \(l_0\) has few likely values.

Use `person_fit_bootstrap` in these cases.

## lz*

Snijders (2001) corrects lz for a level \(\hat\theta\) that solves an equation of the form
\(r_0(\theta) + \sum_i (x_i - P_i(\theta))\, r_i(\theta) = 0\). With
\(s_{ik} = \partial \ln P_{ik} / \partial \theta\):

- `"ml"`: \(\sum_i s_{i x_i}(\hat\theta) = 0\), so \(r_0 = 0\).
- `"map"` with a standard normal prior: \(-\hat\theta + \sum_i s_{i x_i}(\hat\theta) = 0\), so
  \(r_0 = -\hat\theta\).

\[
A = \sum_i \sum_k P_{ik}\, s_{ik} \ln P_{ik}, \qquad
I = \sum_i \sum_k P_{ik}\, s_{ik}^2, \qquad
c = \frac{A}{I},
\]

\[
l_z^* = \frac{l_0 - E + c\, r_0}{\sqrt{V - A^2 / I}} .
\]

- \(I\) is the Fisher information of the answered items. \(A\) is the covariance of \(\ln P\) and
  its derivative: how fast the mean of \(l_0\) moves with the level.
- \(V - A^2/I\) is the variance of \(\sum_i (\ln P_{i x_i} - c\, s_{i x_i})\). The weights
  \(\ln P_{ik} - c\, s_{ik}\) are the modified weights of Snijders, one per category.
- The result has `null_mean` \(= E - c\, r_0\) and `null_variance` \(= V - A^2/I\).
- For `"ml"` the numerator is that of lz and the variance is smaller. lz* has the sign of lz and
  is at least as large in size.
- When \(A = 0\), lz* equals lz. This happens when the curves are symmetric around the level.

Where the formula comes from:

- Snijders (2001) is for yes/no items. Only its abstract was read. The formulas for yes/no items
  are those of `lzstar` in PerFit, which has the levels `ML`, `BM` (posterior mode, with
  \(r_0 = (\mu - \hat\theta)/\sigma^2\)) and `WL` (the weighted likelihood of Warm). Magis, Raîche
  and Béland (2012) state the same formulas for `ML`.
- Sinharay (2016) extends the correction to items with several categories. Only its abstract was
  read. The form above was derived again: expand \(l_0 - E\) at \(\hat\theta\) around the true
  level, and replace \(\hat\theta - \theta\) by the estimating equation over \(I\).
- With two categories every line above equals the lines of `lzstar` (a test compares them, for
  `"ml"` and `"map"`).
- The form for categories is checked by a second computation over all answer patterns of 3 items,
  and by simulation: under the model lz* has a standard deviation near 1.

Which levels:

| Levels | lz* |
|---|---|
| `"ml"` | Computed. A person with answers all at one end has an infinite level and gets NaN. |
| `"map"` | Computed, with \(r_0 = -\hat\theta\). |
| `"eap"` | Refused with `ValueError`. The posterior mean solves no equation of that form. |
| Numbers | Need `method="ml"` or `"map"`. Refused when a level does not solve its equation on these answers. |

statsx has no weighted likelihood level, so `WL` is not offered.

The correction is for many items. The variance of the `"map"` level uses \(I\), as Snijders and
PerFit do, and not \(I + 1\). In the table below lz* flags 3.5% to 5.2% of the people from the
model at the nominal 5%.

## The bootstrap p-value

`person_fit_bootstrap(items, answers, levels, statistic="lz", n_replicates=1000, seed=0)`:

1. For each person, draw `n_replicates` answer rows from the model at the level of the person, on
   the items that person answered.
2. When `levels` is a `PersonLevels`, estimate the level of each row again by the same method.
   When `levels` is numbers, they are the true levels and nothing is estimated.
3. Compute the statistic of each row at its level.
4. `p_value` \(= (1 + \text{rows at or below the statistic of the person}) / (1 + \text{rows})\).

- A row with no statistic (answers all at one end under `"ml"`) counts as above.
- The smallest p-value is \(1 / (1 + \text{rows})\).
- The cost is people times rows. `"ml"` and `"map"` rows cost more than `"eap"` rows.
- The rows are drawn at the estimated level, not at the true one. With 10 items and `"eap"` levels
  the false-alarm rate in the table below is 2.2%, with a simulation error of 1 point.

Sinharay (2016b) and de la Torre and Deng (2008) propose p-values by simulation for person fit.
Only their records were read. The steps above are not taken from them.

## Guttman errors

No item response model is used.

- Item \(i\) with the categories \(0, \dots, K_i - 1\) has the steps \(k = 1, \dots, K_i - 1\). A
  person passes step \(k\) when the answer is \(k\) or higher.
- The popularity of a step is the share of people who pass it. `ItemSteps.from_answers(answers)`
  computes it.
- A Guttman error is a pair of steps where the person fails the more popular one and passes the
  less popular one (Molenaar 1991). `errors` counts the pairs.
- `max_errors` is the largest count of a person with the same answered items and the same number
  of steps passed. `normed` is `errors / max_errors`, from 0 to 1 (Emons 2008).
- Steps with equal popularity keep the order of the items.

The largest count. With the steps ranked by popularity (1 is the most popular), a person who
passes \(r\) steps has \(\sum \text{ranks of the steps passed} - r(r+1)/2\) errors. A person passes
the first steps of each item, so the largest sum is found item by item over how many steps to pass
in each. `Gnormed.poly` of PerFit does the same. A test compares it with a search over all
patterns.

Why this one. Emons (2008) studies three statistics for items with several categories: the count,
the normed count and \(U3^p\). Only the abstract was read. The count needs no weights and no
logits, PerFit has it, and it is checked here by hand. None of the three has a known null
distribution. PerFit takes its cut from simulated answers.

A cut for `normed`:

1. Compute `steps = ItemSteps.from_answers(answers)` on your sample.
2. Simulate answers from a model at the estimated levels with `simulate_answers`.
3. Score them with the same steps: `guttman_errors(simulated, steps)`.
4. Take the 95th percentile of `normed` as the cut.

With no model, the cut can come from a sample of answers that you trust.

## Missing answers and answers at one end

NaN marks a missing answer. Every statistic uses the items the person answered and no other.
`has_missing` marks those people and `n_answered` counts the items. This is right when answers are
missing at random. A person who skips the items they would answer low breaks it.

Who gets no statistic (NaN in `statistic` and `p_value`):

- `no_level`: the level is NaN or infinite. A `"ml"` level is infinite when the answers are all at
  one end. The log-likelihood is then 0 with variance 0, so nothing can be standardised.
- `degenerate`: the null variance is 0. Example: lz* of a person with one yes/no answer.

`all_extreme` marks people whose answers are all at the end that a high level favours, or all at
the other end. With a finite level (`"eap"`, `"map"`, a given number) they get a statistic like
anyone else.

`guttman_errors` gives `normed` NaN when no pair can be an error: answers all in the lowest or all
in the highest category, or no answer. PerFit gives 0 there.

`fit.flagged(alpha)` is `p_value < alpha`. A person with no statistic is not flagged.

## False alarms and detection on simulated data

Items with 5 categories, discriminations from 0.8 to 2.0, thresholds from -2.2 to 2.2, taken as
known. 2000 people with standard normal levels per row, seed 27. Each number is the share of people
flagged at the nominal 5%.

- From the model: answers drawn from the model. The share is the false-alarm rate.
- Random half: for each person, a random half of the items gets a category drawn with equal
  probabilities.
- Top on hard items: for people with a level below 0, the quarter of the items with the highest
  thresholds gets the highest category.
- Reversed half: for each person, a random half of the items gets \(4 - \text{answer}\).

| Items | Answers | lz, true level | lz, `"eap"` | lz*, `"ml"` | lz*, `"map"` | Bootstrap lz, `"eap"` | Normed Guttman |
|---|---|---|---|---|---|---|---|
| 10 | From the model | 5.8% | 1.8% | 3.9% | 3.5% | 2.2% | 4.1% |
| 10 | Random half | 40.1% | 15.0% | 21.7% | 21.3% | 21.0% | 12.7% |
| 10 | Top on hard items | 67.4% | 33.5% | 52.9% | 52.8% | 57.2% | 53.0% |
| 10 | Reversed half | 53.2% | 22.8% | 27.1% | 27.0% | 27.4% | 19.6% |
| 20 | From the model | 5.1% | 2.5% | 5.2% | 5.1% | 5.8% | 5.5% |
| 20 | Random half | 59.0% | 35.0% | 42.9% | 42.6% | 45.4% | 32.2% |
| 20 | Top on hard items | 99.3% | 88.2% | 90.8% | 90.7% | 93.0% | 90.9% |
| 20 | Reversed half | 70.1% | 48.5% | 50.3% | 50.2% | 52.6% | 40.0% |
| 40 | From the model | 5.3% | 2.1% | 4.4% | 4.3% | 4.8% | 4.5% |
| 40 | Random half | 77.3% | 59.5% | 65.6% | 65.5% | 65.2% | 41.4% |
| 40 | Top on hard items | 100.0% | 99.6% | 99.8% | 99.8% | 100.0% | 99.6% |
| 40 | Reversed half | 81.1% | 65.1% | 65.7% | 65.7% | 67.4% | 46.9% |

How to read it:

- lz with the true level is the reference. A real study does not have the true level.
- lz at an estimated level flags about 2% of the people from the model, and finds fewer of the
  others.
- lz* flags 3.5% to 5.2% of the people from the model, and finds more of the others than lz at
  the same level.
- The normed Guttman errors find the high answers on hard items as often as lz*. They find fewer
  of the random and of the reversed answers.
- With 10 items no statistic finds half of the random or of the reversed answers.

Details:

- The bootstrap column uses the first 500 people of each row and 500 replicates. Its simulation
  error is about 1 point near 5% and 2 points near 50%. The other columns have half of that.
- The cut of the normed Guttman errors is the 95th percentile of a second sample of 2000 people
  from the model, scored with the steps of the first. Its false-alarm rate is near 5% by
  construction.
- A person with an infinite `"ml"` level counts as not flagged: 0.4% of the people from the model
  with 10 items, 0.1% with 20, none with 40.
- The item parameters are the true ones. With estimated item parameters the rates differ. This was
  not simulated.

The function is `rates` in `tests/test_personfit.py`. The table uses `rates(10)`, `rates(20)` and
`rates(40)`. The tests run `rates(20, n_people=600, n_bootstrap_people=150, n_replicates=150)`.

## What each assumes

All of lz, lz* and the bootstrap:

- The graded response model holds for people who answer as intended: one level per person,
  logistic curves, answers independent given the level.
- The item parameters are known. Their error is not in the p-value.
- Missing answers are missing at random.

In addition:

- lz with the normal p-value: the level is the true level, and the test is long.
- lz*: the level is the `"ml"` or `"map"` level of the same answers, and the test is long.
- The bootstrap: the answers are drawn at the estimated level, taken as the true one. No long test
  is needed.

Guttman errors:

- The steps have one order of popularity that holds for every person. No curve is assumed.
- The popularity comes from the sample. Many people who answer off the model change it.
- The cut assumes that the reference answers (simulated, or a clean sample) are free of misfit.

## What the library checks and does not check

Checked:

- Answers are a (people, items) array of the categories of the items, or NaN.
- Levels match the people. A `PersonLevels` must have the same number of answered items per
  person.
- lz* gets `"ml"` or `"map"` levels, and each level solves its equation on these answers.
- A level that is not finite and a null variance of 0 give NaN with a flag, not a number.

Not checked:

- That the model fits the people who answer as intended. An item that does not fit lowers lz for
  everyone.
- That the item parameters come from other people. When the people tested are also the people
  fitted, their misfit is partly in the item parameters.
- Why a person is flagged. A low lz does not say which kind of answers it was.
- Many people tested at once. With 500 people about 25 are flagged at 5% by chance. See
  `statsx.multiple` for the false discovery rate.

## Checked in the tests

- lz of two answers computed by hand: -1 and 1.
- The null mean and variance equal sums over all answer patterns of 3 items, and lz has mean 0 and
  variance 1 over those patterns.
- lz* equals a second computation over all answer patterns, with the derivative of the curves by
  differences, for `"ml"` and `"map"`.
- With two categories, lz equals the classic formula and lz* equals the lines of `lzstar` of
  PerFit, written again in the test.
- lz* equals lz when \(A = 0\) (a case by hand), and for `"ml"` has the sign of lz and is larger.
- On 60 items, lz at the true level has mean 0 within 0.06 and standard deviation 1 within 0.05.
  lz at estimated levels has a standard deviation below 0.93, and lz* has 1 within 0.05.
- Guttman errors of 8 answer rows counted by hand. The count and the largest count equal a
  search over all patterns of 4 items, with and without a missing item.
- A missing answer gives the statistic of a test without that item.
- The bootstrap p-value at a known level equals the exact lower tail over all patterns within
  0.03.
- The refusals, the warning and the flags above.
- A smaller run of the table.

Not checked:

- No number of PerFit or another program was reproduced: R was not run. The formulas were compared
  with the PerFit source.
- Drasgow, Levine and Williams (1985) was not read (paywall). Of Snijders (2001), Sinharay (2016)
  and Emons (2008) only the abstracts were read; of Molenaar (1991), de la Torre and Deng (2008)
  and Sinharay (2016b) only the records.
- That Snijders (2001) covers the posterior mode. This rests on `lzstar` of PerFit (`BM`).
- The rates with estimated item parameters, with missing answers, with other numbers of
  categories, and for levels that are not normal.

## References

- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with
  polychotomous item response models and standardized indices. *British Journal of Mathematical
  and Statistical Psychology* 38(1):67-86. <https://doi.org/10.1111/j.2044-8317.1985.tb00817.x>
- Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with estimated
  person parameter. *Psychometrika* 66(3):331-342. <https://doi.org/10.1007/BF02294437>
- Magis, D., Raîche, G., & Béland, S. (2012). A didactic presentation of Snijders's lz* index of
  person fit with emphasis on response model selection and ability estimation. *Journal of
  Educational and Behavioral Statistics* 37(1):57-81. <https://doi.org/10.3102/1076998610396894>
- Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics beyond
  dichotomous items. *Psychometrika* 81(4):992-1013. <https://doi.org/10.1007/s11336-015-9465-x>
- Sinharay, S. (2016b). Assessment of person fit using resampling-based approaches. *Journal of
  Educational Measurement*. <https://doi.org/10.1111/jedm.12101>. Volume and pages were not
  confirmed.
- de la Torre, J., & Deng, W. (2008). Improving person-fit assessment by correcting the ability
  estimate and its reference distribution. *Journal of Educational Measurement* 45(2):159-177.
  <https://doi.org/10.1111/j.1745-3984.2008.00058.x>
- Molenaar, I. W. (1991). A weighted Loevinger H-coefficient extending Mokken scaling to
  multicategory items. *Kwantitatieve Methoden* 12(37):97-117.
- Emons, W. H. M. (2008). Nonparametric person-fit analysis of polytomous item scores. *Applied
  Psychological Measurement* 32(3):224-247. <https://doi.org/10.1177/0146621607302479>
- Nering, M. L. (1995). The distribution of person fit using true and estimated person parameters.
  *Applied Psychological Measurement* 19(2):121-129. <https://doi.org/10.1177/014662169501900201>.
  The abstract: lz may not behave as expected with estimated levels.
- Tendeiro, J. N., Meijer, R. R., & Niessen, A. S. M. (2016). PerFit: an R package for person-fit
  analysis in IRT. *Journal of Statistical Software* 74(5). <https://doi.org/10.18637/jss.v074.i05>.
  The source of `lzpoly`, `lzstar`, `Gpoly` and `Gnormed.poly` was read.
