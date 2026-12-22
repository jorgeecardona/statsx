# Scale linking: two questionnaires on one scale

Use this when two questionnaires (forms) measure the same trait and you want the levels of both on
one scale. Each fit of the [graded response model](graded-response.md) has its own scale. A link is
the line that takes a level on the scale of the other form to the scale of the base form. The
module is `statsx.linking`.

- `link_common_items(base, other, anchors)`: some items are in both forms (anchor items), and
  different people answered each form.
- `link_common_people(base, other)`: the same people answered both forms, and the item parameters
  of each form are known.
- `link.transform_levels(levels)` and `link.transform_items(items)`: apply the link.

Which one:

| You have | Use |
|---|---|
| Two fits on two groups of people, with items in common | `link_common_items` |
| Published item parameters of two forms with items in common, no covariance | `link_common_items`: it gives the line with no error |
| Known item parameters of two forms with no item in common, and people who answered both | `link_common_people` |
| Two forms fitted together on the same people in one fit | No link: they are on one scale already |

Both functions return the slope \(A\) and the intercept \(B\) with standard errors and their
covariance.

## The example

Two forms of 8 items with 4 categories. The first 5 items of the base form are the last 5 items of
the other form. 600 people with standard normal levels answer the base form. 600 other people with
mean 0.5 and standard deviation 1.2 answer the other form. Each form is fitted on its own.

```python
import warnings

import numpy as np

from statsx.irt import GradedItems, fit_graded_response, score_graded_response
from statsx.linking import link_common_items, link_common_people
from statsx.personfit import simulate_answers

rng = np.random.default_rng(0)
slopes = rng.uniform(0.8, 2.0, 11)
cuts = [np.array([-1.1, 0.0, 1.1]) + rng.uniform(-0.6, 0.6) for _ in range(11)]


def form(which):
    return GradedItems(
        slopes[which], tuple(cuts[i] for i in which), tuple(np.arange(4.0) for _ in which)
    )


base_items = form([0, 1, 2, 3, 4, 5, 6, 7])
other_items = form([8, 9, 10, 0, 1, 2, 3, 4])
base_fit = fit_graded_response(simulate_answers(base_items, rng.standard_normal(600), seed=1))
other_fit = fit_graded_response(
    simulate_answers(other_items, 0.5 + 1.2 * rng.standard_normal(600), seed=2)
)

anchors = [(0, 3), (1, 4), (2, 5), (3, 6), (4, 7)]  # (item of base, item of other)
link = link_common_items(base_fit, other_fit, anchors)
a, b = link.slope_estimate(), link.intercept_estimate()
for name, value, se in (("A", a, link.slope_se), ("B", b, link.intercept_se)):
    low, high = value.interval.lower, value.interval.upper
    print(f"{name} = {value.estimate:.3f} [{low:.3f}, {high:.3f}]  se {se:.3f}")
print(f"method {link.method}, criterion {link.criterion:.5f}, steps {link.n_iterations}")
worst = [
    max(abs(za), np.abs(zb).max())
    for za, zb in zip(link.drift.discrimination_z, link.drift.threshold_z)
]
print("largest |z| of each anchor:", np.round(worst, 2))
print("flagged anchors:", link.drift.flagged)
```

```text
A = 1.067 [0.931, 1.203]  se 0.070
B = 0.396 [0.247, 0.545]  se 0.076
method haebara, criterion 0.03629, steps 6
largest |z| of each anchor: [0.83 1.57 0.8  1.16 2.41]
flagged anchors: ()
```

The true values are \(A = 1.2\) and \(B = 0.5\): the standard deviation and the mean of the second
group on the scale of the first.

The other methods and the bootstrap error on the same fits:

```python
for method in ("haebara", "stocking-lord", "mean-sigma", "mean-mean"):
    by_delta = link_common_items(base_fit, other_fit, anchors, method=method)
    by_draws = link_common_items(base_fit, other_fit, anchors, method=method, error="bootstrap")
    print(
        f"{method:14s} A {by_delta.slope:.3f}  B {by_delta.intercept:.3f}  "
        f"se delta {by_delta.slope_se:.3f} {by_delta.intercept_se:.3f}  "
        f"se bootstrap {by_draws.slope_se:.3f} {by_draws.intercept_se:.3f}"
    )
```

```text
haebara        A 1.067  B 0.396  se delta 0.070 0.076  se bootstrap 0.067 0.073
stocking-lord  A 1.079  B 0.401  se delta 0.074 0.078  se bootstrap 0.072 0.075
mean-sigma     A 1.114  B 0.452  se delta 0.082 0.087  se bootstrap 0.080 0.084
mean-mean      A 1.081  B 0.433  se delta 0.077 0.085  se bootstrap 0.074 0.082
```

Levels and items of the other form on the base scale:

```python
answers = [[0, 0, 1, 0, 1, 0, 0, 1], [3, 2, 3, 3, 2, 3, 3, 3]]
people = score_graded_response(other_fit.items, answers)
linked = link.transform_levels(people)
for p in range(2):
    print(
        f"person {p}: level {people.level[p]:5.2f} -> {linked.level[p]:5.2f}  se {linked.se[p]:.3f} "
        f"(measurement {linked.se_measurement[p]:.3f}, link {linked.se_link[p]:.3f})"
    )
on_base = link.transform_items(other_fit.items)
print("item 0 of the other form on the base scale:",
      f"a {on_base.discrimination[0]:.3f}, b {np.round(on_base.thresholds[0], 3)}")
```

```text
person 0: level -1.70 -> -1.42  se 0.432 (measurement 0.414, link 0.124)
person 1: level  0.87 ->  1.33  se 0.484 (measurement 0.472, link 0.108)
item 0 of the other form on the base scale: a 1.640, b [-1.104 -0.093  0.89 ]
```

## The line

\[
\theta_x = A\,\theta_y + B, \qquad a_x = \frac{a_y}{A}, \qquad b_x = A\,b_y + B .
\]

\(x\) is the base form and \(y\) the other form. With these three changes the answer probabilities
of every item stay the same, so the two sets of numbers describe one model.

What \(A\) and \(B\) mean. `fit_graded_response` sets the levels of the people it is fitted on to
mean 0 and standard deviation 1. So when each form is fitted on its own group:

- \(B\) is the mean of the group of the other form on the base scale.
- \(A\) is the standard deviation of that group on the base scale.
- Two groups with the same distribution of levels have \(A = 1\) and \(B = 0\). A link then adds
  only error.

## Common items: the four methods

\(a_{xj}, b_{xjk}\) are the parameters of anchor \(j\) in the base form and \(a_{yj}, b_{yjk}\) in
the other form. Means and standard deviations of \(b\) are over all thresholds of all anchors,
pooled: an anchor with 5 categories counts 4 times. The R package plink does the same. Marco (1977)
and Loyd and Hoover (1980) give the formulas for yes/no items. The pooling of the thresholds of a
graded item follows plink and is in none of the papers read.

| `method` | \(A\) | \(B\) |
|---|---|---|
| `"mean-sigma"` | \(\mathrm{sd}(b_x) / \mathrm{sd}(b_y)\) | \(\bar b_x - A\,\bar b_y\) |
| `"mean-mean"` | \(\bar a_y / \bar a_x\) | \(\bar b_x - A\,\bar b_y\) |
| `"haebara"` (default) | minimise \(Q\) with the category probabilities | |
| `"stocking-lord"` | minimise \(Q\) with the expected sum | |

The criterion of the last two (the characteristic curve methods), with `symmetric=True`:

\[
Q(A, B) = \sum_q w_q \left\lVert f_x(t_q) - f_y\!\left(\tfrac{t_q - B}{A}\right) \right\rVert^2
        + \sum_q w_q \left\lVert f_y(t_q) - f_x(A\,t_q + B) \right\rVert^2 .
\]

- Haebara: \(f(t)\) is the vector of the category probabilities \(P_{jk}(t)\) of all anchors, all
  categories.
- Stocking-Lord: \(f(t) = \sum_j \sum_k k\,P_{jk}(t)\), the expected sum of the anchors with the
  categories scored \(0, \dots, K_j - 1\).
- The curve of the other form with transformed parameters at \(t\) equals its own curve at
  \((t - B)/A\). So the first sum compares the two forms on the base scale and the second on the
  other scale.
- `symmetric=False` uses the first sum only.
- The grid \(t_q\) is `n_quadrature` (61) equally spaced levels from -6 to 6. The weights \(w_q\)
  are proportional to the standard normal density: the distribution of each group on its own
  scale. plink uses 40 points from -4 to 4 with equal weights by default. The papers differ.
  Haebara (1980) weights by the observed distribution of the ability estimates of each group (31
  intervals of 0.2). Stocking and Lord (1983) use about 200 examinees with equal weights. Baker
  (1992) uses 21 points from -4 to 4 with equal weights. The normal density is as in Ogasawara
  (2001, eqs. 6-8).

With `symmetric=True` the link from base to other is the inverse of the link from other to base.
With `symmetric=False` it is not.

What the papers say about the criterion:

- The two-sum form is the criterion of Haebara (1980, eq. 8).
- Stocking and Lord (1983, eqs. 4-6) and Baker (1992, eq. 7) use the first sum only. Ogasawara
  (2001, p. 64) notes that a one-direction criterion does not give the inverse link when the
  direction is reversed. So `symmetric=True` for Stocking-Lord follows plink, not these papers.
- Baker scores the categories \(1, \dots, K\). With \(0, \dots, K - 1\) both curves shift by the
  same constant, so \(Q\) is the same.
- The papers of Haebara, Stocking and Lord, and Marco cover yes/no items. Sums over all the
  categories of a graded item are an extension; Baker covers it for Stocking-Lord.

The search starts at the mean-sigma values. It takes Gauss-Newton steps with halving, then Newton
steps until the step is below \(10^{-10}\). It ends only where the second derivatives of \(Q\) are
positive definite. If not, it raises `ScaleLinkError`. `link.criterion` is \(Q\) at the end and
`link.max_gradient` the largest derivative left.

Which method:

- Haebara and Stocking-Lord use the whole curves. In the simulation below their \(A\) varies less
  than that of the moment methods.
- Mean-sigma uses only the thresholds. One threshold far out with a large error moves it.
- Mean-mean needs positive discriminations. Loyd and Hoover (1980, pp. 180-182) have one
  discrimination per form. The mean of \(a\) over items is in Ogasawara (2000, eq. 7) and
  (2001, eq. 25).

## The error of the link

The two fits are on different people, so their errors are independent. \(A\) and \(B\) are
functions of the anchor parameters. By the delta method:

\[
\mathrm{Cov}(A, B) = J_x\,\Sigma_x\,J_x^\top + J_y\,\Sigma_y\,J_y^\top .
\]

- \(\Sigma_x\): the covariance of the anchor parameters of the base form, from
  `GradedResponseFit.covariance`. \(\Sigma_y\): the same for the other form.
- \(J_x\): the derivatives of \((A, B)\) by the anchor parameters of the base form.
- Moment methods: \(J\) is in closed form.
- Characteristic curve methods: \((A, B)\) solves \(\partial Q / \partial (A, B) = 0\), so
  \(J = -H^{-1} G\). \(H\) is the second derivatives of \(Q\) by \((A, B)\). \(G\) is the
  derivatives of \(\partial Q / \partial (A, B)\) by the item parameters. \(\partial Q / \partial
  (A, B)\) is in closed form. \(H\) and \(G\) are central differences of it.

Ogasawara (2001, eqs. 31 and 34; 2000, eqs. 9 and 10) gives this delta method, with the covariance
of the two groups block-diagonal, and the step \(J = -H^{-1} G\), with analytic derivatives. His
items are yes/no items and his criterion has one direction. The extension to graded items and to
the symmetric criterion is not in these papers. Battauz (2013, p. 466) restates the formula; her
own results are for chains of forms.

`error="bootstrap"` does not use \(J\):

1. Draw the anchor parameters of each form from a normal distribution with the estimates as mean
   and \(\Sigma\) as covariance, `n_replicates` (1000) times.
2. Compute \(A\) and \(B\) of each draw.
3. Return their covariance.

A draw with thresholds out of order or a discrimination of the other sign is not a model. It is
left out and counted in `link.n_discarded`.

When the two disagree. The delta method treats \(A\) and \(B\) as straight lines in the item
parameters. This fails when the item parameters are uncertain: few people, anchors with thresholds
close together (the standard deviation in mean-sigma is then a ratio of two noisy numbers), a
category with few answers. With `error="bootstrap"` the function computes both and gives a
`ScaleLinkWarning` when the ratio of the two errors is above 1.25 or below 0.8. In the simulation
below they agree within 4% from 250 people on.

The intervals are \(A \pm z\,\mathrm{se}\) and \(B \pm z\,\mathrm{se}\), from
`link.slope_estimate()` and `link.intercept_estimate()`.

Items given as `GradedItems` (published parameters) have no covariance. The line is returned with
NaN errors and a `ScaleLinkWarning`.

## Anchor drift

An anchor item must work the same way in both groups. After the link, each anchor parameter of the
other form is put on the base scale and subtracted from the base value. `link.drift` has, per
anchor:

- `discrimination_difference`: \(a_x - a_y / A\), and `threshold_difference`:
  \(b_x - (A\,b_y + B)\).
- `discrimination_z` and `threshold_z`: each difference over its standard error. The error is by
  the delta method and includes the error of \(A\) and \(B\), which come from the same items.
- `curve_distance`: \(\sqrt{\sum_q w_q \sum_k (P_{xjk}(t_q) - P_{yjk}((t_q - B)/A))^2}\), the
  size of the difference between the category curves of the anchor in the two forms, on the base
  scale. It needs no covariance.
- `flagged`: the anchors with a \(z\) beyond `DRIFT_Z` (3) in size. They give an `AnchorWarning`.

A flagged anchor is still in the link. Remove it from `anchors` and link again. One anchor that
drifts moves the line, so it can make another anchor look different too. With 5 anchors and 4
parameters each there are 20 values of \(z\): one beyond 2 is expected by chance.

## Applying the link

`link.transform_items(items)` returns \(a / A\) and \(A\,b + B\). It returns no error for them.

`link.transform_levels(levels)` returns a `LinkedLevels`:

- `level`: \(A\,\theta + B\).
- `se_measurement`: \(A\) times the standard error of the level.
- `se_link`: \(\sqrt{\theta^2\,\mathrm{Var}(A) + 2\,\theta\,\mathrm{Cov}(A, B) + \mathrm{Var}(B)}\).
- `se`: the square root of the sum of the squares of the two.

The error of the link is the same draw for every person. It does not shrink in a mean over people:
the error of a group mean on the base scale is at least `se_link` at that mean. A level that is
not finite stays so, with `se_link` NaN.

## Common people

`link_common_people(base, other)` takes two `PersonLevels` of the same people in the same order,
from `score_graded_response` with the known item parameters of each form.

\[
A = \frac{\sigma_x}{\sigma_y}, \qquad B = \bar\theta_x - A\,\bar\theta_y ,
\]

with \(\sigma\) the standard deviation of the true levels. Marco (1977, p. 141) gives this line
for the same examinees. An estimated level is the true level
plus an error, so the variance of the estimated levels is too large by the error variance. With
`correct=True` (the default):

\[
\hat\sigma_x^2 = \mathrm{Var}(\hat\theta_x) - \overline{\mathrm{se}_x^2} ,
\]

and the same for \(y\). This is exact for an unbiased level with error variance
\(\mathrm{se}^2\), which a maximum likelihood level is for a long test. So `correct=True` needs
`method="ml"` levels and refuses the others. Without the correction \(A\) is off by the factor
\(\sqrt{\rho_y / \rho_x}\), with \(\rho\) the reliability of the levels of each form (true variance
over observed variance). It is right only when both forms are equally precise.
`correct=False` gives a warning.

The result also has:

- `slope_uncorrected`: the plain ratio of the standard deviations.
- `base_reliability` and `other_reliability`: \(\rho_x\) and \(\rho_y\).
- `correlation` of the two levels, and `disattenuated_correlation`:
  \(r / \sqrt{\rho_x\,\rho_y}\). It is near 1 when both forms measure the same trait.
- `n_dropped`: people with a level that is not finite on one form (all answers at one end). They
  are left out, with a warning.

The error is the standard deviation of \(A\) and \(B\) over `n_replicates` (2000) resamples of the
people. It takes the item parameters of both forms as known.

The same 1500 people answer a form of 25 items and a form of 10 items with 5 categories. The true
values are \(A = 0.8\) and \(B = 0.3\).

```python
def long_items(n_items):
    return GradedItems(
        rng.uniform(1.0, 2.2, n_items),
        tuple(np.linspace(-1.8, 1.8, 4) + rng.uniform(-0.5, 0.5) for _ in range(n_items)),
        tuple(np.arange(5.0) for _ in range(n_items)),
    )


long_form, short = long_items(25), long_items(10)
# The short form has its own scale: theta_long = 0.8 * theta_short + 0.3.
short_form = GradedItems(
    short.discrimination * 0.8, tuple((c - 0.3) / 0.8 for c in short.thresholds), short.categories
)
theta = rng.standard_normal(1500)
on_long = score_graded_response(long_form, simulate_answers(long_form, theta, seed=3), method="ml")
on_short = score_graded_response(
    short_form, simulate_answers(short_form, (theta - 0.3) / 0.8, seed=4), method="ml"
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # people with all answers at one end are left out
    by_people = link_common_people(on_long, on_short)
print(f"A = {by_people.slope:.3f} (se {by_people.slope_se:.3f})  B = {by_people.intercept:.3f} "
      f"(se {by_people.intercept_se:.3f})")
print(f"A with no correction: {by_people.slope_uncorrected:.3f}")
print(f"reliability: long {by_people.base_reliability:.2f}, short {by_people.other_reliability:.2f}")
print(f"correlation {by_people.correlation:.2f}, disattenuated "
      f"{by_people.disattenuated_correlation:.2f}")
print(f"people used {by_people.n}, left out {by_people.n_dropped}")
```

```text
A = 0.799 (se 0.010)  B = 0.290 (se 0.012)
A with no correction: 0.767
reliability: long 0.95, short 0.88
correlation 0.92, disattenuated 1.01
people used 1498, left out 2
```

## Recovery of a known line

Common items. Two forms of 8 items with 4 categories, discriminations 0.8 to 2.0, 5 items in
both forms. The group of the base form has standard normal levels. The group of the other form
has mean 0.5 and standard deviation 1.2, so \(A = 1.2\) and \(B = 0.5\). Each form is fitted on
its own with `fit_graded_response`. 300 samples per row (200 with 1000 people), seed 28. Errors
by the delta method.

| People per form | Method | Bias of \(A\) | Bias of \(B\) | SD of \(A\) | Mean se of \(A\) | SD of \(B\) | Mean se of \(B\) | Coverage, \(A\) | Coverage, \(B\) |
|---|---|---|---|---|---|---|---|---|---|
| 250 | Haebara | 0.006 | 0.010 | 0.122 | 0.116 | 0.127 | 0.121 | 93.0% | 94.3% |
| 250 | Stocking-Lord | 0.007 | 0.013 | 0.127 | 0.121 | 0.128 | 0.123 | 94.3% | 93.3% |
| 250 | Mean-sigma | 0.013 | 0.016 | 0.139 | 0.134 | 0.133 | 0.126 | 95.3% | 94.3% |
| 250 | Mean-mean | 0.006 | 0.014 | 0.134 | 0.129 | 0.136 | 0.130 | 94.0% | 94.3% |
| 500 | Haebara | -0.004 | 0.006 | 0.083 | 0.081 | 0.087 | 0.085 | 94.0% | 96.0% |
| 500 | Stocking-Lord | -0.004 | 0.007 | 0.088 | 0.084 | 0.088 | 0.086 | 94.3% | 94.7% |
| 500 | Mean-sigma | -0.001 | 0.009 | 0.095 | 0.092 | 0.091 | 0.088 | 95.3% | 94.3% |
| 500 | Mean-mean | -0.006 | 0.008 | 0.094 | 0.090 | 0.094 | 0.091 | 93.7% | 94.7% |
| 1000 | Haebara | 0.001 | -0.005 | 0.054 | 0.057 | 0.058 | 0.060 | 97.5% | 96.0% |
| 1000 | Stocking-Lord | 0.002 | -0.003 | 0.059 | 0.060 | 0.058 | 0.061 | 95.5% | 96.5% |
| 1000 | Mean-sigma | 0.001 | -0.003 | 0.060 | 0.064 | 0.060 | 0.062 | 97.0% | 95.5% |
| 1000 | Mean-mean | 0.002 | -0.002 | 0.066 | 0.064 | 0.062 | 0.064 | 93.0% | 96.0% |

How to read it:

- Bias: the mean estimate minus the true value. The simulation error of a bias is the SD over the
  square root of the 300 samples: about 0.007 with 250 people, 0.005 with 500, 0.003 with 1000.
  Every bias is within 2.1 simulation errors. The bias of \(B\) is positive in all 8 rows with 250
  or 500 people (1.2 to 2.1 errors), so a small upward bias of \(B\) at these sizes is possible.
  It is at most 0.016, far below the SD of \(B\).
- SD: the standard deviation of the estimate over the samples. The mean standard error is within
  7% of it.
- Coverage: the share of the 95% intervals that hold the true value. Its simulation error is
  about 1.3 points (1.5 with 1000 people).
- Haebara has the smallest SD of \(A\) in every row. This is one set of items, not a proof.
- No sample was left out: no fit failed and no category was empty.

The bootstrap error on the first 100 samples with 250 people and the first 60 with 500 people,
300 draws each. Mean standard error of \(A\), delta method then bootstrap:

| People per form | Haebara | Stocking-Lord | Mean-sigma | Mean-mean |
|---|---|---|---|---|
| 250 | 0.115, 0.117 | 0.119, 0.123 | 0.133, 0.132 | 0.127, 0.130 |
| 500 | 0.081, 0.082 | 0.084, 0.085 | 0.091, 0.091 | 0.090, 0.091 |

The two errors agree within 4%, and the same for \(B\). The coverage of the two intervals differs
by at most 3 points, which is within the simulation error of 100 samples.

Anchor drift on the same samples (Haebara), where no anchor drifts: the root mean square of all
\(z\) is 0.97, 0.99 and 1.01 with 250, 500 and 1000 people. 1.7%, 2.7% and 7.5% of the samples
have an anchor flagged by chance. 20 values of \(z\) per sample give about 5%.

The functions are `recovery` and `recovery_samples` in `tests/test_linking.py`. The tests run
`recovery(400, n_samples=16)`.

Common people. 500 people with levels of mean 0.2 and standard deviation 0.9 on the base scale
answer a base form of 30 items and another form of 12 or 6 items, all with 5 categories and known
parameters. \(A = 0.8\) and \(B = 0.3\). Levels by maximum likelihood. 300 samples per row, seed
29, 400 resamples each.

| Items of the other form | Reliability of its levels | Bias of \(A\) | Bias of \(A\), no correction | Bias of \(B\) | Coverage, \(A\) | Coverage, \(B\) | People left out |
|---|---|---|---|---|---|---|---|
| 12 | 0.87 | -0.007 | -0.041 | 0.000 | 92.7% | 96.0% | 0.1% |
| 6 | 0.75 | -0.002 | -0.087 | 0.006 | 94.7% | 94.7% | 0.7% |

- Without the correction \(A\) is 5% to 11% too low here, because the other form is the less
  precise one.
- With the correction the bias of \(A\) is below 1%.
- The limit: in one trial run (1500 people, a form of 5 items with 4 categories, not in the
  tests) 6% of the people had no finite level, and the corrected \(A\) was 0.89 for a true 0.8.
  Look at `n_dropped`. With more than a few people left out the link is biased.

The function is `people_recovery` in `tests/test_linking.py`. The tests run
`people_recovery(300, n_samples=16)`.

## What it assumes

Both designs:

- Both forms measure one and the same trait. A link between forms that measure different things is
  a line with no meaning.
- The graded response model holds for both forms: one level per person, logistic curves, answers
  independent given the level.
- The relation between the two scales is a straight line.

Common items:

- Each anchor item has the same parameters in both groups, up to the line. An item that one group
  reads differently (translation, wording, order in the form) breaks this.
- The two forms were fitted on different people. For the same people the two fits are not
  independent and the error is wrong.
- Each fit used standard normal levels for its group. A group whose levels are far from normal has
  biased item parameters, and the link takes the bias.
- The covariance of each fit is right: many people, the model holds.
- The errors and intervals are first order (delta method) or assume normal item parameter
  estimates (bootstrap). They need many people.

Common people:

- Each person has the same true level on both forms. An effect of the order, of practice, of
  fatigue or of time between the forms breaks this.
- The item parameters of both forms are known. Their error is not in the error of the link.
- The levels are by maximum likelihood, unbiased, with error variance \(\mathrm{se}^2\). A short
  form breaks this.
- People with all answers at one end have no finite level and are left out. They are the highest
  and the lowest people, so the variance of the rest is too small.
- People are independent.

## What the library checks and does not check

Checked:

- At least 2 anchor items. Fewer than 5 give an `AnchorWarning`; 5 is a convention and not a proven
  limit.
- Each anchor pair has the same number of categories in both forms.
- Each anchor pair has discriminations of the same sign, so \(A\) is positive. `"mean-mean"` needs
  them positive.
- Each anchor parameter has a standard error. An anchor with a discrimination held at the bound of
  the fit is refused.
- `"mean-sigma"`: the thresholds are not all equal.
- The end of the search: a Newton step below \(10^{-10}\) and positive definite second
  derivatives. If not, `ScaleLinkError`.
- Anchor drift: a difference beyond 3 standard errors gives an `AnchorWarning`.
- Bootstrap: draws that are not a model are left out and counted. More than 5% left out, or an
  error whose ratio to the delta method is above 1.25 or below 0.8, gives a `ScaleLinkWarning`.
- Common people: the same number of people in both inputs, at least 3 with finite levels, a
  positive correlation, an error variance below the variance of the levels. Fewer than 100 people
  give a `ScaleLinkWarning`; 100 is a convention.

Not checked:

- That the two forms measure the same trait. For common people, look at
  `disattenuated_correlation`.
- That the two fits are on different people.
- That an anchor pair is the same item. The pairs are yours.
- That the answer values of an anchor mean the same in both forms. Only the number of categories
  is compared. A category that nobody chose in one sample is left out of that fit, and the pair is
  then refused for its number of categories.
- That the levels of each group are normal.
- That the minimum of \(Q\) is the lowest one. One start is used.
- That the intervals have their stated coverage for your data.
- That the same people are in the same order in the two `PersonLevels`.

## What is left out

- Linking more than two forms, chains of links and their error.
- Fitting both forms together with one group as the reference (concurrent calibration).
- The geometric mean of the discriminations in place of their mean.
- Removing drifting anchors by itself and linking again.
- Errors for the transformed item parameters.
- Equating of sum scores (true score and observed score equating).
- The correction for the error of levels that are not by maximum likelihood.
- A common-person link that is not a line.

## Checked in the tests

- Exact transforms: when the parameters of the other form are exact transforms of the base
  parameters, all four methods return \(A\) and \(B\) to \(10^{-12}\), with and without the
  second sum, with items of 2 to 5 categories, a reversed item and another order of the items.
- The moment methods of two yes/no items computed by hand, and the pooled thresholds against
  `numpy` on items with different numbers of categories.
- \(Q\) at the end equals a second computation with `GradedItems.category_probabilities` of the
  transformed items, and every nearby \((A, B)\) has a higher \(Q\).
- The minimum of the Haebara and of the Stocking-Lord criterion equals that of
  `scipy.optimize.minimize` on the second computation, to \(2 \times 10^{-6}\). scipy is not a
  dependency: the values are stored in the test.
- With both sums, the link of the other direction is the inverse. With one sum it is not.
- The delta-method covariance equals \(J \Sigma J^\top\) with \(J\) from linking again after
  moving each item parameter, for all four methods.
- The delta-method and the bootstrap errors agree within 6% when the covariance of the item
  parameters is 100 times smaller (1500 draws), and within 10% on fits of 500 people.
- A covariance 40 times larger gives the warning and discarded draws.
- Items and levels on the base scale: the answer probabilities are unchanged, and the three parts
  of the error of a level equal the formulas by hand.
- An anchor with thresholds moved by 0.8 is flagged, and the link without it is closer to the
  clean one.
- The common-person link of 4 people computed by hand, with and without the correction.
- The refusals and the warnings above.
- A smaller run of both simulations.

Not checked:

- No number of plink, equateIRT or another program was reproduced: R was not run. The formulas
  were compared with the plink source.
- Cohen and Kim (1998) and Kolen and Brennan (2014) were not read. The other papers of the
  methods were read in December 2026; the references say what each gave.
- The standard errors were not compared with the numbers of Ogasawara (2000, 2001). They are
  checked against differences and against the bootstrap.
- The correction of the common-person link was derived here. No source for it was checked.
- The coverage with anchors that drift, with levels that are not normal, with missing answers and
  with other numbers of items and categories.

## References

Read:

- Weeks, J. P. (2010). plink: an R package for linking mixed-format tests using IRT-based methods.
  *Journal of Statistical Software* 35(12). <https://doi.org/10.18637/jss.v035.i12>. The source
  (`plink.R`, `weight.R`) was read: the four methods for graded items, the pooled thresholds, the
  direction of the ratios, category probabilities in the Haebara criterion, scores
  \(0, \dots, K - 1\) in the Stocking-Lord criterion, `symmetric`, the default grid.
- Battauz, M. (2015). equateIRT: an R package for IRT test equating. *Journal of Statistical
  Software* 68(7). <https://doi.org/10.18637/jss.v068.i07>. The vignette was read: the same four
  methods, the delta method for the errors of \(A\) and \(B\), a block-diagonal covariance of
  the item parameters. The package covers yes/no items only, so it is no reference for graded
  items.

Read, and the record checked against the first page:

- Marco, G. L. (1977). Item characteristic curve solutions to three intractable testing problems.
  *Journal of Educational Measurement* 14(2):139-160.
  <https://doi.org/10.1111/j.1745-3984.1977.tb00033.x>. Mean-sigma, p. 141: the line, and A and B
  from the standard deviations and means. For common items the page gives it in words only.
- Loyd, B. H., & Hoover, H. D. (1980). Vertical equating using the Rasch model. *Journal of
  Educational Measurement* 17(3):179-193. <https://doi.org/10.1111/j.1745-3984.1980.tb00825.x>.
  Mean-mean, pp. 180-182: one discrimination per form.
- Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method.
  *Japanese Psychological Research* 22(3):144-149. <https://doi.org/10.4992/psycholres1954.22.144>.
  The two-direction criterion (eq. 8), the weights, the search from mean-sigma. Yes/no items.
- Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory.
  *Applied Psychological Measurement* 7(2):201-210. <https://doi.org/10.1177/014662168300700208>.
  The test characteristic curve criterion, one direction (eqs. 4-6). Yes/no items.
- Baker, F. B. (1992). Equating tests under the graded response model. *Applied Psychological
  Measurement* 16(1):87-96. <https://doi.org/10.1177/014662169201600111>. Stocking-Lord for
  graded items (eq. 7), one direction.
- Ogasawara, H. (2000). Asymptotic standard errors of IRT equating coefficients using moments.
  *Economic Review, Otaru University of Commerce* 51(1):1-23. Moment methods, 2PL, yes/no items.
- Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response
  function methods. *Applied Psychological Measurement* 25(1):53-67.
  <https://doi.org/10.1177/01466216010251004>. Delta method and implicit function step, yes/no
  items, one direction.
- Battauz, M. (2013). IRT test equating in complex linkage plans. *Psychometrika* 78(3):464-480.
  <https://doi.org/10.1007/s11336-012-9316-y>. Restates Ogasawara's delta formula (p. 466).

Not read:

- Cohen, A. S., & Kim, S.-H. (1998). An investigation of linking methods under the graded response
  model. *Applied Psychological Measurement* 22(2):116-130.
  <https://doi.org/10.1177/01466216980222002>. The file is a scan with no text layer.
- Kolen, M. J., & Brennan, R. L. (2014). *Test Equating, Scaling, and Linking* (3rd ed.). Springer.
  The chapter number of IRT scale linking is not confirmed for this edition.
