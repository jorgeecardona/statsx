# Rank systems from pairwise results

Use this when a judge (a person, or a model) compares two systems on the same item and says which is
better, or that they tie, and you want one strength per system with intervals. The module is
`statsx.pairwise`.

## The data

One row per comparison: the two systems, the outcome (the first wins, the second wins, or a tie),
and the item (the prompt, the task, the match). Rows of the same item are resampled together, as
explained below. This is the `Comparisons` table.

## Bradley-Terry

Give system \(i\) a strength \(\theta_i\). With \(d = \theta_a - \theta_b\), the chance that \(a\) beats
\(b\) is

\[
\mathbb{P}(a \succ b) = \frac{e^{\theta_a}}{e^{\theta_a} + e^{\theta_b}} = \sigma(d) .
\]

With `ties="half"`, a tie counts as half a win and half a loss: a row with outcome \(y \in \{1, \tfrac12, 0\}\)
adds \(y \log\sigma(d) + (1 - y)\log\sigma(-d)\) to the log likelihood.

## Davidson: ties as an outcome

Davidson (1970) gives a tie its own probability. With \(Z = e^{d/2} + e^{-d/2} + \nu\) and a tie
parameter \(\nu \ge 0\),

\[
\mathbb{P}(a \succ b) = \frac{e^{d/2}}{Z}, \qquad
\mathbb{P}(b \succ a) = \frac{e^{-d/2}}{Z}, \qquad
\mathbb{P}(\text{tie}) = \frac{\nu}{Z} .
\]

With \(\nu = 0\) this is the Bradley-Terry model. The tie probability is largest for equal systems
(\(\nu / (2 + \nu)\) at \(d = 0\)) and falls as the systems move apart. With \(\tau = \log\nu\), a row adds
\(\tfrac{d}{2} - \log Z\) (first wins), \(-\tfrac{d}{2} - \log Z\) (second wins) or \(\tau - \log Z\) (tie).

## The fit

The strengths have a Gaussian prior \(\theta_i \sim \mathcal{N}(0, s^2)\) (`prior_sd`, default 3), and
\(\tau \sim \mathcal{N}(0, 3^2)\). The prior keeps a strength finite for a system that never loses, and
fixes the mean of the strengths at 0. Newton's method maximizes the log posterior, with the exact
gradient and Hessian. With \(g_r = \partial \ell_r / \partial d\), the gradient of strength \(i\) is
\(\sum_{r: a_r = i} g_r - \sum_{r: b_r = i} g_r - \theta_i/s^2\), and the second derivatives of a row
enter the Hessian in the same pattern, with \(\partial^2 \ell / \partial d^2 = -\big(\tfrac{\cosh(d/2)}{2Z}
- \tfrac{\sinh^2(d/2)}{Z^2}\big)\) for Davidson's model.

For two systems the fit has a closed form. With shares \(f_w, f_l, f_t\) of wins, losses and ties and a flat prior,

\[
\hat d = \log\frac{f_w}{f_l}, \qquad
\hat\nu = \frac{f_t\,(e^{\hat d/2} + e^{-\hat d/2})}{1 - f_t} .
\]

## Intervals: resample the items

Rows of one item are not independent: the same prompt judged for several pairs, or by one judge in
one session. Treating the rows as independent gives intervals that are too narrow. The package resamples
the items with replacement, and refits each time (as a weight per row, the number of times its
item was drawn). The percentile interval of the resampled strengths is the interval
(Efron 1979; for whole clusters, Field and Welsh 2007).

`p_better(a, b)` is the share of resamples in which \(\theta_a > \theta_b\). It is a bootstrap frequency,
not a posterior probability.

Defaults of `fit_bradley_terry`: `ties="davidson"`, `prior_sd=3`, `bias_sd=1`, `n_bootstrap=1000`,
`seed=0`. Defaults of `fit_by_judge`: the same, with `n_bootstrap=500`. Every interval method takes
`level=0.95`.

### How few items

n items have only \(\binom{2n-1}{n}\) distinct resamples: 1 for one item, 3 for two, 126 for five. One
item gives an interval of width 0, because every resample is the same. In 40 simulated studies per
size (three systems, true difference of 1.0 between the best and the worst, 90% interval of that
difference), the interval held the true difference in 0.40 of the studies with 2 items, 0.88 with 5,
0.85 with 10, 0.93 with 20 and 0.85 with 40. The standard error of each share is about 0.06. Below 5
items, do not read the intervals.

## Judges: remove the position bias

A judge, a person or a model, often prefers the answer shown first. Give each judge \(j\) a position
bias \(\gamma_j\) and add it to the difference (Davidson and Beaver 1977):

\[
d = \theta_a - \theta_b + \gamma_{j}, \qquad \mathbb{P}(a \succ b) = \sigma(d) ,
\]

where \(a\) is the system shown first. A judge with \(\gamma_j > 0\) favours the first answer, and
\(\sigma(\gamma_j)\) is the chance that the first answer wins when the two systems are equal. Pass the
judge of each row to `Comparisons.from_long(..., judge=...)`. The first column must be the system shown
first. Each \(\gamma_j\) has a Normal(0, `bias_sd`\(^2\)) prior, with `bias_sd = 1` by default.

The bias is separate from the strengths only when the same pairs are shown in both orders. If a judge
always sees system A first, then "A is strong" and "this judge favours the first answer" fit the data
equally well. `fit_bradley_terry` refuses such data with a `ValueError` that names the judges. Randomize
the order of each pair.

`fit.position_bias` holds one value per judge, `fit.position_bias_interval(judge)` its bootstrap
interval, and `fit.p_first_wins(judge)` the chance that the first answer wins between equal systems (with Davidson
ties, a tie is not a win, so it is below \(\sigma(\gamma_j)\)).
The strengths are then read as if every judge had no position bias.

## Example

The data are simulated: four systems with true strengths 0.9, 0.3, -0.3 and -0.9, a tie parameter
\(\nu = 0.5\), every pair judged on each of 40 prompts.

```python
import math
import numpy as np
from statsx.pairwise import Comparisons, fit_bradley_terry

theta = np.array([0.9, 0.3, -0.3, -0.9])
names = ["frontier", "large", "medium", "small"]
nu = 0.5
rng = np.random.default_rng(0)
first, second, outcome, prompt = [], [], [], []
for p in range(40):
    for i in range(4):
        for j in range(i + 1, 4):
            d = theta[i] - theta[j]
            u = rng.random() * (2 * math.cosh(d / 2) + nu)
            win, loss = math.exp(d / 2), math.exp(-d / 2)
            first.append(names[i])
            second.append(names[j])
            outcome.append(1.0 if u < win else 0.0 if u < win + loss else 0.5)
            prompt.append(p)

fit = fit_bradley_terry(Comparisons.from_long(first, second, outcome, item=prompt), seed=1)
for name, value, truth in zip(fit.systems, fit.strength, theta, strict=True):
    held = fit.strength_interval(name, 0.9).contains(float(truth))
    print(f"{name:9s} strength {value:4.1f}   true {truth:4.1f}   interval holds it: {held}")
print("tie parameter", round(fit.tie_parameter, 1))
print("P(large above medium) above 0.95:", fit.p_better("large", "medium") > 0.95)
print("frontier vs small (win, loss, tie):", [round(p, 1) for p in fit.probabilities("frontier", "small")])
```

```text
frontier  strength  1.0   true  0.9   interval holds it: True
large     strength  0.2   true  0.3   interval holds it: True
medium    strength -0.4   true -0.3   interval holds it: True
small     strength -0.8   true -0.9   interval holds it: True
tie parameter 0.7
P(large above medium) above 0.95: True
frontier vs small (win, loss, tie): [0.7, 0.1, 0.2]
```

A second example, with two judges. The judge `strict` favours the first answer; the judge `fair`
does not. The stronger systems were shown first 90% of the time, which inflates their strength when
the bias is ignored.

```python
import numpy as np
from statsx.pairwise import Comparisons, fit_bradley_terry

rng = np.random.default_rng(0)
theta = {"s0": 0.8, "s1": 0.0, "s2": -0.8}
bias = {"strict": 0.8, "fair": 0.0}
first, second, outcome, judge, item = [], [], [], [], []
for i in range(1500):
    a, b = rng.choice(list(theta), size=2, replace=False)
    if theta[a] < theta[b] and rng.random() < 0.8:  # the stronger one is shown first 90% of the time
        a, b = b, a
    j = str(rng.choice(list(bias)))
    p = 1 / (1 + np.exp(-(theta[a] - theta[b] + bias[j])))
    first.append(str(a)); second.append(str(b)); judge.append(j); item.append(i)
    outcome.append(float(rng.random() < p))

def gap(fit):
    return fit.strength[fit.systems.index("s0")] - fit.strength[fit.systems.index("s2")]

plain = fit_bradley_terry(Comparisons.from_long(first, second, outcome, item=item), ties="half", seed=1)
judged = fit_bradley_terry(
    Comparisons.from_long(first, second, outcome, item=item, judge=judge), ties="half", seed=1
)
print("true strength gap s0 - s2: 1.6")
print("without judges:", round(float(gap(plain)), 1))
print("with judges:   ", round(float(gap(judged)), 1))
for name in judged.judges:
    print(name, "favours the first answer:", judged.position_bias_interval(name).lower > 0)
```

```text
true strength gap s0 - s2: 1.6
without judges: 1.9
with judges:    1.6
strict favours the first answer: True
fair favours the first answer: False
```

## Do the judges rank the systems differently?

One strength per system assumes the judges agree on the ranking. A judge may favour the first answer
(a position bias, handled above) and still rank the systems like the others. A judge may also have
other criteria and rank them differently. `fit_by_judge(data)` fits a set of strengths for each judge
and tests the first assumption.

```python
from statsx.pairwise import fit_by_judge

data = Comparisons.from_long(first, second, outcome, item=item, judge=judge)
agree = fit_by_judge(data, ties="half", seed=1)
print("judges differ in position bias only: p =", round(agree.p_value, 2), "df", agree.df)
print("strict ranks:", agree.ranking("strict"))
```

```text
judges differ in position bias only: p = 0.32 df 2
strict ranks: ('s0', 's1', 's2')
```

The test is a Wald test of "every judge has the same strengths". The differences between the judges
have a covariance matrix that comes from resampling the items once for all judges, so rows of one item
that depend on each other do not make the p-value too small.

The statistic is \(W = \delta^\top V^{+} \delta\). Here \(\delta\) stacks the strengths of each judge
minus those of the last judge, each centred within the judge, and \(V\) is the covariance of the same
differences over the `n_bootstrap` resamples. \(V^{+}\) inverts \(V\) on the eigenvalues above
\(10^{-9}\) of the largest; the function raises an error if fewer than \((J - 1)(k - 1)\) remain.
\(W\) is compared with a chi-square distribution with \((J - 1)(k - 1)\) degrees of freedom for \(J\)
judges and \(k\) systems. This reference is approximate: the strengths are penalised by a prior, and
\(V\) is estimated from a finite number of resamples. Wald (1943) does not cover a bootstrap covariance. The result has
the strengths of each judge, the ranking of each judge, and
`difference_interval(judge_a, judge_b, system)`, the interval of the difference of the strengths of one
system between two judges (strengths are centred within each judge).

A second example, where the judge `fair` ranks the systems in the opposite order of the judge `strict`:

```python
rng = np.random.default_rng(3)
truth = {"strict": {"s0": 0.8, "s1": 0.0, "s2": -0.8}, "fair": {"s0": -0.8, "s1": 0.0, "s2": 0.8}}
first, second, outcome, judge, item = [], [], [], [], []
for i in range(120):
    for name, strengths in truth.items():
        for a, b in (("s0", "s1"), ("s0", "s2"), ("s1", "s2")):
            if rng.random() < 0.5:
                a, b = b, a
            p = 1 / (1 + np.exp(-(strengths[a] - strengths[b])))
            first.append(a); second.append(b); judge.append(name); item.append(i)
            outcome.append(float(rng.random() < p))
data = Comparisons.from_long(first, second, outcome, item=item, judge=judge)
split = fit_by_judge(data, ties="half", seed=1)
print("p below 0.001:", split.p_value < 0.001)
print("strict ranks:", split.ranking("strict"), "fair ranks:", split.ranking("fair"))
box = split.difference_interval("strict", "fair", "s0")
print("s0 strength, strict minus fair: interval above 0:", box.lower > 0)
```

```text
p below 0.001: True
strict ranks: ('s0', 's1', 's2') fair ranks: ('s2', 's1', 's0')
s0 strength, strict minus fair: interval above 0: True
```

## The Elo scale

Chess ratings use Elo's scale: 400 points are a factor of 10 in the odds that one side wins
(Elo 1978). One log-odds unit of strength is 400 / ln 10, about 173.7 points. `fit.elo(system)` is
`1500 + 173.7 * strength`, so the ratings average 1500; `base=` sets another zero point. The interval
comes from the item resamples above, not from a game-by-game Elo update.

`elo_interval` is marginal: it is the interval of one system. The resamples that move one system also
move the others, so two systems whose intervals overlap can still differ clearly. Read a pair with
`difference_interval(a, b)`, which resamples the difference itself.

The fit of the second example, on the Elo scale:

```python
for name in judged.systems:
    box = judged.elo_interval(name, 0.9)
    print(name, round(judged.elo(name)), (round(box.lower), round(box.upper)))
```

```text
s1 1499 (1485, 1513)
s2 1363 (1342, 1381)
s0 1638 (1619, 1660)
```

Only the zero point is a choice. The scale is fixed, so the numbers match what a reader of chess
or arena tables expects.

## Ranks and the first place

`rank_interval(system, level)` gives the interval of the rank of one system over the item resamples,
1 being the strongest. The rank in a resample is 1 plus the number of systems with a higher strength
in that resample, and the ends are whole ranks. `p_first(system)` is the share of resamples in which
the system is the strongest. When several systems tie for the top in a resample, each gets an equal
share, so the values of all systems add to 1.

```python
for name in judged.systems:
    box = judged.rank_interval(name, 0.9)
    print(name, (int(box.lower), int(box.upper)), round(judged.p_first(name), 3))
```

```text
s1 (2, 2) 0.0
s2 (3, 3) 0.0
s0 (1, 1) 1.0
```

These are marginal summaries, one system at a time. The ranks of two close systems swap between
resamples, so a rank interval can be narrow for a system whose place is not settled by the data, and
two rank intervals that overlap say nothing about the order of the pair. For a pair use
`difference_interval(a, b)` or `p_better(a, b)`. `p_first` is a bootstrap frequency, not a posterior
probability.

## Checked in the tests

- The fitted point is the maximum of the penalized log likelihood: the gradient is 0, and any move
  that keeps the mean at 0 lowers the objective, for both models.
- Two systems give the closed-form fit above (65/100 wins with ties as half a win; for Davidson the
  win and tie probabilities 0.6, 0.3 and 0.1 are recovered).
- With 800 items, the strengths are within 0.08 of the truth and the tie parameter within 0.1.
- A system that always wins gets a finite strength.
- When rows of an item depend on each other, the item-level interval is on average wider than the
  row-level one (1.12 times in the test); with one row per item they are identical.
- The item-level 90% interval held the population value in about 82% of 80 runs with 20 items. The
  percentile bootstrap is a little narrow for few items: use more items before you decide between two close systems.

- With two judges (one with bias 0.8, one with 0) and 1500 items, the fitted biases were 0.74 and 0.01,
  with 95% intervals (0.62, 0.93) and (-0.16, 0.17).
- The 90% interval of the bias held the truth in 56 of 60 runs (300 items each).
- When the stronger system is shown first 90% of the time and one judge favours the first answer, the
  error of the strength gap was 0.11 with the judge term and 0.30 without it (mean of 6 runs).
- A judge that always sees the same system first is refused, and the message names the judge.
- `fit_by_judge`: judges that agree are rarely called different (at most 8 rejections of the 5% test in 40 runs),
  judges that rank the systems in opposite orders are found, the strengths of each judge are recovered, and
  the difference interval holds the true difference. Over 150 runs at 25 and at 60 items the rejection rate
  was 0.053 and 0.047 (a check run once, not a test).

## What it assumes

- Each system has one strength, and \(\mathbb{P}(a \succ b)\) depends only on the difference.
  Preferences are transitive.
- All judges share one preference scale. Only the position bias of each judge is modelled. `fit_by_judge`
  tests this assumption. It does not repair a failed test.
- Items are independent of each other. Rows of one item are resampled together.
- Ties follow the model you choose: half a win each, or Davidson's tie parameter.

## What the library checks and does not check

Checked: the columns are non-empty and of one length, an outcome is a, b, tie, win, loss, 1, 0 or 0.5,
a system is not compared with itself, `ties` is `davidson` or `half`, the sds are positive, Newton's
method converged, and judges whose position bias cannot be told from the strengths are refused and
named.

Not checked:

- A comparison graph that is not connected. Systems in different groups are not on one scale. The
  prior sets each group to mean 0, so the fit runs. `statsx.evals` refuses the same condition.
- Whether the judges rank the systems alike. `fit_bradley_terry` assumes it. `fit_by_judge`
  tests it, and refuses a judge that does not link all the systems.
- Judges with other biases (length, style).
- Intransitive preferences (A beats B, B beats C, C beats A).

## References

- Bradley, R. A., and Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of
  paired comparisons. *Biometrika* 39(3/4):324-345. <https://doi.org/10.2307/2334029>
- Davidson, R. R. (1970). On extending the Bradley-Terry model to accommodate ties in paired comparison
  experiments. *Journal of the American Statistical Association* 65(329):317-328.
  <https://doi.org/10.1080/01621459.1970.10481082>
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7(1):1-26.
  <https://doi.org/10.1214/aos/1176344552>
- Field, C. A., and Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical
  Society B* 69(3):369-390. <https://doi.org/10.1111/j.1467-9868.2007.00593.x>
- Elo, A. E. (1978). *The Rating of Chessplayers, Past and Present*. Arco, New York.
- Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of
  observations is large. *Transactions of the American Mathematical Society* 54(3):426-482.
  <https://doi.org/10.1090/S0002-9947-1943-0012401-3>
- Chiang, W.-L., et al. (2024). Chatbot Arena: an open platform for evaluating LLMs by human preference.
  *ICML*, PMLR 235. <https://proceedings.mlr.press/v235/chiang24b.html>
- Davidson, R. R., and Beaver, R. J. (1977). On extending the Bradley-Terry model to incorporate
  within-pair order effects. *Biometrics* 33(4). <https://doi.org/10.2307/2529467>
