# Which method do I use?

Find your situation in the first column. The last column is the page to read.

Every method assumes something about your data that the library cannot check. Read the page before
you trust a number. Every result also has an `assumption` field and, for the main fits and tests, a
check. See [Every result shows its assumption](recipes/read-the-assumption.md).

## Forecast and explain a count series

| You have | You want | Use | Read |
|---|---|---|---|
| Monthly counts | Trend, season, forecast, anomalies | `statsx.trend` | [Trend, season and forecast](methods/trend.md) |
| Counts from a classifier or review step that misses events, and a date where its rate changed | The trend of the true count, with the share seen and how much of it the prior sets | `statsx.detection` | [Trend of the true count when records can be missed](methods/detection.md) |
| Counts for a treated series and control series | The effect of an intervention | `statsx.impact` | [Effect of an intervention](methods/impact.md) |
| A monthly count series | A rolling-origin test of its forecast: CRPS and interval coverage | `statsx.backtest` | [Backtest a count forecast](methods/backtest.md) |

## Compare two groups or two estimates

| You have | You want | Use | Read |
|---|---|---|---|
| A count of successes out of trials | An interval for the proportion | `statsx.proportion` | [Intervals for a proportion, an effect size and any statistic](methods/intervals.md) |
| Two groups of values | An effect size with an interval | `statsx.effect` | [Intervals for a proportion, an effect size and any statistic](methods/intervals.md) |
| Any statistic and a sample | A bootstrap interval, with a named resample unit | `statsx.bootstrap` | [Intervals for a proportion, an effect size and any statistic](methods/intervals.md) |
| Paired results (same items, two systems) | McNemar, sign, Wilcoxon, or a bootstrap difference | `statsx.paired` | [Tests for paired results, equivalence and many tests](methods/tests.md) |
| Many p-values | Holm, Benjamini-Hochberg, q-values | `statsx.multiple` | [Tests for paired results, equivalence and many tests](methods/tests.md) |
| Many candidates against one reference, on the same items | Intervals that hold together, adjusted p-values, and the side | `statsx.simultaneous` | [Intervals that hold together for many differences](methods/simultaneous.md) |
| A margin of practical equivalence | TOST or the ROPE probability | `statsx.equivalence` | [Tests for paired results, equivalence and many tests](methods/tests.md) |
| Two posteriors | P(A > B) and a summary of the difference | `statsx.posterior` | [Priors, conjugate updates and posterior summaries](methods/bayes.md) |

## Stop an experiment early, or choose between arms

| You have | You want | Use | Read |
|---|---|---|---|
| A stream of data you look at often | A confidence sequence or e-value that stays valid | `statsx.alwaysvalid` | [Always-valid inference](methods/always-valid.md) |
| A fixed number of planned looks | Stopping boundaries | `statsx.groupsequential` | [Group sequential bounds](methods/group-sequential.md) |
| A budget and several arms | Thompson sampling, Bayes-UCB, successive halving | `statsx.bandit` | [Spending a budget over arms](methods/arms.md) |
| Several arms and a target error | The best arm, with a stop rule | `statsx.identify` | [Spending a budget over arms](methods/arms.md) |

## Read an experiment

| You have | You want | Use | Read |
|---|---|---|---|
| Units in two or more arms | To know whether the split matches the shares you set, also while it runs | `statsx.experiment` | [Read an experiment](methods/experiment.md) |
| An outcome and a measure of each unit from before the experiment | A tighter effect, and how much variance it removed | `statsx.experiment` | [Read an experiment](methods/experiment.md) |
| A ratio metric, or many rows per unit | An effect with an interval that counts the unit | `statsx.experiment` | [Read an experiment](methods/experiment.md) |
| An effect from data that were not randomised, and its interval | How strong a hidden confounder must be to remove it | `statsx.causal` | [Hidden confounders and the effect on compliers](methods/causal.md) |
| A random assignment that not every unit followed | The effect on the units that complied, with a set of effects that holds its level | `statsx.causal` | [Hidden confounders and the effect on compliers](methods/causal.md) |

## Plan a run

| You have | You want | Use | Read |
|---|---|---|---|
| An expected effect and a variance | Power, sample size, minimum detectable effect | `statsx.design` | [Plan a run](methods/design.md) |
| An evaluation set with strata | How many items per stratum | `statsx.allocation` | [Plan a run](methods/design.md) |

## Group points with no labels

| You have | You want | Use | Read |
|---|---|---|---|
| Points in a feature space, no labels | k-means clusters, a check of them, and how many there are (gap statistic or elbow) | `statsx.clustering` | [Cluster points](methods/clustering.md) |
| Points whose groups are stretched or overlap | A Gaussian mixture, a probability per point, and the number of components by BIC | `statsx.clustering` | [Cluster points](methods/clustering.md) |
| Many measurements per point, and you want a map to look at | A 2 or 3 dimensional map that keeps each point's neighbours, and a check of how many it kept | `statsx.embedding` | [Map points](methods/embedding.md) |
| Many columns per point, such as embeddings, before clustering or mapping | The directions of largest variance, and the points on them | `statsx.embedding` | [Reduce many columns](methods/pca.md) |

## Compare models and systems

| You have | You want | Use | Read |
|---|---|---|---|
| Results of several models on shared tasks | One scale for the models, with costs | `statsx.evals` | [Compare models on one scale](methods/model-comparison.md) |
| Pairwise judgements (A beats B), possibly with judges | One strength per system, with intervals | `statsx.pairwise` | [Rank systems from pairwise results](methods/pairwise.md) |
| A stream of match results | Online Elo or Glicko-2 ratings | `statsx.rating` | [Update ratings from a stream](methods/rating.md) |
| Ratings from several raters | Cohen's kappa, Fleiss' kappa, Krippendorff's alpha | `statsx.agreement` | [Agreement between raters](methods/agreement.md) |

## Check a classifier, a distribution or a drift

| You have | You want | Use | Read |
|---|---|---|---|
| Predicted probabilities and outcomes | Calibration, Brier decomposition, Platt, isotonic | `statsx.calibration` | [Calibration of predicted probabilities](methods/calibration.md) |
| Sufficient statistics of a sample | A fitted normal, lognormal or shifted exponential | `statsx.distributions` | [Distributions and goodness of fit](methods/distributions.md) |
| A fitted distribution and a sample | Goodness of fit at an effective sample size | `statsx.goodness` | [Distributions and goodness of fit](methods/distributions.md) |
| A series of values, one at a time | How surprising each new value is, flagged at a stated false-alarm rate | `statsx.filtering` | [Flag an unusual observation](methods/filtering.md) |
| A series that is the noisy reading of a state that moves | The state after each observation, the state at each past date from all the data, a forecast several steps ahead, and whether a surprise was one bad value or a lasting shift | `statsx.statespace` | [Filter, smooth and forecast](methods/statespace.md) |

| An array of values or probabilities | The cdf, survival function or quantile of a beta, t or chi-square | `statsx.special` | [Beta, t and chi-square functions](methods/special.md) |
| Two samples | Whether they drifted: KS, MMD, classifier test, PSI | `statsx.drift` | [Drift between two samples](methods/drift.md) |
| The 2x2 counts of a yes/no test against a reference | Sensitivity, specificity, likelihood ratios, odds ratio and predictive values, with intervals | `statsx.accuracy` | [Accuracy of a yes/no test against a reference](methods/accuracy.md) |
| A likelihood ratio and a range of pre-test probabilities | The post-test probability for each, with a band | `statsx.accuracy` | [Accuracy of a yes/no test against a reference](methods/accuracy.md) |
| The counts of a score in bands, with and without the condition | A likelihood ratio per band with an interval, and ratios kept monotone in the score | `statsx.scorebands` | [Accuracy of a score against a reference](methods/score-accuracy.md) |
| One score per person and who has the condition | ROC points, the area under the curve with an interval, and a test of two areas on the same people | `statsx.roc` | [Accuracy of a score against a reference](methods/score-accuracy.md) |
| The answers of each person to each item of a questionnaire | The reliability of the sum score: Cronbach's alpha and McDonald's omega, with intervals | `statsx.reliability` | [Reliability of a sum score](methods/reliability.md) |
| Two real-valued measures of the same items | Pearson or Spearman correlation with an interval, the share of items with the same sign, or a least squares line | `statsx.correlation` | [Pearson and Spearman correlation, sign agreement and a line](methods/correlation.md) |
| The answers of each person to ordinal items (1 to 5, yes/no), or a table of two items | The polychoric correlation of two items, or the matrix for many, with intervals | `statsx.correlation` | [Polychoric correlation of ordinal items](methods/polychoric.md) |
| The positives of a test with known sensitivity and specificity, and no reference | The prevalence corrected for the error of the test, with an interval | `statsx.prevalence` | [Prevalence and accuracy without a perfect reference](methods/prevalence.md) |
| The counts of two yes/no tests on the same people in two populations, and no reference | The sensitivity and specificity of both tests and both prevalences, with intervals | `statsx.prevalence` | [Prevalence and accuracy without a perfect reference](methods/prevalence.md) |
| The 2x2 tables of several studies of one yes/no test | The pooled sensitivity and specificity with intervals, the between-study variances and correlation, and two regions | `statsx.meta` | [Pooled sensitivity and specificity of several studies](methods/meta-accuracy.md) |
| The answers of each person to items with ordered categories (0 to 3, 1 to 5, yes/no) | The discrimination and thresholds of each item and the level of each person on one scale, with errors | `statsx.irt` | [Graded response model for ordered answers](methods/graded-response.md) |
| Item parameters of a graded response model and the answers of each person | Which people gave answers that the model finds unlikely (random, copied, reversed), with a p-value per person | `statsx.personfit` | [Person fit: answers that do not follow the model](methods/person-fit.md) |
| Two questionnaires that measure the same trait, with items in common or people who answered both | The line that puts the levels of one on the scale of the other, with its error, and the anchor items that differ | `statsx.linking` | [Scale linking: two questionnaires on one scale](methods/scale-linking.md) |

## Bayes and decisions

| You have | You want | Use | Read |
|---|---|---|---|
| Counts and a conjugate model | The closed-form posterior | `statsx.conjugate` | [Priors, conjugate updates and posterior summaries](methods/bayes.md) |
| An expert's calibrated interval | A lognormal prior | `statsx.prior` | [Priors, conjugate updates and posterior summaries](methods/bayes.md) |
| Draws from an MCMC run | Convergence checks and Monte Carlo error | `statsx.diagnostics` | [Check MCMC draws](methods/convergence.md) |
| A posterior method | A test that it is correct | `statsx.sbc` | [Check a posterior method](methods/sbc.md) |
| Uncertain costs and benefits | A cost distribution, break-even, value of information | `statsx.decision` | [Decisions under uncertainty](methods/decisions.md) |

## Time to finish a task

| You have | You want | Use | Read |
|---|---|---|---|
| Past tasks, with their input parameters and durations | The duration of a new task, with a credible interval | `statsx.eta` | [Time to finish a task](methods/duration.md) |
| A running task with its progress | An updated ETA | `statsx.progress` | [Time to finish a task](methods/duration.md) |
