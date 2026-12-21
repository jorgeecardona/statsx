# Problems statsx helps its users solve

This page lists the problems a caller brings to statsx, by area. Use it to choose the next release.
Each row says which needs serve the problem and what is missing.

Status words:

- **served**: needs are delivered and proven.
- **partly**: some needs are delivered, a part is filed and not built.
- **filed**: needs exist, nothing is built.
- **idea**: no need exists. It is a guess by the product role, with no evidence yet.

The scope is fast computation (NumPy only, Rust inside), statistics, causal analysis, Bayesian
analysis, forecasting, and filtering. A problem outside that scope is not listed.

## Prototypical problems

A prototypical problem is one question that many callers ask, in their words, with the data they
have and the answer they act on. Each one should have a recipe in `docs/recipes/` that runs as
written, and a test that runs the same steps. "Recipe" says whether it exists today.

| # | The question | The data | The answer they act on | Status | Recipe |
|---|---|---|---|---|---|
| 1 | Did version B win the experiment? | successes and trials per arm | effect with interval, P(B > A), stop or go on | served | no |
| 2 | Can I stop the test early? | a stream of results | always-valid interval or boundary | served | no |
| 3 | How many samples do I need? | a guess of the effect | sample size and power | served | no |
| 4 | Is model A better than model B on the same tasks? | paired results | paired test, equivalence, rank | served | partly |
| 5 | Is this week's count unusual? | a count series | trend, band, anomaly flag at a stated rate | served | no |
| 6 | What will the count be next quarter? | a monthly count series | forecast with 50/80/95% bands | served | partly |
| 7 | Did my intervention change the series? | treated and control series, a date | effect size with interval | served | no |
| 8 | My reports miss events. What is the true count? | counts, a date the rate changed, a prior | true trend, data and prior share | served | no |
| 9 | How long will this job take? | past runs and their inputs | predicted duration with interval | served | no |
| 10 | Are these model scores calibrated? | probabilities and outcomes | reliability, recalibrated scores | served | no |
| 11 | What groups are in my embeddings? | rows of embeddings | clusters, k, a 2D map | served | no |
| 12 | Do the sampler's draws deserve trust? | MCMC draws | R-hat, ESS, MCSE | served | no |
| 13 | Did a metric drift between two periods? | two samples | drift test, effect size | partly | no |
| 14 | Do I act: cost against value of a decision | a cost model with uncertain inputs | expected value, break-even | served | no |
| 15 | Which date did the change happen? | a count series with a jump | posterior of the date | filed | no |
| 16 | How many events did both of my lists miss? | two lists with matches | missed count, detection rate | filed | no |
| 17 | What do the last weeks look like once late reports arrive? | counts by event and report date | completed estimate | filed | no |
| 18 | Track a signal as it arrives and flag a break | a stream of values, noise levels | filtered state, forecast, alarm | partly | no |
| 19 | Did B win, using what I knew before the test? | a measure per unit before the test | tighter effect interval | filed (EX-1) | no |
| 20 | Did B win when my metric is a ratio or rows repeat per user? | rows with a unit id | interval that counts units | partly (EX-2) | no |
| 21 | Is my traffic split broken? | units per arm, the planned split | stop or trust the test | filed (EX-3) | no |
| 22 | Ship or not, with guardrail metrics? | one success metric, several guardrails | one decision with its error rate | idea | no |
| 23 | What is the true accuracy from few human and many judge labels? | paired labels and judge labels | accuracy with interval | idea | no |
| 24 | Did a percentile such as p95 change? | values per unit | quantile effect with interval | idea | no |
| 25 | What was the effect when I randomised regions or time windows? | region and window outcomes | effect with clustered interval | idea | no |
| 26 | What did a campaign in some regions do? | treated and other regions over time | effect with interval | partly | no |
| 27 | What is the long-term effect of a short test? | past experiments with both horizons | surrogate estimate | idea | no |
| 28 | Can I read the test while outcomes still arrive? | assignment and event times | interval valid at any time | idea | no |

Rows 19 to 28 come from company blogs and papers read on 2026-12-21 (public, mostly about
experiments). No statsx user asked for them.

The recipe column is the next piece of work for rows 1 to 14: one page each, with a test of the
same steps. Rows 15 to 18 wait for their needs.

## Fast computation

| Problem | Status | Needs |
|---|---|---|
| I need results fast on large data, with one dependency | partly | PK-1, PK-2, TS-21, MG-5, MG-6 |
| I need the same bytes on any machine and thread count | partly | MG-6, MG-22 (filed) |
| I need to know the time and memory of a call before I run it | filed | MG-24, MG-27 |
| I need a fast import and a small install | partly | PK-1, PK-2, MG-20 (filed) |

## Estimating a quantity with its uncertainty

| Problem | Status | Needs |
|---|---|---|
| I need an interval for a proportion, an effect size, or any statistic | served | ES-1 to ES-5 |
| I need every result to show what it assumes | served | ES-6, AS-1 |
| I need to know when the data contradict the assumption | partly | AS-1, TS-4, TS-5 |
| I have only summary numbers, not rows | served | DI-1, DI-2 |

## Comparing and testing

| Problem | Status | Needs |
|---|---|---|
| Are two systems different, or practically the same | served | CO-1, CO-4, CO-14, CO-16 |
| I ran many tests and need honest p-values | served | CO-3 |
| I want to rank systems from pairwise results | served | CO-2, CO-5 to CO-10 |
| Do two samples come from the same distribution (drift) | partly | DI-3, ED-1 (filed) |
| How much agreement is there between raters | served | CA-3, CO-15 |

## Experiments: planning and stopping

| Problem | Status | Needs |
|---|---|---|
| How many samples do I need, and what effect can I detect | served | DE-1 to DE-4 |
| Can I look at my experiment every day without cheating | served | SQ-1, SQ-2 |
| How do I spend a budget over arms | served | SQ-3, SQ-4 |
| Is it worth acting: expected cost and value of a decision | served | DC-1, DC-2, CO-11 to CO-13 |

## Bayesian analysis

| Problem | Status | Needs |
|---|---|---|
| I need to update a conjugate model and compare posteriors | served | BA-1, BA-2, BA-3, BA-7 |
| I need to check that MCMC draws can be trusted | served | BA-5, BA-8, BA-9 |
| I need MCMC for a model with no conjugate form | filed | BA-4 |
| I need to install the MCMC part without JAX or a C compiler | filed | BA-6 |
| I need a posterior predictive check for any fit | idea | none (TrendFit has one, AS-1) |
| I need a hierarchical model with partial pooling | idea | none (part of BA-4) |

## Causal analysis

| Problem | Status | Needs |
|---|---|---|
| What was the effect of an intervention on a series, with control series | served | TS-7 |
| I know the date a change happened and want its size | served | TS-22 |
| I do not know the date of the change | filed | TS-23 |
| Difference in differences with several units and dates | idea | none |
| Synthetic control | idea | none |
| Adjust for confounders: propensity scores, inverse weighting, doubly robust | idea | none |
| Regression discontinuity | idea | none |
| Instrumental variables | idea | none |
| Which users respond to a treatment (uplift) | idea | none |
| A sensitivity analysis: how strong must a hidden confounder be | idea | none |

## Time series and forecasting

| Problem | Status | Needs |
|---|---|---|
| Trend, season and forecast of a count series, with a check | served | TS-1 to TS-19 |
| Backtest a forecast | served | TS-8 |
| I want an estimate of how long a task will take | served | ET-1 to ET-5 |
| My counts miss events, and I know the date the rate changed | served | TS-20 |
| My counts also gain events that are not real | filed | TS-26 |
| The last periods are incomplete because reports arrive late | filed | TS-25 |
| I have two lists of the same events and want the missed count | filed | TS-24 |

## Filtering and state-space models

| Problem | Status | Needs |
|---|---|---|
| Is the newest value surprising, at a stated false-alarm rate | served | FL-2, FL-7 |
| Update my estimate one observation at a time | filed | FL-1 |
| Estimate the noise levels I do not know | filed | FL-3 |
| Filter counts (Poisson or negative binomial observations) | filed | FL-4 |
| Filter a nonlinear or non-Gaussian model (particle filter) | filed | FL-5 |
| Save a filter and update it later in another process | filed | FL-6 |
| Smooth the past once all data are in (fixed-interval smoother) | idea | none |
| Forecast several steps ahead from a filter, with intervals | idea | none |
| Track several related series at once (multivariate filter) | idea | none |
| Extended or unscented Kalman filter for a nonlinear model | idea | none |
| Time-varying regression coefficients | idea | none |

## Clustering and embeddings

| Problem | Status | Needs |
|---|---|---|
| Cluster points, choose k, see the size and spread of each cluster | served | CL-1 to CL-8, MG-1 to MG-4 |
| Map embeddings to 2 or 3 dimensions and judge the map | partly | CL-4 to CL-7, MG-7 to MG-10, MG-11 to MG-16 (filed) |
| Do it on very large data | partly | MG-9, MG-17 (filed) |

## Measurement and scales

| Problem | Status | Needs |
|---|---|---|
| Are my probabilities calibrated, and how do I fix them | served | CA-1, CA-2 |
| Is a questionnaire reliable | idea | none filed in product/needs (methods pages exist) |

## How to use this page

1. Pick the area with the most "idea" and "filed" rows that match what users ask for.
2. For an "idea" row, research first: who asks for it, which library already does it, and what
   the data can identify. File it as an assumption need only after that.
3. Put the needs of the chosen rows in the next release in `product/needs/releases.yaml`.
