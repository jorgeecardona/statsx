---
title: Trend of the true count when the detection rate changes at given dates
status: open
area: core
owner: null
filed: 20-12-2026
fixed_in: null
priority: high
scope: L
verify: test
needs: [TS-20, TS-22, TS-21]
---

`fit_trend_with_detection` fits the trend of the true count when a classifier or a review step
sees a share of the events and the share changes at dates the caller gives. `fit_step` returns the
size of one step at a known date. The Kalman filter of `anomaly_scores` runs in Rust.

Done in 0.1.118 and after:

- Model: one step column for each date in the `fit_trend` model. Binomial thinning keeps a Poisson
  count Poisson and a negative binomial count negative binomial of the same size (D-90).
- The prior of the first rate is a required `Beta`. The data share and the prior share of each rate
  are in the result. `WeakIdentificationWarning` is raised below a data share of 0.2.
- Refused: no date, a segment under 4 observed months, a prior that needs a rate above 1.

Not done: a false-positive rate. It adds a constant to the mean, which the log-linear fit cannot
hold. It needs a new likelihood in `rust/src/structural.rs` (TS-26).
