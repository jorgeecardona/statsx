---
title: A cold UMAP fit keeps fewer neighbours than a second pass at step size 0.1
status: done
area: core
owner: null
filed: 2026-11-26
fixed_in: null
priority: low
scope: M
verify: probe
---

Find out why, before any change of the default schedule.

## Seen

600 points in 8 Gaussian groups of 64 columns, 3 data sets (D-78):

- cold fit, 500 epochs: `neighbor_preservation` 0.35 to 0.36
- refresh of a moving window at `learning_rate=0.1`: 0.385 to 0.389

## To measure

- Other data shapes and sizes.
- A cold fit followed by a refresh of the same data.
- Whether the spectral start or the end of the schedule causes the difference.

## Also not measured for `init`

- A chain of many refreshes: how far the map drifts from the first one.
- A start from another source (PCA scores, another library's map).

## Answer (14-12-2026)

Measured with `scripts/umap_cold_vs_refresh.py` (6 shapes, 3 data sets each) and written up in
`docs/methods/embedding.md`, in the section on the step size.

- Other shapes and sizes: the gap is there in all six, from 300 to 3,000 rows and 8 to 128 columns. A
  refresh keeps 0.019 to 0.040 more neighbours than a cold fit.
- A cold fit followed by a refresh: the refresh keeps 0.381 against 0.353 (600x8x64).
- Spectral start or end of the schedule: neither. The step size is the cause. A cold fit at
  `learning_rate=0.1` keeps what a refresh keeps (within 0.004). A PCA start behaves like the spectral
  start at both step sizes. A random start fails at step 0.1.
- Chain of refreshes: the map drifts 2.8%, 4.2%, 7.7% and 11.2% of its width after 1, 2, 5 and 10
  refreshes (600x8x64), and the neighbours kept do not fall.
- Start from another source: PCA scores keep more at step 0.1 on unchanged data. Not measured for rows
  that must move far.

No default was changed. The measure is `neighbor_preservation` only. Before a cold fit uses a smaller step
size, measure the cross entropy and the separation of groups, and decide against the paper's 1.0.
