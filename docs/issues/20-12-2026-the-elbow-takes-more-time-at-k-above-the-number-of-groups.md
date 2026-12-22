---
title: The elbow takes more time at k above the number of groups
status: open
area: core
owner: null
filed: 20-12-2026
fixed_in: null
priority: high
scope: M
verify: probe
needs: [MG-27]
---

Make `elbow_k` faster on one CPU for 5,000 rows of 1,024 columns and k up to 10.

## Measurement (20-12-2026, one pinned CPU, one thread, 8 planted groups, `n_init` 5)

| k | seconds | Lloyd steps of the best run |
|---|---|---|
| 2 to 8 | 0.07 to 0.17 | 2 to 3 |
| 9 | 0.41 | 8 |
| 10 | 0.43 | 10 |

The sum is 1.64 s, and k = 9 and 10 are half of it. Per step the cost is the same (about 8 ms for 5
starts). The k above the number of groups split one group, and that needs 3 times more steps.
With `n_init=1` the elbow takes 0.47 s.

Tried and dropped: screening the assignment for 3 to 8 centres (`EXACT_CENTRES` 8 to 2). It is slower
(k=3: 0.09 s to 0.18 s).

## Options

- Skip distances with bounds (Hamerly 2010). The labels are those of Lloyd, so the results do not
  change. The steps after the first move few rows.
- Start k from the best fit of k - 1 plus one k-means++ centre. Faster, but the fits change.
- Keep the starts that lead after 3 steps and stop the others. The fits change.

Choose the first unless the bounds cost too much at 1,024 columns; the other two change the inertia.

## Result of the first option (20-12-2026, one pinned CPU)

Hamerly bounds in `lloyd` (`rust/src/kmeans.rs`), with the rows the bounds cannot settle sent to
`assign_all`. Labels, centres and inertia have the same bytes as before on 7 data sets, k of 1 to 70,
both metrics, float32 and float64. It is not merged: the gain is small and it slows other calls.

| Call | before | with bounds |
|---|---|---|
| elbow, k up to 10, 5,000 rows | 1.62 s | 1.35 s |
| k = 9 and k = 10 (`n_init` 5) | 0.41 and 0.43 s | 0.22 and 0.24 s |
| k = 2 (`n_init` 5) | 0.074 s | 0.107 s |
| k-means (k=40), 5,000 rows | 1.37 s | 1.68 s |

For k up to 8 the cost per start is the seeding, the first full assignment and the last pass, which the
bounds do not touch. The elbow with `n_init=1` takes 0.47 s, so the five starts are the gap to the
other library (0.73 s). Closing it needs fewer starts or a warm start, and both change the fits.
Decide that before more work on the bounds.

## Simulation of the fits (20-12-2026, one pinned CPU, one thread)

Three ways to fit the candidates, on the same data: A is the current `n_init=5` fresh starts, B is one
fresh start, C is a warm start (the centres of k - 1 plus one centre drawn by the k-means++ rule,
Lloyd once). 1,376 data sets, 2 seeds each: 2,000 rows, 2, 16, 128 and 1,024 columns, 3, 6, 8 and 12
planted groups, two separations, equal and unequal sizes and spreads. The design follows an outside
review. Script: not kept.

| Columns | A: right k | B: right k | C: right k | A: same k for 2 seeds | C: same k for 2 seeds | A seconds | C seconds |
|---|---|---|---|---|---|---|---|
| 2 | 16% | 15% | 16% | 91% | 60% | 0.058 | 0.010 |
| 16 | 63% | 45% | 46% | 78% | 41% | 0.091 | 0.013 |
| 128 | 74% | 57% | 55% | 87% | 51% | 0.236 | 0.014 |
| 1,024 | 59% | 39% | 38% | 65% | 25% | 0.998 | 0.115 |
| all | 49% | 37% | 37% | 84% | 49% | 0.176 | 0.019 |

Decision: keep A as the default. B and C pick the planted k 12 to 21 points less often at 16 or more
columns, and two seeds agree on the k half as often. C is as accurate as B and only a little faster,
so the warm start buys nothing over one fresh start. At 2 columns every method is poor: the groups
overlap, and no fit can find them.

The speed gap is therefore a choice of quality, not a cost to remove. Open: an option for the caller
(`n_init=1`, which is B), and one more test of a warm start that draws several candidate centres and
re-fits a fresh start at the chosen k and its neighbours.
