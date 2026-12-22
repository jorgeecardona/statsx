---
title: HDBSCAN takes twice the time of one pass over the pairs on one CPU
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

Make `hdbscan` faster on one CPU for 5,000 rows of 1,024 columns, without changing a label or a tree.

## Measurement (20-12-2026, one pinned CPU, one thread)

- `k_distances` (one matrix-product pass over every pair): 1.03 s.
- `hdbscan`: 1.96 s. The extra 0.93 s is `Pairs::new` in `rust/src/density.rs`.
- A competing library with 30 neighbours takes 1.0 s in total: it also pays one matrix-product pass.

## Cause

`Pairs::new` computes each of the 12.5 million pair distances with `dist2`, the 8-lane sum without
fused multiply-add (D-76). It runs at about 7.5 G values a second, near the limit of that form
(sub, mul and add on two ports). The matrix product runs at about 25 G multiply-adds a second. Blocking
rows to share loads would gain at most 1.2 times. Only the matrix product changes the cost.

## Option

1. Compute the pair distances with the matrix product, tile by tile, upper triangle only. Keep an error
   bound for each pair, as `cut_error` does for `kth_distance`.
2. Run Prim on those values.
3. Recompute exactly every pair whose weight is within the bound of a tree edge or of a competing edge.
   An exact tie must break as it does now.
4. If a check fails, fall back to `Pairs::new` as it is.

The result must be the same bits on any processor (D-84). The estimate is 1.0 to 1.2 s, so it only
reaches parity. Measure the product on the upper triangle before writing the rest.
