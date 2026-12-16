---
title: Measure the symmetric product and NN-descent for the neighbour search
status: open
area: core
owner: null
filed: 2026-12-14
fixed_in: null
priority: low
scope: M
verify: probe
needs: [MG-9]
---

Decide, by measurement, whether either is worth writing. Neither is needed for correctness: the exact
search is proved and tested (`26-11-2026-make-the-exact-neighbour-search-faster-and-prove-its-cut.md`).

## Symmetric product

A product that uses each pair of rows once could save up to half of the remaining time (D-85). To measure:
the share of the time of `umap_knn` that is the product and the share that is the exact recomputation of
the candidates, for 256, 1,024 and 2,048 columns and 20,000 and 100,000 rows. If the product is below
half of the time, the gain is below a quarter of it, and it is not worth the complexity.

### Result (14-12-2026, lead, one thread, loaded laptop)

The time of `umap_knn` against a float32 matrix product of the same sizes (numpy, one thread, blocks of
1,024 rows; the Rust kernel is not instrumented, so this is the cost of the product alone, not its
measured share). Standard normal data, `k = 15`. Script: not kept (22 lines).

| rows | columns | `umap_knn` | float32 product | share |
|---|---|---|---|---|
| 10,000 | 256 | 2.5 s | 1.6 s | 0.65 |
| 10,000 | 1,024 | 10.2 s | 5.0 s | 0.49 |
| 10,000 | 2,048 | 22.5 s | 12.2 s | 0.54 |
| 20,000 | 256 | 14.4 s | 6.1 s | 0.42 |
| 20,000 | 1,024 | 37.0 s | 20.9 s | 0.56 |

The share is 0.42 to 0.65 and the load of the machine was 12 (16 logical CPUs, thermal throttling), so the
spread is noise as much as signal. Using each pair once saves at most half of the product: 21 to 33% of the time, about 1.3 to
1.5 times faster. The rule above says a product below half of the time gives a gain below a quarter, and
four of the five rows are at or near that line. The rest of the time is the insertion of the candidates
and the exact recomputation, which the symmetric product does not touch. Each thread would also have to
update the lists of two row blocks, which needs a lock or a second pass.

Verdict: not worth writing now. Measure again with timers inside the Rust search (product, insertion,
recomputation) on a quiet machine before reopening.

## NN-descent

NN-descent (Dong, Charikar and Li 2011) is approximate. Measure it against the exact search on real
embeddings of 1,024 columns: the recall with `neighbor_recall`, and the time, at the settings where the
recall is above 0.99. If its time is not below half of the exact search at that recall, do not write it
(D-79).
