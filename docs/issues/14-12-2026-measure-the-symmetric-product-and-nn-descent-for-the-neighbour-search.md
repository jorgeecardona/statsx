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
---

Decide, by measurement, whether either is worth writing. Neither is needed for correctness: the exact
search is proved and tested (`26-11-2026-make-the-exact-neighbour-search-faster-and-prove-its-cut.md`).

## Symmetric product

A product that uses each pair of rows once could save up to half of the remaining time (D-85). To measure:
the share of the time of `umap_knn` that is the product and the share that is the exact recomputation of
the candidates, for 256, 1,024 and 2,048 columns and 20,000 and 100,000 rows. If the product is below
half of the time, the gain is below a quarter of it, and it is not worth the complexity.

## NN-descent

NN-descent (Dong, Charikar and Li 2011) is approximate. Measure it against the exact search on real
embeddings of 1,024 columns: the recall with `neighbor_recall`, and the time, at the settings where the
recall is above 0.99. If its time is not below half of the exact search at that recall, do not write it
(D-79).
