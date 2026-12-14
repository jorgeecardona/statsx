---
title: Make the exact neighbour search faster, and prove which rows it cuts
status: done
area: core
owner: null
filed: 2026-11-26
fixed_in: 0.1.87
priority: medium
scope: M
verify: test
---

`umap_knn` takes 13 minutes for 100,000 rows of 1,024 columns on 4 threads of a loaded laptop
(D-79).

## Speed

Measured on one thread, in units of 1e9 operations per second, for 1,024 columns:

- the current float64 Gram blocks: 8 to 15
- a float32 product: 32 to 35
- a symmetric float64 product (each pair once): 25 to 29

Plan: screen the candidates in float32, recompute them in float64, and use each pair once for
both rows. An estimate, not measured together: about 3 times faster.

## The cut

`search` keeps the k best rows by the value of `|a|^2 + |b|^2 - 2 a.b` and recomputes only those.
Two rows whose distances differ by less than the rounding of that value can fall on the wrong
side of the k-th place. No failing case was found. A float32 screen needs a proof step anyway:
compare the cut with the rounding bound of the inner product, and search a row again in float64
when the proof fails.

## Tests

The same bytes as a brute-force float64 search: copies of rows, near ties at the k-th place, rows
far from the origin, 1 and 3 threads.

## After it

Measure NN-descent (Dong, Charikar and Li 2011) against the faster search on real embeddings of
1,024 columns, recall with `neighbor_recall`, before writing it (D-79).

## Closed (14-12-2026)

- Speed: done in 0.1.87 (D-85). A float32 product screens the candidates from 256 columns, and each
  candidate is computed again in float64. Measured on 4 threads against the old search, with equal
  indices and distances: 1,024 columns, 5,000 rows 1.78 to 0.71 s, 20,000 rows 27.4 to 12.2 s,
  40,000 rows 109 to 61 s. The estimate of 3 times was too high; the measured gain is 1.8 to 2.5 times.
- The cut: done in 0.1.87 (D-85). A row stays in the candidate list while its value is within twice a
  rounding bound of the k-th smallest value, so the cut cannot fall on the wrong side. The bound is in D-85.
- Tests: `tests/test_neighbors.py` compares the search with a brute-force search on float64 differences.
  Before this closing, the file did not test three of the four cases of this issue directly: it compared
  the search with brute force only on data near the origin, and with a row far from the origin it compared
  the search with itself. It now has near ties at the k-th place (spacing 1e-12, 1e-9 and 1e-6, below the
  rounding of a float32 product), rows at an offset of 1e3, 1e6 and 1e8, copies of a row, and 1 thread
  against 3 threads with the same bytes, for the Euclidean and the cosine metric. All pass.
- Not done: the symmetric product and NN-descent. D-85 keeps both as alternatives. They moved to
  `14-12-2026-measure-the-symmetric-product-and-nn-descent-for-the-neighbour-search.md`.
