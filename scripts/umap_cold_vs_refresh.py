"""Why a refresh of a UMAP map keeps more neighbours than a cold fit (a measurement, no change).

Usage:
    python scripts/umap_cold_vs_refresh.py                     # every shape, 3 data sets each
    python scripts/umap_cold_vs_refresh.py --shapes 600x8x64 --seeds 0

A shape is ``rows x groups x columns``: rows from Gaussian groups with centres drawn from
N(0, 2^2) in every column and unit spread. For each data set the script fits and measures:

- ``start``: the spectral start alone: one epoch at a step size of 1e-6, which moves nothing.
- ``cold``: ``umap(x)``, 500 epochs, step size 1.0, the spectral start.
- ``cold lr 0.1``: ``umap(x, learning_rate=0.1)``. Same start, a small step size. If this keeps the
  neighbours of a refresh, the step size of the schedule is the cause.
- ``cold 2000``: 2000 epochs at step size 1.0. If this keeps them, the cold fit is not converged.
- ``refresh``: ``umap(x, init=cold.embedding)``: a refresh of the same data (step size 0.1).
- ``random lr 1``: a random start at step size 1.0, ``random lr 0.1`` at 0.1. If the second is
  as good as ``cold lr 0.1``, the spectral start does not matter at a small step size.
- ``pca lr 0.1`` and ``pca lr 1``: the start is the first two principal components, scaled to the
  spread of the cold map.
- ``chain``: 10 refreshes in a row, each from the one before. It gives the share of neighbours
  kept after the 10th, and the median distance of the 10th map from the cold one, as a share of
  the width of the cold map.

"Kept" is ``neighbor_preservation`` with 15 neighbours, a mean over the data sets.
"""

# ruff: noqa: INP001, T201 (a script that prints)

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from statsx.embedding import neighbor_preservation, umap

Floats = npt.NDArray[np.float64]

NEIGHBOURS = 15
CHAIN = 10


@dataclass(frozen=True, slots=True)
class Shape:
    """Rows, groups and columns of a data set."""

    rows: int
    groups: int
    columns: int

    @classmethod
    def parse(cls, text: str) -> Shape:
        """Return the shape of ``"600x8x64"``."""
        rows, groups, columns = (int(part) for part in text.split("x"))
        return cls(rows, groups, columns)

    def label(self) -> str:
        """Return ``"600x8x64"``."""
        return f"{self.rows}x{self.groups}x{self.columns}"


@dataclass(frozen=True, slots=True)
class Result:
    """The neighbours kept by each run on one data set, and the drift of the chain."""

    start: float
    cold: float
    cold_small_step: float
    cold_long: float
    refresh: float
    random_big_step: float
    random_small_step: float
    pca_small_step: float
    pca_big_step: float
    chain_kept: float
    chain_drift: float


def make_data(shape: Shape, seed: int) -> Floats:
    """Return rows from Gaussian groups, with the centres of the groups drawn from N(0, 4)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 2.0, (shape.groups, shape.columns))
    labels = rng.integers(0, shape.groups, shape.rows)
    return np.ascontiguousarray(centres[labels] + rng.normal(size=(shape.rows, shape.columns)))


def _kept(x: Floats, embedding: Floats) -> float:
    return neighbor_preservation(x, embedding, NEIGHBOURS)


def _scaled_like(start: Floats, reference: Floats) -> Floats:
    """Return ``start`` centred, with the spread of ``reference``."""
    centred = start - start.mean(axis=0)
    return np.ascontiguousarray(centred * (reference.std() / centred.std()))


def run(x: Floats, seed: int) -> Result:
    """Fit and measure every run on one data set."""
    cold = umap(x, seed=seed)
    rng = np.random.default_rng(seed + 1)
    random_start = rng.normal(0.0, cold.embedding.std(), cold.embedding.shape)
    centred = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pca_start = _scaled_like(centred @ vt[:2].T, cold.embedding)
    chain = cold
    for _ in range(CHAIN):
        chain = umap(x, init=chain.embedding, seed=seed)
    width = float(np.ptp(cold.embedding, axis=0).mean())
    drift = float(np.median(np.linalg.norm(chain.embedding - cold.embedding, axis=1))) / width
    return Result(
        start=_kept(x, umap(x, n_epochs=1, learning_rate=1e-6, seed=seed).embedding),
        cold=_kept(x, cold.embedding),
        cold_small_step=_kept(x, umap(x, learning_rate=0.1, seed=seed).embedding),
        cold_long=_kept(x, umap(x, n_epochs=2000, seed=seed).embedding),
        refresh=_kept(x, umap(x, init=cold.embedding, seed=seed).embedding),
        random_big_step=_kept(
            x, umap(x, init=random_start, learning_rate=1.0, seed=seed).embedding
        ),
        random_small_step=_kept(
            x, umap(x, init=random_start, learning_rate=0.1, seed=seed).embedding
        ),
        pca_small_step=_kept(x, umap(x, init=pca_start, learning_rate=0.1, seed=seed).embedding),
        pca_big_step=_kept(x, umap(x, init=pca_start, learning_rate=1.0, seed=seed).embedding),
        chain_kept=_kept(x, chain.embedding),
        chain_drift=drift,
    )


def table(rows: list[tuple[Shape, list[Result]]]) -> str:
    """Return the markdown table: the mean of each run over the data sets of a shape."""
    header = (
        "| Shape | start | cold | cold lr 0.1 | cold 2000 | refresh | random lr 1 | random lr 0.1 | "
        "pca lr 1 | pca lr 0.1 | chain kept | chain drift |"
    )
    lines = [header, "|" + "---|" * 12]
    for shape, results in rows:

        def mean(name: str, group: list[Result] = results) -> float:
            return float(np.mean([getattr(r, name) for r in group]))

        lines.append(
            f"| {shape.label()} | {mean('start'):.3f} | {mean('cold'):.3f} | {mean('cold_small_step'):.3f} | "
            f"{mean('cold_long'):.3f} | {mean('refresh'):.3f} | {mean('random_big_step'):.3f} | "
            f"{mean('random_small_step'):.3f} | {mean('pca_big_step'):.3f} | "
            f"{mean('pca_small_step'):.3f} | {mean('chain_kept'):.3f} | "
            f"{100 * mean('chain_drift'):.1f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run the shapes given on the command line, or the default ones, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["600x8x64", "300x4x16", "600x8x8", "600x20x64", "1500x10x64", "3000x8x128"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    arguments = parser.parse_args()
    rows: list[tuple[Shape, list[Result]]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text in arguments.shapes:
            shape = Shape.parse(text)
            rows.append((shape, [run(make_data(shape, s), s) for s in arguments.seeds]))
            print(table(rows[-1:]).splitlines()[-1], flush=True)
    print()
    print(table(rows))


if __name__ == "__main__":
    main()
