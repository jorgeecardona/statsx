"""Coverage of the intervals of Pearson's r and Spearman's rho for 10 to 20 items.

Usage:
    python scripts/correlation_coverage.py              # the full table of docs/methods/correlation.md
    python scripts/correlation_coverage.py --samples 300 --sizes 10 20   # a quick run

A sample is ``n`` pairs from a bivariate normal with correlation ``rho``, with or without ties.
Ties come from rounding both measures to a grid of 0.75 standard deviations, which leaves about
seven distinct values. For each sample the script builds the intervals and records whether each
holds the true value, and its width. The true value of Pearson's r is ``rho`` without ties. The
true value of Spearman's rho is ``6 / pi * asin(rho / 2)`` without ties. With ties both are the
population value of the rounded pair, from one large sample (4 million pairs).

The intervals, all at 95%:

- Pearson: Fisher z with variance ``1 / (n - 3)``; percentile bootstrap over items.
- Spearman: Fisher z with ``1 / (n - 3)``; Fisher z with ``(1 + rho^2 / 2) / (n - 3)`` (Bonett and
  Wright 2000, the default of ``statsx.correlation.spearman``); percentile bootstrap over items.

It also records how often the 5% t test of a zero correlation rejects at ``rho = 0``, its size.
"""

# ruff: noqa: INP001, T201 (a script that prints)

from __future__ import annotations

import argparse
import functools
import math
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from statsx.bootstrap import IID, bootstrap
from statsx.correlation import pearson, spearman

Floats = npt.NDArray[np.float64]

GRID = 0.75
BOOTSTRAP_RESAMPLES = 1000
LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class Cell:
    """The coverage (in percent) and the mean width of one interval, and the samples used."""

    coverage: float
    width: float
    samples: int


@dataclass(frozen=True, slots=True)
class Row:
    """The results of one setting (n, ties, rho) for each statistic and interval."""

    n: int
    ties: bool
    rho: float
    pearson_fisher: Cell
    pearson_bootstrap: Cell
    spearman_fisher: Cell
    spearman_bonett_wright: Cell
    spearman_bootstrap: Cell
    pearson_size: float
    spearman_size: float


def _draw(n: int, rho: float, rng: np.random.Generator, *, ties: bool) -> tuple[Floats, Floats]:
    first = rng.normal(size=n)
    second = rho * first + math.sqrt(1.0 - rho * rho) * rng.normal(size=n)
    if ties:
        first, second = np.round(first / GRID) * GRID, np.round(second / GRID) * GRID
    return first, second


@functools.cache
def truth(rho: float, *, ties: bool) -> tuple[float, float]:
    """Return the population Pearson and Spearman correlation of the pair."""
    if not ties:
        return rho, 6.0 / math.pi * math.asin(rho / 2.0)
    rng = np.random.default_rng(99)
    first, second = _draw(4_000_000, rho, rng, ties=True)
    return float(np.corrcoef(first, second)[0, 1]), _population_spearman(first, second)


def _mid_distribution(values: Floats) -> Floats:
    """Return the mid-distribution value of each entry: P(X < x) + P(X = x) / 2."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    below = np.cumsum(counts) - counts
    return ((below + 0.5 * counts) / values.size)[inverse.reshape(values.shape)]


def _population_spearman(first: Floats, second: Floats) -> float:
    return float(np.corrcoef(_mid_distribution(first), _mid_distribution(second))[0, 1])


def _pearson_by_resample(stack: Floats) -> Floats:
    x, y = stack[:, :, 0], stack[:, :, 1]
    dx, dy = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    sxx, syy = np.sum(dx * dx, axis=1), np.sum(dy * dy, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sum(dx * dy, axis=1) / np.sqrt(sxx * syy)
    return np.where((sxx == 0.0) | (syy == 0.0), np.nan, r)


def _fisher(r: float, variance: float) -> tuple[float, float]:
    if abs(r) >= 1.0:
        return r, r
    half = 1.959963984540054 * math.sqrt(variance)
    z = math.atanh(r)
    return math.tanh(z - half), math.tanh(z + half)


def run(n: int, rho: float, samples: int, seed: int, *, ties: bool) -> Row:
    """Simulate ``samples`` samples of ``n`` pairs and return the row of results."""
    true_r, true_rho = truth(rho, ties=ties)
    rng = np.random.default_rng(seed)
    hits = np.zeros(5)
    widths = np.zeros(5)
    used = np.zeros(5, dtype=np.int64)
    rejected_pearson = rejected_spearman = kept = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for index in range(samples):
            x, y = _draw(n, rho, rng, ties=ties)
            if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
                continue
            kept += 1
            r = pearson(x, y)
            s = spearman(x, y)
            boot_pearson = bootstrap(
                np.column_stack([x, y]),
                _pearson_by_resample,
                IID(),
                n_resamples=BOOTSTRAP_RESAMPLES,
                level=LEVEL,
                seed=index,
                vectorized=True,
            ).estimate.interval
            boot_spearman = spearman(
                x, y, interval="bootstrap", n_resamples=BOOTSTRAP_RESAMPLES, seed=index
            ).interval
            fisher_pearson = (r.interval.lower, r.interval.upper)
            fisher_spearman = _fisher(s.estimate, 1.0 / (n - 3.0))
            intervals = (
                (fisher_pearson, true_r),
                ((boot_pearson.lower, boot_pearson.upper), true_r),
                (fisher_spearman, true_rho),
                ((s.interval.lower, s.interval.upper), true_rho),
                ((boot_spearman.lower, boot_spearman.upper), true_rho),
            )
            for slot, ((lower, upper), target) in enumerate(intervals):
                if math.isnan(lower) or math.isnan(upper):
                    continue
                used[slot] += 1
                hits[slot] += lower <= target <= upper
                widths[slot] += upper - lower
            rejected_pearson += r.p_value < 0.05  # noqa: PLR2004
            rejected_spearman += s.p_value < 0.05  # noqa: PLR2004

    def cell(slot: int) -> Cell:
        count = int(used[slot])
        return Cell(100.0 * hits[slot] / count, widths[slot] / count, count)

    return Row(
        n=n,
        ties=ties,
        rho=rho,
        pearson_fisher=cell(0),
        pearson_bootstrap=cell(1),
        spearman_fisher=cell(2),
        spearman_bonett_wright=cell(3),
        spearman_bootstrap=cell(4),
        pearson_size=100.0 * rejected_pearson / kept,
        spearman_size=100.0 * rejected_spearman / kept,
    )


def tables(rows: list[Row]) -> str:
    """Return the three markdown tables: Pearson, Spearman, and the size of the t tests."""
    pearson_lines = [
        "| n | Ties | rho | Fisher cover | Fisher width | Bootstrap cover | Bootstrap width |",
        "|---|---|---|---|---|---|---|",
    ]
    spearman_lines = [
        (
            "| n | Ties | rho | Fisher cover | Fisher width | Bonett-Wright cover | "
            "Bonett-Wright width | Bootstrap cover | Bootstrap width |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    size_lines = ["| n | Ties | Pearson test size | Spearman test size |", "|---|---|---|---|"]
    for row in rows:
        ties = "yes" if row.ties else "no"
        a, b = row.pearson_fisher, row.pearson_bootstrap
        pearson_lines.append(
            f"| {row.n} | {ties} | {row.rho} | {a.coverage:.1f}% | {a.width:.2f} | "
            f"{b.coverage:.1f}% | {b.width:.2f} |"
        )
        c, d, e = row.spearman_fisher, row.spearman_bonett_wright, row.spearman_bootstrap
        spearman_lines.append(
            f"| {row.n} | {ties} | {row.rho} | {c.coverage:.1f}% | {c.width:.2f} | "
            f"{d.coverage:.1f}% | {d.width:.2f} | {e.coverage:.1f}% | {e.width:.2f} |"
        )
        if row.rho == 0.0:
            size_lines.append(
                f"| {row.n} | {ties} | {row.pearson_size:.1f}% | {row.spearman_size:.1f}% |"
            )
    return "\n".join([*pearson_lines, "", *spearman_lines, "", *size_lines])


def main() -> None:
    """Run the full grid, or the one given on the command line, and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 12, 15, 20])
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    arguments = parser.parse_args()
    rows = [
        run(n, rho, arguments.samples, seed=1000 * n + int(100 * rho) + int(ties), ties=ties)
        for ties in (False, True)
        for n in arguments.sizes
        for rho in arguments.rhos
    ]
    print(tables(rows))


if __name__ == "__main__":
    main()
