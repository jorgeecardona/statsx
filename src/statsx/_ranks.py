"""Rank helpers shared by the rank tests and the ROC area."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def midranks(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the ranks of ``values`` from 1, with the mean rank for tied values."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start : stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def mann_whitney_u(low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]) -> float:
    """Return the number of pairs where the value of ``high`` is above the value of ``low``.

    A tied pair counts as a half. Divided by ``low.size * high.size`` it is the area under the
    ROC curve of a score that should be higher in ``high``.
    """
    ranks = midranks(np.concatenate([low, high]))
    return float(ranks[low.size :].sum() - high.size * (high.size + 1) / 2.0)
