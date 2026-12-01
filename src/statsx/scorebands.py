"""Likelihood ratios for bands of a score, against a reference.

``band_likelihood_ratios(ScoreBands(...))`` returns one likelihood ratio per band of a score,
each an ``Estimate`` with an interval. ``ScoreBands.from_scores`` counts the bands from raw
scores and cut points. With ``monotone="increasing"`` or ``"decreasing"`` the result also has
ratios that never go the wrong way along the score.

The formulas, with ``a_j`` the people of band ``j`` with the condition, ``b_j`` the people of
band ``j`` without it, and ``n1`` and ``n0`` the two totals:

- ``LR_j = (a_j / n1) / (b_j / n0)``. This is the likelihood ratio of a positive result of the
  yes/no test "the score is in band ``j``", and the slope of the segment of the ROC curve for
  that band (Peirce and Cornell 1993).
- The interval is the log method of ``statsx.accuracy``: ``exp(ln LR_j -/+ z * SE)`` with
  ``SE(ln LR_j) = sqrt(1/a_j - 1/n1 + 1/b_j - 1/n0)`` (Simel et al. 1991).

Each interval is for its own band. With several bands, the chance that all intervals hold their
true value at once is lower than the level.

Zero counts. A band with ``a_j = 0`` or ``b_j = 0`` has a ratio of 0 or no ratio, and the log
method has no standard error. The function then adds 0.5 to the four cells of the table "band
``j`` or another band", as ``diagnostic_accuracy`` does: ``a_j``, ``b_j``, ``n1 - a_j`` and
``n0 - b_j``. Only that band changes. ``added_to_cells`` and ``cautions`` say so. A band with
nobody in it has no likelihood ratio: the function raises ``UnfittableInput``.

Small counts. A count under ``statsx.accuracy.SMALL_CELL`` gives a ``SmallCellWarning``, or
``UnfittableInput`` with ``small_cells="refuse"``. The coverage of the log method for small
counts is in the notes of ``statsx.accuracy``: the band ratio has the same formula as ``LR+``.

Monotone ratios. The observed ratios can go down between two bands where the score goes up.
``monotone=`` pools neighbouring bands until the ratios never go the wrong way, with the
pool-adjacent-violators algorithm (Ayer et al. 1955) on the share with the condition in each
band, ``a_j / (a_j + b_j)``, weighted by ``a_j + b_j``. The ratio of a pooled group is the
ratio of its summed counts. The pooled groups are the segments of the convex hull of the ROC
curve (Fawcett and Niculescu-Mizil 2007).

The monotone ratios have no interval. The data choose which bands are pooled, and an interval
computed from the pooled counts takes that choice as fixed in advance, so it is too narrow.
statsx knows no standard interval that is valid after the pooling and gives none. A monotone
ratio can be 0 or infinite, because it gets no 0.5.

References:
    Simel, D. L., Samsa, G. P., & Matchar, D. B. (1991). Likelihood ratios with confidence:
    sample size estimation for diagnostic test studies. *Journal of Clinical Epidemiology*
    44(8):763-770. https://doi.org/10.1016/0895-4356(91)90128-V.

    Peirce, J. C., & Cornell, R. G. (1993). Integrating stratum-specific likelihood ratios with
    the analysis of ROC curves. *Medical Decision Making* 13(2):141-151.
    https://doi.org/10.1177/0272989X9301300208.

    Ayer, M., Brunk, H. D., Ewing, G. M., Reid, W. T., & Silverman, E. (1955). An empirical
    distribution function for sampling with incomplete information. *Annals of Mathematical
    Statistics* 26(4):641-647. https://doi.org/10.1214/aoms/1177728423. Pool adjacent
    violators.

    Fawcett, T., & Niculescu-Mizil, A. (2007). PAV and the ROC convex hull. *Machine Learning*
    68(1):97-106. https://doi.org/10.1007/s10994-007-5011-0.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import pairwise
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from statsx._arrays import as_scores_and_condition
from statsx.accuracy import SMALL_CELL, SmallCells, SmallCellWarning, WeightedCountWarning
from statsx.errors import UnfittableInput
from statsx.result import Estimate, Interval

Monotone = Literal["increasing", "decreasing"]

_MIN_BANDS = 2
_ASSUMPTION = (
    "people are independent; one chance of each band with the condition and one without; "
    "log method, large samples; interval for this band alone"
)
_SAME_PEOPLE = "holds only for people like those of the study"


@dataclass(frozen=True, slots=True)
class ScoreBands:
    """Counts of people in each band of a score, by the reference standard.

    Args:
        with_condition: People with the condition in each band, lowest scores first.
        without_condition: People without the condition in each band, in the same order.
        labels: One name per band. Empty (default) names them ``"band 1"``, ``"band 2"``, ...

    Raises:
        UnfittableInput: If a count is negative or not finite.
        ValueError: If there are fewer than 2 bands, or the lengths differ.
    """

    with_condition: tuple[float, ...]
    without_condition: tuple[float, ...]
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.with_condition) != len(self.without_condition):
            raise ValueError(
                "with_condition and without_condition must have one count per band, got "
                f"{len(self.with_condition)} and {len(self.without_condition)}"
            )
        if len(self.with_condition) < _MIN_BANDS:
            raise ValueError(f"need at least 2 bands, got {len(self.with_condition)}")
        if self.labels and len(self.labels) != len(self.with_condition):
            raise ValueError(
                f"need one label per band, got {len(self.labels)} for "
                f"{len(self.with_condition)} bands"
            )
        for name, counts in (
            ("with_condition", self.with_condition),
            ("without_condition", self.without_condition),
        ):
            for value in counts:
                if not math.isfinite(value) or value < 0.0:
                    raise UnfittableInput(f"{name} must be finite and at least 0, got {value}")
        if not self.labels:
            names = tuple(f"band {j + 1}" for j in range(len(self.with_condition)))
            object.__setattr__(self, "labels", names)

    @classmethod
    def from_scores(
        cls, scores: npt.ArrayLike, condition: npt.ArrayLike, cuts: npt.ArrayLike
    ) -> ScoreBands:
        """Return the counts of the bands that ``cuts`` make of ``scores``.

        A score equal to a cut goes to the band above it. With cuts 5 and 10 the bands are
        ``< 5``, ``5 to < 10`` and ``>= 10``.

        Args:
            scores: One finite score per person.
            condition: True or 1 for a person with the condition, False or 0 without.
            cuts: The cut points between bands, strictly increasing, at least one.

        Raises:
            ValueError: If the arrays differ in length or are empty, a score is not finite,
                ``condition`` has a value other than 0 and 1, or ``cuts`` is empty, not finite
                or not strictly increasing.
        """
        values, present = as_scores_and_condition(scores, condition)
        edges = np.asarray(cuts, dtype=np.float64)
        if edges.ndim != 1 or edges.size == 0 or not bool(np.all(np.isfinite(edges))):
            raise ValueError("cuts must be a 1-D array of at least one finite number")
        if not bool(np.all(np.diff(edges) > 0.0)):
            raise ValueError("cuts must be strictly increasing")
        band = np.searchsorted(edges, values, side="right")
        size = edges.size + 1
        labels = (
            f"< {edges[0]:g}",
            *(f"{low:g} to < {high:g}" for low, high in pairwise(edges.tolist())),
            f">= {edges[-1]:g}",
        )
        return cls(
            tuple(float(c) for c in np.bincount(band[present], minlength=size)),
            tuple(float(c) for c in np.bincount(band[~present], minlength=size)),
            labels,
        )

    @property
    def total_with_condition(self) -> float:
        """Return the number of people with the condition."""
        return math.fsum(self.with_condition)

    @property
    def total_without_condition(self) -> float:
        """Return the number of people without the condition."""
        return math.fsum(self.without_condition)

    @property
    def is_weighted(self) -> bool:
        """Return True when a count is not a whole number."""
        return any(v != math.floor(v) for v in (*self.with_condition, *self.without_condition))


@dataclass(frozen=True, slots=True)
class BandLikelihoodRatios:
    """One likelihood ratio per band of a score, and the monotone ratios when asked for.

    Args:
        bands: The counts as given.
        ratios: The likelihood ratio of each band with its interval, in the order of the bands.
            Each interval is for its own band.
        added_to_cells: Per band, 0.5 when the band had a zero count, else 0: the amount added
            to the four cells of "this band or another band" before computing its ratio.
        monotone: The direction asked for, or None.
        monotone_ratios: The ratios after pooling, one per band, or None when ``monotone`` is
            None. Bands of one pooled group share one value. No interval: see the module notes.
            A value can be 0 or infinite.
        pooled: The pooled groups as tuples of band positions from 0, lowest scores first, or
            None when ``monotone`` is None. A band that was not pooled is a group of one.
        cautions: One line per reason an interval can be off: a zero count, a small count,
            weighted counts. Empty when there is none.
    """

    bands: ScoreBands
    ratios: tuple[Estimate, ...]
    added_to_cells: tuple[float, ...]
    monotone: Monotone | None
    monotone_ratios: tuple[float, ...] | None
    pooled: tuple[tuple[int, ...], ...] | None
    cautions: tuple[str, ...]


def _pool(
    with_condition: tuple[float, ...], without_condition: tuple[float, ...]
) -> list[tuple[float, float, list[int]]]:
    """Return the groups that make the share with the condition never decrease.

    Pool adjacent violators. Each group is its two summed counts and its band positions. Two
    groups are compared by ``a1 * b2 > a2 * b1``, which is exact for whole counts.
    """
    groups: list[tuple[float, float, list[int]]] = []
    for j, (a, b) in enumerate(zip(with_condition, without_condition, strict=True)):
        groups.append((a, b, [j]))
        while len(groups) > 1 and groups[-2][0] * groups[-1][1] > groups[-1][0] * groups[-2][1]:
            a2, b2, members2 = groups.pop()
            a1, b1, members1 = groups.pop()
            groups.append((a1 + a2, b1 + b2, members1 + members2))
    return groups


def _monotone(
    bands: ScoreBands, direction: Monotone
) -> tuple[tuple[float, ...], tuple[tuple[int, ...], ...]]:
    """Return the pooled ratio of each band and the pooled groups, lowest scores first."""
    k = len(bands.with_condition)
    n1, n0 = bands.total_with_condition, bands.total_without_condition
    if direction == "increasing":
        groups = _pool(bands.with_condition, bands.without_condition)
    else:
        mirrored = _pool(bands.with_condition[::-1], bands.without_condition[::-1])
        groups = [(a, b, sorted(k - 1 - j for j in members)) for a, b, members in mirrored[::-1]]
    ratios = [0.0] * k
    for a, b, members in groups:
        ratio = math.inf if b == 0.0 else (a / n1) / (b / n0)
        for j in members:
            ratios[j] = ratio
    return tuple(ratios), tuple(tuple(members) for _, _, members in groups)


def _cautions(bands: ScoreBands) -> tuple[list[str], list[str]]:
    """Return the cautions for small or zero counts, and the ones for weighted counts."""
    pairs = list(zip(bands.labels, bands.with_condition, bands.without_condition, strict=True))
    zero = [label for label, a, b in pairs if min(a, b) == 0.0]
    low = [label for label, a, b in pairs if 0.0 < min(a, b) < SMALL_CELL]
    small: list[str] = []
    if zero:
        small.append(
            f"zero count ({', '.join(zero)}): 0.5 was added to the four cells of the band "
            "against the other bands for its likelihood ratio"
        )
    if zero or low:
        small.append(
            f"count under {SMALL_CELL:g} ({', '.join(zero + low)}): the log-method intervals "
            "are large-sample approximations and can miss their level"
        )
    weighted = (
        [
            (
                "weighted counts: the intervals are correct only when each weighted total is "
                "the effective sample size of its group"
            )
        ]
        if bands.is_weighted
        else []
    )
    return small, weighted


def band_likelihood_ratios(
    bands: ScoreBands,
    *,
    level: float = 0.95,
    monotone: Monotone | None = None,
    small_cells: SmallCells = "warn",
) -> BandLikelihoodRatios:
    """Return the likelihood ratio of each band of a score, with an interval.

    A band with a zero count gets 0.5 added to its four cells. See the module notes for zero
    counts, small counts and the monotone ratios.

    Args:
        bands: The counts per band, lowest scores first.
        level: Interval coverage in (0, 1).
        monotone: ``"increasing"`` when a higher score means the condition is more likely,
            ``"decreasing"`` when it means less likely. The result then also has
            ``monotone_ratios`` and ``pooled``. They have no interval. None (default) skips it.
        small_cells: ``"warn"`` (default) gives a ``SmallCellWarning`` when a count is under
            ``statsx.accuracy.SMALL_CELL``. ``"refuse"`` raises instead.

    Raises:
        UnfittableInput: If nobody has the condition, or nobody is without it, or a band has
            nobody in it, or a count is under ``SMALL_CELL`` and ``small_cells="refuse"``.
        ValueError: If ``level`` is not in (0, 1), or ``monotone`` or ``small_cells`` is
            unknown.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if monotone is not None and monotone not in get_args(Monotone):
        raise ValueError(f"monotone must be 'increasing', 'decreasing' or None, got {monotone!r}")
    if small_cells not in get_args(SmallCells):
        raise ValueError(f"small_cells must be 'warn' or 'refuse', got {small_cells!r}")
    n1, n0 = bands.total_with_condition, bands.total_without_condition
    if n1 == 0.0 or n0 == 0.0:
        raise UnfittableInput(
            f"need at least one person with the condition and one without, got {n1:g} and {n0:g}"
        )
    pairs = list(zip(bands.labels, bands.with_condition, bands.without_condition, strict=True))
    empty = [label for label, a, b in pairs if a == 0.0 and b == 0.0]
    if empty:
        raise UnfittableInput(
            f"nobody is in {', '.join(empty)}: a band with nobody has no likelihood ratio; "
            "merge it with a neighbour"
        )

    small, weighted = _cautions(bands)
    if small and small_cells == "refuse":
        raise UnfittableInput("; ".join(small))
    for message in small:
        warnings.warn(message, SmallCellWarning, stacklevel=2)
    for message in weighted:
        warnings.warn(message, WeightedCountWarning, stacklevel=2)

    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    n = round(n1 + n0)
    ratios: list[Estimate] = []
    added_to_cells: list[float] = []
    for _, count_with, count_without in pairs:
        added = 0.5 if min(count_with, count_without) == 0.0 else 0.0
        a, b = count_with + added, count_without + added
        total1, total0 = n1 + 2.0 * added, n0 + 2.0 * added
        ratio = (a / total1) / (b / total0)
        se = math.sqrt(1.0 / a - 1.0 / total1 + 1.0 / b - 1.0 / total0)
        assumption = (
            _ASSUMPTION
            + ("; 0.5 added to the four cells of this band" if added else "")
            + ("; weighted counts used as counts" if bands.is_weighted else "")
            + f"; {_SAME_PEOPLE}"
        )
        interval = Interval(ratio * math.exp(-z * se), ratio * math.exp(z * se), level)
        ratios.append(Estimate(ratio, interval, n, assumption))
        added_to_cells.append(added)

    monotone_ratios, pooled = (None, None) if monotone is None else _monotone(bands, monotone)
    return BandLikelihoodRatios(
        bands=bands,
        ratios=tuple(ratios),
        added_to_cells=tuple(added_to_cells),
        monotone=monotone,
        monotone_ratios=monotone_ratios,
        pooled=pooled,
        cautions=tuple(small + weighted),
    )
