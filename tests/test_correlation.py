import math
import warnings
from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pytest

import statsx.correlation as correlation_module
from statsx.bootstrap import IID, bootstrap
from statsx.correlation import (
    MAX_CORRELATION,
    SMALL_SAMPLE,
    BoundaryWarning,
    NotPositiveDefiniteWarning,
    PolychoricFitError,
    PolychoricMatrix,
    PolychoricResult,
    polychoric,
    polychoric_matrix,
    polychoric_table,
)
from statsx.errors import StatsxError, UnfittableInput
from statsx.reliability import SmallSampleWarning, fit_one_factor

Floats = npt.NDArray[np.float64]

_ERF = np.vectorize(math.erf, otypes=[np.float64])
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(400)


def normal_cdf(z: Floats) -> Floats:
    return np.asarray(0.5 * (1.0 + _ERF(z / math.sqrt(2.0))), dtype=np.float64)


def thresholds_of(margin: Floats) -> Floats:
    """Thresholds from the counts of the categories of one item, with -8 and 8 at the ends."""
    quantile = NormalDist().inv_cdf
    shares = np.cumsum(margin)[:-1] / float(np.sum(margin))
    return np.array([-8.0, *(quantile(float(p)) for p in shares), 8.0])


def cell_probabilities(rho: float, a: Floats, b: Floats) -> Floats:
    """Cell probabilities by another route than the module: one integral over the first variable.

    ``P(a0 < X < a1, b0 < Y < b1)`` is the integral over ``x`` of the normal density times the
    probability that ``Y`` is in its class given ``x``, with 400 Gauss-Legendre points.
    """
    cells = np.empty((a.size - 1, b.size - 1))
    spread = math.sqrt(1.0 - rho * rho)
    for i in range(a.size - 1):
        half = (a[i + 1] - a[i]) / 2.0
        x = a[i] + half * (_NODES + 1.0)
        density = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        below = normal_cdf((b[:, None] - rho * x[None, :]) / spread)
        cells[i] = (np.diff(below, axis=0) * density) @ _WEIGHTS * half
    return cells


def log_likelihood(rho: float, table: Floats) -> float:
    cells = cell_probabilities(
        rho, thresholds_of(table.sum(axis=1)), thresholds_of(table.sum(axis=0))
    )
    seen = table > 0
    return float(np.sum(table[seen] * np.log(cells[seen])))


def two_step_by_search(table: Sequence[Sequence[float]]) -> float:
    """The two-step estimate by a golden-section search on ``log_likelihood``."""
    counts = np.asarray(table, dtype=np.float64)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    low, high = -0.999, 0.999
    while high - low > 1e-9:
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if log_likelihood(left, counts) < log_likelihood(right, counts):
            low = left
        else:
            high = right
    return (low + high) / 2.0


def quiet[T](call: Callable[[], T]) -> T:
    """Run ``call`` without the warnings of small samples, bounds and matrices."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return call()


def people_of(table: Sequence[Sequence[int]]) -> tuple[Floats, Floats]:
    """One answer pair per person counted in ``table``."""
    counts = np.asarray(table, dtype=np.int64)
    row, column = np.indices(counts.shape)
    x = np.repeat(row.reshape(-1), counts.reshape(-1)).astype(np.float64)
    y = np.repeat(column.reshape(-1), counts.reshape(-1)).astype(np.float64)
    return x, y


def ordinal(
    n: int,
    rho: float,
    row_cuts: Sequence[float],
    column_cuts: Sequence[float],
    rng: np.random.Generator,
) -> tuple[Floats, Floats]:
    """``n`` people from the model: two normal variables with correlation ``rho``, cut in classes."""
    first = rng.normal(size=n)
    second = rho * first + math.sqrt(1.0 - rho * rho) * rng.normal(size=n)
    x = np.digitize(first, np.asarray(row_cuts)).astype(np.float64)
    y = np.digitize(second, np.asarray(column_cuts)).astype(np.float64)
    return x, y


SURVEY = [[59, 90, 5], [98, 499, 81], [5, 95, 68]]
NEGATIVE = [[5, 20, 40], [15, 30, 12], [50, 18, 4]]
UNEVEN = [[30, 20, 10, 3], [5, 12, 25, 40]]
SPARSE = [[12, 3, 0, 0, 0], [4, 10, 5, 1, 0], [1, 6, 14, 4, 0], [0, 1, 5, 9, 3], [0, 0, 1, 4, 7]]

# Two-step estimates of an implementation with scipy.stats.multivariate_normal.cdf for the cell
# probabilities and scipy.optimize.minimize_scalar for the search (scipy 1.x, run on 2026-12-01).
SCIPY_VALUES = [
    (SURVEY, 0.4920589170),
    ([[40, 10], [20, 30]], 0.6070728038),
    (NEGATIVE, -0.7312961940),
    (UNEVEN, 0.7745440167),
    (SPARSE, 0.8791877363),
]


@pytest.mark.parametrize(("table", "expected"), SCIPY_VALUES)
def test_the_estimate_equals_that_of_an_implementation_with_scipy(
    table: list[list[int]], expected: float
) -> None:
    result = quiet(lambda: polychoric_table(table, n_resamples=20))
    assert result.correlation.estimate == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("table", [SURVEY, NEGATIVE, UNEVEN, SPARSE, [[45, 7], [12, 36]]])
def test_the_estimate_maximises_a_likelihood_computed_by_another_integral(
    table: list[list[int]],
) -> None:
    result = quiet(lambda: polychoric_table(table, n_resamples=20))
    assert result.correlation.estimate == pytest.approx(two_step_by_search(table), abs=1e-6)


def test_the_thresholds_are_the_normal_quantiles_of_the_cumulative_shares() -> None:
    result = polychoric_table(SURVEY, n_resamples=20)
    quantile = NormalDist().inv_cdf
    assert result.row_thresholds == pytest.approx([quantile(0.154), quantile(0.832)])
    assert result.column_thresholds == pytest.approx([quantile(0.162), quantile(0.846)])
    assert result.correlation.n == 1000
    assert result.table.tolist() == SURVEY
    assert result.zero_cells == 0
    assert not result.at_bound


def test_with_two_categories_the_model_gives_back_the_table() -> None:
    # A 2x2 table has one free cell once the margins are fixed, so the fit is exact.
    table = np.array([[40.0, 10.0], [20.0, 30.0]])
    rho = quiet(lambda: polychoric_table(table, n_resamples=20)).correlation.estimate
    cells = cell_probabilities(
        rho, thresholds_of(table.sum(axis=1)), thresholds_of(table.sum(axis=0))
    )
    assert cells * 100.0 == pytest.approx(table, abs=1e-5)


def test_a_large_sample_from_the_model_gives_back_the_correlation_and_the_thresholds() -> None:
    rng = np.random.default_rng(3)
    for rho in (-0.6, 0.3, 0.85):
        x, y = ordinal(20_000, rho, [-1.0, 0.0, 0.8], [-0.5, 0.4, 1.2, 1.8], rng)
        result = polychoric(x, y, n_resamples=20)
        assert result.correlation.estimate == pytest.approx(rho, abs=0.02)
        assert result.row_thresholds == pytest.approx([-1.0, 0.0, 0.8], abs=0.04)
        assert result.column_thresholds == pytest.approx([-0.5, 0.4, 1.2, 1.8], abs=0.05)
        # The product-moment correlation of the category numbers is closer to 0.
        assert abs(float(np.corrcoef(x, y)[0, 1])) < abs(result.correlation.estimate) - 0.03


def test_the_answers_and_their_table_give_the_same_estimate() -> None:
    x, y = people_of(UNEVEN)
    from_answers = quiet(lambda: polychoric(x, y, n_resamples=20))
    from_table = quiet(lambda: polychoric_table(UNEVEN, n_resamples=20))
    assert from_answers.correlation.estimate == pytest.approx(
        from_table.correlation.estimate, abs=1e-12
    )
    assert from_answers.table.tolist() == UNEVEN
    assert from_answers.row_categories.tolist() == [0.0, 1.0]
    assert from_answers.column_categories.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_the_estimate_depends_on_the_order_of_the_categories_only() -> None:
    x, y = people_of(NEGATIVE)
    base = quiet(lambda: polychoric(x, y, n_resamples=20)).correlation.estimate
    swapped = quiet(lambda: polychoric(y, x, n_resamples=20)).correlation.estimate
    relabelled = quiet(lambda: polychoric(np.exp(x), 10.0 * y - 3.0, n_resamples=20))
    reversed_item = quiet(lambda: polychoric(-x, y, n_resamples=20)).correlation.estimate
    assert swapped == pytest.approx(base, abs=1e-9)
    assert relabelled.correlation.estimate == pytest.approx(base, abs=1e-12)
    assert relabelled.column_categories.tolist() == [-3.0, 7.0, 17.0]
    assert reversed_item == pytest.approx(-base, abs=1e-9)


def test_a_row_or_column_of_zeros_is_dropped_and_changes_nothing() -> None:
    with_zeros = [[5, 0, 20, 40], [0, 0, 0, 0], [15, 0, 30, 12], [50, 0, 18, 4]]
    result = quiet(lambda: polychoric_table(with_zeros, n_resamples=50, seed=4))
    plain = quiet(lambda: polychoric_table(NEGATIVE, n_resamples=50, seed=4))
    assert result.correlation == plain.correlation
    assert result.table.tolist() == NEGATIVE
    assert result.row_categories.tolist() == [0.0, 2.0, 3.0]
    assert result.column_categories.tolist() == [0.0, 2.0, 3.0]


def test_zero_cells_are_counted_and_nothing_is_added_to_them() -> None:
    result = quiet(lambda: polychoric_table(SPARSE, n_resamples=20))
    assert result.zero_cells == 8
    assert not result.at_bound
    # With 0.5 in each zero cell, as psych does by default, the estimate is another number.
    filled = np.where(np.asarray(SPARSE) == 0, 0.5, np.asarray(SPARSE, dtype=np.float64))
    assert abs(two_step_by_search(filled.tolist()) - result.correlation.estimate) > 0.005


@pytest.mark.parametrize(
    ("table", "bound"),
    [
        ([[30, 0], [12, 28]], MAX_CORRELATION),
        ([[0, 25], [31, 9]], -MAX_CORRELATION),
        ([[20, 0, 0], [0, 35, 0], [0, 0, 15]], MAX_CORRELATION),
    ],
)
def test_a_table_that_a_correlation_of_one_explains_gives_the_bound_and_a_warning(
    table: list[list[int]], bound: float
) -> None:
    with pytest.warns(BoundaryWarning, match="likelihood still rises"):
        result = quiet_but(BoundaryWarning, lambda: polychoric_table(table, n_resamples=20))
    assert result.at_bound
    assert result.correlation.estimate == bound


def test_an_interval_that_ends_at_the_bound_gives_a_warning() -> None:
    # Many resamples of this table have a zero cell, so their estimate is the bound.
    with pytest.warns(BoundaryWarning, match="end of the interval"):
        result = quiet_but(
            BoundaryWarning, lambda: polychoric_table([[30, 1], [2, 30]], n_resamples=200)
        )
    assert not result.at_bound
    assert result.resamples_at_bound > 5
    assert result.correlation.interval.upper == MAX_CORRELATION
    assert result.correlation.estimate < 0.99


def test_a_step_past_the_maximum_does_not_end_the_search_at_the_bound() -> None:
    # From the start of this table Newton's first step goes to the bound, where a cell with a
    # count has almost no probability and the derivatives are rounding error.
    table = [[45, 7], [12, 36]]
    result = polychoric_table(table, n_resamples=20)
    assert not result.at_bound
    assert result.correlation.estimate == pytest.approx(two_step_by_search(table), abs=1e-6)
    assert 0.7 < result.correlation.estimate < 0.9


def test_the_search_ends_at_the_same_point_from_any_start() -> None:
    table = np.asarray(SPARSE, dtype=np.float64)[None]
    starts = np.array([-0.9999, -0.5, 0.0, 0.4, 0.99, 0.9999])
    fit = correlation_module._fit(np.repeat(table, starts.size, axis=0), starts)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert bool(fit.ended.all())
    assert fit.rho == pytest.approx(np.full(starts.size, fit.rho[0]), abs=1e-9)


def test_on_random_small_tables_no_point_of_a_grid_has_a_higher_likelihood() -> None:
    # Tables of 15 to 400 people with 2 to 5 categories, many with zero cells. The likelihood
    # of the grid is computed by the other integral. An estimate at the bound must have a
    # likelihood that is not below any point of the grid.
    rng = np.random.default_rng(31)
    grid = np.linspace(-0.999, 0.999, 41)
    at_bound = 0
    for _ in range(40):
        rows, columns = (int(v) for v in rng.integers(2, 6, size=2))
        rho = float(rng.choice([-0.97, -0.6, 0.0, 0.5, 0.9, 0.98]))
        x, y = ordinal(
            int(rng.choice([15, 30, 60, 150, 400])),
            rho,
            np.sort(rng.normal(size=rows - 1)).tolist(),
            np.sort(rng.normal(size=columns - 1)).tolist(),
            rng,
        )
        if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
            continue
        table = np.zeros((int(np.unique(x).size), int(np.unique(y).size)))
        np.add.at(
            table, (np.unique(x, return_inverse=True)[1], np.unique(y, return_inverse=True)[1]), 1.0
        )
        fit = correlation_module._fit(table[None], np.array([float(np.corrcoef(x, y)[0, 1])]))  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        assert bool(fit.ended[0])
        with np.errstate(all="ignore"):
            values = np.nan_to_num([log_likelihood(float(g), table) for g in grid], nan=-math.inf)
        best = float(np.max(values))
        if bool(fit.at_bound[0]):
            at_bound += 1
            assert values[-1 if fit.rho[0] > 0 else 0] >= best - 1e-6
        else:
            assert log_likelihood(float(fit.rho[0]), table) >= best - 1e-9
    assert at_bound >= 5


def test_a_search_that_finds_no_accurate_maximum_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(correlation_module, "_MIN_PROBABILITY", 2.0)
    with pytest.raises(PolychoricFitError):
        polychoric_table(SURVEY, n_resamples=20)
    assert issubclass(PolychoricFitError, StatsxError)


def test_the_interval_is_the_bootstrap_over_people_of_the_same_statistic() -> None:
    x, y = people_of(NEGATIVE)
    result = polychoric(x, y, n_resamples=25, seed=11, level=0.9)

    def one(sample: Floats) -> float:
        table = np.zeros((3, 3))
        np.add.at(table, (sample[:, 0].astype(np.intp), sample[:, 1].astype(np.intp)), 1.0)
        return two_step_by_search(table.tolist())

    slow = bootstrap(np.column_stack([x, y]), one, IID(), n_resamples=25, seed=11, level=0.9)
    assert result.correlation.interval.lower == pytest.approx(
        slow.estimate.interval.lower, abs=1e-6
    )
    assert result.correlation.interval.upper == pytest.approx(
        slow.estimate.interval.upper, abs=1e-6
    )
    assert result.correlation.interval.level == 0.9
    assert "two-step" in result.correlation.assumption
    assert "bootstrap over people" in result.correlation.assumption


@pytest.mark.parametrize("method", ["basic", "bca"])
def test_the_other_interval_methods_of_the_bootstrap_are_available(method: str) -> None:
    x, y = people_of(NEGATIVE)
    result = polychoric(x, y, n_resamples=100, method=method)  # type: ignore[arg-type]
    interval = result.correlation.interval
    assert interval.lower < result.correlation.estimate < interval.upper
    assert method in result.correlation.assumption


def test_an_item_with_one_category_is_refused() -> None:
    with pytest.raises(UnfittableInput, match="one category"):
        polychoric([1, 1, 1, 1], [1, 2, 1, 2])
    with pytest.raises(UnfittableInput, match="one category"):
        polychoric_table([[3, 4], [0, 0]])
    with pytest.raises(UnfittableInput, match=r"items \[2\]"):
        polychoric_matrix([[1, 2, 5], [2, 1, 5], [1, 1, 5], [2, 2, 5]])


def test_an_item_with_too_many_distinct_values_is_refused_unless_the_limit_is_raised() -> None:
    rng = np.random.default_rng(8)
    x, y = ordinal(400, 0.5, np.linspace(-1.5, 1.5, 11).tolist(), [0.0], rng)
    with pytest.raises(UnfittableInput, match="more than 10 distinct values"):
        polychoric(x, y)
    result = polychoric(x, y, max_categories=12, n_resamples=20)
    assert result.row_categories.size == 12
    with pytest.raises(UnfittableInput, match="more than 10"):
        polychoric(rng.normal(size=50), y[:50])


def test_a_missing_value_raises_and_listwise_gives_the_result_of_the_complete_people() -> None:
    x, y = people_of(NEGATIVE)
    broken_x, broken_y = np.append(x, [math.nan, 1.0]), np.append(y, [2.0, math.nan])
    with pytest.raises(ValueError, match="2 of 196 people have a missing value"):
        polychoric(broken_x, broken_y)
    dropped = polychoric(broken_x, broken_y, missing="listwise", n_resamples=40, seed=2)
    assert dropped.correlation == polychoric(x, y, n_resamples=40, seed=2).correlation
    assert dropped.correlation.n == 194
    items = np.column_stack([broken_x, broken_y])
    with pytest.raises(ValueError, match="missing value"):
        polychoric_matrix(items)
    assert polychoric_matrix(items, missing="listwise", n_resamples=40).n == 194


def test_input_that_is_not_valid_raises() -> None:
    x, y = people_of(NEGATIVE)
    with pytest.raises(ValueError, match="same length"):
        polychoric(x, y[:-1])
    with pytest.raises(ValueError, match="1-D"):
        polychoric(np.column_stack([x, y]), y)
    with pytest.raises(ValueError, match="infinite"):
        polychoric(np.append(x, math.inf), np.append(y, 1.0))
    with pytest.raises(ValueError, match="missing must be"):
        polychoric(x, y, missing="pairwise")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="level"):
        polychoric(x, y, level=1.0)
    with pytest.raises(ValueError, match="method"):
        polychoric(x, y, method="wald")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_categories"):
        polychoric(x, y, max_categories=1)
    with pytest.raises(ValueError, match="whole counts"):
        polychoric_table([[3.5, 2], [1, 4]])
    with pytest.raises(ValueError, match="whole counts"):
        polychoric_table([[3, -2], [1, 4]])
    with pytest.raises(ValueError, match="finite"):
        polychoric_table([[3, math.nan], [1, 4]])
    with pytest.raises(ValueError, match="rows, columns"):
        polychoric_table([3, 2, 1])
    with pytest.raises(ValueError, match="people, items"):
        polychoric_matrix(x)
    with pytest.raises(UnfittableInput, match="at least 2 items"):
        polychoric_matrix(x[:, None])
    with pytest.raises(UnfittableInput, match="at least 2 people"):
        polychoric([1], [2])


def test_a_resample_with_a_constant_item_is_refused() -> None:
    # One person of seven is in the second category: many resamples do not hold that person.
    with pytest.raises(UnfittableInput, match="bootstrap resamples have no polychoric"):
        quiet(lambda: polychoric([1, 1, 1, 1, 1, 1, 2], [1, 2, 1, 2, 2, 1, 2], n_resamples=200))


def test_fewer_than_100_people_gives_a_warning() -> None:
    rng = np.random.default_rng(6)
    x, y = ordinal(SMALL_SAMPLE, 0.4, [-0.5, 0.5], [0.0], rng)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SmallSampleWarning)
        polychoric(x, y, n_resamples=20)
        polychoric_matrix(np.column_stack([x, y]), n_resamples=20)
    with pytest.warns(SmallSampleWarning, match="99 people"):
        polychoric(x[1:], y[1:], n_resamples=20)
    with pytest.warns(SmallSampleWarning, match="99 people"):
        polychoric_matrix(np.column_stack([x, y])[1:], n_resamples=20)


def answers_of_one_factor(n: int, loadings: Floats, cuts: Sequence[float], seed: int) -> Floats:
    """Answers of ``n`` people to ordinal items that cut the items of a one-factor model."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, 1))
    hidden = factor * loadings + rng.normal(size=(n, loadings.size)) * np.sqrt(1.0 - loadings**2)
    return np.digitize(hidden, np.asarray(cuts)).astype(np.float64)


def test_each_entry_of_the_matrix_is_the_result_of_its_pair() -> None:
    answers = answers_of_one_factor(300, np.array([0.8, 0.6, 0.5, 0.7]), [-0.8, 0.1, 1.0], seed=12)
    answers[:, 3] = (answers[:, 3] > 1).astype(np.float64)
    matrix = polychoric_matrix(answers, n_resamples=80, seed=5, level=0.9)
    assert isinstance(matrix, PolychoricMatrix)
    assert matrix.n == 300
    assert matrix.level == 0.9
    for values in (matrix.correlation, matrix.lower, matrix.upper):
        assert values.shape == (4, 4)
        assert values.tolist() == values.T.tolist()
        assert np.diagonal(values).tolist() == [1.0] * 4
    for i, j in ((0, 1), (1, 3), (2, 3)):
        pair = polychoric(answers[:, i], answers[:, j], n_resamples=80, seed=5, level=0.9)
        assert isinstance(pair, PolychoricResult)
        assert matrix.pair(i, j) == pair.correlation
        assert matrix.pair(j, i) == pair.correlation
        assert matrix.thresholds[i].tolist() == pair.row_thresholds.tolist()
        assert matrix.thresholds[j].tolist() == pair.column_thresholds.tolist()
        assert matrix.zero_cells[i, j] == matrix.zero_cells[j, i] == pair.zero_cells
    assert [c.tolist() for c in matrix.categories] == [[0.0, 1.0, 2.0, 3.0]] * 3 + [[0.0, 1.0]]
    assert matrix.at_bound == ()
    assert matrix.positive_definite
    assert matrix.smallest_eigenvalue == pytest.approx(
        float(np.linalg.eigvalsh(matrix.correlation)[0])
    )
    with pytest.raises(ValueError, match="two different items"):
        matrix.pair(1, 1)
    with pytest.raises(ValueError, match="two different items"):
        matrix.pair(0, 4)


def test_a_matrix_that_is_not_positive_definite_is_returned_as_estimated_with_a_warning() -> None:
    # 120 people and three yes/no items. Each pair is estimated on its own, and the three
    # numbers together are not the correlations of any three variables.
    patterns = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
    answers = np.repeat(np.asarray(patterns, dtype=np.float64), [36, 21, 3, 48, 3, 9], axis=0)
    with pytest.warns(NotPositiveDefiniteWarning, match="not smoothed"):
        matrix = quiet_but(
            NotPositiveDefiniteWarning, lambda: polychoric_matrix(answers, n_resamples=50)
        )
    assert not matrix.positive_definite
    assert matrix.smallest_eigenvalue == pytest.approx(-0.0261, abs=1e-3)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        table = np.zeros((2, 2))
        np.add.at(table, (answers[:, i].astype(np.intp), answers[:, j].astype(np.intp)), 1.0)
        assert matrix.correlation[i, j] == pytest.approx(
            two_step_by_search(table.tolist()), abs=1e-6
        )


def quiet_but[T](kept: type[Warning], call: Callable[[], T]) -> T:
    """Run ``call`` without the warnings of this module, except those of class ``kept``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("always", kept)
        return call()


def test_pairs_at_the_bound_are_listed_in_the_matrix() -> None:
    x, y = people_of([[30, 0], [12, 28]])
    third = np.tile([0.0, 1.0], 35)
    with pytest.warns(BoundaryWarning, match=r"\[\(0, 1\)\]"):
        matrix = quiet_but(
            BoundaryWarning,
            lambda: polychoric_matrix(np.column_stack([x, y, third]), n_resamples=30),
        )
    assert matrix.at_bound == ((0, 1),)
    assert matrix.correlation[0, 1] == MAX_CORRELATION


def test_one_factor_fitted_to_the_matrix_gives_back_the_loadings_of_the_hidden_items() -> None:
    loadings = np.array([0.8, 0.7, 0.6, 0.5, 0.4])
    answers = answers_of_one_factor(20_000, loadings, [-0.4, 0.9], seed=21)
    matrix = polychoric_matrix(answers, n_resamples=10)
    fit = fit_one_factor(matrix.correlation)
    assert fit.standardized_loadings == pytest.approx(loadings, abs=0.03)
    # The product-moment correlations of the category numbers give loadings that are too low.
    pearson = fit_one_factor(np.corrcoef(answers, rowvar=False))
    assert bool(np.all(pearson.standardized_loadings < fit.standardized_loadings - 0.03))


def cuts_of(shares: Sequence[float]) -> list[float]:
    """The thresholds that give these shares of answers per category."""
    quantile = NormalDist().inv_cdf
    return [quantile(float(p)) for p in np.cumsum(shares)[:-1]]


def coverage(
    n: int, shares: Sequence[float], rho: float, samples: int, n_resamples: int
) -> tuple[float, float, float, float]:
    """Mean estimate, coverage of the 95% percentile interval, and two shares, in percent.

    The shares are the samples whose estimate is at the bound and the samples that are
    refused. Both items have the thresholds of ``cuts_of(shares)``. The mean and the coverage
    are over the samples that are not refused.
    """
    rng = np.random.default_rng(2512)
    cuts = cuts_of(shares)
    total, covered, bound, refused = 0.0, 0, 0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for sample in range(samples):
            x, y = ordinal(n, rho, cuts, cuts, rng)
            try:
                result = polychoric(x, y, n_resamples=n_resamples, seed=sample)
            except UnfittableInput:
                refused += 1
                continue
            total += result.correlation.estimate
            covered += result.correlation.interval.contains(rho)
            bound += result.at_bound
    kept = samples - refused
    return (
        total / kept,
        100.0 * covered / kept,
        100.0 * bound / samples,
        100.0 * refused / samples,
    )


def test_the_interval_holds_the_true_value_at_about_its_level_with_200_people() -> None:
    # A smaller run of the simulation behind the coverage table of the docs (1000 samples
    # and 500 resamples per row there).
    mean, covered, bound, refused = coverage(200, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5, 150, 200)
    assert mean == pytest.approx(0.5, abs=0.02)
    assert 90.0 <= covered <= 99.0
    assert bound == 0.0
    assert refused == 0.0


ROWS: list[tuple[int, list[float], float]] = [
    (50, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5),
    (100, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5),
    (200, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5),
    (500, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5),
    (200, [0.1, 0.2, 0.4, 0.2, 0.1], 0.2),
    (200, [0.1, 0.2, 0.4, 0.2, 0.1], 0.8),
    (200, [0.5, 0.25, 0.15, 0.07, 0.03], 0.5),
    (100, [0.5, 0.5], 0.5),
    (200, [0.5, 0.5], 0.5),
    (100, [0.85, 0.15], 0.5),
    (200, [0.85, 0.15], 0.5),
    (500, [0.85, 0.15], 0.5),
    (30, [0.1, 0.2, 0.4, 0.2, 0.1], 0.5),
    (50, [0.1, 0.2, 0.4, 0.2, 0.1], 0.8),
    (50, [0.85, 0.15], 0.5),
    (100, [0.5, 0.25, 0.15, 0.07, 0.03], 0.5),
]

if __name__ == "__main__":  # the coverage table of docs/methods/polychoric.md
    import sys

    chosen = [int(i) for i in sys.argv[1:]] or list(range(len(ROWS)))
    for index in chosen:
        people, row_shares, true_rho = ROWS[index]
        row = coverage(people, row_shares, true_rho, samples=1000, n_resamples=500)
        print(  # noqa: T201
            index,
            people,
            row_shares,
            true_rho,
            f"{row[0]:.3f}",
            " ".join(f"{v:.1f}" for v in row[1:]),
            flush=True,
        )
