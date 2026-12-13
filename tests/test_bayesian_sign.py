"""``Dirichlet.sample`` and ``bayesian_sign_test`` (CO-18).

The reference is the construction of ``baycomp.SignTest`` (Benavoli et al. 2017): a Dirichlet
draw of ``counts + 1e-4`` with the prior strength added on the rope, and the share of draws in
which each of the three is the largest. It is rebuilt here with ``numpy.random`` so that the test
needs no ``baycomp``. The second reference is exact: with no pairs inside the rope it never leads and the
negative outcome leads when a ``Beta`` share is above one half.
"""

import math

import numpy as np
import pytest

from statsx.conjugate import Dirichlet
from statsx.paired import SignTestPosterior, bayesian_sign_test
from statsx.special import beta_sf


def _monte_carlo_error(p: float, n: int, repeats: float = 1.0) -> float:
    """Return four standard errors of a share ``p`` from ``n`` draws (``repeats`` independent)."""
    return 4.0 * math.sqrt(repeats * max(p * (1.0 - p), 1e-6) / n)


def test_dirichlet_draws_add_up_to_one_and_have_the_right_means_and_variances() -> None:
    alpha = (2.0, 5.0, 0.5, 12.5)
    n = 200_000
    draws = Dirichlet(alpha).sample(n, seed=4)
    assert draws.shape == (n, 4)
    np.testing.assert_allclose(draws.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert np.all(draws >= 0.0)
    total = sum(alpha)
    for i, a in enumerate(alpha):
        mean, var = a / total, a * (total - a) / (total**2 * (total + 1.0))
        assert draws[:, i].mean() == pytest.approx(mean, abs=4.0 * math.sqrt(var / n))
        assert draws[:, i].var() == pytest.approx(var, rel=0.03)


def test_the_first_share_of_a_dirichlet_is_beta_distributed() -> None:
    draws = Dirichlet((3.0, 4.0, 2.0)).sample(200_000, seed=1)
    expected = float(beta_sf(0.4, 3.0, 6.0))
    assert float(np.mean(draws[:, 0] > 0.4)) == pytest.approx(
        expected, abs=_monte_carlo_error(expected, 200_000)
    )


def test_the_same_seed_gives_the_same_draws_and_another_seed_gives_others() -> None:
    d = Dirichlet((1.0, 2.0, 3.0))
    np.testing.assert_array_equal(d.sample(50, seed=3), d.sample(50, seed=3))
    assert not np.array_equal(d.sample(50, seed=3), d.sample(50, seed=4))


def test_a_very_small_alpha_gives_a_share_that_is_zero_and_never_nan() -> None:
    draws = Dirichlet((1e-4, 1.0, 1e-4)).sample(10_000, seed=2)
    assert not np.isnan(draws).any()
    np.testing.assert_allclose(draws.sum(axis=1), 1.0, atol=1e-12)
    assert np.mean(draws[:, 1] > 0.99) > 0.99


@pytest.mark.parametrize(
    "call",
    [
        lambda: Dirichlet((1.0,)).sample(10),
        lambda: Dirichlet((1.0, 0.0)).sample(10),
        lambda: Dirichlet((1.0, float("nan"))).sample(10),
        lambda: Dirichlet((1.0, 2.0)).sample(0),
        lambda: bayesian_sign_test(-1, 0, 0),
        lambda: bayesian_sign_test(1.5, 0, 0),  # pyright: ignore[reportArgumentType]
        lambda: bayesian_sign_test(1, 0, 1, prior=(0.0, 1.0, 1e-4)),
        lambda: bayesian_sign_test(1, 0, 1, n_samples=0),
    ],
)
def test_bad_input_is_refused(call: object) -> None:
    with pytest.raises(ValueError, match=r"."):
        call()  # type: ignore[operator]


def test_the_three_probabilities_add_up_to_one_and_the_result_records_its_inputs() -> None:
    result = bayesian_sign_test(18, 7, 5, seed=5)
    assert isinstance(result, SignTestPosterior)
    assert result.p_negative + result.p_rope + result.p_positive == pytest.approx(1.0, abs=1e-12)
    assert result.counts == (18, 7, 5)
    assert result.prior == (1e-4, 1.0, 1e-4)
    assert result.n_samples == 50_000
    assert "Dirichlet" in result.assumption
    assert bayesian_sign_test(18, 7, 5, seed=5) == result


def test_without_rope_pairs_the_negative_outcome_leads_above_one_half() -> None:
    n = 400_000
    result = bayesian_sign_test(30, 0, 20, prior=(1e-4, 1e-4, 1e-4), n_samples=n, seed=7)
    exact = float(beta_sf(0.5, 30.0001, 20.0001))
    assert result.p_negative == pytest.approx(exact, abs=_monte_carlo_error(exact, n))
    assert result.p_rope < 1e-3
    assert result.p_positive == pytest.approx(1.0 - exact, abs=_monte_carlo_error(exact, n))


@pytest.mark.parametrize(
    ("negative", "rope", "positive"), [(18, 7, 5), (3, 40, 4), (60, 10, 30), (0, 0, 0)]
)
def test_the_probabilities_match_the_baycomp_construction(
    negative: int, rope: int, positive: int
) -> None:
    n = 100_000
    ours = bayesian_sign_test(negative, rope, positive, n_samples=n, seed=11)
    rng = np.random.RandomState(0)
    alpha = (
        np.array([negative, rope, positive], dtype=float) + 0.0001
    )  # baycomp: numerical stability
    alpha[1] += 1.0  # baycomp: the prior strength, on the rope
    reference = np.bincount(np.argmax(rng.dirichlet(alpha, 1_000_000), axis=1), minlength=3)
    reference = reference / 1_000_000
    for got, want in zip((ours.p_negative, ours.p_rope, ours.p_positive), reference, strict=True):
        assert got == pytest.approx(want, abs=_monte_carlo_error(want, n, repeats=1.2))


def test_pairs_inside_the_rope_go_to_the_rope_and_swapping_x_and_y_swaps_the_outer_ones() -> None:
    assert bayesian_sign_test(0, 40, 0).p_rope > 0.999
    n = 200_000
    forward = bayesian_sign_test(25, 10, 12, n_samples=n, seed=1)
    backward = bayesian_sign_test(12, 10, 25, n_samples=n, seed=2)
    tolerance = _monte_carlo_error(0.5, n, repeats=2.0)
    assert forward.p_negative == pytest.approx(backward.p_positive, abs=tolerance)
    assert forward.p_positive == pytest.approx(backward.p_negative, abs=tolerance)
    assert forward.p_rope == pytest.approx(backward.p_rope, abs=tolerance)


def test_more_weight_on_the_rope_moves_probability_to_the_rope() -> None:
    light = bayesian_sign_test(12, 3, 9, prior=(1e-4, 1.0, 1e-4), n_samples=100_000, seed=3)
    heavy = bayesian_sign_test(12, 3, 9, prior=(1e-4, 10.0, 1e-4), n_samples=100_000, seed=3)
    assert heavy.p_rope > light.p_rope + 0.05
