import numpy as np
import pytest

from model import Params, std_perfect
from transition import Sim, autocorr_time, p_higher_wins


@pytest.mark.parametrize("g,sigma,theta,beta", [(0.0, 1.0, 0.0, 1.0), (1.5, 2.0, 0.0, 1.0),
                                                (0.7, 0.5, 0.3, 3.0), (3.0, 1.0, -0.5, 0.2)])
def test_p_higher_wins_matches_contest_rule(g, sigma, theta, beta):
    """Closed form equals a Monte Carlo of the contest rule used in model._advance."""
    rng = np.random.default_rng(0)
    n = 400_000
    hawk_i = g + sigma * rng.standard_normal(n) > theta
    hawk_j = -g + sigma * rng.standard_normal(n) > theta
    fight = hawk_i & hawk_j
    u = rng.random(n)
    i_wins = np.where(fight, u < 1 / (1 + np.exp(-beta * g)),
                      np.where(hawk_i | hawk_j, hawk_i, u < 0.5))
    assert p_higher_wins(np.array([g]), sigma, theta, beta)[0] == pytest.approx(i_wins.mean(), abs=3e-3)


def test_p_higher_wins_noiseless():
    assert p_higher_wins(np.array([0.1]), 0.0, 0.0, 1.0)[0] == 1.0


def test_autocorr_time_ar1():
    """AR(1) with coefficient phi has tau_int = (1 + phi) / (1 - phi)."""
    rng = np.random.default_rng(1)
    phi, n = 0.8, 200_000
    e = rng.standard_normal(n)
    y = np.empty(n)
    y[0] = 0
    for k in range(1, n):
        y[k] = phi * y[k - 1] + e[k]
    assert autocorr_time(y) == pytest.approx((1 + phi) / (1 - phi), rel=0.1)


def test_sim_reproducible_and_init():
    p = Params(N=30, mu=0.05, seed=4)
    ra = Sim(p).sample(3.0, 50, 5)  # one Sim at a time: numba's RNG is per process
    rb = Sim(p).sample(3.0, 50, 5)
    for k in ra:
        np.testing.assert_array_equal(ra[k], rb[k])
    o = Sim(p, "ordered")
    assert o.d.std() == pytest.approx(std_perfect(p))
    assert o.d.sum() == pytest.approx(0.0, abs=1e-9)
