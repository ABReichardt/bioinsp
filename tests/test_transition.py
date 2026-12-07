import numpy as np
import pytest

from model import Params, std_perfect
from transition import (Sim, _escape_one, _nucleation_one, autocorr_time, flat_growth_rate,
                        p_higher_wins, spinodal_sigma)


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


# ---------------------------------------------------------------- variant 1 (no-gain D–D, theta > 0)
V1 = Params(N=20, mu=0.01, theta=5.0, delta_dd=0.0)


def test_spinodal_is_root_of_growth_rate():
    s = spinodal_sigma(V1)
    assert flat_growth_rate(s, V1) == pytest.approx(0.0, abs=1e-12)
    assert flat_growth_rate(0.9 * s, V1) < 0 < flat_growth_rate(1.1 * s, V1)


def test_flat_state_frozen_without_noise():
    """delta_dd = 0, theta > 0, sigma = 0: everybody plays dove and nothing ever changes."""
    sim = Sim(V1.replace(seed=2))
    sim.advance(0.0, 500)
    assert np.all(sim.d == 0.0)
    assert sim.counts[0] == sim.counts[1] == 0


def test_escape_censored_and_fast():
    slow = _escape_one(V1.replace(seed=3), 0.5, 200, 5)     # deep in the metastable region
    assert slow["t_esc"] == np.inf
    fast = _escape_one(V1.replace(seed=3), 5.0, 2000, 5)    # well above the spinodal
    assert np.isfinite(fast["t_esc"]) and fast["t_nuc"] <= fast["t_esc"]


def test_nucleation_window():
    r = _nucleation_one(V1.replace(seed=5), 5.0, 30, 20, 5000)
    assert r is not None
    assert r["d"].shape == (50, V1.N)
    np.testing.assert_array_equal(np.diff(r["t"]), 1)
    assert r["t"][29] == r["t_esc"]                       # last kept pre-escape row is the escape sweep
    assert r["d"][29].std() / std_perfect(V1) > 0.5 >= r["d"][28].std() / std_perfect(V1)


def test_lifetime_mle_recovers_mean():
    from plot import lifetime_mle
    rng = np.random.default_rng(0)
    t = rng.exponential(100.0, 4000)
    t_max = 150.0
    t[t > t_max] = np.inf
    tau, err, lb = lifetime_mle(t, t_max)
    assert not lb and tau == pytest.approx(100.0, rel=0.06)
    assert lifetime_mle(np.full(10, np.inf), t_max)[2]
