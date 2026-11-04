"""Model-level sanity tests."""
import numpy as np
import pytest

from model import Params, run


def small(**kw) -> Params:
    base = dict(N=20, n_sweeps=200, record_every=5, linearity_every=50, snapshot_every=10)
    return Params(**(base | kw))


def test_reproducible_per_seed():
    a, b, c = run(small(seed=7)), run(small(seed=7)), run(small(seed=8))
    np.testing.assert_array_equal(a["d"], b["d"])
    np.testing.assert_array_equal(a["W_cum"], b["W_cum"])
    assert not np.array_equal(a["d"], c["d"])


@pytest.mark.parametrize("mu", [0.0, 0.05, 0.9])
def test_zero_sum_and_contest_count(mu):
    """±delta is zero-sum and decay is multiplicative, so sum(d) stays 0."""
    p = small(mu=mu)
    r = run(p)
    assert abs(r["d"].sum()) < 1e-8 * max(1.0, np.abs(r["d"]).max())
    assert r["W_cum"].sum() == p.N * p.n_sweeps


def test_delta_zero_keeps_d_zero():
    r = run(small(delta=0.0, s_q=1.0))
    assert np.all(r["d"] == 0)


def test_no_fights_without_noise_when_theta_positive():
    r = run(small(sigma=0.0, theta=0.5))
    assert np.all(r["frac_hh"] == 0)
    assert r["cost"].sum() == 0


def test_fight_cost_bookkeeping():
    p = small(sigma=50.0, C=2.5)
    r = run(p)
    assert r["cost"].sum() == pytest.approx(r["cum_cost"][-1])


def test_snapshot_times():
    p = small()
    r = run(p)
    np.testing.assert_array_equal(r["t_snap"], np.arange(0, p.n_sweeps + 1, p.snapshot_every))
    assert r["d_snap"].shape == (r["t_snap"].size, p.N)
    np.testing.assert_array_equal(r["t"], np.arange(p.record_every, p.n_sweeps + 1, p.record_every))


def test_scale_trick_equals_naive_decay():
    """The O(1) scale-factor decay must equal decaying every agent every contest.

    Replays one sweep with a naive implementation on the same random stream.
    """
    from model import _advance, _seed
    N, mu = 6, 0.3
    lam = (1 - mu) ** (1 / N)
    d0 = np.array([3.0, -1.0, 0.5, 2.0, -2.5, -2.0])

    q, cost = np.zeros(N), np.zeros(N)
    W, Wc, counts = np.zeros((N, N), np.int64), np.zeros((N, N), np.int64), np.zeros(3, np.int64)
    d = d0.copy()
    _seed(11)
    _advance(d, q, W, Wc, cost, counts, 1, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, lam, 1.0)

    # naive reference: same random stream, decay applied to every agent each contest
    from numba import njit

    _seed(11)

    @njit
    def naive(d, n):
        for _ in range(n):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N - 1)
            if j >= i:
                j += 1
            d *= lam
            g = d[i] - d[j]
            hi = g + np.random.standard_normal() > 0.0
            hj = -g + np.random.standard_normal() > 0.0
            if hi and hj:
                iw = np.random.random() < 1 / (1 + np.exp(-g))
            elif hi or hj:
                iw = hi
            else:
                iw = np.random.random() < 0.5
            w, l = (i, j) if iw else (j, i)
            d[w] += 1.0
            d[l] -= 1.0
        return d

    ref = naive(d0.copy(), N)
    np.testing.assert_allclose(d, ref, rtol=1e-12, atol=1e-12)
