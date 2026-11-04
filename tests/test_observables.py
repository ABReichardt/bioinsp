"""Tests for observables on matrices / vectors with known answers."""
import numpy as np
import pytest
from scipy import stats

import observables as obs


def linear_W(n: int, wins: int = 3) -> np.ndarray:
    """Perfectly linear hierarchy: i beats every j > i."""
    return np.triu(np.full((n, n), wins), k=1)


@pytest.mark.parametrize("n", [3, 5, 10, 40])
def test_landau_perfectly_linear(n):
    h, hp, fu = obs.landau_h(linear_W(n))
    assert h == pytest.approx(1.0)
    assert hp == pytest.approx(1.0)
    assert fu == 0.0


def test_landau_all_ties_is_zero():
    n = 8
    W = np.ones((n, n)) - np.eye(n)  # every dyad 1:1
    h, hp, _ = obs.landau_h(W)
    assert h == pytest.approx(0.0)
    assert hp == pytest.approx(0.0)


def test_landau_cyclic_triad():
    W = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # 0>1>2>0
    h, _, _ = obs.landau_h(W)
    assert h == pytest.approx(0.0)


def test_de_vries_correction_counts_unknowns():
    n = 6
    W = linear_W(n)
    W[0, 1] = 0  # dyad (0, 1) never met
    h, hp, fu = obs.landau_h(W)
    assert fu == pytest.approx(1 / 15)
    assert hp == pytest.approx(h + 6 / (n**3 - n))


def test_de_vries_is_expectation_over_random_resolution():
    """h' equals the mean of h over all fair resolutions of the unknown dyads."""
    n = 7
    W = linear_W(n)
    unknown = [(0, 3), (2, 5), (1, 6)]
    for i, j in unknown:
        W[i, j] = 0
    hs = []
    for bits in range(2 ** len(unknown)):
        Wr = W.copy()
        for k, (i, j) in enumerate(unknown):
            Wr[i, j], Wr[j, i] = ((1, 0) if bits >> k & 1 else (0, 1))
        hs.append(obs.landau_h(Wr)[0])
    assert obs.landau_h(W)[1] == pytest.approx(np.mean(hs))


def test_triads():
    assert obs.triad_transitivity(linear_W(10)) == pytest.approx(1.0)
    cyc = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert obs.triad_transitivity(cyc) == pytest.approx(0.0)
    assert np.isnan(obs.triad_transitivity(np.zeros((4, 4))))


def test_triads_brute_force():
    rng = np.random.default_rng(1)
    n = 12
    W = rng.integers(0, 3, (n, n))
    np.fill_diagonal(W, 0)
    A = W > W.T
    trans = cyc = 0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                trio = [(i, j), (j, k), (i, k)]
                if not all(A[a, b] or A[b, a] for a, b in trio):
                    continue
                out = [A[x, [y for y in (i, j, k) if y != x]].sum() for x in (i, j, k)]
                if sorted(out) == [1, 1, 1]:
                    cyc += 1
                else:
                    trans += 1
    assert obs.triad_transitivity(W) == pytest.approx(trans / (trans + cyc))


def test_rank_correlations_match_scipy():
    rng = np.random.default_rng(2)
    a = rng.normal(size=60)
    b = a + rng.normal(size=60)
    b[:10] = np.round(b[:10])  # some ties
    a[5:15] = 0.0
    assert obs.kendall_tau(a, b) == pytest.approx(stats.kendalltau(a, b).statistic)
    assert obs.spearman(a, b) == pytest.approx(stats.spearmanr(a, b).statistic)
    assert obs.kendall_tau(a, a) == pytest.approx(1.0)
    assert obs.kendall_tau(a, -a) == pytest.approx(-1.0)
    assert np.isnan(obs.kendall_tau(np.zeros(5), a[:5]))


def test_rankdata_ties():
    np.testing.assert_allclose(obs.rankdata(np.array([3.0, 1.0, 3.0, 2.0])), [2.5, 0, 2.5, 1])


def test_davids_score_orders_linear_hierarchy():
    ds = obs.davids_score(linear_W(8))
    assert np.all(np.diff(ds) < 0)
    assert ds.sum() == pytest.approx(0.0)
