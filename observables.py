"""Observables for dominance hierarchies.

Rank statistics (Spearman, Kendall tau-b) and win-matrix statistics
(Landau's h / de Vries' h', triad transitivity, David's score).

Win-matrix convention: ``W[i, j]`` = number of contests i won against j.
"""
from __future__ import annotations

import numpy as np
from numba import njit


# --------------------------------------------------------------------------
# Rank correlations
# --------------------------------------------------------------------------

@njit(cache=True)
def rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks 0..n-1 of ``x`` (ascending); ties get their average rank."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


@njit(cache=True)
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if den == 0.0:
        return np.nan
    return (a * b).sum() / den


@njit(cache=True)
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (NaN if either input is constant)."""
    return _pearson(rankdata(a), rankdata(b))


@njit(cache=True)
def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall tau-b between two score vectors, O(n^2). NaN if a vector is constant.

    Used for rank stability: tau between the dominance vectors at two times
    equals tau between the corresponding rankings.
    """
    n = a.size
    conc = 0
    disc = 0
    ties_a = 0
    ties_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0.0 and db == 0.0:
                continue  # tied in both: counts in neither n1 nor n2 excess
            if da == 0.0:
                ties_a += 1
            elif db == 0.0:
                ties_b += 1
            elif (da > 0.0) == (db > 0.0):
                conc += 1
            else:
                disc += 1
    n_a = conc + disc + ties_b  # pairs not tied in a
    n_b = conc + disc + ties_a  # pairs not tied in b
    if n_a == 0 or n_b == 0:
        return np.nan
    return (conc - disc) / np.sqrt(float(n_a) * float(n_b))


# --------------------------------------------------------------------------
# Win-matrix statistics
# --------------------------------------------------------------------------

def dominance_matrix(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dyadic dominance from a win matrix.

    Returns
    -------
    P : float array, P[i, j] = 1 if i beat j more often than the reverse,
        0.5 for ties *and* unknown (never-met) dyads, 0 otherwise. Diagonal 0.
    unknown : bool array, True where the dyad never interacted (off-diagonal).
    """
    W = np.asarray(W, dtype=np.float64)
    Wt = W.T
    P = np.where(W > Wt, 1.0, np.where(W < Wt, 0.0, 0.5))
    unknown = (W + Wt) == 0
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(unknown, False)
    return P, unknown


def landau_h(W: np.ndarray) -> tuple[float, float, float]:
    """Landau's linearity index h and de Vries' (1995) corrected h'.

    h = 12/(n^3 - n) * sum_i (V_i - (n-1)/2)^2, with V_i = row sums of the
    dominance matrix (ties and unknown dyads scored 1/2).
    h' = h + 6 u / (n^3 - n), u = number of unknown dyads; this is the
    expectation of h when unknown dyads are resolved by fair coin flips.

    Returns (h, h_prime, fraction_of_dyads_unknown).
    """
    n = W.shape[0]
    P, unknown = dominance_matrix(W)
    V = P.sum(axis=1)
    norm = n**3 - n
    h = 12.0 / norm * ((V - (n - 1) / 2.0) ** 2).sum()
    u = unknown.sum() / 2  # each dyad counted twice
    h_prime = h + 6.0 * u / norm
    return float(h), float(h_prime), float(u / (n * (n - 1) / 2))


def triad_transitivity(W: np.ndarray) -> float:
    """Fraction of transitive triads among triads whose three dyads are all
    strictly decided (ties/unknowns excluded). Random expectation is 0.75.

    Uses matrix algebra instead of an explicit O(n^3) loop:
    cyclic triads = trace(A^3)/3 for the strict dominance digraph A, and
    fully decided triads = trace(B^3)/6 for the undirected graph B = A + A^T.
    """
    W = np.asarray(W, dtype=np.float64)
    A = (W > W.T).astype(np.float64)
    B = A + A.T
    n_triads = np.einsum("ij,ji->", B @ B, B) / 6.0
    if n_triads == 0:
        return np.nan
    n_cyclic = np.einsum("ij,ji->", A @ A, A) / 3.0
    return float(1.0 - n_cyclic / n_triads)


def davids_score(W: np.ndarray) -> np.ndarray:
    """David's score from dyadic win proportions P_ij = W_ij / (W_ij + W_ji).

    DS_i = w_i + w2_i - l_i - l2_i, where w = P.sum(1), w2 = P @ w,
    l = P.T.sum(1), l2 = P.T @ l. Dyads that never met contribute 0.
    """
    W = np.asarray(W, dtype=np.float64)
    tot = W + W.T
    P = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    w = P.sum(axis=1)
    l = P.sum(axis=0)
    return w + P @ w - l - P.T @ l
