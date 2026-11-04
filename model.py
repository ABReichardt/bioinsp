"""Hawk–dove contest model that self-organises into dominance hierarchies.

One contest: a random pair (i, j) perceives the dominance gap with noise,
each plays HAWK if its perceived advantage exceeds theta, else DOVE.
  H–D: hawk wins.  D–D: coin flip.  H–H: fight, logistic in (d + q) gap.
Winner d += step, loser d -= step (+ optional extra fight loss).
Forgetting d <- (1 - mu) d per sweep (1 sweep = N contests).

Forgetting is applied continuously: every contest multiplies all d by
lam = (1 - mu)^(1/N), which compounds to exactly (1 - mu) per sweep. Rather
than touching all N agents each contest, we store d = scale * x and only
update the scalar ``scale`` (O(1) per contest); the scale is folded back into
the array once per sweep (O(N) per N contests), so ``scale`` stays >= 1 - mu
and there is no precision loss. This is exact and avoids the saw-tooth that a
once-per-sweep decay would produce.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from math import gcd

import numpy as np
from numba import njit

import observables as obs


@dataclass(frozen=True)
class Params:
    """Model and recording parameters. All times are in sweeps."""

    N: int = 50                 # group size
    sigma: float = 2.0          # perception noise std
    theta: float = 0.0          # hawk threshold on perceived gap
    beta: float = 1.0           # fight-outcome steepness
    delta: float = 1.0          # winner/loser step (default for all outcomes)
    delta_hh: float | None = None  # step after H–H fights   (None -> delta)
    delta_hd: float | None = None  # step after H–D contests (None -> delta)
    delta_dd: float | None = None  # step after D–D coin flips (None -> delta)
    fight_loss: float = 0.0     # extra d loss for the H–H loser (0 = C is bookkeeping only)
    mu: float = 0.01            # forgetting rate per sweep, 0 <= mu < 1
    C: float = 1.0              # cost paid by the H–H loser (tracked only)
    s_q: float = 0.0            # std of intrinsic quality q (0 = no quality)
    n_sweeps: int = 5000
    seed: int = 0
    record_every: int = 5       # time-series observables
    linearity_every: int = 100  # h', triads; also the win-matrix window length
    snapshot_every: int = 10    # full d vector; 0 = off

    def __post_init__(self) -> None:
        if self.N < 2:
            raise ValueError("N must be >= 2")
        if not 0.0 <= self.mu < 1.0:
            raise ValueError("mu must be in [0, 1)")
        if self.record_every < 1 or self.linearity_every < 1 or self.snapshot_every < 0:
            raise ValueError("recording intervals must be positive (snapshot_every >= 0)")

    @property
    def steps(self) -> tuple[float, float, float]:
        """(delta_hh, delta_hd, delta_dd) with None resolved to delta."""
        pick = lambda v: self.delta if v is None else v  # noqa: E731
        return pick(self.delta_hh), pick(self.delta_hd), pick(self.delta_dd)

    def replace(self, **changes) -> "Params":
        return dataclasses.replace(self, **changes)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "Params":
        return cls(**json.loads(s))


# --------------------------------------------------------------------------
# numba core
# --------------------------------------------------------------------------

@njit(cache=True)
def _seed(seed: int) -> None:
    """Seed numba's internal (per-process) Mersenne Twister."""
    np.random.seed(seed)


@njit(cache=True)
def _assessed_gap(d: np.ndarray, scale: float, i: int, j: int) -> float:
    """Noise-free gap d_i - d_j that agent i assesses.

    Single place where 'what an agent knows' is defined: a pairwise-memory
    variant (agents use a memory matrix m_ij instead of global d) would
    replace this function and pass its own state.
    """
    return scale * (d[i] - d[j])


@njit(cache=True)
def _advance(d, q, W, W_cum, cost, counts, n_sweeps, sigma, theta, beta,
             step_hh, step_hd, step_dd, fight_loss, lam, C):
    """Run ``n_sweeps`` sweeps of N contests in place.

    Arrays modified in place: d (dominance; exact at sweep boundaries),
    W / W_cum (win matrices, window / cumulative), cost (per-agent fight cost),
    counts (cumulative number of [H–H, H–D, D–D] contests).
    """
    N = d.size
    for _ in range(n_sweeps):
        scale = 1.0  # true dominance = scale * d during the sweep
        for _ in range(N):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N - 1)
            if j >= i:
                j += 1
            scale *= lam
            gap_i = _assessed_gap(d, scale, i, j)
            gap_j = _assessed_gap(d, scale, j, i)
            hawk_i = gap_i + sigma * np.random.standard_normal() > theta
            hawk_j = gap_j + sigma * np.random.standard_normal() > theta
            fight = hawk_i and hawk_j
            if fight:
                true_gap = scale * (d[i] - d[j]) + q[i] - q[j]
                i_wins = np.random.random() < 1.0 / (1.0 + np.exp(-beta * true_gap))
                step = step_hh
                counts[0] += 1
            elif hawk_i or hawk_j:
                i_wins = hawk_i
                step = step_hd
                counts[1] += 1
            else:
                i_wins = np.random.random() < 0.5
                step = step_dd
                counts[2] += 1
            if i_wins:
                w, l = i, j
            else:
                w, l = j, i
            d[w] += step / scale
            if fight:
                d[l] -= (step + fight_loss) / scale
                cost[l] += C
            else:
                d[l] -= step / scale
            W[w, l] += 1
            W_cum[w, l] += 1
        for k in range(N):  # fold the decay back into d
            d[k] *= scale


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(p: Params) -> dict[str, np.ndarray]:
    """Simulate one realisation and return all recorded observables.

    Keys (times in sweeps):
      t, std_d, frac_hh, frac_hd, frac_dd, cum_cost, tau, rho_q   (every record_every)
      t_lin, h, h_prime, transitivity, frac_unknown, rho_ds_q     (every linearity_every,
                                                                   on the window's win matrix)
      t_snap, d_snap, cost_snap                                   (every snapshot_every, incl. t=0)
      d, q, W_cum, cost                                           (final state)
      params                                                      (JSON string)
    """
    N = p.N
    rng = np.random.default_rng(p.seed)
    q = rng.normal(0.0, p.s_q, N) if p.s_q > 0 else np.zeros(N)
    d = np.zeros(N)
    W = np.zeros((N, N), dtype=np.int64)
    W_cum = np.zeros((N, N), dtype=np.int64)
    cost = np.zeros(N)
    counts = np.zeros(3, dtype=np.int64)
    lam = (1.0 - p.mu) ** (1.0 / N)
    step_hh, step_hd, step_dd = p.steps
    _seed(p.seed)

    intervals = [p.record_every, p.linearity_every] + ([p.snapshot_every] if p.snapshot_every else [])
    chunk = intervals[0]
    for v in intervals[1:]:
        chunk = gcd(chunk, v)

    rec: dict[str, list] = {k: [] for k in
                            ("t", "std_d", "frac_hh", "frac_hd", "frac_dd", "cum_cost", "tau", "rho_q")}
    lin: dict[str, list] = {k: [] for k in
                            ("t_lin", "h", "h_prime", "transitivity", "frac_unknown", "rho_ds_q")}
    snap_t, snap_d, snap_c = [0], [d.copy()], [cost.copy()]
    has_q = p.s_q > 0
    d_prev = d.copy()
    counts_prev = counts.copy()

    for c in range(1, p.n_sweeps // chunk + 1):
        _advance(d, q, W, W_cum, cost, counts, chunk, p.sigma, p.theta, p.beta,
                 step_hh, step_hd, step_dd, p.fight_loss, lam, p.C)
        t = c * chunk
        if t % p.record_every == 0:
            n_win = (counts - counts_prev).astype(np.float64)
            n_win /= n_win.sum()
            rec["t"].append(t)
            rec["std_d"].append(d.std())
            rec["frac_hh"].append(n_win[0])
            rec["frac_hd"].append(n_win[1])
            rec["frac_dd"].append(n_win[2])
            rec["cum_cost"].append(p.C * counts[0])
            rec["tau"].append(obs.kendall_tau(d_prev, d))
            rec["rho_q"].append(obs.spearman(d, q) if has_q else np.nan)
            d_prev[:] = d
            counts_prev[:] = counts
        if t % p.linearity_every == 0:
            h, hp, fu = obs.landau_h(W)
            lin["t_lin"].append(t)
            lin["h"].append(h)
            lin["h_prime"].append(hp)
            lin["frac_unknown"].append(fu)
            lin["transitivity"].append(obs.triad_transitivity(W))
            lin["rho_ds_q"].append(obs.spearman(obs.davids_score(W), q) if has_q else np.nan)
            W[:] = 0
        if p.snapshot_every and t % p.snapshot_every == 0:
            snap_t.append(t)
            snap_d.append(d.copy())
            snap_c.append(cost.copy())

    out: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in {**rec, **lin}.items()}
    if p.snapshot_every:
        out.update(t_snap=np.asarray(snap_t), d_snap=np.asarray(snap_d), cost_snap=np.asarray(snap_c))
    out.update(d=d, q=q, W_cum=W_cum, cost=cost, params=np.asarray(p.to_json()))
    return out


# --------------------------------------------------------------------------
# Reference scales (used to normalise the order parameter)
# --------------------------------------------------------------------------

def decay_rate(p: Params) -> float:
    """Continuous forgetting rate kappa = -ln(1 - mu) per sweep (~mu for small mu)."""
    return -np.log1p(-p.mu)


def std_null(p: Params) -> float:
    """Stationary std(d) without any hierarchy (pure ±delta random walk).

    Each agent gets ~2 kicks of ±delta per sweep and decays at rate kappa:
    Var = delta^2 / kappa.
    """
    return np.inf if p.mu == 0 else p.delta / np.sqrt(decay_rate(p))


def std_perfect(p: Params) -> float:
    """Stationary std(d) of a perfectly linear, frozen hierarchy.

    Rank-r agent wins a fraction p_r = (N-1-r)/(N-1) of ~2 contests per sweep,
    so d_r = 2 delta (2 p_r - 1) / kappa: uniform on [-2delta/kappa, 2delta/kappa].
    """
    if p.mu == 0:
        return np.inf
    return 2.0 * p.delta / decay_rate(p) * np.sqrt((p.N + 1) / (3.0 * (p.N - 1)))


def neighbour_gap(p: Params) -> float:
    """Gap between adjacent ranks in the perfect hierarchy: 4 delta / (kappa (N-1))."""
    return np.inf if p.mu == 0 else 4.0 * p.delta / (decay_rate(p) * (p.N - 1))


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def save_run(path: str, res: dict[str, np.ndarray]) -> None:
    """Save a run() result to a compressed .npz (params stored as JSON)."""
    np.savez_compressed(path, **res)


def load_run(path: str) -> tuple[Params, dict[str, np.ndarray]]:
    """Load a saved run; returns (params, arrays)."""
    with np.load(path) as f:
        res = {k: f[k] for k in f.files}
    return Params.from_json(str(res.pop("params"))), res
