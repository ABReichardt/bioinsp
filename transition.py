"""Is the ordered/disordered change a true phase transition or a smooth crossover?

Three experiments, each saved to one .npz (figures: ``python plot.py fss|hysteresis|bistability``).
The control parameter is the scaled noise x = sigma * kappa / delta (kappa = -ln(1-mu)).

  fss          Finite-size scan. For each N and x: burn in, then record stationary time
               series of the order parameters. A phase transition shows up as a
               susceptibility peak chi = N Var(m) that grows with N (∝ N for a first-order
               transition, ∝ N^(γ/ν) for a continuous one) and an autocorrelation time
               that diverges at x_c (critical slowing down). A crossover gives
               N-independent curves, chi_max ~ N^0 and a finite relaxation time.
  hysteresis   Ramp x up then down, holding each value for T_hold sweeps. Bistability
               (first order) leaves a loop that survives as T_hold -> inf and grows with N;
               a crossover's loop is pure lag and shrinks ∝ 1/T_hold.
  bistability  Start the same parameters from a flat state (all d = 0) and from a perfect
               hierarchy. Coexisting phases keep the two runs apart; a single stable state
               makes them converge within a few memory times 1/kappa.

Order parameters (both macroscopic, i.e. defined by the distribution of d, not by ranks):
  S = std(d) / std_perfect      1 = perfect frozen hierarchy, ~0.3 at large noise
  E = 1 - 4 * (H–H fraction)    1 = no escalated fights, 0 = noise-driven play (H–H = 1/4)
Plus two resolution measures, computed from the exact contest-outcome probability:
  P_rand  P(higher-d agent wins) for a random pair       (what the group "knows" globally)
  P_adj   P(higher-d agent wins) for rank neighbours     (resolution of the full linear order)

    python transition.py fss         --out data/fss.npz
    python transition.py hysteresis  --out data/hysteresis.npz
    python transition.py bistability --out data/bistability.npz

Variant 1: "no gain" dove–dove contests (delta_dd = 0) with a hawk threshold theta > 0.
Without coin flips the flat state (all d = 0, everyone plays dove) can only be left
through noise-driven hawk moves, so it can be metastable. Two more experiments:

  escape       From a flat start at fixed sigma: time until one agent first reaches |d| >= theta
               (nucleation) and until the group is ordered (S > 1/2). Exponentially
               distributed escape times = memoryless nucleation out of a metastable state.
  nucleation   One run recorded every sweep around its escape (for the d_i(t) figure).

    python transition.py escape      --delta-dd 0 --theta 5 --out data/v1_escape.npz
    python transition.py nucleation  --delta-dd 0 --theta 5 --out data/v1_nucleation.npz
    python transition.py hysteresis  --delta-dd 0 --theta 5 --x-min 0.005 --x-max 10 --n-x 61 \
                                     --hold 0.5 1.5 5 15 50 --out data/v1_hysteresis.npz
    python transition.py bistability --delta-dd 0 --theta 5 --sigma 1 1.25 1.5 2.5 \
                                     --duration 100 --every 10 --out data/v1_bistability.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import expit, ndtr

import model  # numba kernels referenced as model.<name>: they pickle by reference for joblib
from model import Params, decay_rate, std_perfect

# ---------------------------------------------------------------------------
# Core driver: evolve a state with a given sigma and sample order parameters
# ---------------------------------------------------------------------------

N_PAIRS = 2000  # random pairs used to estimate P_rand per sample


def p_higher_wins(g: np.ndarray, sigma: float, theta: float, beta: float) -> np.ndarray:
    """Exact probability that the agent ahead by g >= 0 wins one contest (q = 0).

    Hawk probabilities a = Phi((g - theta)/sigma) (leader), b = Phi((-g - theta)/sigma);
    H–D: hawk wins, H–H: logistic(beta g), D–D: coin flip.
    """
    if sigma > 0:
        a, b = ndtr((g - theta) / sigma), ndtr((-g - theta) / sigma)
    else:
        a, b = (g > theta).astype(float), (-g > theta).astype(float)
    return a * (1 - b) + a * b * expit(beta * g) + 0.5 * (1 - a) * (1 - b)


class Sim:
    """Mutable simulation state for one agent group (wraps model._advance).

    Creating a Sim seeds numba's per-process RNG, so drive one Sim at a time per
    process (as the joblib workers do) for reproducible runs.
    """

    def __init__(self, p: Params, init: str = "flat"):
        self.p, N = p, p.N
        self.rng = np.random.default_rng(p.seed)
        model._seed(p.seed)
        if init == "flat":
            self.d = np.zeros(N)
        elif init == "ordered":  # perfect stationary hierarchy, random identities
            self.d = self.rng.permutation(np.linspace(2, -2, N) * p.delta / decay_rate(p))
        else:
            raise ValueError(init)
        self.q = np.zeros(N)
        self.W = np.zeros((N, N), dtype=np.int64)
        self.W_cum = np.zeros((N, N), dtype=np.int64)
        self.cost = np.zeros(N)
        self.counts = np.zeros(3, dtype=np.int64)
        self.lam = (1.0 - p.mu) ** (1.0 / N)
        self.s_perf = std_perfect(p)

    def advance(self, sigma: float, n_sweeps: int) -> None:
        p = self.p
        hh, hd, dd = p.steps
        model._advance(self.d, self.q, self.W, self.W_cum, self.cost, self.counts, n_sweeps, sigma,
                 p.theta, p.beta, hh, hd, dd, p.fight_loss, self.lam, p.C)

    def sample(self, sigma: float, n_sweeps: int, every: int, resolution: bool = True) -> dict[str, np.ndarray]:
        """Advance n_sweeps, sampling every ``every`` sweeps. E is measured over each interval."""
        p, N = self.p, self.p.N
        n = n_sweeps // every
        out = {k: np.empty(n) for k in ("S", "E", "P_rand", "P_adj")}
        for k in range(n):
            c0 = self.counts.copy()
            self.advance(sigma, every)
            dc = self.counts - c0
            out["S"][k] = self.d.std() / self.s_perf
            out["E"][k] = 1.0 - 4.0 * dc[0] / dc.sum()
            if resolution:
                i = self.rng.integers(0, N, N_PAIRS)
                j = (i + self.rng.integers(1, N, N_PAIRS)) % N
                out["P_rand"][k] = p_higher_wins(np.abs(self.d[i] - self.d[j]), sigma, p.theta, p.beta).mean()
                out["P_adj"][k] = p_higher_wins(np.diff(np.sort(self.d)), sigma, p.theta, p.beta).mean()
            else:
                out["P_rand"][k] = out["P_adj"][k] = np.nan
        return out


def sigma_of(x: float | np.ndarray, p: Params) -> float | np.ndarray:
    """Noise sigma for scaled noise x = sigma kappa / delta."""
    return x * p.delta / decay_rate(p)


def flat_growth_rate(sigma: float | np.ndarray, p: Params) -> float | np.ndarray:
    """Linear growth rate (per sweep) of one agent's d around the flat state, variant 1.

    With delta_dd = 0 an agent at small d = u among agents at 0 hawks with prob
    a = Phi((u - theta)/sigma); its opponent with b = Phi((-u - theta)/sigma). It plays
    ~2 contests per sweep, so du/dt = 2 delta (a - b) - kappa u ~ [4 delta phi(theta/sigma)/sigma - kappa] u.
    Positive: the flat state is linearly unstable (deterministic, fast hierarchy formation).
    """
    sigma = np.asarray(sigma, dtype=float)
    z = p.theta / sigma
    return 4.0 * p.delta * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) / sigma - decay_rate(p)


def spinodal_sigma(p: Params) -> float:
    """Noise level at which the flat state loses linear stability (variant 1, theta > 0)."""
    if p.theta <= 0:
        return 0.0
    return float(brentq(lambda s: flat_growth_rate(s, p), 0.05 * p.theta, p.theta))


def autocorr_time(y: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time (in samples), Sokal's automatic window."""
    y = y - y.mean()
    n = y.size
    if n < 4 or y.var() == 0:
        return np.nan
    f = np.fft.rfft(y, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 2.0 * np.cumsum(acf) - 1.0
    m = np.arange(n) < c * tau
    w = np.argmin(m) if not m.all() else n - 1
    return float(tau[w])


# ---------------------------------------------------------------------------
# Experiments (one worker call = one run)
# ---------------------------------------------------------------------------

def _fss_one(p: Params, x: float, burn: int, measure: int, every: int) -> dict:
    sim = Sim(p)
    s = sigma_of(x, p)
    sim.advance(s, burn)
    r = sim.sample(s, measure, every)
    out = {f"{k}_mean": r[k].mean() for k in r}
    out |= {f"{k}_var": r[k].var() for k in ("S", "E")}
    out |= {f"{k}_tau": autocorr_time(r[k]) * every for k in ("S", "E")}  # in sweeps
    out |= {"S_series": r["S"].astype(np.float32), "E_series": r["E"].astype(np.float32)}
    return out


def _hyst_one(p: Params, xs_up: np.ndarray, hold: int, burn: int) -> dict:
    sim = Sim(p)
    sim.advance(sigma_of(xs_up[0], p), burn)
    xs = np.concatenate([xs_up, xs_up[::-1]])
    S, E = np.empty(xs.size), np.empty(xs.size)
    every = max(1, hold // 10)
    for k, x in enumerate(xs):
        r = sim.sample(sigma_of(x, p), hold, every, resolution=False)
        S[k], E[k] = r["S"].mean(), r["E"].mean()
    n = xs_up.size
    return {"S_up": S[:n], "S_down": S[n:][::-1], "E_up": E[:n], "E_down": E[n:][::-1]}


def _bist_one(p: Params, x: float, init: str, n_sweeps: int, every: int) -> dict:
    sim = Sim(p, init)
    s = sigma_of(x, p)
    S0 = sim.d.std() / sim.s_perf
    r = sim.sample(s, n_sweeps, every, resolution=False)
    return {"S": np.concatenate([[S0], r["S"]])}


def _escape_one(p: Params, sigma: float, t_max: int, every: int) -> dict:
    """Flat start; first times (sweeps) of nucleation (max|d| >= theta) and escape (S > 1/2)."""
    sim = Sim(p)
    t_nuc, t = np.inf, 0
    while t < t_max:
        sim.advance(sigma, every)
        t += every
        if t_nuc == np.inf and np.abs(sim.d).max() >= p.theta:
            t_nuc = t
        if sim.d.std() / sim.s_perf > 0.5:
            return {"t_nuc": float(t_nuc), "t_esc": float(t)}
    return {"t_nuc": float(t_nuc), "t_esc": np.inf}


def _nucleation_one(p: Params, sigma: float, before: int, after: int, t_max: int) -> dict | None:
    """Run from flat until escape; return d(t) every sweep from ``before`` sweeps before the
    escape to ``after`` sweeps after it (None if no escape within t_max). If the escape
    comes before ``before`` sweeps, the window starts with the flat initial state (d = 0)."""
    sim = Sim(p)
    buf = np.zeros((before, p.N))  # ring buffer; zeros = the flat start at t <= 0
    for t in range(1, t_max + 1):
        sim.advance(sigma, 1)
        buf[t % before] = sim.d
        if sim.d.std() / sim.s_perf > 0.5:
            past = np.roll(buf, -(t % before) - 1, axis=0)       # oldest first, ends at t
            future = np.empty((after, p.N))
            for k in range(after):
                sim.advance(sigma, 1)
                future[k] = sim.d
            D = np.vstack([past, future])
            return {"d": D, "t": np.arange(t - before + 1, t + after + 1), "t_esc": t}
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _seeds(base: int, n: int) -> np.ndarray:
    return np.random.SeedSequence(base).generate_state(n).astype(np.int64)


def _parallel(jobs: list, n_jobs: int) -> list:
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=2)(jobs)
    print(f"{len(jobs)} runs in {time.time() - t:.1f} s")
    return res


def _stack(rows: list[dict], shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    return {k: np.stack([np.asarray(r[k]) for r in rows]).reshape(*shape, *np.shape(rows[0][k]))
            for k in rows[0]}


def _save(path: str, base: Params, config: dict, **arrays: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, base_params=base.to_json(), config=json.dumps(config))
    print(f"saved {path}")


def cmd_fss(a: argparse.Namespace, base: Params) -> None:
    Ns, xs, seeds = np.array(a.N), np.geomspace(a.x_min, a.x_max, a.n_x), _seeds(a.seed, a.seeds)
    k = decay_rate(base)
    burn, measure = int(round(a.burn / k)), int(round(a.measure / k))
    # biggest N first so the slow runs do not straggle at the end
    keys = [(i, j, s) for i in np.argsort(-Ns) for j in range(xs.size) for s in range(seeds.size)]
    jobs = [delayed(_fss_one)(base.replace(N=int(Ns[i]), seed=int(seeds[s])), xs[j], burn, measure, a.every)
            for i, j, s in keys]
    res = _parallel(jobs, a.jobs)
    rows = [None] * len(keys)
    for (i, j, s), r in zip(keys, res):
        rows[(i * xs.size + j) * seeds.size + s] = r
    data = _stack(rows, (Ns.size, xs.size, seeds.size))
    _save(a.out, base, dict(burn_sweeps=burn, measure_sweeps=measure, every=a.every),
          N=Ns, x=xs, seeds=seeds, **data)


def cmd_hysteresis(a: argparse.Namespace, base: Params) -> None:
    Ns, holds, seeds = np.array(a.N), np.array(a.hold), _seeds(a.seed, a.seeds)
    xs = np.geomspace(a.x_min, a.x_max, a.n_x)
    k = decay_rate(base)
    hold_sw = np.maximum(1, np.round(holds / k)).astype(int)
    burn = int(round(a.burn / k))
    keys = [(i, h, s) for i in range(Ns.size) for h in np.argsort(-hold_sw) for s in range(seeds.size)]
    jobs = [delayed(_hyst_one)(base.replace(N=int(Ns[i]), seed=int(seeds[s])), xs, int(hold_sw[h]), burn)
            for i, h, s in keys]
    res = _parallel(jobs, a.jobs)
    rows = [None] * len(keys)
    for (i, h, s), r in zip(keys, res):
        rows[(i * holds.size + h) * seeds.size + s] = r
    data = _stack(rows, (Ns.size, holds.size, seeds.size))
    _save(a.out, base, dict(burn_sweeps=burn, hold_sweeps=hold_sw.tolist()),
          N=Ns, hold=holds, x=xs, seeds=seeds, **data)


def cmd_bistability(a: argparse.Namespace, base: Params) -> None:
    xs = np.array(a.x) if a.sigma is None else np.array(a.sigma) * decay_rate(base) / base.delta
    Ns, seeds = np.array(a.N), _seeds(a.seed, a.seeds)
    inits = ["flat", "ordered"]
    n_sweeps = int(round(a.duration / decay_rate(base)))
    keys = [(i, j, m, s) for i in range(Ns.size) for j in range(xs.size)
            for m in range(2) for s in range(seeds.size)]
    jobs = [delayed(_bist_one)(base.replace(N=int(Ns[i]), seed=int(seeds[s])), xs[j], inits[m],
                               n_sweeps, a.every) for i, j, m, s in keys]
    data = _stack(_parallel(jobs, a.jobs), (Ns.size, xs.size, 2, seeds.size))
    t = np.arange(data["S"].shape[-1]) * a.every
    _save(a.out, base, dict(inits=inits), N=Ns, x=xs, seeds=seeds, t=t, **data)


def cmd_escape(a: argparse.Namespace, base: Params) -> None:
    Ns, sig, seeds = np.array(a.N), np.array(a.sigma), _seeds(a.seed, a.seeds)
    t_max = int(round(a.t_max / decay_rate(base)))
    keys = [(i, j, s) for i in np.argsort(-Ns) for j in range(sig.size) for s in range(seeds.size)]
    jobs = [delayed(_escape_one)(base.replace(N=int(Ns[i]), seed=int(seeds[s])), sig[j], t_max, a.every)
            for i, j, s in keys]
    res = _parallel(jobs, a.jobs)
    rows = [None] * len(keys)
    for (i, j, s), r in zip(keys, res):
        rows[(i * sig.size + j) * seeds.size + s] = r
    data = _stack(rows, (Ns.size, sig.size, seeds.size))
    _save(a.out, base, dict(t_max_sweeps=t_max, every=a.every, sigma_spinodal=spinodal_sigma(base)),
          N=Ns, sigma=sig, seeds=seeds, **data)


def cmd_nucleation(a: argparse.Namespace, base: Params) -> None:
    p = base.replace(N=a.N[0])
    for seed in _seeds(a.seed, 64):
        r = _nucleation_one(p.replace(seed=int(seed)), a.sigma[0], a.before, a.after,
                            int(round(a.t_max / decay_rate(base))))
        if r is not None:
            break
    else:
        raise SystemExit("no escape in 64 seeds; raise --sigma or --t-max")
    _save(a.out, p.replace(seed=int(seed)), dict(sigma=a.sigma[0], t_esc=int(r["t_esc"]),
                                                  sigma_spinodal=spinodal_sigma(base)), d=r["d"], t=r["t"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, out: str, Ns: list[int], seeds: int) -> None:
        sp.add_argument("--out", default=out)
        sp.add_argument("--N", type=int, nargs="+", default=Ns)
        sp.add_argument("--seeds", type=int, default=seeds)
        sp.add_argument("--seed", type=int, default=0, help="base seed")
        sp.add_argument("--mu", type=float, default=Params.mu)
        sp.add_argument("--theta", type=float, default=Params.theta)
        sp.add_argument("--beta", type=float, default=Params.beta)
        sp.add_argument("--delta-dd", type=float, default=None,
                        help="step after D–D contests (default: delta, i.e. coin flip; 0 = no gain)")
        sp.add_argument("--jobs", type=int, default=8, help="parallel workers (default 8)")

    sp = sub.add_parser("fss", help="finite-size scan over (N, x)")
    common(sp, "data/fss.npz", [25, 50, 100, 200, 400, 800, 1600], 8)
    sp.add_argument("--x-min", type=float, default=0.25)
    sp.add_argument("--x-max", type=float, default=40.0)
    sp.add_argument("--n-x", type=int, default=25)
    sp.add_argument("--burn", type=float, default=10.0, help="burn-in, in memory times 1/kappa")
    sp.add_argument("--measure", type=float, default=100.0, help="measurement, in memory times 1/kappa")
    sp.add_argument("--every", type=int, default=5, help="sampling interval (sweeps)")

    sp = sub.add_parser("hysteresis", help="slow up/down ramps of x at several hold times")
    common(sp, "data/hysteresis.npz", [50, 200, 800], 8)
    sp.add_argument("--x-min", type=float, default=0.25)
    sp.add_argument("--x-max", type=float, default=40.0)
    sp.add_argument("--n-x", type=int, default=25)
    sp.add_argument("--hold", type=float, nargs="+", default=[0.05, 0.15, 0.5, 1.5, 5.0, 15.0],
                    help="time per x value, in memory times 1/kappa")
    sp.add_argument("--burn", type=float, default=10.0)

    sp = sub.add_parser("bistability", help="flat vs perfect-hierarchy starts")
    common(sp, "data/bistability.npz", [50, 800], 8)
    sp.add_argument("--x", type=float, nargs="+", default=[1.0, 2.0, 3.0, 6.0])
    sp.add_argument("--sigma", type=float, nargs="+", default=None, help="give sigma values instead of x")
    sp.add_argument("--duration", type=float, default=12.0, help="in memory times 1/kappa")
    sp.add_argument("--every", type=int, default=2)

    sp = sub.add_parser("escape", help="escape times from the flat state (variant 1)")
    common(sp, "data/v1_escape.npz", [25, 50, 100, 200, 400, 800, 1600], 32)
    sp.add_argument("--sigma", type=float, nargs="+",
                    default=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.5, 3.0])
    sp.add_argument("--t-max", type=float, default=300.0, help="in memory times 1/kappa")
    sp.add_argument("--every", type=int, default=5)

    sp = sub.add_parser("nucleation", help="one escape recorded every sweep (variant 1)")
    common(sp, "data/v1_nucleation.npz", [200], 1)
    sp.add_argument("--sigma", type=float, nargs=1, default=[1.25])
    sp.add_argument("--before", type=int, default=400, help="sweeps kept before the escape")
    sp.add_argument("--after", type=int, default=250, help="sweeps recorded after the escape")
    sp.add_argument("--t-max", type=float, default=1000.0, help="in memory times 1/kappa")

    a = ap.parse_args()
    base = Params(mu=a.mu, theta=a.theta, beta=a.beta, delta_dd=a.delta_dd, n_sweeps=0, snapshot_every=0)
    {"fss": cmd_fss, "hysteresis": cmd_hysteresis, "bistability": cmd_bistability,
     "escape": cmd_escape, "nucleation": cmd_nucleation}[a.cmd](a, base)


if __name__ == "__main__":
    # Run from the importable module so joblib pickles the workers by reference
    # (functions defined in __main__ are pickled by value, which breaks on scipy ufuncs).
    import transition
    transition.main()
