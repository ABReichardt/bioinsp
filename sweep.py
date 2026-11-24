"""Parameter sweeps, parallel over (point, seed), saved to .npz.

Each run is reduced to stationary averages (mean over the last ``--stat-frac``
of the run); arrays have shape (*grid_shape, n_seeds).

    python sweep.py phase   --out data/phase.npz
    python sweep.py scaling --out data/scaling.npz
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from model import Params, run, std_null, std_perfect

# stationary observables stored per run
KEYS = ("std_d", "order", "std_ratio_null", "frac_hh", "tau", "rho_q",
        "h", "h_prime", "transitivity", "frac_unknown", "rho_ds_q")


def summarize(p: Params, res: dict[str, np.ndarray], stat_frac: float = 0.5) -> dict[str, float]:
    """Stationary averages of a run over its last ``stat_frac`` fraction.

    order = std(d) / std_perfect (1 = perfect frozen hierarchy);
    std_ratio_null = std(d) / std_null (1 = no hierarchy, pure random walk).
    """
    t0 = (1.0 - stat_frac) * p.n_sweeps
    m, ml = res["t"] > t0, res["t_lin"] > t0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices (e.g. rho_q when s_q=0)
        out = {k: float(np.nanmean(res[k][m])) for k in ("std_d", "frac_hh", "tau", "rho_q")}
        out |= {k: float(np.nanmean(res[k][ml]))
                for k in ("h", "h_prime", "transitivity", "frac_unknown", "rho_ds_q")}
    out["order"] = out["std_d"] / std_perfect(p)
    out["std_ratio_null"] = out["std_d"] / std_null(p)
    return out


def _run_one(p: Params, stat_frac: float) -> dict[str, float]:
    return summarize(p, run(p), stat_frac)


def run_points(points: list[Params], stat_frac: float, n_jobs: int) -> dict[str, np.ndarray]:
    """Run all points in parallel; returns {key: flat array in input order}."""
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_run_one)(p, stat_frac) for p in points)
    return {k: np.array([r[k] for r in rows]) for k in KEYS}


def seeds_for(base_seed: int, n: int) -> np.ndarray:
    """n independent 32-bit seeds derived from one base seed."""
    return np.random.SeedSequence(base_seed).generate_state(n).astype(np.int64)


def n_sweeps_for(mu: float, min_sweeps: int, forget_times: float) -> int:
    """Run length: ``forget_times`` memory times 1/mu, at least ``min_sweeps``."""
    return int(max(min_sweeps, np.ceil(forget_times / mu / 100) * 100))


def linearity_window(N: int, contests_per_dyad: float = 5.0) -> int:
    """Win-matrix window (sweeps, multiple of 5, >= 100) giving ~contests_per_dyad
    expected contests per dyad: a dyad meets 2/(N-1) times per sweep."""
    return int(max(100, np.ceil(contests_per_dyad * (N - 1) / 2 / 5) * 5))


def _save(path: str, axes: dict[str, np.ndarray], data: dict[str, np.ndarray],
          base: Params, config: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **axes, **data, base_params=base.to_json(),
                        config=json.dumps(config), axes=json.dumps(list(axes)))
    print(f"saved {path}")


def cmd_phase(a: argparse.Namespace) -> None:
    """Grid over (mu, sigma) at fixed N."""
    base = Params(N=a.N, theta=a.theta, beta=a.beta, s_q=a.s_q, snapshot_every=0,
                  linearity_every=linearity_window(a.N))
    mus = np.geomspace(a.mu_min, a.mu_max, a.n_mu)
    sigmas = np.geomspace(a.sigma_min, a.sigma_max, a.n_sigma)
    seeds = seeds_for(a.seed, mus.size * sigmas.size * a.seeds)
    pts = []
    for mu in mus:
        n_sw = n_sweeps_for(mu, a.min_sweeps, a.forget_times)
        for s in sigmas:
            for _ in range(a.seeds):
                pts.append(base.replace(mu=float(mu), sigma=float(s), n_sweeps=n_sw,
                                        seed=int(seeds[len(pts)])))
    t = time.time()
    flat = run_points(pts, a.stat_frac, a.jobs)
    print(f"{len(pts)} runs in {time.time() - t:.1f} s")
    shape = (mus.size, sigmas.size, a.seeds)
    _save(a.out, {"mu": mus, "sigma": sigmas}, {k: v.reshape(shape) for k, v in flat.items()},
          base, vars(a) | {"func": None})


def cmd_scaling(a: argparse.Namespace) -> None:
    """Group-size scaling: grid over (N, sigma) at fixed mu."""
    Ns = np.array(a.Ns, dtype=int)
    sigmas = np.array(a.sigmas, dtype=float)
    seeds = seeds_for(a.seed, Ns.size * sigmas.size * a.seeds)
    pts = []
    for N in Ns:
        lin = linearity_window(int(N))
        n_sw = max(n_sweeps_for(a.mu, a.min_sweeps, a.forget_times), 10 * lin)
        for s in sigmas:
            for _ in range(a.seeds):
                pts.append(Params(N=int(N), mu=a.mu, sigma=float(s), theta=a.theta, beta=a.beta,
                                  s_q=a.s_q, seed=int(seeds[len(pts)]), n_sweeps=n_sw,
                                  linearity_every=lin, snapshot_every=0))
    t = time.time()
    flat = run_points(pts, a.stat_frac, a.jobs)
    print(f"{len(pts)} runs in {time.time() - t:.1f} s")
    shape = (Ns.size, sigmas.size, a.seeds)
    base = Params(mu=a.mu, theta=a.theta, beta=a.beta, s_q=a.s_q)
    _save(a.out, {"N": Ns, "sigma": sigmas}, {k: v.reshape(shape) for k, v in flat.items()},
          base, vars(a) | {"func": None})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, out: str) -> None:
        sp.add_argument("--out", default=out)
        sp.add_argument("--seeds", type=int, default=10, help="seeds per grid point")
        sp.add_argument("--seed", type=int, default=12345, help="base seed")
        sp.add_argument("--theta", type=float, default=0.0)
        sp.add_argument("--beta", type=float, default=1.0)
        sp.add_argument("--s-q", type=float, default=0.0)
        sp.add_argument("--min-sweeps", type=int, default=2000)
        sp.add_argument("--forget-times", type=float, default=20.0,
                        help="run length in units of 1/mu (memory time)")
        sp.add_argument("--stat-frac", type=float, default=0.5,
                        help="stationary average over this last fraction of the run")
        sp.add_argument("--jobs", type=int, default=8, help="parallel workers (default 8)")

    sp = sub.add_parser("phase", help="(mu, sigma) phase diagram")
    common(sp, "data/phase.npz")
    sp.add_argument("--N", type=int, default=50)
    sp.add_argument("--mu-min", type=float, default=1e-3)
    sp.add_argument("--mu-max", type=float, default=0.9)
    sp.add_argument("--n-mu", type=int, default=19)
    sp.add_argument("--sigma-min", type=float, default=0.1)
    sp.add_argument("--sigma-max", type=float, default=1e4)
    sp.add_argument("--n-sigma", type=int, default=25)
    sp.set_defaults(func=cmd_phase)

    sp = sub.add_parser("scaling", help="group-size scaling")
    common(sp, "data/scaling.npz")
    sp.add_argument("--mu", type=float, default=0.01)
    sp.add_argument("--Ns", type=int, nargs="+", default=[10, 20, 50, 100, 200, 500])
    sp.add_argument("--sigmas", type=float, nargs="+", default=[2.0, 100.0, 300.0, 1000.0])
    sp.set_defaults(func=cmd_scaling)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
