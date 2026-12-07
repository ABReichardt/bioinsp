"""One default run end-to-end: simulate, save, and make all single-run figures.

    python run_example.py [--out-data data/example.npz] [--out figures] [--s-q 3] [--seed 1]
    python run_example.py --regimes   # also save three runs for animate.py --mode regimes

Uses the default Params except s_q (quality on, so the rank–quality panel
is informative). --regimes adds runs at scaled noise sigma*kappa/delta =
0.2 (low noise), 3 (crossover) and 30 (high noise), same seed and same s_q.
For the identical-agent runs used by the slides and GIFs:
    python run_example.py --s-q 0 --out-data data/identical.npz --out <dir> --regimes
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import plot
from model import Params, decay_rate, run, save_run

REGIMES = {"low_noise": 0.2, "crossover": 3.0, "high_noise": 30.0}  # sigma * kappa / delta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-data", default="data/example.npz")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--s-q", type=float, default=3.0)
    ap.add_argument("--sigma", type=float, default=Params.sigma)
    ap.add_argument("--mu", type=float, default=Params.mu)
    ap.add_argument("--N", type=int, default=Params.N)
    ap.add_argument("--n-sweeps", type=int, default=Params.n_sweeps)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--regimes", action="store_true",
                    help="also save low-noise/crossover/high-noise runs to data/regime_*.npz")
    a = ap.parse_args()

    p = Params(N=a.N, sigma=a.sigma, mu=a.mu, s_q=a.s_q, n_sweeps=a.n_sweeps, seed=a.seed)
    t = time.time()
    res = run(p)
    print(f"simulated {p.n_sweeps * p.N:,} contests in {time.time() - t:.2f} s")
    Path(a.out_data).parent.mkdir(parents=True, exist_ok=True)
    save_run(a.out_data, res)
    print(f"saved {a.out_data}")

    plot.set_style()
    out = Path(a.out)
    plot.fig_trajectories(p, res, out, "rank")
    plot.fig_timeseries(p, res, out)
    plot.fig_final(p, res, out)

    if a.regimes:
        base = p.replace(n_sweeps=20 * round(1 / p.mu), snapshot_every=2)
        for k, (name, x) in enumerate(REGIMES.items()):
            pr = base.replace(sigma=round(x * p.delta / decay_rate(p), 1))
            path = Path(a.out_data).with_name(f"regime_{k}_{name}.npz")
            save_run(str(path), run(pr))
            print(f"saved {path}  (sigma = {pr.sigma:g})")


if __name__ == "__main__":
    main()
