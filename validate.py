"""Validation checks and timing benchmark; prints a markdown report.

    python validate.py [--out data/validation.md] [--seeds 5]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from joblib import Parallel, delayed

import observables as obs
from model import Params, _advance, _seed, run
from sweep import summarize


def _stat(p: Params) -> dict[str, float]:
    return summarize(p, run(p))


def _mean_over_seeds(p: Params, seeds: int) -> dict[str, float]:
    rows = Parallel(n_jobs=-1)(delayed(_stat)(p.replace(seed=s)) for s in range(seeds))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (rho_q when s_q=0)
        return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def check_forgetting(seeds: int) -> list[str]:
    lines = ["### 1. Forgetting: large μ → no hierarchy, small μ → strong hierarchy",
             f"N=50, σ=2, θ=0, mean of {seeds} seeds. std_null = random-walk std (no hierarchy); "
             "random-tournament h ≈ 3/(N+1) = 0.06.", "",
             "| μ | std(d)/std_null | std(d)/std_perfect | Landau h′ | Kendall τ (Δt=5) | H–H fraction |",
             "|---|---|---|---|---|---|"]
    for mu in (0.001, 0.01, 0.1, 0.5, 0.9):
        p = Params(mu=mu, n_sweeps=int(max(2000, 20 / mu)), snapshot_every=0)
        s = _mean_over_seeds(p, seeds)
        lines.append(f"| {mu:g} | {s['std_ratio_null']:.2f} | {s['order']:.2f} | {s['h_prime']:.3f} "
                     f"| {s['tau']:.3f} | {s['frac_hh']:.4f} |")
    return lines


def check_noise(seeds: int) -> list[str]:
    lines = ["### 2. Small σ with θ > 0: fights die out once the hierarchy forms",
             f"N=50, μ=0.01, θ=0.5, mean of {seeds} seeds. 'early' = first 5 sweeps, "
             "'late' = stationary (last 50%).", "",
             "| σ | H–H early | H–H late | late/early |", "|---|---|---|---|"]
    for sigma in (0.0, 0.25, 1.0, 4.0):
        early, late = [], []
        for s in range(seeds):
            r = run(Params(sigma=sigma, theta=0.5, seed=s, record_every=1, snapshot_every=0))
            early.append(r["frac_hh"][:5].mean())
            late.append(r["frac_hh"][r["t"] > 2500].mean())
        e, l = np.mean(early), np.mean(late)
        ratio = f"{l / e:.3f}" if e > 0 else "–"
        lines.append(f"| {sigma:g} | {e:.4f} | {l:.5f} | {ratio} |")
    lines.append("")
    lines.append("With σ = 0 and θ > 0 an H–H contest is impossible (Δ̂_j = −Δ̂_i, both must exceed θ), "
                 "so the escalation rate is exactly 0 from the start, not only after formation.")
    return lines


def check_quality(seeds: int) -> list[str]:
    lines = ["### 3. δ = 0, s_q > 0: rank determined purely by quality",
             "With δ = 0, d ≡ 0, so agents are ranked by David's score of the cumulative win matrix. "
             f"N=50, σ=1, θ=0, s_q=1, β=1, mean of {seeds} seeds.", "",
             "| sweeps | max abs d | Spearman ρ(David's score, q) |", "|---|---|---|"]
    for n_sw in (100, 1000, 10000):
        rho, dmax = [], []
        for s in range(seeds):
            r = run(Params(delta=0.0, s_q=1.0, sigma=1.0, n_sweeps=n_sw, seed=s, snapshot_every=0,
                           linearity_every=n_sw))
            rho.append(obs.spearman(obs.davids_score(r["W_cum"]), r["q"]))
            dmax.append(np.abs(r["d"]).max())
        lines.append(f"| {n_sw} | {max(dmax):g} | {np.mean(rho):.3f} ± {np.std(rho):.3f} |")
    lines += ["", "For contrast, with δ = 1 (winner–loser effect on, s_q = 3) history dominates "
              "when fights are rare:", "", "| σ | H–H fraction | Spearman ρ(d, q) |", "|---|---|---|"]
    for sigma in (2.0, 300.0):
        s = _mean_over_seeds(Params(s_q=3.0, sigma=sigma, snapshot_every=0), seeds)
        lines.append(f"| {sigma:g} | {s['frac_hh']:.3f} | {s['rho_q']:.3f} |")
    return lines


def benchmark() -> list[str]:
    lines = ["### 4. Timing", "Single core. 'core loop' = contests only; 'full run' includes all "
             "default recording (every 5 sweeps, linearity every 100, snapshots every 10).", "",
             "| N | core loop (contests/s) | full run (contests/s) |", "|---|---|---|"]
    for N, target in ((50, 2e7), (500, 2e7)):
        p = Params(N=N)
        d, q, cost = np.zeros(N), np.zeros(N), np.zeros(N)
        W, Wc, counts = np.zeros((N, N), np.int64), np.zeros((N, N), np.int64), np.zeros(3, np.int64)
        lam = (1 - p.mu) ** (1 / N)
        _seed(0)
        _advance(d, q, W, Wc, cost, counts, 10, p.sigma, p.theta, p.beta, 1.0, 1.0, 1.0, 0.0, lam, 1.0)
        n_sw = int(target / N)
        t = time.perf_counter()
        _advance(d, q, W, Wc, cost, counts, n_sw, p.sigma, p.theta, p.beta, 1.0, 1.0, 1.0, 0.0, lam, 1.0)
        core = n_sw * N / (time.perf_counter() - t)
        pr = p.replace(n_sweeps=5000)
        run(pr.replace(n_sweeps=100))  # warm-up
        t = time.perf_counter()
        run(pr)
        full = pr.n_sweeps * N / (time.perf_counter() - t)
        lines.append(f"| {N} | {core:.3g} | {full:.3g} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/validation.md")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    report = ["## Validation results", ""]
    for part in (check_forgetting(a.seeds), check_noise(a.seeds), check_quality(a.seeds), benchmark()):
        report += part + [""]
        print("\n".join(part) + "\n", flush=True)
    with open(a.out, "w") as f:
        f.write("\n".join(report))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
