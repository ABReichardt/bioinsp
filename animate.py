"""Animate a saved run (needs snapshots, i.e. snapshot_every > 0).

    python animate.py data/example.npz [--mode scatter|bump] [--out figures/anim]
                      [--t-max 1000] [--max-frames 300] [--fps 25]
    python animate.py data/regime_*.npz --mode regimes    # after run_example.py --regimes

scatter/bump: one run. Left: agents at x = current rank, y = d, or rank
trajectories over time. Right: live std(d) and escalation rate.
regimes: several runs side by side (low noise / crossover / high noise):
agents at (rank, d / d_max), a sliding-window bump chart, and live escalation
rate and rank memory for all runs.
Writes mp4 via ffmpeg if available, otherwise a gif.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

import plot  # noqa: E402  (shared style and palette)
from model import decay_rate, load_run  # noqa: E402
from observables import kendall_tau as obs_kendall  # noqa: E402
from observables import rankdata  # noqa: E402


def ranks_over_time(D: np.ndarray) -> np.ndarray:
    """Rank (0 = top) of every agent in every snapshot, shape like D."""
    return np.array([D.shape[1] - 1 - rankdata(row) for row in D])


def trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean over the last ``w`` samples (fewer at the start); no look-ahead."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    k = np.arange(1, x.size + 1)
    lo = np.maximum(0, k - w)
    return (c[k] - c[lo]) / (k - lo)


def make_animation(path: str, out: str, mode: str, t_max: float | None,
                   max_frames: int, fps: int) -> Path:
    p, r = load_run(path)
    if "d_snap" not in r:
        raise SystemExit("run has no snapshots (snapshot_every=0)")
    ts, D = r["t_snap"], r["d_snap"]
    keep = ts <= (t_max if t_max else ts[-1])
    ts, D = ts[keep], D[keep]
    frames = np.unique(np.linspace(0, ts.size - 1, min(max_frames, ts.size)).astype(int))
    R = ranks_over_time(D)

    # colour follows the agent, never its current rank: quality q in scatter mode
    # (if present), final rank otherwise (bump charts read better that way)
    if p.s_q > 0 and mode == "scatter":
        lim = np.abs(r["q"]).max()
        norm, cmap, val, clabel = Normalize(-lim, lim), plot.DIV, r["q"], "quality q"
    else:
        norm, cmap, val, clabel = Normalize(0, p.N - 1), plot.SEQ_ORDINAL.reversed(), R[-1], "final rank"
    colors = cmap(norm(val))

    plot.set_style()
    fig = plt.figure(figsize=(10, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.15, wspace=0.28, bottom=0.15, top=0.92)
    ax = fig.add_subplot(gs[:, 0])
    ax_s = fig.add_subplot(gs[0, 1])
    ax_h = fig.add_subplot(gs[1, 1], sharex=ax_s)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=clabel, pad=0.02)

    if mode == "scatter":
        pad = 0.05 * (D.max() - D.min() + 1e-9)
        ax.set(xlim=(-1, p.N), ylim=(D.min() - pad, D.max() + pad),
               xlabel="current rank (0 = top)", ylabel="dominance $d$")
        scat = ax.scatter(R[0], D[0], c=colors, s=36, edgecolors=plot.MUTED, linewidths=0.5, zorder=3)
        lines = []
    else:
        ax.set(xlim=(ts[0], ts[-1]), ylim=(p.N - 0.5, -0.5),
               xlabel="time (sweeps)", ylabel="rank (0 = top)")
        lines = [ax.plot([], [], color=colors[k], lw=0.9)[0] for k in range(p.N)]
        scat = None
    title = ax.set_title("")

    t, std_d, hh = r["t"], r["std_d"], r["frac_hh"]
    m = t <= ts[-1]
    ax_s.set(xlim=(0, ts[-1]), ylim=(0, 1.05 * std_d[m].max()), ylabel="std($d$)")
    ax_h.set(ylim=(0, max(0.05, 1.1 * hh[m].max())), ylabel="H–H fraction", xlabel="time (sweeps)")
    plt.setp(ax_s.get_xticklabels(), visible=False)
    ax_s.set_title("Hierarchy strength and escalation")
    (l_s,) = ax_s.plot([], [], color=plot.CATEGORICAL[0])
    (l_h,) = ax_h.plot([], [], color=plot.CATEGORICAL[0])
    fig.text(0.01, 0.015, plot.param_caption(p), color=plot.MUTED, fontsize=7)

    def update(f: int):
        tf = ts[f]
        title.set_text(f"t = {tf:g} sweeps")
        if scat is not None:
            scat.set_offsets(np.column_stack([R[f], D[f]]))
        for k, ln in enumerate(lines):
            ln.set_data(ts[: f + 1], R[: f + 1, k])
        sel = t <= tf
        l_s.set_data(t[sel], std_d[sel])
        l_h.set_data(t[sel], hh[sel])
        return [title, l_s, l_h, *lines] + ([scat] if scat is not None else [])

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    return save_animation(anim, fig, out, fps)


def save_animation(anim: animation.FuncAnimation, fig: plt.Figure, out: str, fps: int, dpi: int = 80) -> Path:
    """Write mp4 if ffmpeg is available, else gif. ``out`` has no extension."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if animation.writers.is_available("ffmpeg"):
        out_path = out_path.with_suffix(".mp4")
        anim.save(out_path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=130)
    else:
        out_path = out_path.with_suffix(".gif")
        anim.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print(f"wrote {out_path}")
    return out_path


def make_regimes_animation(paths: list[str], out: str, max_frames: int, fps: int,
                           window: float | None = None, n_track: int = 4, dpi: int = 60) -> Path:
    """Side-by-side runs that differ in one parameter (e.g. low noise / crossover / high noise).

    Top: agents at (current rank, d / d_max), d_max = 2 delta / kappa.
    Middle: rank trajectories in a sliding window.
    In both, ``n_track`` agents are followed in colour, chosen by their rank at
    t_ref = 3/mu (once the hierarchy has formed); all others are gray.
    Bottom: escalation rate and rank memory tau(t, t - 1/mu) of every run.
    """
    runs = [load_run(pth) for pth in paths]
    for p, r in runs:
        if "d_snap" not in r:
            raise SystemExit(f"run without snapshots: {p}")
    p0 = runs[0][0]
    ts = runs[0][1]["t_snap"]
    t_ref = min(3.0 / p0.mu, ts[-1] / 2)
    window = window or 3.0 / p0.mu
    lag = 1.0 / p0.mu
    lag_k = max(1, int(round(lag / (ts[1] - ts[0]))))
    k_ref = int(np.searchsorted(ts, t_ref))
    ref_ranks = np.round(np.linspace(0.04, 0.96, n_track) * (p0.N - 1)).astype(int)

    # frames: slow during formation (t <= t_ref), faster afterwards
    n_form = min(k_ref + 1, max_frames // 3)
    frames = np.unique(np.concatenate([np.linspace(0, k_ref, n_form).astype(int),
                                       np.linspace(k_ref, ts.size - 1, max_frames - n_form).astype(int)]))

    panels = []
    for p, r in runs:
        D = r["d_snap"] / (2 * p.delta / decay_rate(p))
        R = ranks_over_time(D)
        tau = np.full(ts.size, np.nan)
        for k in range(lag_k, ts.size):
            tau[k] = obs_kendall(D[k - lag_k], D[k])
        tracked = [int(np.argmin(np.abs(R[k_ref] - rr))) for rr in ref_ranks]
        hh = trailing_mean(r["frac_hh"], max(1, round(50 / p.record_every)))
        panels.append(dict(p=p, D=D, R=R, tau=tau, tracked=tracked, t_rec=r["t"], hh=hh))

    n = len(runs)
    names = ["Low noise", "Crossover", "High noise"] if n == 3 else [f"Run {i + 1}" for i in range(n)]
    grays = ["#0b0b0b", "#6b6a66", "#b0afa9", "#d4d3ce"][:n]  # ordinal: low -> high noise
    others = "#c9c8c3"

    plot.set_style()
    fig = plt.figure(figsize=(3.6 * n + 0.8, 7.8))
    gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.75], hspace=0.45, wspace=0.12)
    bottom = gs[2, :].subgridspec(1, 2, wspace=0.22)
    ax_hh = fig.add_subplot(bottom[0, 0])
    ax_tau = fig.add_subplot(bottom[0, 1], sharex=ax_hh)

    artists = []
    for c, P in enumerate(panels):
        p = P["p"]
        ax = fig.add_subplot(gs[0, c])
        ax.set(xlim=(-1, p.N), ylim=(-1.15, 1.15), xlabel="current rank (0 = top)")
        ax.axhline(0, color=plot.MUTED, lw=0.6)
        ax.set_title(f"{names[c]}:  σκ/δ = {p.sigma * decay_rate(p) / p.delta:.2g}  (σ = {p.sigma:g})")
        sc_all = ax.scatter(P["R"][0], P["D"][0], s=14, color=others, zorder=2)
        sc_trk = ax.scatter(P["R"][0, P["tracked"]], P["D"][0, P["tracked"]], s=60,
                            color=plot.CATEGORICAL[:n_track], edgecolors="white", linewidths=1.2, zorder=3)
        axb = fig.add_subplot(gs[1, c])
        axb.set(ylim=(p.N - 0.5, -0.5), xlabel="time (sweeps)")
        bg = [axb.plot([], [], color=others, lw=0.5, zorder=1)[0] for _ in range(p.N)]
        fg = [axb.plot([], [], color=plot.CATEGORICAL[i], lw=2, zorder=3,
                       label=f"rank {ref_ranks[i]}")[0] for i in range(n_track)]
        if c == 0:
            ax.set_ylabel("dominance  d / d_max")
            axb.set_ylabel("rank (0 = top)")
        else:
            ax.tick_params(labelleft=False)
            axb.tick_params(labelleft=False)
        artists.append((sc_all, sc_trk, axb, bg, fg))
    fig.legend(handles=artists[0][4], title=f"followed agents (rank at t = {t_ref:g})",
               loc="upper right", ncols=n_track, bbox_to_anchor=(0.99, 1.0))

    hh_lines, tau_lines = [], []
    for c in range(n):
        hh_lines.append(ax_hh.plot([], [], color=grays[c], label=names[c].lower())[0])
        tau_lines.append(ax_tau.plot([], [], color=grays[c], label=names[c].lower())[0])
    ax_hh.set(xlim=(0, ts[-1]), ylim=(0, 0.27), xlabel="time (sweeps)", ylabel="H–H fraction")
    ax_hh.set_title("Escalation rate (50-sweep mean)")
    ax_tau.set(ylim=(0, 1.02), xlabel="time (sweeps)", ylabel=f"Kendall τ(t, t−{lag:g})")
    ax_tau.set_title(f"Rank memory over 1/μ = {lag:g} sweeps")
    ax_tau.legend(loc="lower right", ncols=n)
    sup = fig.suptitle("", x=0.01, y=0.985, ha="left", fontsize=11, color=plot.INK, fontweight="semibold")
    fig.text(0.01, 0.005, f"N={p0.N}, μ={p0.mu:g}, θ={p0.theta:g}, β={p0.beta:g}, δ={p0.delta:g}, "
             f"s_q={p0.s_q:g}, seed={p0.seed}.  d_max = 2δ/κ is the range of a perfect hierarchy.",
             color=plot.MUTED, fontsize=7)

    def update(f: int):
        tf = ts[f]
        sup.set_text(f"t = {tf:g} sweeps  ({'formation' if tf <= t_ref else 'stationary'})")
        lo = max(0.0, tf - window)
        sel = (ts >= lo) & (ts <= tf)
        for c, P in enumerate(panels):
            sc_all, sc_trk, axb, bg, fg = artists[c]
            sc_all.set_offsets(np.column_stack([P["R"][f], P["D"][f]]))
            sc_trk.set_offsets(np.column_stack([P["R"][f, P["tracked"]], P["D"][f, P["tracked"]]]))
            for k, ln in enumerate(bg):
                ln.set_data(ts[sel], P["R"][sel, k])
            for i, ln in enumerate(fg):
                ln.set_data(ts[sel], P["R"][sel, P["tracked"][i]])
            axb.set_xlim(lo, max(lo + window, tf))
            m = P["t_rec"] <= tf
            hh_lines[c].set_data(P["t_rec"][m], P["hh"][m])
            tau_lines[c].set_data(ts[: f + 1], P["tau"][: f + 1])
        return []

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    return save_animation(anim, fig, out, fps, dpi=dpi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="one run (scatter/bump) or several (regimes)")
    ap.add_argument("--mode", choices=("scatter", "bump", "regimes"), default="scatter")
    ap.add_argument("--out", default=None, help="output path without extension")
    ap.add_argument("--t-max", type=float, default=None, help="only animate up to this time")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    out = a.out or f"figures/anim_{a.mode}"
    if a.mode == "regimes":
        make_regimes_animation(a.paths, out, a.max_frames, a.fps)
    else:
        make_animation(a.paths[0], out, a.mode, a.t_max, a.max_frames, a.fps)


if __name__ == "__main__":
    main()
