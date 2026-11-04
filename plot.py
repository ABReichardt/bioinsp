"""All figures, read from saved .npz files (never re-runs simulations).

    python plot.py single  data/example.npz   [--out figures] [--color-by rank|q]
    python plot.py phase   data/phase.npz     [--out figures]
    python plot.py scaling data/scaling.npz   [--out figures]

Every figure is saved as PNG and PDF.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

from model import Params, decay_rate, load_run, std_null, std_perfect  # noqa: E402
from observables import rankdata  # noqa: E402

# ---------------------------------------------------------------- style
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
SEQ_ORDINAL = LinearSegmentedColormap.from_list("seq_blue_ord", BLUE_RAMP[2:])  # visible on white
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#b8322f"])
SEQ.set_bad("#f0efec")
if "seq_blue" not in matplotlib.colormaps:
    matplotlib.colormaps.register(SEQ)


def set_style() -> None:
    """Shared matplotlib style for all figures (also used by animate.py)."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": MUTED,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
        "lines.linewidth": 1.6, "lines.markersize": 4,
        "legend.frameon": False, "image.cmap": "seq_blue",
        "axes.titlelocation": "left", "axes.titleweight": "semibold",
    })


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out / name}.{{png,pdf}}")


def caption(fig: plt.Figure, p: Params) -> None:
    """Parameter footer below the axes (call after layout)."""
    fig.text(0.0, -0.01, param_caption(p), color=MUTED, fontsize=7, va="top", ha="left",
             transform=fig.transFigure)


def param_caption(p: Params) -> str:
    return (f"N={p.N}, σ={p.sigma:g}, θ={p.theta:g}, β={p.beta:g}, δ={p.delta:g}, "
            f"μ={p.mu:g}, s_q={p.s_q:g}, seed={p.seed}")


# ---------------------------------------------------------------- single run
def fig_trajectories(p: Params, r: dict, out: Path, color_by: str = "rank") -> None:
    """d_i(t) for all agents, coloured by final rank or by quality q.

    Left: hierarchy formation (first ~3 memory times 1/mu); right: whole run.
    """
    if "d_snap" not in r:
        raise SystemExit("run has no snapshots (snapshot_every=0)")
    t, D = r["t_snap"], r["d_snap"]
    if color_by == "q" and p.s_q > 0:
        lim = np.abs(r["q"]).max()
        norm, cmap, val, label = Normalize(-lim, lim), DIV, r["q"], "quality q"
        order = np.argsort(np.abs(val))  # extreme q drawn on top
    else:
        val = p.N - 1 - rankdata(r["d"])  # final rank, 0 = top
        norm, cmap, label = Normalize(0, p.N - 1), SEQ_ORDINAL.reversed(), "final rank (0 = top)"
        order = np.argsort(-val)
    t_form = min(t[-1], 3.0 / p.mu if p.mu > 0 else t[-1] / 10)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True, gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, tmax, title in ((axs[0], t_form, "Formation"), (axs[1], t[-1], "Whole run")):
        m = t <= tmax
        for k in order:
            ax.plot(t[m], D[m, k], color=cmap(norm(val[k])), lw=0.8, alpha=0.9)
        ax.set(xlabel="time (sweeps)", xlim=(0, tmax))
        ax.set_title(title)
    axs[0].set_ylabel("dominance $d_i$")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label=label, pad=0.015)
    caption(fig, p)
    save(fig, out, "fig1_trajectories")


def fig_timeseries(p: Params, r: dict, out: Path) -> None:
    """Stacked observables vs time, shared x axis."""
    t, tl = r["t"], r["t_lin"]
    has_q = p.s_q > 0
    n = 5 if has_q else 4
    fig, axs = plt.subplots(n, 1, figsize=(6.4, 1.45 * n + 0.6), sharex=True)
    ax = axs[0]
    ax.plot(t, r["std_d"], color=CATEGORICAL[0])
    ax.axhline(std_perfect(p), color=MUTED, ls="--", lw=1)
    ax.axhline(std_null(p), color=MUTED, ls=":", lw=1)
    ax.text(t[-1], 0.97 * std_perfect(p), "perfect hierarchy", ha="right", va="top", color=INK2, fontsize=7)
    ax.text(t[-1], std_null(p), "no hierarchy (random walk)", ha="right", va="bottom", color=INK2, fontsize=7)
    ax.set(ylabel="std($d$)")
    ax.set_title("Hierarchy strength, escalation, stability, linearity")

    ax = axs[1]
    ax.plot(t, r["frac_hh"], color=CATEGORICAL[0])
    ax.set(ylabel="H–H fraction", ylim=(0, None))

    ax = axs[2]
    ax.plot(t, r["tau"], color=CATEGORICAL[0])
    ax.set(ylabel=f"Kendall τ\n(Δt={p.record_every})", ylim=(min(0, np.nanmin(r["tau"])), 1.02))

    ax = axs[3]
    ax.plot(tl, r["h_prime"], "-o", ms=3, color=CATEGORICAL[0], label="Landau h′")
    ax.plot(tl, r["transitivity"], "-s", ms=3, color=CATEGORICAL[1], label="transitive triads")
    ax.set(ylabel="linearity", ylim=(0, 1.05))
    ax.legend(loc="lower right", ncols=2)

    if has_q:
        ax = axs[4]
        ax.plot(t, r["rho_q"], color=CATEGORICAL[0], label="ρ(d, q)")
        ax.plot(tl, r["rho_ds_q"], "o", ms=3, color=CATEGORICAL[1], label="ρ(David's score, q)")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(ylabel="Spearman ρ\nwith quality", ylim=(-1, 1))
        ax.legend(loc="lower right", ncols=2)
    axs[-1].set(xlabel="time (sweeps)", xlim=(0, t[-1]))
    fig.align_ylabels(axs)
    fig.tight_layout(h_pad=0.6)
    caption(fig, p)
    save(fig, out, "fig2_timeseries")


def fig_final(p: Params, r: dict, out: Path) -> None:
    """Final dominance distribution and the cumulative win matrix sorted by rank."""
    d, W = r["d"], r["W_cum"].astype(float)
    order = np.argsort(-d)
    Ws = W[np.ix_(order, order)]
    tot = Ws + Ws.T
    P = np.divide(Ws, tot, out=np.full_like(Ws, np.nan), where=tot > 0)
    np.fill_diagonal(Ws, np.nan)

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    ax = axs[0]
    ax.hist(d, bins=min(30, max(8, p.N // 2)), color=CATEGORICAL[0], edgecolor="white", linewidth=1)
    ax.set(xlabel="final dominance $d$", ylabel="agents")
    ax.set_title("Final dominance distribution")

    ax = axs[1]
    pos = Ws[Ws > 0]
    im = ax.imshow(np.where(Ws > 0, Ws, np.nan), cmap=SEQ, interpolation="nearest",
                   norm=LogNorm(max(pos.min(), 1), pos.max()) if pos.size else None)
    fig.colorbar(im, ax=ax, label="wins $W_{ij}$, whole run (log)", pad=0.02)
    ax.set_title("Win matrix, sorted by rank")
    ax.set(xlabel="loser rank j", ylabel="winner rank i")
    ax.grid(False)

    ax = axs[2]
    im = ax.imshow(P, cmap=DIV, vmin=0, vmax=1, interpolation="nearest")
    fig.colorbar(im, ax=ax, label="$W_{ij} / (W_{ij}+W_{ji})$", pad=0.02)
    ax.set_title("Dyadic win proportion")
    ax.set(xlabel="rank j", ylabel="rank i")
    ax.grid(False)
    fig.tight_layout()
    caption(fig, p)
    save(fig, out, "fig3_final")


# ---------------------------------------------------------------- sweeps
def load_sweep(path: str) -> tuple[dict[str, np.ndarray], Params, dict]:
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    base = Params.from_json(str(data.pop("base_params")))
    config = json.loads(str(data.pop("config")))
    data.pop("axes")
    return data, base, config


def _mean_std(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=-1), np.nanstd(a, axis=-1)


def _edges(x: np.ndarray) -> np.ndarray:
    """Cell edges for a log-spaced axis."""
    lx = np.log10(x)
    mid = 0.5 * (lx[1:] + lx[:-1])
    return 10 ** np.concatenate([[2 * lx[0] - mid[0]], mid, [2 * lx[-1] - mid[-1]]])


PHASE_PANELS = [  # key, title, vmin, vmax
    ("std_ratio_null", "Hierarchy strength  std(d)/std_null (log)", None, None),
    ("frac_hh", "Escalation rate (H–H fraction)", 0, 0.25),
    ("h_prime", "Linearity  Landau h′", 0, 1),
    ("tau", "Rank stability  Kendall τ", 0, 1),
    ("transitivity", "Transitive triads (random = 0.75)", 0.75, 1),
]


def fig_phase(path: str, out: Path) -> None:
    """Heatmaps over (mu, sigma) of stationary observables, mean over seeds."""
    data, base, cfg = load_sweep(path)
    mu, sigma = data["mu"], data["sigma"]
    kappa = -np.log1p(-mu)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    panels = PHASE_PANELS + [("h_prime_sd", "Seed-to-seed std of h′", 0, None)]
    for ax, (key, title, vmin, vmax) in zip(axs.flat, panels):
        if key == "h_prime_sd":
            val = _mean_std(data["h_prime"])[1]
        else:
            val = _mean_std(data[key])[0]
        norm = LogNorm(1, np.nanmax(val)) if key == "std_ratio_null" else Normalize(vmin, vmax)
        im = ax.pcolormesh(_edges(sigma), _edges(mu), val, cmap=SEQ, norm=norm,
                           shading="flat", rasterized=True)
        fig.colorbar(im, ax=ax, pad=0.02)
        # sigma equal to the half-range of a perfect hierarchy, 2 delta / kappa
        ax.plot(2 * base.delta / kappa, mu, color=INK, ls="--", lw=1)
        ax.set(xscale="log", yscale="log", xlim=_edges(sigma)[[0, -1]], ylim=_edges(mu)[[0, -1]])
        ax.set_title(title)
        ax.grid(False)
    for ax in axs[-1]:
        ax.set_xlabel("perception noise σ")
    for ax in axs[:, 0]:
        ax.set_ylabel("forgetting rate μ (per sweep)")
    axs[0, 0].text(2 * base.delta / kappa[2] * 1.3, mu[2], "σ = 2δ/κ", color=INK, fontsize=7, va="center")
    fig.suptitle(f"Stationary phase diagram (N={base.N}, θ={base.theta:g}, β={base.beta:g}, "
                 f"s_q={base.s_q:g}; mean of {data['order'].shape[-1]} seeds, last "
                 f"{cfg['stat_frac']:.0%} of each run)", x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig4_phase")


def fig_cuts(path: str, out: Path, n_cuts: int = 4) -> None:
    """1D cuts at fixed mu vs sigma (top) and vs the scaled noise sigma*kappa/delta (bottom)."""
    data, base, _ = load_sweep(path)
    mu, sigma = data["mu"], data["sigma"]
    idx = np.unique(np.round(np.linspace(0, mu.size - 1, n_cuts + 2)[:-1]).astype(int))[:n_cuts]
    keys = [("order", "std(d)/std_perfect"), ("frac_hh", "H–H fraction"), ("h_prime", "Landau h′")]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey="col")
    for col, (key, label) in enumerate(keys):
        m, s = _mean_std(data[key])
        for c, i in enumerate(idx):
            kappa = -np.log1p(-mu[i])
            for row, x in enumerate((sigma, sigma * kappa / base.delta)):
                axs[row, col].errorbar(x, m[i], yerr=s[i], marker="o", ms=3.5, capsize=2, lw=1.4,
                                       color=CATEGORICAL[c], label=f"μ = {mu[i]:.3g}")
        axs[0, col].set(xscale="log", xlabel="perception noise σ", ylabel=label)
        axs[1, col].set(xscale="log", xlabel="scaled noise σκ/δ   (κ = −ln(1−μ))", ylabel=label)
    axs[0, 0].set_title("Cuts at fixed μ (mean ± std over seeds)")
    axs[1, 0].set_title("Same data vs scaled noise")
    axs[0, 1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig5_cuts")


def fig_scaling(path: str, out: Path) -> None:
    """Linearity, hierarchy strength and escalation vs group size N, one line per sigma."""
    data, base, _ = load_sweep(path)
    N, sigma = data["N"], data["sigma"]
    keys = [("h_prime", "Landau h′"), ("transitivity", "transitive triads"),
            ("order", "std(d)/std_perfect"), ("frac_hh", "H–H fraction")]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (key, label) in zip(axs, keys):
        m, s = _mean_std(data[key])
        for c in range(sigma.size):
            ax.errorbar(N, m[:, c], yerr=s[:, c], marker="o", ms=3.5, capsize=2, lw=1.4,
                        color=CATEGORICAL[c], label=f"σ = {sigma[c]:g}")
        if key == "h_prime":
            nn = np.geomspace(N.min(), N.max(), 100)
            ax.plot(nn, 3 / (nn + 1), color=MUTED, ls="--", lw=1, label="random, 3/(N+1)")
        ax.set(xscale="log", xlabel="group size N", ylabel=label)
        ax.set_xticks(N, [str(n) for n in N])
        ax.minorticks_off()
    axs[0].set_title(f"Group-size scaling (μ = {base.mu:g}, mean ± std over seeds)")
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig6_scaling")


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("single", "phase", "scaling"):
        sp = sub.add_parser(name)
        sp.add_argument("path")
        sp.add_argument("--out", default="figures")
        if name == "single":
            sp.add_argument("--color-by", choices=("rank", "q"), default="rank")
    a = ap.parse_args()
    set_style()
    out = Path(a.out)
    if a.cmd == "single":
        p, r = load_run(a.path)
        fig_trajectories(p, r, out, a.color_by)
        fig_timeseries(p, r, out)
        fig_final(p, r, out)
    elif a.cmd == "phase":
        fig_phase(a.path, out)
        fig_cuts(a.path, out)
    else:
        fig_scaling(a.path, out)


if __name__ == "__main__":
    main()
