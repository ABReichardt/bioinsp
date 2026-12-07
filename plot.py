"""All figures, read from saved .npz files (never re-runs simulations).

    python plot.py single  data/example.npz   [--out figures] [--color-by rank|q]
    python plot.py phase   data/phase.npz     [--out figures]
    python plot.py scaling data/scaling.npz   [--out figures]
    python plot.py fss         data/fss.npz          (fig7_fss, fig10_resolution)
    python plot.py hysteresis  data/hysteresis.npz   (fig8_hysteresis)
    python plot.py bistability data/bistability.npz  (fig9_bistability)
    python plot.py v1-bistability data/v1_bistability.npz                        (fig11)
    python plot.py escape         data/v1_escape.npz                             (fig12)
    python plot.py v1-hysteresis  data/v1_hysteresis.npz --compare data/hysteresis.npz  (fig13)
    python plot.py nucleation     data/v1_nucleation.npz                         (fig14)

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


# ---------------------------------------------------------------- transition tests
def load_npz(path: str) -> tuple[dict[str, np.ndarray], Params, dict]:
    """Load a transition.py output: (arrays, base params, config)."""
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    return data, Params.from_json(str(data.pop("base_params"))), json.loads(str(data.pop("config")))


def _ordinal(n: int) -> list:
    """n colours from the blue ramp, light -> dark (for an ordered variable such as N)."""
    return [SEQ_ORDINAL(v) for v in np.linspace(0.05, 1.0, n)]


def _sem(a: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    return a.mean(axis), a.std(axis) / np.sqrt(a.shape[axis])


def _xlabel(base: Params) -> str:
    return "scaled noise  x = σκ/δ"


def fig_fss(path: str, out: Path) -> None:
    """Finite-size scan: order parameters, susceptibility, relaxation time, fluctuations."""
    D, base, cfg = load_npz(path)
    N, x = D["N"], D["x"]
    kappa = decay_rate(base)
    cols = _ordinal(N.size)
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.6))

    chi = N[:, None, None] * D["S_var"]                       # (N, x, seed)
    for i, n in enumerate(N):
        kw = dict(color=cols[i], label=f"N = {n}", lw=1.4)
        m, e = _sem(D["S_mean"][i])
        axs[0, 0].errorbar(x, m, yerr=e, marker="o", ms=2.5, **kw)
        m, e = _sem(D["E_mean"][i])
        axs[0, 1].errorbar(x, m, yerr=e, marker="o", ms=2.5, **kw)
        m, e = _sem(chi[i])
        axs[0, 2].errorbar(x, m, yerr=e, marker="o", ms=2.5, **kw)
        m, e = _sem(D["S_tau"][i] * kappa)
        axs[1, 0].errorbar(x, m, yerr=e, marker="o", ms=2.5, **kw)

    ax = axs[0, 0]
    ax.set(ylabel="S = std(d) / std_perfect", ylim=(0, 1.05))
    ax.set_title("(a) Hierarchy strength")
    ax = axs[0, 1]
    ax.set(ylabel="E = 1 − 4·(H–H fraction)", ylim=(-0.02, 1.0))
    ax.set_title("(b) Fight avoidance")
    ax = axs[0, 2]
    ax.set(ylabel="χ = N · Var(S)", ylim=(0, None))
    ax.set_title("(c) Susceptibility")
    ax = axs[1, 0]
    ax.set(ylabel="autocorrelation time of S  (× 1/κ)", ylim=(0, None))
    ax.set_title("(d) Relaxation time: finite, no growth with N")
    for ax in (*axs[0], axs[1, 0]):
        ax.set(xscale="log", xlabel=_xlabel(base))

    # (e) peak susceptibility vs N against the two transition scenarios
    ax = axs[1, 1]
    jmax = chi.mean(-1).argmax(1)
    peak = np.array([chi[i, j].mean() for i, j in enumerate(jmax)])
    peak_e = np.array([chi[i, j].std() / np.sqrt(chi.shape[-1]) for i, j in enumerate(jmax)])
    ax.errorbar(N, peak, yerr=peak_e, marker="o", color=CATEGORICAL[0], lw=1.6, label="simulation")
    ref = peak[0] * N / N[0]
    ax.plot(N, ref, color=MUTED, ls="--", lw=1, label="∝ N   (first-order)")
    ax.plot(N, peak[0] * np.sqrt(N / N[0]), color=MUTED, ls=":", lw=1, label="∝ N^½ (illustrative continuous)")
    ax.axhline(peak.mean(), color=CATEGORICAL[0], lw=0.6, alpha=0.5)
    ax.set(xscale="log", yscale="log", xlabel="group size N", ylabel="max over x of χ")
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.legend(loc="upper left")
    ax.set_title("(e) Peak susceptibility vs N")

    # (f) fluctuations at the peak, rescaled by sqrt(N): Gaussian collapse = ordinary CLT noise
    ax = axs[1, 2]
    j0 = int(np.round(np.median(jmax)))
    bins = np.linspace(-0.5, 0.5, 41)
    for i, n in enumerate(N):
        s = D["S_series"][i, j0].astype(float)               # (seed, time)
        z = np.sqrt(n) * (s - s.mean(-1, keepdims=True))
        ax.hist(z.ravel(), bins=bins, density=True, histtype="step", color=cols[i], lw=1.4)
    sd = np.sqrt(chi[:, j0].mean())
    zz = np.linspace(bins[0], bins[-1], 200)
    ax.plot(zz, np.exp(-zz ** 2 / (2 * sd ** 2)) / np.sqrt(2 * np.pi) / sd, color=INK, ls="--", lw=1,
            label="Gaussian, var = χ")
    ax.set(xlabel=f"√N · (S − ⟨S⟩)   at x = {x[j0]:.2g}", ylabel="density")
    ax.legend(loc="upper right")
    ax.set_title("(f) Fluctuations: unimodal, collapse")
    ax.set_yticks([])

    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), title="group size")
    fig.suptitle(f"Finite-size scan  (μ = {base.mu:g}, θ = {base.theta:g}, β = {base.beta:g}; "
                 f"{D['S_mean'].shape[-1]} seeds; {cfg['measure_sweeps'] * kappa:.0f}/κ sweeps measured "
                 f"after {cfg['burn_sweeps'] * kappa:.0f}/κ burn-in; mean ± s.e.m.)",
                 x=0.01, y=1.02, ha="left", fontsize=9, color=INK2)
    save(fig, out, "fig7_fss")


def fig_resolution(path: str, out: Path) -> None:
    """Global vs neighbour-level resolution of the hierarchy (from the finite-size scan)."""
    D, base, _ = load_npz(path)
    N, x = D["N"], D["x"]
    cols = _ordinal(N.size)
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for i, n in enumerate(N):
        for ax, key in zip(axs[:2], ("P_rand_mean", "P_adj_mean")):
            m, e = _sem(D[key][i])
            ax.errorbar(x, m, yerr=e, marker="o", ms=2.5, color=cols[i], lw=1.4, label=f"N = {n}")
    for ax, t in zip(axs[:2], ("(a) Random pair: no N dependence", "(b) Rank neighbours: lost as N grows")):
        ax.axhline(0.5, color=MUTED, ls=":", lw=1)
        ax.set(xscale="log", xlabel=_xlabel(base), ylim=(0.45, 1.0))
        ax.set_title(t)
    axs[0].set_ylabel("P(higher-d agent wins)")
    ax = axs[2]
    pick = np.unique(np.round(np.linspace(0, x.size - 1, 4)).astype(int))
    for c, j in enumerate(pick):
        m = D["P_adj_mean"][:, j].mean(-1) - 0.5
        ax.plot(N, m, marker="o", color=CATEGORICAL[c], label=f"x = {x[j]:.2g}")
    tail = D["P_adj_mean"][-1, pick[-1]].mean() - 0.5            # anchor the 1/N line at the largest N
    ax.plot(N, tail * N[-1] / N, color=MUTED, ls="--", lw=1, label="∝ 1/N")
    ax.set(xscale="log", yscale="log", xlabel="group size N", ylabel="P_adj − ½")
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.legend(loc="lower left")
    ax.set_title("(c) Neighbour resolution → ∝ 1/N at large N")
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.0, 0.5),
               title="group size")
    save(fig, out, "fig10_resolution")


def fig_hysteresis(path: str, out: Path) -> None:
    """Up/down ramps of the scaled noise: loops, their N dependence, area vs ramp speed."""
    D, base, cfg = load_npz(path)
    N, holds, x = D["N"], D["hold"], D["x"]
    lx = np.log10(x)
    area = np.trapezoid(D["S_up"] - D["S_down"], lx, axis=-1)  # (N, hold, seed)
    iN = N.size - 1
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})

    ax = axs[0]
    show = [int(np.argmin(np.abs(holds - v))) for v in (0.15, 1.5, 15.0)]
    show = sorted(set(show))
    shades = _ordinal(len(show) + 1)[1:]
    for c, h in zip(shades, show):
        up, dn = D["S_up"][iN, h].mean(0), D["S_down"][iN, h].mean(0)
        ax.fill_between(x, dn, up, color=c, alpha=0.22, lw=0)
        ax.plot(x, up, color=c, lw=1.5, label=f"T = {holds[h]:g}/κ per step")
        ax.plot(x, dn, color=c, lw=1.5, ls="--")
    ax.plot([], [], color=INK2, lw=1.2, label="ramp up (x increasing)")
    ax.plot([], [], color=INK2, lw=1.2, ls="--", label="ramp down")
    ax.set(xscale="log", xlabel=_xlabel(base), ylabel="S = std(d) / std_perfect", ylim=(0, 1.05))
    ax.legend(loc="lower left")
    ax.set_title(f"(a) Ramp loops, N = {N[iN]}")

    ax = axs[1]
    h = int(np.argmin(np.abs(holds - 0.5)))
    for i, n in enumerate(N):
        m, e = _sem(D["S_up"][i, h] - D["S_down"][i, h], axis=0)
        ax.errorbar(x, m, yerr=e, color=CATEGORICAL[i], marker="o", ms=2.5, lw=1.4, label=f"N = {n}")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(xscale="log", xlabel=_xlabel(base), ylabel="S_up − S_down")
    ax.legend(loc="upper left")
    ax.set_title(f"(b) Loop opening at {holds[h]:g}/κ per step")

    ax = axs[2]
    for i, n in enumerate(N):
        m, e = _sem(area[i])
        ax.errorbar(holds, m, yerr=e, color=CATEGORICAL[i], marker="o", lw=1.4, label=f"N = {n}")
    slow = holds >= 0.5
    ref = area[-1, slow].mean(-1)[0] * holds[slow][0] / holds[slow]
    ax.plot(holds[slow], ref, color=MUTED, ls="--", lw=1, label="∝ 1/T (pure lag)")
    ax.set(xscale="log", yscale="log", xlabel="time per x step  T  (× 1/κ)",
           ylabel="loop area  ∫(S_up − S_down) d log₁₀x")
    ax.legend(loc="lower left")
    ax.set_title("(c) Loop closes as the ramp slows")
    fig.tight_layout()
    fig.suptitle(f"Hysteresis test  (μ = {base.mu:g}, θ = {base.theta:g}, β = {base.beta:g}; "
                 f"{D['S_up'].shape[2]} seeds; S averaged over each step; mean ± s.e.m.)",
                 x=0.01, y=1.03, ha="left", fontsize=9, color=INK2)
    save(fig, out, "fig8_hysteresis")


def fig_bistability(path: str, out: Path) -> None:
    """Same parameters, two very different starts: do they end up in the same state?"""
    D, base, cfg = load_npz(path)
    N, x, t = D["N"], D["x"], D["t"] * decay_rate(base)
    fig, axs = plt.subplots(N.size, x.size, figsize=(2.6 * x.size + 0.6, 2.2 * N.size + 0.5),
                            sharex=True, sharey=True, squeeze=False)
    labels = {"flat": "start: all d = 0", "ordered": "start: perfect hierarchy"}
    for i, n in enumerate(N):
        for j, xv in enumerate(x):
            ax = axs[i, j]
            for m, init in enumerate(cfg["inits"]):
                s = D["S"][i, j, m]                                # (seed, time)
                mu_, sd = s.mean(0), s.std(0)
                ax.fill_between(t, mu_ - sd, mu_ + sd, color=CATEGORICAL[m], alpha=0.2, lw=0)
                ax.plot(t, mu_, color=CATEGORICAL[m], lw=1.4, label=labels[init])
            if i == 0:
                ax.set_title(f"x = σκ/δ = {xv:g}")
            if j == 0:
                ax.set_ylabel(f"N = {n}\nS = std(d)/std_perfect")
            if i == N.size - 1:
                ax.set_xlabel("time  (× 1/κ)")
    axs[0, 0].set(ylim=(0, 1.05), xlim=(0, t[-1]))
    fig.tight_layout()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncols=2,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.0, -0.01, f"mean ± std over {D['S'].shape[3]} seeds; μ = {base.mu:g}, θ = {base.theta:g}, "
             f"β = {base.beta:g}. One stable state: both starts converge within a few memory times.",
             color=MUTED, fontsize=7, va="top", ha="left", transform=fig.transFigure)
    save(fig, out, "fig9_bistability")


# ---------------------------------------------------------------- variant 1: no-gain D–D, theta > 0
def _sigma_sp(base: Params) -> float:
    from transition import spinodal_sigma
    return spinodal_sigma(base)


def _variant_note(base: Params) -> str:
    return (f"variant 1: D–D contests change nothing (δ_dd = {base.steps[2]:g}), hawk threshold θ = {base.theta:g}; "
            f"μ = {base.mu:g}, β = {base.beta:g}, δ = {base.delta:g}")


def lifetime_mle(t: np.ndarray, t_max: float) -> tuple[float, float, bool]:
    """Mean escape time from censored exponential data: (estimate, std error, is_lower_bound).

    tau = (total observed time) / (number of escapes). With no escapes, a 95% lower bound.
    """
    t = np.asarray(t, dtype=float)
    k = np.isfinite(t).sum()
    total = np.minimum(t, t_max).sum()
    if k == 0:
        return total / 3.0, np.nan, True
    return total / k, total / k / np.sqrt(k), False


def fig_v1_bistability(path: str, out: Path) -> None:
    """Variant 1: flat vs ordered start, every seed drawn (escapes happen at random times)."""
    D, base, cfg = load_npz(path)
    kappa = decay_rate(base)
    N, t = D["N"], D["t"] * kappa
    sig = D["x"] * base.delta / kappa
    fig, axs = plt.subplots(N.size, sig.size, figsize=(2.6 * sig.size + 0.6, 2.2 * N.size + 0.5),
                            sharex=True, sharey=True, squeeze=False)
    labels = {"flat": "start: all d = 0", "ordered": "start: perfect hierarchy"}
    for i, n in enumerate(N):
        for j, sv in enumerate(sig):
            ax = axs[i, j]
            for m, init in enumerate(cfg["inits"]):
                for k, s in enumerate(D["S"][i, j, m]):
                    ax.plot(t, s, color=CATEGORICAL[m], lw=0.9, alpha=0.75,
                            label=labels[init] if k == 0 else None)
            if i == 0:
                ax.set_title(f"σ = {sv:.3g}  (σ/θ = {sv / base.theta:.2g})")
            if j == 0:
                ax.set_ylabel(f"N = {n}\nS = std(d)/std_perfect")
            if i == N.size - 1:
                ax.set_xlabel("time  (× 1/κ)")
    axs[0, 0].set(ylim=(-0.03, 1.08), xlim=(0, t[-1]))
    fig.tight_layout()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncols=2, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.0, -0.01, f"each line one seed ({D['S'].shape[3]} per start). Flat state loses linear stability "
             f"at σ_sp = {_sigma_sp(base):.3g}. " + _variant_note(base),
             color=MUTED, fontsize=7, va="top", ha="left", transform=fig.transFigure)
    save(fig, out, "fig11_v1_bistability")


def fig_escape(path: str, out: Path) -> None:
    """Variant 1: escape-time statistics of the flat (egalitarian) state."""
    D, base, cfg = load_npz(path)
    N, sig, kappa = D["N"], D["sigma"], decay_rate(base)
    t_max = cfg["t_max_sweeps"]
    s_sp = cfg["sigma_spinodal"]
    T = D["t_esc"]                                              # (N, sigma, seed), inf = censored
    cols = _ordinal(N.size)
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2))

    # (a) survival curves at one N: straight on log-y = exponential = memoryless nucleation
    ax = axs[0, 0]
    iN = int(np.argmin(np.abs(N - 200)))
    meta = [j for j in range(sig.size) if sig[j] < s_sp and np.isfinite(T[iN, j]).sum() >= 4]
    sc = _ordinal(len(meta) + 1)[1:]
    tt = np.linspace(0, t_max, 400)
    for c, j in zip(sc, meta):
        surv = (T[iN, j][None, :] > tt[:, None]).mean(1)
        ax.step(tt * kappa, surv, where="post", color=c, lw=1.5, label=f"σ = {sig[j]:g}")
    ax.set(yscale="log", ylim=(0.8 / T.shape[-1], 1.1), xlim=(0, t_max * kappa),
           xlabel="time  (× 1/κ)", ylabel="P(group still flat)")
    ax.legend(loc="upper right", ncols=2)
    ax.set_title(f"(a) Survival of the flat state, N = {N[iN]}")

    # (b) Arrhenius plot: lifetime vs (theta/sigma)^2
    ax = axs[0, 1]
    z = (base.theta / sig) ** 2
    for i, n in enumerate(N):
        est = np.array([lifetime_mle(T[i, j], t_max) for j in range(sig.size)], dtype=object)
        tau, err, lb = est[:, 0].astype(float) * kappa, est[:, 1].astype(float) * kappa, est[:, 2].astype(bool)
        ax.errorbar(z[~lb], tau[~lb], yerr=err[~lb], color=cols[i], marker="o", ms=3, lw=1.3, label=f"N = {n}")
        if lb.any():
            ax.plot(z[lb], tau[lb], color=cols[i], marker="^", ls="none", ms=5, mfc="white")
    ax.axvline((base.theta / s_sp) ** 2, color=INK, ls="--", lw=1)
    ax.annotate("← flat state linearly unstable", xy=((base.theta / s_sp) ** 2, 0.97),
                xycoords=("data", "axes fraction"), fontsize=7, color=INK2, va="top", ha="right")
    ax.set(yscale="log", xlabel="(θ/σ)²", ylabel="mean time to hierarchy  (× 1/κ)")
    ax.set_title("(b) Arrhenius law: lifetime ~ exp(c·θ²/σ²)")
    ax.plot([], [], color=MUTED, marker="^", ls="none", mfc="white", label="no escape: lower bound")
    ax.legend(loc="upper left", fontsize=7)

    # (c) lifetime vs N at fixed sigma
    ax = axs[1, 0]
    pick = [j for j in range(sig.size) if sig[j] <= s_sp * 1.1 and
            all(np.isfinite(T[i, j]).sum() >= 4 for i in range(N.size))]
    for c, j in enumerate(pick):
        tau = np.array([lifetime_mle(T[i, j], t_max)[0] for i in range(N.size)]) * kappa
        err = np.array([lifetime_mle(T[i, j], t_max)[1] for i in range(N.size)]) * kappa
        ax.errorbar(N, tau, yerr=err, marker="o", color=CATEGORICAL[c % 8], lw=1.4, label=f"σ = {sig[j]:g}")
    if pick:
        j = pick[0]
        t0 = lifetime_mle(T[0, j], t_max)[0] * kappa
        ax.plot(N, t0 * N[0] / N, color=MUTED, ls="--", lw=1, label="∝ 1/N (one nucleus suffices)")
    ax.set(xscale="log", yscale="log", xlabel="group size N", ylabel="mean time to hierarchy  (× 1/κ)")
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("(c) Group size barely matters")

    # (d) from the first runaway agent to an ordered group
    ax = axs[1, 1]
    lag = (D["t_esc"] - D["t_nuc"]) * kappa
    data, pos = [], []
    for i in range(N.size):
        v = lag[i][np.isfinite(lag[i])]
        if v.size:
            data.append(v)
            pos.append(i)
    bp = ax.boxplot(data, positions=pos, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.2))
    for b, i in zip(bp["boxes"], pos):
        b.set(facecolor=cols[i], edgecolor=INK2, alpha=0.9)
    ax.set_xticks(range(N.size), [str(n) for n in N])
    ax.set(xlabel="group size N", ylabel="time from first |d| ≥ θ to S > ½  (× 1/κ)", ylim=(0, None))
    ax.set_title("(d) Avalanche after nucleation (all σ pooled)")

    fig.tight_layout()
    fig.suptitle(f"Escape from the egalitarian state  ({T.shape[-1]} seeds per point; runs stop at "
                 f"{t_max * kappa:.0f}/κ; σ_sp = {s_sp:.3g})", x=0.01, y=1.02, ha="left", fontsize=9, color=INK2)
    fig.text(0.0, -0.01, _variant_note(base), color=MUTED, fontsize=7, va="top", ha="left",
             transform=fig.transFigure)
    save(fig, out, "fig12_v1_escape")


def _loop_area(D: dict) -> np.ndarray:
    return np.trapezoid(np.abs(D["S_up"] - D["S_down"]), np.log10(D["x"]), axis=-1)


def _jump_x(x: np.ndarray, s_up: np.ndarray, level: float = 0.5) -> float:
    """First x on the up-ramp where S exceeds ``level`` (log-interpolated)."""
    k = np.argmax(s_up > level)
    if k == 0:
        return np.nan
    lx = np.log10(x)
    return 10 ** np.interp(level, [s_up[k - 1], s_up[k]], [lx[k - 1], lx[k]])


def fig_v1_hysteresis(path: str, out: Path, compare: str | None = None) -> None:
    """Variant 1 ramps: loops that do not close, compared with the original model."""
    D, base, cfg = load_npz(path)
    kappa = decay_rate(base)
    N, holds = D["N"], D["hold"]
    sig = D["x"] * base.delta / kappa
    s_sp = _sigma_sp(base)
    iN = N.size - 1
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"width_ratios": [1.3, 1, 1]})

    ax = axs[0]
    show = sorted({int(np.argmin(np.abs(holds - v))) for v in (0.5, 5.0, 50.0)})
    shades = _ordinal(len(show) + 1)[1:]
    for c, h in zip(shades, show):
        up, dn = D["S_up"][iN, h].mean(0), D["S_down"][iN, h].mean(0)
        ax.fill_between(sig, dn, up, color=c, alpha=0.2, lw=0)
        ax.plot(sig, up, color=c, lw=1.5, label=f"T = {holds[h]:g}/κ per step")
        ax.plot(sig, dn, color=c, lw=1.5, ls="--")
    ax.plot([], [], color=INK2, lw=1.2, label="ramp up (from flat)")
    ax.plot([], [], color=INK2, lw=1.2, ls="--", label="ramp down")
    ax.axvline(s_sp, color=INK, ls=":", lw=1)
    ax.text(s_sp * 1.08, 0.5, "σ_sp", fontsize=7, color=INK2)
    ax.axvline(2 * base.delta / kappa, color=MUTED, ls=":", lw=1)
    ax.text(2 * base.delta / kappa * 1.08, 0.5, "2δ/κ", fontsize=7, color=INK2)
    ax.set(xscale="log", xlabel="perception noise σ", ylabel="S = std(d) / std_perfect", ylim=(-0.02, 1.05))
    ax.legend(loc="center left", fontsize=7)
    ax.set_title(f"(a) Ramp loops, N = {N[iN]}")

    ax = axs[1]
    A = _loop_area(D)                                             # (N, hold, seed)
    for i, n in enumerate(N):
        m, e = _sem(A[i])
        ax.errorbar(holds, m, yerr=e, color=CATEGORICAL[i], marker="o", lw=1.4, label=f"variant 1, N = {n}")
    if compare:
        C, cb, _ = load_npz(compare)
        Ac = _loop_area(C)
        m, e = _sem(Ac[-1])
        ax.errorbar(C["hold"], m, yerr=e, color=MUTED, marker="s", ms=3.5, lw=1.2, ls="--",
                    label=f"original model, N = {C['N'][-1]}")
    ax.set(xscale="log", yscale="log", xlabel="time per step  T  (× 1/κ)",
           ylabel="loop area  ∫|S_up − S_down| d log₁₀σ")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("(b) Variant 1: the loop stays open")

    ax = axs[2]
    for i, n in enumerate(N):
        xj = np.array([[_jump_x(D["x"], D["S_up"][i, h, s]) for s in range(D["S_up"].shape[2])]
                       for h in range(holds.size)]) * base.delta / kappa
        m, e = _sem(xj)
        ax.errorbar(holds, m, yerr=e, color=CATEGORICAL[i], marker="o", lw=1.4, label=f"N = {n}")
    ax.axhline(s_sp, color=INK, ls=":", lw=1, label="σ_sp (linear instability)")
    ax.set(xscale="log", xlabel="time per step  T  (× 1/κ)", ylabel="σ where the up-ramp orders (S > ½)")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("(c) Ordering point drifts slowly with T")
    fig.tight_layout()
    fig.suptitle(f"Hysteresis, variant 1  ({D['S_up'].shape[2]} seeds; S averaged over each step; mean ± s.e.m.)",
                 x=0.01, y=1.03, ha="left", fontsize=9, color=INK2)
    fig.text(0.0, -0.01, _variant_note(base), color=MUTED, fontsize=7, va="top", ha="left",
             transform=fig.transFigure)
    save(fig, out, "fig13_v1_hysteresis")


def fig_nucleation(path: str, out: Path) -> None:
    """Variant 1: one escape from the flat state, every agent's d(t) around the event."""
    D, base, cfg = load_npz(path)
    d, t = D["d"], D["t"] - cfg["t_esc"]
    theta = base.theta
    # first agent to reach |d| >= theta (agents that never do get index len(t))
    hit = np.where((np.abs(d) >= theta).any(0), np.argmax(np.abs(d) >= theta, axis=0), d.shape[0])
    first = int(hit.argmin())
    t_nuc = t[hit[first]]
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axs[0]
    final = d[-1]
    norm = Normalize(-np.abs(final).max(), np.abs(final).max())
    for k in np.argsort(np.abs(final)):
        if k != first:
            ax.plot(t, d[:, k], color=DIV(norm(final[k])), lw=0.6, alpha=0.8)
    ax.plot(t, d[:, first], color=INK, lw=1.8, label="first agent to reach |d| = θ")
    ax.axhspan(-theta, theta, color=GRID, alpha=0.6, lw=0)
    ax.set_yscale("symlog", linthresh=theta, linscale=1.2)
    ax.set(ylabel="dominance $d_i$  (symlog; linear inside ±θ)")
    ax.legend(loc="upper left")
    ax.set_title(f"How a hierarchy nucleates  (N = {base.N}, σ = {cfg['sigma']:g}, θ = {theta:g}, "
                 f"σ_sp = {cfg['sigma_spinodal']:.3g})")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIV), ax=axs, label="final d", pad=0.015)

    ax = axs[1]
    act = (np.abs(d) >= theta).mean(1)
    S = d.std(1) / std_perfect(base)
    ax.plot(t, act, color=CATEGORICAL[1], label="fraction with |d| ≥ θ")
    ax.plot(t, S, color=CATEGORICAL[0], label="S = std(d)/std_perfect")
    for ax_ in axs:
        ax_.axvline(t_nuc, color=MUTED, ls="--", lw=1)
        ax_.axvline(0, color=MUTED, ls=":", lw=1)
    ax.text(t_nuc, 1.02, " nucleus", fontsize=7, color=INK2, va="bottom", ha="left")
    ax.text(0, 1.02, " S = ½", fontsize=7, color=INK2, va="bottom", ha="left")
    ax.set(xlabel="time relative to escape (sweeps)", ylabel="fraction / S", ylim=(0, 1.0), xlim=(t[0], t[-1]))
    ax.legend(loc="center left")
    fig.text(0.0, -0.01, _variant_note(base) + f"; escape at t = {cfg['t_esc']} sweeps from a flat start",
             color=MUTED, fontsize=7, va="top", ha="left", transform=fig.transFigure)
    save(fig, out, "fig14_v1_nucleation")


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("single", "phase", "scaling", "fss", "hysteresis", "bistability",
                 "escape", "nucleation", "v1-hysteresis", "v1-bistability"):
        sp = sub.add_parser(name)
        sp.add_argument("path")
        sp.add_argument("--out", default="figures")
        if name == "single":
            sp.add_argument("--color-by", choices=("rank", "q"), default="rank")
        if name == "v1-hysteresis":
            sp.add_argument("--compare", default=None, help="original-model hysteresis .npz to overlay")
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
    elif a.cmd == "scaling":
        fig_scaling(a.path, out)
    elif a.cmd == "fss":
        fig_fss(a.path, out)
        fig_resolution(a.path, out)
    elif a.cmd == "hysteresis":
        fig_hysteresis(a.path, out)
    elif a.cmd == "bistability":
        fig_bistability(a.path, out)
    elif a.cmd == "escape":
        fig_escape(a.path, out)
    elif a.cmd == "nucleation":
        fig_nucleation(a.path, out)
    elif a.cmd == "v1-hysteresis":
        fig_v1_hysteresis(a.path, out, a.compare)
    else:
        fig_v1_bistability(a.path, out)


if __name__ == "__main__":
    main()
