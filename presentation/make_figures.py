"""Slide-sized redraws of the project figures for presentation.tex (reads data/*.npz only).

    python presentation/make_figures.py            # from the project root -> presentation/figures/

Fewer panels and larger type than the report figures in figures/; Fira Sans (the slide
font) from TeX Live so figures and slides match; colours = the deck palette.
Missing data files are skipped with a message, so the script can be rerun piecemeal.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

import plot as P  # noqa: E402  (loaders and helpers; its style is not applied)
from model import decay_rate, load_run, std_perfect  # noqa: E402

OUT = ROOT / "presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

for _w in ("Regular", "Bold", "Italic", "SemiBold"):
    _p = f"/usr/share/texlive/texmf-dist/fonts/opentype/public/fira/FiraSans-{_w}.otf"
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
BLUE, ORANGE, GREEN, GREY, RED = "#1f6fb4", "#d97a1e", "#2a9d78", "#6e7079", "#c0392b"
INK, GRID = "#222222", "#e6e6e3"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Fira Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Fira Sans", "mathtext.it": "Fira Sans:italic",
    "mathtext.bf": "Fira Sans:bold",
    "font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#333333",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False,
    "lines.linewidth": 2.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
RAMP = LinearSegmentedColormap.from_list("deck_blue", ["#b9d3ee", "#6fa3d9", BLUE, "#123f6b"])
XLAB = r"scaled noise  $x = \sigma\kappa/\delta$"


def ordinal(n: int) -> list:
    return [RAMP(v) for v in np.linspace(0.0, 1.0, n)]


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, transparent=(ext == "pdf"))
    plt.close(fig)
    print("saved", name)


def need(path: str) -> bool:
    if not Path(path).exists():
        print(f"skip: {path} missing")
        return False
    return True


def logx(ax, xlabel=XLAB):
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)


# ----------------------------------------------------------------------------- base model
def title_hero() -> None:
    """Formation of a hierarchy from identical agents: right-hand art for the title slide."""
    if not need("data/identical.npz"):
        return
    p, r = load_run("data/identical.npz")
    t, D = r["t_snap"], r["d_snap"]
    m = t <= 800
    rank = np.argsort(np.argsort(-D[m][-1]))
    fig, ax = plt.subplots(figsize=(5.6, 7.2))
    for k in np.argsort(-rank):
        ax.plot(t[m], D[m, k], color=RAMP(1 - rank[k] / (p.N - 1)), lw=1.3, alpha=0.95)
    ax.set_axis_off()
    ax.set_xlim(0, t[m][-1])
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "title_hero.png", dpi=200, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print("saved title_hero")


def formation() -> None:
    """One run: trajectories (formation) + escalation dies out + linearity."""
    if not need("data/identical.npz"):
        return
    p, r = load_run("data/identical.npz")
    t, D = r["t_snap"], r["d_snap"]
    tmax = 1500
    m = t <= tmax
    rank = np.argsort(np.argsort(-D[m][-1]))
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    for k in np.argsort(-rank):
        ax.plot(t[m], D[m, k], color=RAMP(1 - rank[k] / (p.N - 1)), lw=1.0)
    dm = 2 * p.delta / decay_rate(p)
    for s in (1, -1):
        ax.axhline(s * dm, color=GREY, ls="--", lw=1)
    ax.text(tmax, dm * 1.04, r"$+2\delta/\kappa$", ha="right", va="bottom", color=GREY, fontsize=11)
    ax.set(xlim=(0, tmax), xlabel="time (sweeps = N contests)", ylabel=r"dominance $d_i$")
    ax.set_title(f"N = {p.N} identical agents, all start at d = 0")

    ax = axs[1]
    tt, tl = r["t"], r["t_lin"]
    tm = 600
    ax.plot(tt[tt <= tm], r["std_d"][tt <= tm] / std_perfect(p), color=BLUE, label="hierarchy strength S")
    ax.plot(tl[tl <= tm], r["h_prime"][tl <= tm], "o", color=ORANGE, ms=7, label="linearity h'")
    ax.axvline(1 / decay_rate(p), color=GREY, ls=":", lw=1.2)
    ax.text(1 / decay_rate(p) * 1.04, 0.08, "memory time 1/κ", color=GREY, fontsize=11)
    ax.set(xlim=(0, tm), ylim=(0, 1.08), xlabel="time (sweeps)", ylabel="")
    ax.legend(loc="lower right")
    ax.set_title("Rank order fixed early, spread follows")
    fig.tight_layout(w_pad=2)
    save(fig, "s_formation")


def phase() -> None:
    """(mu, sigma) heatmaps of linearity and escalation with the sigma = 2 delta / kappa line."""
    if not need("data/phase.npz"):
        return
    data, base, _ = P.load_sweep("data/phase.npz")
    mu, sigma = data["mu"], data["sigma"]
    kappa = -np.log1p(-mu)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
    for ax, (key, title, vmax) in zip(axs, (("h_prime", "Linearity  h'", 1.0),
                                             ("frac_hh", "Escalated fights  (H–H fraction)", 0.25))):
        val = np.nanmean(data[key], -1)
        im = ax.pcolormesh(P._edges(sigma), P._edges(mu), val, cmap=RAMP, norm=Normalize(0, vmax),
                           shading="flat", rasterized=True)
        fig.colorbar(im, ax=ax, pad=0.02)
        ax.plot(2 * base.delta / kappa, mu, color=ORANGE, ls="--", lw=2.2)
        ax.set(xscale="log", yscale="log", xlim=P._edges(sigma)[[0, -1]], ylim=P._edges(mu)[[0, -1]],
               xlabel=r"perception noise $\sigma$")
        ax.set_title(title)
        ax.grid(False)
    axs[0].set_ylabel(r"forgetting rate $\mu$ (per sweep)")
    axs[0].text(2 * base.delta / kappa[3] * 1.5, mu[3], r"$\sigma = 2\delta/\kappa$", color=ORANGE,
                fontsize=12, va="center", fontweight="semibold")
    fig.tight_layout(w_pad=2)
    save(fig, "s_phase")


def collapse() -> None:
    """Linearity at four forgetting rates: vs sigma, and vs the scaled noise (collapse)."""
    if not need("data/phase.npz"):
        return
    data, base, _ = P.load_sweep("data/phase.npz")
    mu, sigma = data["mu"], data["sigma"]
    idx = np.unique(np.round(np.linspace(0, mu.size - 1, 6)[:-1]).astype(int))[:4]
    cols = [BLUE, ORANGE, GREEN, RED]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    m, s = P._mean_std(data["h_prime"])
    for c, i in enumerate(idx):
        kappa = -np.log1p(-mu[i])
        for ax, x in zip(axs, (sigma, sigma * kappa / base.delta)):
            ax.plot(x, m[i], "o-", ms=4, color=cols[c], label=rf"$\mu$ = {mu[i]:.2g}")
    logx(axs[0], r"perception noise $\sigma$")
    logx(axs[1])
    axs[0].set(ylabel="linearity  h'", ylim=(0, 1.05))
    axs[0].legend(loc="lower left")
    axs[0].set_title("Different forgetting rates…")
    axs[1].set_title(r"…one curve in $\sigma\kappa/\delta$")
    axs[1].axvspan(2, 3, color=ORANGE, alpha=0.15, lw=0)
    fig.tight_layout(w_pad=2)
    save(fig, "s_collapse")


def group_size() -> None:
    """h' vs N (observed) and adjacent-rank resolution vs N (explanation)."""
    if not (need("data/scaling.npz") and need("data/fss.npz")):
        return
    data, base, _ = P.load_sweep("data/scaling.npz")
    N, sigma = data["N"], data["sigma"]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax = axs[0]
    m, s = P._mean_std(data["h_prime"])
    cols = [BLUE, GREEN, ORANGE, RED]
    for c in range(sigma.size):
        x = sigma[c] * decay_rate(base) / base.delta
        ax.errorbar(N, m[:, c], yerr=s[:, c], marker="o", ms=5, capsize=2, color=cols[c], label=f"x = {x:.2g}")
    nn = np.geomspace(N.min(), N.max(), 100)
    ax.plot(nn, 3 / (nn + 1), color=GREY, ls="--", lw=1.2, label="random")
    ax.set(xscale="log", xlabel="group size N", ylabel="linearity  h'", ylim=(0, 1.05))
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.73), ncols=2, fontsize=10)
    ax.set_title("Large groups lose linearity…")

    D, b2, _ = P.load_npz("data/fss.npz")
    Nf, x = D["N"], D["x"]
    ax = axs[1]
    cols2 = ordinal(Nf.size)
    for i, n in enumerate(Nf):
        ax.plot(x, D["P_rand_mean"][i].mean(-1), color=cols2[i], lw=1.6)
        ax.plot(x, D["P_adj_mean"][i].mean(-1), color=cols2[i], lw=1.6, ls="--")
    ax.plot([], [], color=GREY, label="random pair")
    ax.plot([], [], color=GREY, ls="--", label="rank neighbours")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    logx(ax)
    ax.set(ylabel="P(higher-ranked wins)", ylim=(0.45, 1.0))
    ax.legend(loc="upper right")
    ax.text(0.3, 0.468, "N = 1600", color=cols2[-1], fontsize=10)
    ax.text(0.3, 0.83, "N = 25", color=cols2[0], fontsize=10)
    ax.set_title("…because neighbours become a coin flip")
    fig.tight_layout(w_pad=2)
    save(fig, "s_groupsize")


def fss() -> None:
    """Order parameter for all N, susceptibility, and its peak vs N."""
    if not need("data/fss.npz"):
        return
    D, base, _ = P.load_npz("data/fss.npz")
    N, x = D["N"], D["x"]
    cols = ordinal(N.size)
    chi = N[:, None, None] * D["S_var"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for i, n in enumerate(N):
        axs[0].plot(x, D["S_mean"][i].mean(-1), color=cols[i], lw=1.8, label=f"{n}")
        axs[1].plot(x, chi[i].mean(-1), color=cols[i], lw=1.6)
    logx(axs[0])
    axs[0].set(ylabel="hierarchy strength  S", ylim=(0, 1.05))
    axs[0].legend(title="N", loc="lower left", ncols=2, fontsize=9, title_fontsize=10)
    axs[0].set_title("Order parameter: same for all N")
    logx(axs[1])
    axs[1].set(ylabel=r"$\chi = N\,\mathrm{Var}(S)$", ylim=(0, None))
    axs[1].set_title("Susceptibility peak at x ≈ 3")
    ax = axs[2]
    peak = chi.mean(-1).max(1)
    ax.plot(N, peak[0] * N / N[0], color=GREY, ls="--", lw=1.3, label="first-order: ~ N")
    ax.plot(N, peak[0] * np.sqrt(N / N[0]), color=GREY, ls=":", lw=1.5, label="critical: ~ N^(γ/ν)")
    ax.plot(N, peak, "o-", color=ORANGE, ms=6, lw=2.4, label="simulation")
    ax.set(xscale="log", yscale="log", xlabel="group size N", ylabel=r"peak $\chi$")
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("Peak does not grow")
    fig.tight_layout(w_pad=1.5)
    save(fig, "s_fss")


def hysteresis() -> None:
    """Original model: ramp loops, loop area vs ramp time, and the two-start test."""
    if not (need("data/hysteresis.npz") and need("data/bistability.npz")):
        return
    D, base, _ = P.load_npz("data/hysteresis.npz")
    N, holds, x = D["N"], D["hold"], D["x"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax = axs[0]
    iN = N.size - 1
    for c, v in zip((RAMP(0.25), RAMP(0.6), RAMP(1.0)), (0.15, 1.5, 15.0)):
        h = int(np.argmin(np.abs(holds - v)))
        up, dn = D["S_up"][iN, h].mean(0), D["S_down"][iN, h].mean(0)
        ax.fill_between(x, dn, up, color=c, alpha=0.2, lw=0)
        ax.plot(x, up, color=c, label=f"{holds[h]:g}/κ per step")
        ax.plot(x, dn, color=c, ls="--")
    logx(ax)
    ax.set(ylabel="S", ylim=(0, 1.05))
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title(f"Ramp up (—) and down (- -), N = {N[iN]}")
    ax = axs[1]
    A = P._loop_area(D)
    for c, (i, n) in zip((BLUE, GREEN, ORANGE), enumerate(N)):
        ax.plot(holds, A[i].mean(-1), "o-", color=c, ms=5, label=f"N = {n}")
    sl = holds >= 0.5
    ax.plot(holds[sl], A[-1, sl].mean(-1)[0] * holds[sl][0] / holds[sl], color=GREY, ls="--", lw=1.3,
            label="~ 1/T: pure lag")
    ax.set(xscale="log", yscale="log", xlabel="time per step T (× 1/κ)", ylabel="loop area")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Loop closes when ramped slowly")
    B, bb, cfg = P.load_npz("data/bistability.npz")
    ax = axs[2]
    i, j = B["N"].size - 1, int(np.argmin(np.abs(B["x"] - 3)))
    t = B["t"] * decay_rate(bb)
    for m_, c, lab in ((0, BLUE, "flat start"), (1, ORANGE, "perfect hierarchy")):
        for k, s in enumerate(B["S"][i, j, m_]):
            ax.plot(t, s, color=c, lw=1.0, alpha=0.7, label=lab if k == 0 else None)
    ax.set(xlabel="time (× 1/κ)", ylabel="S", ylim=(0, 1.05), xlim=(0, t[-1]))
    ax.legend(loc="center right", fontsize=10)
    ax.set_title(f"Two starts, x = {B['x'][j]:g}: one state")
    fig.tight_layout(w_pad=1.5)
    save(fig, "s_hysteresis")


# ----------------------------------------------------------------------------- variant 1
def v1_rate() -> None:
    """Growth rate of a small perturbation of the flat state vs sigma (variant 1)."""
    from model import Params
    from transition import flat_growth_rate, spinodal_sigma
    p = Params(theta=5.0, delta_dd=0.0)
    s = np.linspace(0.6, 4.0, 400)
    lam = flat_growth_rate(s, p)
    ssp = spinodal_sigma(p)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axhline(0, color=GREY, lw=1)
    ax.plot(s, lam / decay_rate(p), color=BLUE, lw=2.4)
    ax.fill_between(s, -1.2, 0, where=s < ssp, color=GREEN, alpha=0.12, lw=0)
    ax.fill_between(s, 0, 12, where=s > ssp, color=ORANGE, alpha=0.12, lw=0)
    ax.axvline(ssp, color=ORANGE, ls="--", lw=1.6)
    ax.text(ssp * 1.03, 6, rf"$\sigma_{{sp}}$ = {ssp:.2f}", color=ORANGE, fontsize=12)
    ax.text(0.7, 2.0, "flat state\nstable", color=GREEN, fontsize=12)
    ax.text(2.6, 9.0, "unstable", color=ORANGE, fontsize=12)
    ax.set(xlabel=r"perception noise $\sigma$   ($\theta = 5$)", ylabel=r"growth rate $\lambda/\kappa$",
           ylim=(-1.2, 12), xlim=(s[0], s[-1]))
    fig.tight_layout()
    save(fig, "s_v1_rate")


def v1_nucleation() -> None:
    if not need("data/v1_nucleation.npz"):
        return
    D, base, cfg = P.load_npz("data/v1_nucleation.npz")
    d, t = D["d"], D["t"] - cfg["t_esc"]
    th = base.theta
    hit = np.where((np.abs(d) >= th).any(0), np.argmax(np.abs(d) >= th, axis=0), d.shape[0])
    first = int(hit.argmin())
    t_nuc = t[hit[first]]
    final = d[-1]
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    order = np.argsort(np.abs(final))
    lim = np.abs(final).max()
    div = LinearSegmentedColormap.from_list("bo", [BLUE, "#d9d9d6", ORANGE])
    for k in order:
        if k != first:
            ax.plot(t, d[:, k], color=div((final[k] / lim + 1) / 2), lw=0.7, alpha=0.85)
    ax.plot(t, d[:, first], color=INK, lw=2.4, label="the first agent to break away")
    ax.axhspan(-th, th, color=GRID, alpha=0.8, lw=0)
    ax.axvline(t_nuc, color=GREY, ls="--", lw=1.2)
    ax.text(t_nuc, lim * 0.9, "  nucleus", color=GREY, fontsize=11, va="top")
    ax.set_yscale("symlog", linthresh=th, linscale=1.3)
    ax.set(xlim=(t[0], t[-1]), xlabel="time relative to ordering (sweeps)",
           ylabel=r"$d_i$  (linear inside $\pm\theta$)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "s_v1_nucleation")


def v1_bistability() -> None:
    if not need("data/v1_bistability.npz"):
        return
    D, base, cfg = P.load_npz("data/v1_bistability.npz")
    kappa = decay_rate(base)
    sig = D["x"] * base.delta / kappa
    t = D["t"] * kappa
    i = D["N"].size - 1
    fig, axs = plt.subplots(1, sig.size, figsize=(12.5, 3.3), sharey=True)
    for j, ax in enumerate(axs):
        for m_, c, lab in ((0, BLUE, "flat start"), (1, ORANGE, "perfect hierarchy")):
            for k, s in enumerate(D["S"][i, j, m_]):
                ax.plot(t, s, color=c, lw=1.1, alpha=0.75, label=lab if k == 0 else None)
        ax.set_title(rf"$\sigma$ = {sig[j]:g}")
        ax.set(xlabel="time (× 1/κ)", xlim=(0, t[-1]), ylim=(-0.03, 1.08))
    axs[0].set_ylabel("S")
    axs[0].legend(loc="center right", fontsize=10)
    fig.tight_layout(w_pad=1)
    save(fig, "s_v1_bistability")


def v1_escape() -> None:
    if not need("data/v1_escape.npz"):
        return
    D, base, cfg = P.load_npz("data/v1_escape.npz")
    N, sig, kappa = D["N"], D["sigma"], decay_rate(base)
    t_max, ssp = cfg["t_max_sweeps"], cfg["sigma_spinodal"]
    T = D["t_esc"]
    cols = ordinal(N.size)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax = axs[0]
    iN = int(np.argmin(np.abs(N - 200)))
    show = [j for j in range(sig.size) if np.round(sig[j], 2) in (1.2, 1.3, 1.4, 1.6)]
    uu = np.linspace(0, 4, 400)
    for c, j in zip((BLUE, GREEN, ORANGE, RED), show):
        t = T[iN, j]
        tau = P.lifetime_mle(t, t_max)[0]
        ok = uu <= t_max / tau  # censored runs: survival is only known up to the end of the runs
        ax.step(uu[ok], (t[None, :] / tau > uu[ok, None]).mean(1), where="post", color=c, lw=2,
                label=rf"$\sigma$ = {sig[j]:g}")
    ax.plot(uu, np.exp(-uu), color=GREY, ls="--", lw=1.4, label="memoryless")
    ax.set(yscale="log", ylim=(0.8 / T.shape[-1], 1.1), xlim=(0, 4),
           xlabel=r"time / mean lifetime", ylabel="P(still egalitarian)")
    ax.legend(loc="upper right", fontsize=10)
    ax.set_title(f"Random vs. sure escape (N = {N[iN]})")

    ax = axs[1]
    z = (base.theta / sig) ** 2
    for i, n in enumerate(N):
        est = [P.lifetime_mle(T[i, j], t_max) for j in range(sig.size)]
        tau = np.array([e[0] for e in est]) * kappa
        lb = np.array([e[2] for e in est])
        ax.plot(z[~lb], tau[~lb], "o-", color=cols[i], ms=4, lw=1.5, label=f"{n}")
        ax.plot(z[lb], tau[lb], "^", color=cols[i], ms=6, mfc="white")
    ax.axvline((base.theta / ssp) ** 2, color=ORANGE, ls="--", lw=1.5)
    ax.set(yscale="log", xlabel=r"$(\theta/\sigma)^2$", ylabel="mean lifetime (× 1/κ)")
    ax.legend(title="N", fontsize=8, title_fontsize=9, ncols=2, loc="lower right")
    ax.text((base.theta / ssp) ** 2 * 0.97, 30, r"$\sigma_{sp}$", color=ORANGE, ha="right", fontsize=12)
    ax.set_title(r"Lifetime explodes below $\sigma_{sp}$")

    ax = axs[2]
    show = [j for j in range(sig.size) if np.round(sig[j], 2) in (1.2, 1.3, 1.4, 1.6)]
    for c, j in zip((BLUE, GREEN, ORANGE, RED), show):
        tau = np.array([P.lifetime_mle(T[i, j], t_max)[0] for i in range(N.size)]) * kappa
        ax.plot(N, tau, "o-", color=c, ms=5)
        ax.text(N[-1] * 1.15, tau[-1], rf"$\sigma$ = {sig[j]:g}", color=c, va="center", fontsize=11)
    t0 = P.lifetime_mle(T[0, show[0]], t_max)[0] * kappa
    ax.plot(N, t0 * N[0] / N, color=GREY, ls="--", lw=1.2)
    ax.text(N[1], t0 * N[0] / N[1] * 0.3, "~ 1/N", color=GREY, fontsize=11)
    ax.set(xscale="log", yscale="log", xlabel="group size N", ylabel="mean lifetime (× 1/κ)",
           xlim=(N[0] * 0.8, N[-1] * 3.2))
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()
    ax.set_title("Larger groups escape sooner")
    fig.tight_layout(w_pad=1.5)
    save(fig, "s_v1_escape")


def v1_hysteresis() -> None:
    if not (need("data/v1_hysteresis.npz") and need("data/hysteresis.npz")):
        return
    D, base, _ = P.load_npz("data/v1_hysteresis.npz")
    kappa = decay_rate(base)
    N, holds = D["N"], D["hold"]
    sig = D["x"] * base.delta / kappa
    from transition import spinodal_sigma
    ssp = spinodal_sigma(base)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    iN = N.size - 1
    for c, v in zip((RAMP(0.25), RAMP(0.6), RAMP(1.0)), (0.5, 5.0, 50.0)):
        h = int(np.argmin(np.abs(holds - v)))
        up, dn = D["S_up"][iN, h].mean(0), D["S_down"][iN, h].mean(0)
        ax.fill_between(sig, dn, up, color=c, alpha=0.18, lw=0)
        ax.plot(sig, up, color=c, label=f"{holds[h]:g}/κ per step")
        ax.plot(sig, dn, color=c, ls="--")
    ax.axvline(ssp, color=ORANGE, ls="--", lw=1.4)
    ax.text(ssp * 1.1, 0.08, r"$\sigma_{sp}$", color=ORANGE, fontsize=12)
    ax.axvline(2 * base.delta / kappa, color=GREY, ls=":", lw=1.4)
    ax.text(2 * base.delta / kappa * 1.1, 0.08, r"$2\delta/\kappa$", color=GREY, fontsize=12)
    ax.set(xscale="log", xlabel=r"perception noise $\sigma$  ($\theta$ = 5)", ylabel="S", ylim=(-0.02, 1.05))
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 0.08), fontsize=10)
    ax.set_title(f"Ramp up (—) from flat, down (- -), N = {N[iN]}")
    ax = axs[1]
    A = P._loop_area(D)
    for c, (i, n) in zip((BLUE, GREEN, ORANGE), enumerate(N)):
        ax.plot(holds, A[i].mean(-1), "o-", color=c, ms=5, label=f"variant, N = {n}")
    C, _, _ = P.load_npz("data/hysteresis.npz")
    ax.plot(C["hold"], P._loop_area(C)[-1].mean(-1), "s--", color=GREY, ms=4, lw=1.5,
            label=f"original, N = {C['N'][-1]}")
    ax.set(xscale="log", yscale="log", xlabel="time per step T (× 1/κ)", ylabel="loop area")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("The loop stays open")
    fig.tight_layout(w_pad=2)
    save(fig, "s_v1_hysteresis")


if __name__ == "__main__":
    for f in (title_hero, formation, phase, collapse, group_size, fss, hysteresis,
              v1_rate, v1_nucleation, v1_bistability, v1_escape, v1_hysteresis):
        f()
