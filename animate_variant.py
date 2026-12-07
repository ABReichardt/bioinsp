"""Animations for variant 1 (dove–dove contests change nothing, hawk threshold theta = 5).

    python animate_variant.py             # both
    python animate_variant.py nucleation  # figures/anim_v1_nucleation.gif  (~2 min)
    python animate_variant.py hysteresis  # figures/anim_v1_hysteresis.gif  (~1 min)

nucleation: a flat group at sigma = 1.3 < sigma_sp: a long quiet period (fast-forwarded), then one
agent breaks away and the whole group orders within ~1 memory time. Left: every agent's
d (the y-axis starts zoomed in on ±1.4 theta and zooms out as the hierarchy grows), agents placed by their final rank, so the flat line tilting into a diagonal is the hierarchy
forming. Right: S(t) and the fraction of contests in which anybody plays hawk.
hysteresis: the noise is ramped up from a flat group over the full range and back down,
as in fig13 / slide 15. Right: S against sigma; the loop between the up and down
branches is shaded as it closes (or doesn't). Left: the group (current rank, d).
Always writes GIFs (they go on GitHub), about 3 MB each.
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
from model import Params, decay_rate  # noqa: E402
from transition import Sim, spinodal_sigma  # noqa: E402

BASE = Params(N=100, theta=5.0, delta_dd=0.0)
UP, DOWN, HIGHLIGHT = plot.CATEGORICAL[0], plot.CATEGORICAL[1], plot.INK


def save_gif(anim: animation.FuncAnimation, fig: plt.Figure, out: Path, fps: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# Nucleation
# ---------------------------------------------------------------------------

def find_seed(p: Params, sigma: float, lo: int, hi: int, max_seed: int = 200) -> tuple[int, int]:
    """First seed whose flat group orders (S > 1/2) between lo and hi sweeps."""
    for seed in range(max_seed):
        sim = Sim(p.replace(seed=seed))
        t = 0
        while t < hi:
            sim.advance(sigma, 10)
            t += 10
            if sim.d.std() / sim.s_perf > 0.5:
                break
        if lo <= t < hi:
            return seed, t
    raise SystemExit(f"no seed escaped between {lo} and {hi} sweeps; change --sigma or the window")


def record_every_sweep(p: Params, sigma: float, n_sweeps: int) -> dict[str, np.ndarray]:
    sim = Sim(p)
    D = np.empty((n_sweeps + 1, p.N))
    hawk = np.empty(n_sweeps + 1)
    D[0], hawk[0] = sim.d, 0.0
    for t in range(1, n_sweeps + 1):
        c0 = sim.counts.copy()
        sim.advance(sigma, 1)
        dc = sim.counts - c0
        D[t] = sim.d
        hawk[t] = (dc[0] + dc[1]) / dc.sum()
    return {"t": np.arange(n_sweeps + 1), "D": D, "hawk": hawk, "S": D.std(1) / sim.s_perf}


def anim_nucleation(out: Path, sigma: float, N: int, fps: int) -> None:
    p = BASE.replace(N=N)
    kappa = decay_rate(p)
    seed, t_esc = find_seed(p, sigma, lo=600, hi=2500)
    print(f"seed {seed}: ordered after ~{t_esc} sweeps")
    after = int(3 / kappa)
    R = record_every_sweep(p.replace(seed=seed), sigma, t_esc + after)
    t, D, S = R["t"], R["D"], R["S"]
    hawk = np.convolve(R["hawk"], np.ones(10) / 10, mode="same")  # 10-sweep mean
    t_nuc = int(np.argmax(np.abs(D).max(1) >= p.theta))
    lead = int(np.argmax(np.abs(D[t_nuc])))
    final_rank = np.argsort(np.argsort(-D[-1]))

    # frames: fast-forward the quiet phase, then 1 sweep per frame around the escape
    slow_from = max(0, t_nuc - 120)
    frames = np.unique(np.concatenate([np.arange(0, slow_from, 12), np.arange(slow_from, t_nuc + 250, 2),
                                       np.arange(t_nuc + 250, t[-1] + 1, 5), [t[-1]] * 30]))

    plot.set_style()
    fig = plt.figure(figsize=(10, 4.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.2, wspace=0.25, bottom=0.17, top=0.92)
    ax = fig.add_subplot(gs[:, 0])
    ax_s = fig.add_subplot(gs[0, 1])
    ax_h = fig.add_subplot(gs[1, 1], sharex=ax_s)

    # camera: the y-range follows the data and only ever zooms out, starting at ±1.4 theta,
    # so the small pre-escape fluctuations are visible and the final hierarchy is undistorted
    zoom = np.maximum.accumulate(np.maximum(1.15 * np.abs(D).max(1), 1.4 * p.theta))
    ax.set(xlim=(-2, N + 1), ylim=(-zoom[0], zoom[0]), xlabel="agent (ordered by final rank, 0 = top)",
           ylabel="dominance $d$")
    for s in (1, -1):
        ax.axhline(s * p.theta, color=plot.MUTED, ls="--", lw=0.9)
    ax.annotate("±θ: gap that triggers hawk", (N + 0.5, p.theta), xytext=(0, 2), textcoords="offset points",
                ha="right", va="bottom", color=plot.MUTED, fontsize=8)
    zoom_txt = ax.text(0.98, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                       color=plot.MUTED)
    colors = plot.SEQ_ORDINAL.reversed()(Normalize(0, N - 1)(final_rank))
    colors[lead] = matplotlib.colors.to_rgba(HIGHLIGHT)
    sizes = np.full(N, 22.0)
    sizes[lead] = 70.0
    scat = ax.scatter(final_rank, D[0], c=colors, s=sizes, edgecolors="white", linewidths=0.4, zorder=3)
    title = ax.set_title("")
    phase = ax.text(0.03, 0.04, "", transform=ax.transAxes, va="bottom", fontsize=10,
                    fontweight="semibold", color=plot.CATEGORICAL[1])

    tm = t * kappa  # memory times
    ax_s.set(xlim=(0, tm[-1]), ylim=(-0.03, 1.1), ylabel="hierarchy strength S")
    ax_h.set(ylim=(0, 1.05 * hawk.max()), ylabel="contests with a hawk", xlabel="time (memory times 1/κ)")
    plt.setp(ax_s.get_xticklabels(), visible=False)
    ax_s.set_title("Order and hawk activity")
    marks = [a.axvline(t_nuc * kappa, color=HIGHLIGHT, lw=0.8, ls=":") for a in (ax_s, ax_h)]
    marks.append(ax_s.text(t_nuc * kappa, 1.02, " one agent reaches θ", fontsize=7.5, color=HIGHLIGHT,
                           va="bottom"))
    (l_s,) = ax_s.plot([], [], color=UP)
    (l_h,) = ax_h.plot([], [], color=UP)
    fig.text(0.01, 0.015, f"Variant 1: dove–dove contests change nothing.  N = {N}, σ = {sigma:g} "
             f"(σ_sp = {spinodal_sigma(p):.2f}), θ = {p.theta:g}, μ = {p.mu:g}, seed = {seed}.  "
             "Black: the agent that breaks away.", color=plot.MUTED, fontsize=7)

    def update(k: int):
        title.set_text(f"t = {tm[k]:.1f} memory times  ({t[k]} sweeps)")
        if k < slow_from:
            phase.set_text("quiet: fast-forward ×6")
        elif k < t_nuc:
            phase.set_text("one agent pulls ahead…")
        elif S[k] < 0.9:
            phase.set_text("cascade: the whole group orders")
        else:
            phase.set_text("hierarchy formed")
        scat.set_offsets(np.column_stack([final_rank, D[k]]))
        ax.set_ylim(-zoom[k], zoom[k])
        zoom_txt.set_text(f"y-axis: ±{zoom[k]:.0f}" + ("  (zoomed out)" if zoom[k] > zoom[0] else "  (zoomed in)"))
        for m in marks:
            m.set_visible(k >= t_nuc)
        l_s.set_data(tm[: k + 1], S[: k + 1])
        l_h.set_data(tm[: k + 1], hawk[: k + 1])
        return []

    save_gif(animation.FuncAnimation(fig, update, frames=frames, blit=False), fig, out, fps)


# ---------------------------------------------------------------------------
# Hysteresis
# ---------------------------------------------------------------------------

def anim_hysteresis(out: Path, N: int, hold: float, fps: int, seed: int = 3) -> None:
    p = BASE.replace(N=N, seed=seed)
    kappa = decay_rate(p)
    sig = np.geomspace(0.5, 1000.0, 61)  # same range as fig13
    n = sig.size
    path = np.concatenate([sig, sig[::-1][1:]])  # up, then down
    per_step = 2
    sub = int(round(hold / kappa)) // per_step
    sim = Sim(p)
    D, S, step = [], [], []
    for k, s in enumerate(path):
        for _ in range(per_step):
            sim.advance(s, sub)
            D.append(sim.d.copy())
            S.append(sim.d.std() / sim.s_perf)
            step.append(k)
    D, S, step = np.array(D), np.array(S), np.array(step)
    S_path = S.reshape(-1, per_step).mean(1)  # mean S over each hold
    S_up = S_path[:n]
    S_dn = np.concatenate([[S_up[-1]], S_path[n:]])[::-1]  # down branch on the ascending sigma grid
    frames = np.concatenate([np.arange(D.shape[0]), [D.shape[0] - 1] * 40])
    ssp, dmax_sig = spinodal_sigma(p), 2 * p.delta / kappa

    plot.set_style()
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(bottom=0.17, top=0.9, wspace=0.25, left=0.07, right=0.98)
    lim = 1.08 * np.abs(D).max()
    ax.set(xlim=(-2, N + 1), ylim=(-lim, lim), xlabel="current rank (0 = top)", ylabel="dominance $d$")
    ax.axhline(0, color=plot.MUTED, lw=0.6)
    scat = ax.scatter(np.arange(N), D[0], s=18, color=UP, edgecolors="white", linewidths=0.4, zorder=3)
    title = ax.set_title("")
    arrow = ax.text(0.03, 0.04, "", transform=ax.transAxes, va="bottom", fontsize=11, fontweight="semibold")

    ax_r.set(xscale="log", xlim=(0.45, 1100), ylim=(-0.03, 1.1), xlabel=f"perception noise σ  (θ = {p.theta:g})",
             ylabel="hierarchy strength S")
    ax_r.axvline(ssp, color=plot.MUTED, ls="--", lw=0.9)
    ax_r.text(ssp * 1.08, 0.04, "σ_sp", color=plot.MUTED, fontsize=9)
    ax_r.axvline(dmax_sig, color=plot.MUTED, ls=":", lw=0.9)
    ax_r.text(dmax_sig * 1.08, 0.04, "2δ/κ", color=plot.MUTED, fontsize=9)
    ax_r.set_title(f"Ramp up from flat, then down  ({hold:g} memory times per step)")
    (l_up,) = ax_r.plot([], [], "-", color=UP, lw=2, label="noise going up (from flat)")
    (l_dn,) = ax_r.plot([], [], "--", color=DOWN, lw=2, label="noise going down")
    (dot,) = ax_r.plot([], [], "o", ms=9, mfc="none", mew=1.8, color=HIGHLIGHT)
    ax_r.legend(loc="lower center", bbox_to_anchor=(0.42, 0.06))
    fill = []
    split = 10.0  # below: the real (open) loop; above: lag of the old crossover
    lag_note = ax_r.annotate("lag, not hysteresis:\ncloses on slower ramps", xy=(170, 0.7), xytext=(12, 0.4),
                             ha="center", va="center", fontsize=9, color=plot.MUTED,
                             arrowprops=dict(arrowstyle="->", color=plot.MUTED, lw=1.2))
    lag_note.set_visible(False)
    note = ax_r.annotate("loop stays open:\nsame σ, two states", xy=(1.0, 0.55), xytext=(3.0, 0.7),
                         ha="left", va="center", fontsize=10, fontweight="semibold", color=DOWN,
                         arrowprops=dict(arrowstyle="->", color=DOWN, lw=1.4))
    note.set_visible(False)
    fig.text(0.01, 0.015, f"Variant 1: dove–dove contests change nothing.  N = {N}, θ = {p.theta:g}, "
             f"μ = {p.mu:g}, seed = {seed}.  Orange: hysteresis (stays open). Grey: lag of the smooth crossover.",
             color=plot.MUTED, fontsize=7)

    def update(f: int):
        k = step[f]
        up = k < n
        title.set_text(f"σ = {path[k]:.3g}")
        arrow.set_text("noise ↑" if up else "noise ↓")
        arrow.set_color(UP if up else DOWN)
        scat.set_offsets(np.column_stack([np.arange(N), np.sort(D[f])[::-1]]))
        scat.set_color(UP if up else DOWN)
        n_up = min(k, n) if up else n  # completed up steps
        l_up.set_data(sig[:n_up], S_up[:n_up])
        while fill:
            fill.pop().remove()
        if not up:
            lo = 2 * n - 2 - k  # index of the current step on the ascending grid
            l_dn.set_data(sig[lo:], S_dn[lo:])
            x, a, b = sig[lo:], S_dn[lo:], S_up[lo:]
            fill.append(ax_r.fill_between(x, a, b, where=x <= split, color=DOWN, alpha=0.32, lw=0))
            fill.append(ax_r.fill_between(x, a, b, where=x >= split, color=plot.MUTED, alpha=0.35, lw=0))
            lag_note.set_visible(path[k] < 100)
            note.set_visible(path[k] < 1.2)
        dot.set_data([path[k]], [S[f]])
        return []

    save_gif(animation.FuncAnimation(fig, update, frames=frames, blit=False), fig, out, fps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("nucleation", "hysteresis", "all"), default="all")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=1.3, help="nucleation noise (below sigma_sp = 1.65)")
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--hold", type=float, default=2.0, help="hysteresis: memory times per noise step")
    a = ap.parse_args()
    out = Path(a.out)
    if a.what in ("nucleation", "all"):
        anim_nucleation(out / "anim_v1_nucleation.gif", a.sigma, a.N, a.fps)
    if a.what in ("hysteresis", "all"):
        anim_hysteresis(out / "anim_v1_hysteresis.gif", a.N, a.hold, a.fps)


if __name__ == "__main__":
    main()
