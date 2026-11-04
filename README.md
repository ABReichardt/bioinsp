# Hawk–dove dominance hierarchies

Agent-based hawk–dove contest model in which a dominance hierarchy self-organises
from identical agents. The contest loop runs under numba; sweeps run in parallel with joblib; figures and animations are made with matplotlib.

## Quick start

```bash
pip install -r requirements.txt          # Python >= 3.11

python run_example.py                    # one run -> data/example.npz + fig1–3   (~1 s)
python sweep.py phase                    # (mu, sigma) grid -> data/phase.npz     (~30 s on 16 cores)
python sweep.py scaling                  # N scaling -> data/scaling.npz          (~15 s)
python plot.py phase   data/phase.npz    # fig4, fig5
python plot.py scaling data/scaling.npz  # fig6
python plot.py single  data/example.npz --color-by q   # re-plot fig1–3 from file
python animate.py data/example.npz --t-max 1500        # scatter animation
python animate.py data/example.npz --mode bump         # bump chart of ranks
python run_example.py --regimes                        # + ordered / critical / disordered runs
python animate.py data/regime_*.npz --mode regimes     # the three regimes side by side
python validate.py                       # validation checks + benchmark -> data/validation.md
python -m pytest                         # 22 tests
```

Every script has `--help`. Figures go to `figures/` as PNG and PDF. Animations are
written as mp4 if ffmpeg is installed, otherwise as gif (this machine has no ffmpeg, so the bundled ones are gifs).

## Files

| file | content |
|---|---|
| `model.py` | `Params` dataclass, numba contest loop `_advance`, `run(p)` → dict of arrays, reference scales, `save_run`/`load_run` |
| `observables.py` | Spearman, Kendall τ-b, Landau h / de Vries h′, triad transitivity, David's score |
| `sweep.py` | parallel parameter sweeps, stationary averages, `.npz` output with params as JSON |
| `plot.py` | all figures (reads files only) and the shared style |
| `animate.py` | animation from a saved run |
| `run_example.py` | default run end-to-end |
| `validate.py` | validation checks and timing |
| `tests/` | pytest suite |

## Model

N agents with dominance `d_i` (start at 0) and optional fixed quality `q_i ~ N(0, s_q²)`.
Each contest works like this:

1. Pick a random pair (i, j).
2. Each agent perceives the gap with its own noise: `Δ̂_i = d_i − d_j + ε_i`, with ε ~ N(0, σ²).
3. An agent plays HAWK if `Δ̂ > θ`, otherwise DOVE.
4. The outcome depends on the strategies:
   - H–D: the hawk wins.
   - D–D: a coin flip decides.
   - H–H: a fight, which i wins with probability `1/(1+exp(−β[(d_i−d_j)+(q_i−q_j)]))`. The loser pays C.
5. The winner's d goes up by δ and the loser's goes down by δ.

Forgetting is `d ← (1−μ)d` per sweep, where 1 sweep = N contests and all times are in sweeps.

### Modelling choices (agreed defaults)

- **Cost C is bookkeeping only.** Each agent's cost is tracked and the total is recorded. The optional
  `fight_loss` (default 0) subtracts an extra amount from the d of the H–H loser, which makes cost feed back into the dynamics.
- **Step sizes per outcome type.** `delta_hh`, `delta_hd` and `delta_dd` all default to `delta`. Setting
  `delta_dd=0` removes the pure-noise coin flips. Setting `delta_hd=delta_dd=0` means only real fights count.
- **Win matrix.** All contests are counted. For h′ and triads, W is reset at every
  linearity measurement, so it reflects the *current* hierarchy. The window is
  `linearity_every` sweeps; sweeps choose it as ≈5 expected contests per dyad, which is ≥100 sweeps and
  `2.5(N−1)` for large N. A cumulative `W_cum` is kept separately for the final heatmap.
- **θ = 0 by default.** Two equal agents then fight with probability ¼.
- **Pairwise-memory variant (not implemented).** Everything an agent knows about an opponent goes
  through `_assessed_gap()` in `model.py`. A memory-matrix variant would replace that function and add its own state array.

### Engineering choices

- **Forgetting is continuous and exact.** Every contest multiplies all d by `λ = (1−μ)^(1/N)`, which
  compounds to exactly (1−μ) per sweep. The code stores `d = scale·x` and updates only
  the scalar `scale` (O(1) per contest), then folds it back into the array once per sweep (O(N) per N
  contests). `scale` never drops below 1−μ, so precision is not an issue. This avoids the
  saw-tooth a once-per-sweep decay would cause and costs nothing. A test checks it against a naive
  implementation on the same random stream. μ is restricted to [0, 1).
- **Random numbers.** numba's Mersenne Twister is seeded with `np.random.seed(seed)` inside njit, and q comes from
  `np.random.default_rng(seed)`, so runs are bitwise reproducible per seed (tested). Sweep seeds come from
  `SeedSequence(base_seed)`.
- **Recording** happens in Python between njit chunks of `gcd(record_every, linearity_every, snapshot_every)`
  sweeps. The observables are njit (rank statistics) or BLAS (triads), so recording is cheap.
- **Triads** use `trace(A³)/3` for cyclic triads and `trace(B³)/6` for fully decided triads, which is the same O(N³) work as a loop but done in BLAS. A test checks it against brute force.
- **Storage** is `.npz` with the parameters stored as JSON. HDF5 isn't worth the extra dependency at this data size.

### Recorded observables

| key | when | meaning |
|---|---|---|
| `std_d` | every `record_every` | std of d (hierarchy strength) |
| `frac_hh`, `frac_hd`, `frac_dd` | " | fraction of each contest type in the last interval |
| `cum_cost` | " | cumulative fight cost C·(#H–H) |
| `tau` | " | Kendall τ-b between d at consecutive records (rank stability; NaN while all d are tied) |
| `rho_q` | " | Spearman ρ(d, q) |
| `h`, `h_prime`, `frac_unknown` | every `linearity_every` | Landau h; de Vries h′ = h + 6u/(N³−N), where ties and unknown dyads are scored ½ and u = #unknown dyads |
| `transitivity` | " | transitive / fully decided triads (0.75 for random) |
| `rho_ds_q` | " | Spearman ρ(David's score of the window's W, q) |
| `d_snap`, `cost_snap` | every `snapshot_every` (incl. t=0) | full vectors |
| `d`, `q`, `W_cum`, `cost` | end | final state |

### Reference scales

These are used to normalise results. κ = −ln(1−μ) is the continuous forgetting rate, ≈ μ for small μ.

- **No hierarchy** (±δ random walk, about 2 contests per agent per sweep): `std_null = δ/√κ`.
- **Perfect frozen hierarchy**: rank r has `d_r = 2δ(2p_r−1)/κ`, i.e. d is uniform on ±2δ/κ, so
  `std_perfect = (2δ/κ)·√((N+1)/(3(N−1)))`.

Sweeps store `order = std/std_perfect` and `std_ratio_null = std/std_null`.

## Figures

| figure | what it shows |
|---|---|
| `fig1_trajectories` | d_i(t) for all agents, coloured by final rank (`--color-by q` for quality). Left: formation (first 3/μ sweeps); right: whole run |
| `fig2_timeseries` | stacked: std(d) with the no-hierarchy and perfect-hierarchy levels, H–H fraction, Kendall τ, h′ and triad transitivity, and rank–quality ρ (when s_q > 0) |
| `fig3_final` | final d histogram; cumulative win matrix sorted by rank (log colour); dyadic win proportion W_ij/(W_ij+W_ji) |
| `fig4_phase` | (μ, σ) heatmaps of stationary std(d)/std_null, H–H fraction, h′, Kendall τ, triad transitivity, and the seed-to-seed std of h′. Dashed line: σ = 2δ/κ |
| `fig5_cuts` | cuts at fixed μ vs σ (mean ± std over 10 seeds), and the same data vs the scaled noise σκ/δ |
| `fig6_scaling` | h′, transitivity, std/std_perfect and H–H fraction vs N for four σ values; dashed line: random-tournament h ≈ 3/(N+1) |
| `anim_scatter.gif` | agents at (current rank, d) coloured by q, plus live std(d) and H–H fraction |
| `anim_bump.gif` | rank trajectories (bump chart), coloured by final rank |
| `anim_regimes.gif` | three groups side by side at σκ/δ = 0.2 / 3 / 30 (ordered / near the transition / disordered). Top: agents at (rank, d/d_max). Middle: rank trajectories in a sliding window, with four agents followed in colour. Bottom: escalation rate and rank memory τ(t, t−1/μ) for all three |

"Stationary" means the average over the last 50% of each run (`--stat-frac`). Run length is
max(2000, 20/μ) sweeps, i.e. at least 20 memory times.

## Main results (defaults: N=50, θ=0, β=1, δ=1, s_q=0)

- **Order–disorder transition at σ ≈ 2δ/κ.** The noise must be comparable to the *whole*
  dominance range ±2δ/κ to destroy the hierarchy, not to the gap between neighbouring ranks
  (4δ/(κ(N−1))). The reason is that an H–H fight is decided by the true gap, which is
  large, so misperception only causes extra fights, not upsets. Plotted against σκ/δ, the curves for
  std/std_perfect, the H–H fraction and h′ at different μ **collapse onto one curve** (fig5,
  bottom row), with the midpoint at σκ/δ ≈ 2–3.
  *Why it collapses:* measured in units of d_max = 2δ/κ, the dynamics depends only on
  σκ/δ, θκ/δ, s_qκ/δ, βδ/κ and the relative step size κ. With θ = s_q = 0,
  deterministic fights (βδ/κ ≫ 1) and small steps (κ ≪ 1), only σκ/δ is left. So
  the collapse is a scaling argument confirmed by simulation. The curve at μ = 0.064 deviates
  slightly, where βδ/κ ≈ 16 and the steps are coarser. The non-trivial number is where the transition sits (σκ/δ ≈ 2–3),
  which a mean-field calculation could try to predict.
- **Forgetting.** For μ ≳ 0.5 the memory is shorter than a few contests per agent. Rank stability τ → 0
  and h′ falls to the random level even at small σ.
- **Group size.** Below the transition (σ = 2) linearity stays ≈ 1 for N = 10…500. Near and above it,
  h′ and transitivity fall with N: h′ goes from 0.97 to 0.49 at σ = 300. Part of this is the random
  baseline 3/(N+1), but h′ stays well above it. std/std_perfect and the escalation rate barely
  depend on N, as expected, since d_max = 2δ/κ does not depend on N.
- **History vs quality.** With s_q = 3, ρ(d, q) is only ≈ 0.2 at small σ: the order is locked in
  by early coin flips and H–D wins before quality can matter, because fights become rare. At large σ, fights stay
  frequent and ρ(d, q) rises (0.55 at σ = 300).

## Validation results

From `python validate.py` (5 seeds per row).

**1. Forgetting: large μ → no hierarchy, small μ → strong hierarchy** (N=50, σ=2; random h ≈ 0.06)

| μ | std(d)/std_null | std(d)/std_perfect | Landau h′ | Kendall τ (Δt=5) | H–H fraction |
|---|---|---|---|---|---|
| 0.001 | 37.27 | 1.00 | 0.969 | 1.000 | 0.0000 |
| 0.01 | 11.83 | 1.01 | 0.972 | 0.988 | 0.0018 |
| 0.1 | 3.86 | 1.06 | 0.891 | 0.849 | 0.0237 |
| 0.5 | 1.78 | 1.26 | 0.283 | 0.240 | 0.1271 |
| 0.9 | 1.25 | 1.61 | 0.093 | 0.005 | 0.2118 |

Small μ gives a near-perfect hierarchy: std matches std_perfect, h′ ≈ 0.97 and τ ≈ 1. At μ = 0.9, τ ≈ 0 and h′ is
near the random level, so no hierarchy persists. std(d) is still 25% above the random-walk level because,
with σ small, the currently higher agent still tends to win (an "instantaneous" ordering that is
reshuffled every sweep). At large μ, std/std_perfect > 1 only because the two reference scales become
comparable (memory of ~1 contest), not because of a hierarchy.

**2. Small σ with θ > 0: fights die out once the hierarchy forms** (N=50, μ=0.01, θ=0.5)

| σ | H–H early (first 5 sweeps) | H–H late (stationary) | late/early |
|---|---|---|---|
| 0 | 0 | 0 | – |
| 0.25 | 0.0000 | 0.00000 | – |
| 1 | 0.0224 | 0.00033 | 0.015 |
| 4 | 0.1312 | 0.00317 | 0.024 |

Caveat: with σ = 0 and θ > 0 an H–H contest is *impossible* from the start (both Δ̂_i = −Δ̂_j must
exceed θ), so this check passes trivially at σ = 0 (also a unit test). The meaningful version is
small σ > 0: escalation drops by a factor of 40–70 once the hierarchy forms.

**3. δ = 0, s_q > 0: rank determined purely by quality** (N=50, σ=1, s_q=1)

With δ = 0, d stays exactly 0, so ranking by d is undefined. Agents are ranked by David's score of the
cumulative win matrix instead.

| sweeps | max abs d | ρ(David's score, q) |
|---|---|---|
| 100 | 0 | 0.734 ± 0.035 |
| 1000 | 0 | 0.969 ± 0.011 |
| 10000 | 0 | 0.995 ± 0.002 |

ρ → 1 as data accumulates. Only H–H fights (¼ of contests here) carry information about q; the rest is noise.

**4. Timing** (single core, this machine)

| N | core loop (contests/s) | full run with default recording (contests/s) |
|---|---|---|
| 50 | 9.1 × 10⁶ | 4.0 × 10⁶ |
| 500 | 9.0 × 10⁶ | 1.3 × 10⁶ |

The overhead at N = 500 comes from Kendall τ (O(N²)) every 5 sweeps. Raise `record_every` for long, large runs.

**5. Unit tests** (`python -m pytest`, 22 pass):
- h = h′ = 1 for a perfectly linear matrix; 0 for all-ties and for a 3-cycle.
- h′ equals the exact average of h over all fair resolutions of the unknown dyads.
- Triad transitivity matches a brute-force count.
- τ-b and Spearman match scipy, including ties.
- David's score orders a linear hierarchy.
- Seed reproducibility.
- Σd = 0 is conserved.
- Every contest is counted in W.
- σ=0 with θ>0 gives no fights.
- Cost bookkeeping is consistent.
- Recording times are correct.
- The scale-factor decay equals naive per-contest decay.
