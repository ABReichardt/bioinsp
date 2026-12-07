# Hawk–dove dominance hierarchies

Can a group of **identical** agents self-organise into a stable pecking order, and is the change
between an ordered and a disordered group a real phase transition? An agent-based hawk–dove
model (Python + numba), course project for Bioinspired Systems.

Full details (every option, observable, result table and validation check):
[README_Extended.md](README_Extended.md).

![a flat group nucleates a hierarchy](figures/anim_v1_nucleation.gif)

## Model in one paragraph

N agents with dominance d (all start at 0). In each contest a random pair meets; each agent sees the
gap d_i − d_j with its own Gaussian noise σ and plays **hawk** if it looks bigger than θ, else
**dove**. Hawk beats dove; two hawks fight and the truly stronger wins (logistic, steepness β);
two doves flip a coin. The winner gains δ, the loser loses δ, and everyone forgets at rate μ per
sweep (1 sweep = N contests, κ = −ln(1−μ)). Defaults: N = 50, θ = 0, β = 1, δ = 1, μ = 0.01.

- **Natural scale:** a perfect hierarchy spans ±d_max with d_max = 2δ/κ.
- **Control parameter:** x = σκ/δ = 2σ/d_max, noise compared to that range.
- **Variant 1:** two doves walk away (δ_DD = 0) and hawk needs θ = 5.

## Setup

```bash
pip install -r requirements.txt     # Python >= 3.11; numba, numpy, scipy, matplotlib, joblib, pillow
python -m pytest                    # 34 tests, ~2 s
```

Every script has `--help`. Parallel scripts use 8 worker processes (`--jobs`).
Data go to `data/` (`.npz`, parameters stored as JSON), figures to `figures/`.

## What we run

| step | command | output | time (8 cores) |
|---|---|---|---|
| one example run | `python run_example.py` | `data/example.npz`, fig1–3 | 1 s |
| phase diagram in (μ, σ) | `python sweep.py phase` | `data/phase.npz` → fig4, fig5 | 1 min |
| group size N | `python sweep.py scaling` | `data/scaling.npz` → fig6 | 30 s |
| finite-size scaling, N = 25…1600 | `python transition.py fss` | `data/fss.npz` → fig7, fig10 | 9 min |
| hysteresis (noise ramps) | `python transition.py hysteresis` | `data/hysteresis.npz` → fig8 | 45 s |
| two starting states | `python transition.py bistability` | `data/bistability.npz` → fig9 | 5 s |
| variant 1 (4 experiments) | `python transition.py {nucleation,bistability,escape,hysteresis} --delta-dd 0 --theta 5 …` | `data/v1_*.npz` → fig11–14 | ~15 min |
| figures | `python plot.py <name> data/<file>.npz` | `figures/fig*.png/pdf` | seconds |
| animations | `animate.py`, `animate_variant.py` | `figures/anim_*.gif` | 1–3 min each |
| talk | `python presentation/make_figures.py`, then `latexmk -pdf` in `presentation/` | `presentation/presentation.pdf` | 1 min |

The exact command lines (including the variant-1 flags) are in the
[quick start of the extended README](README_Extended.md#quick-start).

## Results

**Base model: a smooth crossover, not a phase transition.**
- The hierarchy breaks down when the noise is comparable to the **whole range** 2δ/κ (x ≈ 2–3), for
  every N, and all forgetting rates collapse onto one curve in x.
- Noise doesn't erase the hierarchy: at infinite noise ¼ of contests become real fights, won by
  the stronger, who still wins 63%, so S stays at about 0.3. A hierarchy settled by perception turns into one settled by fighting.
- Finite-size scaling: the curves don't sharpen with N, the susceptibility peak doesn't grow,
  fluctuations are ordinary 1/√N noise, the hysteresis loop closes as 1/(ramp time), and flat and
  ordered starts converge. Large groups keep a clear top and bottom, but the middle blurs
  (neighbours are only ~4δ/(κN) apart).

**Variant 1 (doves walk away, θ = 5): a discontinuous, history-dependent transition.**
- The egalitarian state is stable below the spinodal σ_sp = 1.65 (one-line stability calculation),
  so equal and hierarchical groups coexist under the same rules.
- Equality ends by **nucleation**: one agent breaks away, then the whole group orders within about one memory time.
- The equal state's lifetime explodes as noise drops and *falls* with group size (≈ 1/N): although
  everyone interacts with everyone, escape is a single-agent event, so a bigger group has more
  chances. A mean-field picture, where the whole group has to tip together, would predict the opposite.
- The hysteresis loop stays open (area ≈ 0.4 for every N); a hierarchy, once formed, never dissolves.

## Files

| file | content |
|---|---|
| `model.py` | parameters, numba contest loop, single runs |
| `observables.py` | rank correlations, Landau/de Vries linearity, triads, David's score |
| `sweep.py` | parallel parameter sweeps (phase diagram, group size) |
| `transition.py` | finite-size scan, hysteresis, two starts; variant-1 escape and nucleation |
| `plot.py` | all figures (reads `data/` only) |
| `animate.py`, `animate_variant.py` | GIF animations |
| `run_example.py`, `validate.py` | example run; validation checks and timing |
| `presentation/` | 15-min talk: slides, slide figures, speaker notes |
| `tests/` | pytest suite |
