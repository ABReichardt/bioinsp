## Validation results

### 1. Forgetting: large μ → no hierarchy, small μ → strong hierarchy
N=50, σ=2, θ=0, mean of 5 seeds. std_null = random-walk std (no hierarchy); random-tournament h ≈ 3/(N+1) = 0.06.

| μ | std(d)/std_null | std(d)/std_perfect | Landau h′ | Kendall τ (Δt=5) | H–H fraction |
|---|---|---|---|---|---|
| 0.001 | 37.27 | 1.00 | 0.969 | 1.000 | 0.0000 |
| 0.01 | 11.83 | 1.01 | 0.972 | 0.988 | 0.0018 |
| 0.1 | 3.86 | 1.06 | 0.891 | 0.849 | 0.0237 |
| 0.5 | 1.78 | 1.26 | 0.283 | 0.240 | 0.1271 |
| 0.9 | 1.25 | 1.61 | 0.093 | 0.005 | 0.2118 |

### 2. Small σ with θ > 0: fights die out once the hierarchy forms
N=50, μ=0.01, θ=0.5, mean of 5 seeds. 'early' = first 5 sweeps, 'late' = stationary (last 50%).

| σ | H–H early | H–H late | late/early |
|---|---|---|---|
| 0 | 0.0000 | 0.00000 | – |
| 0.25 | 0.0000 | 0.00000 | – |
| 1 | 0.0224 | 0.00033 | 0.015 |
| 4 | 0.1312 | 0.00317 | 0.024 |

With σ = 0 and θ > 0 an H–H contest is impossible (Δ̂_j = −Δ̂_i, both must exceed θ), so the escalation rate is exactly 0 from the start, not only after formation.

### 3. δ = 0, s_q > 0: rank determined purely by quality
With δ = 0, d ≡ 0, so agents are ranked by David's score of the cumulative win matrix. N=50, σ=1, θ=0, s_q=1, β=1, mean of 5 seeds.

| sweeps | max abs d | Spearman ρ(David's score, q) |
|---|---|---|
| 100 | 0 | 0.734 ± 0.035 |
| 1000 | 0 | 0.969 ± 0.011 |
| 10000 | 0 | 0.995 ± 0.002 |

For contrast, with δ = 1 (winner–loser effect on, s_q = 3) history dominates when fights are rare:

| σ | H–H fraction | Spearman ρ(d, q) |
|---|---|---|
| 2 | 0.002 | 0.231 |
| 300 | 0.238 | 0.546 |

### 4. Timing
Single core. 'core loop' = contests only; 'full run' includes all default recording (every 5 sweeps, linearity every 100, snapshots every 10).

| N | core loop (contests/s) | full run (contests/s) |
|---|---|---|
| 50 | 9.12e+06 | 3.98e+06 |
| 500 | 8.98e+06 | 1.25e+06 |
