# Slide overview: Dominance hierarchies from identical agents (15 min)

Numbers are PDF page numbers. Animations from `figures/` are shown separately: `anim_regimes.gif`
after slide 6, `anim_v1_nucleation.gif` after slide 12, `anim_v1_hysteresis.gif` after slide 15.

Rough timing: motivation and model (1–5) 4 min, base model (6–10) 4.5 min, variant (11–15) 4.5 min, summary 1 min.

## 1. Title
How can identical animals end up with a stable pecking order, and is the change between an ordered and a disordered group sharp, like a phase transition?

## 2. Pecking orders
- Linear hierarchies are common (hens are the classic example); once the order is known, most contests are settled without a fight.
- Two explanations: intrinsic differences, or self-organisation through the winner–loser effect. Here all agents are identical, so only history matters.
- Bonabeau et al. (1995) found a phase transition in a related model, so we test for one explicitly.

## 3. The model
- Random pair; each perceives the gap with its own noise σ and plays hawk if it looks bigger than θ.
- Hawk beats dove, two hawks fight (the truly stronger wins, logistic), two doves flip a coin. Winner +δ, loser −δ, everyone forgets at rate μ.
- Noise decides who plays hawk, so it can cause upsets; a real fight is decided by the true gap.

## 4. What we vary and measure
- Varied: σ, μ, N. Fixed: θ = 0, β = 1, δ = 1 (until the variant). κ = −ln(1−μ) is the continuous forgetting rate.
- A perfect hierarchy spans ±2δ/κ. Control parameter x = σκ/δ = 2σ/d_max: noise compared to that range. Time is measured in memory times 1/κ.
- Observables: hierarchy strength S, linearity h′, fraction of hawk–hawk fights.

## 5. Expectations
- Four hypotheses: order from nothing; noise and forgetting destroy it (compared to the neighbour gap or the whole range?); large groups are harder; possibly a phase transition.
- The tests for a transition: sharpening with N, growing fluctuations, hysteresis, two starting states.

## 6. Formation
- All agents start at 0; early random wins are amplified and the group fans out to ±2δ/κ.
- Linearity is about 0.97 already in the first window: the order is set early, the spread follows on the memory timescale. Fights drop below 1%.

## 7. Where does the hierarchy break down?
- The boundary is σ ≈ 2δ/κ for every N: global order is set by typical pairs, which are about one range apart. Neighbours blur much earlier (next slide).
- At very high noise ¼ of contests become real fights, won by the stronger, who still wins 63% (¼ + ¼ + ⅛), so S stays at about 0.3.
- The change is from a hierarchy settled by perception to one settled by fighting. All forgetting rates collapse onto one curve in x (backup), so later slides sweep x only.

## 8. Group size
- At intermediate noise linearity falls with N (0.97 → 0.49 at x = 3).
- Random pairs are equally well resolved for every N, but neighbours are only ~4δ/(κN) apart, so their contests approach coin flips. Large groups keep a clear top and bottom with a blurred middle.

## 9. Finite-size scaling
- A phase transition would sharpen with N and show a growing fluctuation peak χ.
- Neither happens: the S curves for N = 25 and 1600 coincide, the χ peak is flat, and the fluctuations are ordinary 1/√N noise.

## 10. Hysteresis and two starting states
- Ramping the noise up and down gives a loop that shrinks as 1/T on slower ramps: it is lag.
- Flat and ordered starts converge to the same state. Conclusion: a smooth crossover, not a phase transition.

## 11. Why no transition? A variant
- The dove–dove coin flip keeps creating differences, so an egalitarian state cannot persist.
- Variant: two doves walk away (δ_DD = 0) and hawk needs θ = 5. A one-agent stability calculation gives a stable flat state below σ_sp = 1.65.
- Expectation: two stable states, i.e. a first-order-like transition.

## 12. Nucleation
- A long quiet period in which small differences fade, then one agent (black) wins a few times in a row and breaks away, as despot or victim.
- Its wins and losses push the others out of the flat state; the whole hierarchy forms within about one memory time.

## 13. Two outcomes
- σ = 1: flat groups stay flat and hierarchies stay hierarchies under the same rules (bistability).
- σ = 1.25: each flat group escapes at a different, random time; σ ≥ 1.5: all order within a few memory times.

## 14. How long does equality last?
- Near σ_sp escape happens at an almost fixed time; deeper below it is random and memoryless.
- The lifetime explodes as noise drops (no escape in 300 memory times at σ = 1).
- Larger groups escape sooner, roughly as 1/N, because any agent can start the cascade. Although everyone interacts with everyone, escape is a single-agent event, unlike the mean-field expectation that the whole group must tip together.

## 15. Same hysteresis test, opposite answer
- Ramping up from flat, nothing happens until nucleation, then S jumps from 0 to 1; ramping down, the hierarchy never dissolves.
- The original model's loop closes as 1/T; the variant's levels off at about 0.4 for every N. A 100× slower ramp moves the jump only from σ ≈ 2.0 to 1.25.
- A discontinuous, history-dependent transition; once a hierarchy forms it does not go back.

## 16. Summary
- Five bullets; the main message is the orange line: the rule between two doves decides whether a hierarchy appears gradually or abruptly.

## 17. Backup: one control parameter
- In units of the range 2δ/κ only σκ/δ is left, so every forgetting rate gives the same curve; in practice x is swept by changing σ at fixed μ and δ.
