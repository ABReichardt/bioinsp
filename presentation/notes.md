# Speaker notes: Dominance hierarchies from identical agents (15 min)

**Time budget:** 16 slides + 1 backup slide. Show `figures/anim_regimes.gif` separately after slide 5 (about 1 min).
- Motivation and model (slides 1–4): about 4 min
- Base-model results (5–9): about 4.5 min, plus about 1 min of animation shown outside the PDF
- Variant (10–14): about 4.5 min
- Summary: about 1 min

**If you run late:** on slide 3 say only the three varied parameters, and on slide 13 show only the right-hand panel.

Backup slide (after the summary): the data collapse onto x = σκ/δ.

---

## 0. Title (~15 s)
- One sentence: "How can a group of identical animals end up with a stable pecking order, and is the change between an ordered and a disordered group sharp, like a phase transition?"

## 1. Pecking orders (~1 min)
- Linear hierarchies are common, and hens are the classic example. Their practical point is that once everyone knows the order, most contests are settled without a real fight.
- There are two explanations. Either the animals differ intrinsically, or the order self-organizes, because a win makes the next win more likely (winner–loser effect).
- The project asks the self-organization question in its purest form: all agents are identical, and only their history differs.
- Bonabeau et al. (1995) found a phase transition in a related model. That is why I test for one explicitly.

## 2. The model (~1 min 15 s)
- Walk through the chain: random pair, each perceives the gap with its own noise, hawk if the gap looks bigger than θ.
- Outcomes:
  - **Hawk vs dove:** the hawk wins.
  - **Two hawks:** they fight, and the truly stronger one wins with logistic probability.
  - **Two doves:** coin flip.
- The winner gains δ and the loser loses δ. Everyone forgets at rate μ.
- Key point for later: noise decides who plays hawk, so it can cause upsets (weaker plays hawk, stronger plays dove). But a real fight (hawk vs hawk) is decided by the true gap.

## 3. Parameters and observables (~50 s)
- We vary three parameters: σ, μ and N. The others are fixed (θ = 0, β = 1, δ = 1) until the variant.
- **The natural scale:** a perfectly ordered group spans ±2δ/κ, because the top agent wins about 2 contests per sweep and forgets at rate κ.
- **The control parameter** x = σκ/δ = 2σ/d_max: the noise measured against that range. It's the knob (like temperature); S, h′ and the fight fraction are what respond. Later slides sweep x alone; slide 7 says why that's allowed.
- Observables:
  - **S:** how spread out the group is, compared to a perfect hierarchy.
  - **h′:** how linear the order is (1 = perfectly linear).
  - **H–H fraction:** how often contests escalate into fights.

## 4. Expectations (~50 s)
- Read the four boxes.
- Box 2 is the interesting question: is noise compared to the gap between neighbours or to the whole range? The answer turns out to be the whole range.
- Box 4: what a phase transition would look like (sharpening with N, growing fluctuations, hysteresis). These are the tests on slides 8–9.

## 5. Formation (~1 min)
- All agents start at 0. Small random early wins get amplified, and the group fans out until it fills ±2δ/κ.
- **Surprise:** linearity is already about 0.97 in the first window. The order is decided early, and only the spread grows on the memory timescale.
- Fights are below 1%: the hierarchy does its job.

## 6. Phase diagram (~1 min)
- Left: linearity h′, dark = linear. Right: fraction of contests that escalate to hawk–hawk fights, dark = many fights (max ¼).
- The boundary is the dashed line σ = 2δ/κ, the same for every N. S measures the spread of the whole group, which is set by typical (random) pairs, and those are about one range apart. So global order goes when the noise matches the range. Neighbours lose their order much earlier (next slide). Don't sell this part as a surprise.
- **The interesting part:** even at infinite noise S stays at about 0.3, not 0. With perception useless, everyone plays hawk half the time: ¼ correct hawk–dove outcomes, ¼ upsets, ¼ real fights won by the truly stronger, ¼ dove–dove coin flips. So the stronger wins ¼ + ¼ + ⅛ ≈ 0.63 (measured: 0.63), enough to keep a hierarchy going.
- So the crossover is not order → disorder. It is a hierarchy settled by perception (almost no fights) → one settled by fighting (¼ of contests are fights). Noise destroys what the hierarchy is good for, avoiding fights, not the order itself.
- Noise, forgetting and step size enter only through x = σκ/δ (backup slide). We checked this on the full grid, so one sweep in x replaces a three-parameter grid. It breaks once there is a threshold θ (the variant).

## 7. Group size (~1 min)
- Left: at intermediate noise, linearity drops a lot with N (0.97 to 0.49 at x = 3).
- Right, the explanation: for a random pair the higher-ranked agent wins equally often at every N (all solid lines coincide). But neighbours are only ~4δ/(κN) apart, so their contests become coin flips as N grows.
- So a large group keeps a clear top and bottom, with a blurred middle.

## 8. Finite-size scaling (~1 min)
- If this were a phase transition, the curve would get sharper with N, and the fluctuation peak χ would grow with N.
- It does neither: the S curves for N = 25 and N = 1600 lie on top of each other, and the χ peak is flat.
- The fluctuations are ordinary 1/√N noise.

## 9. Hysteresis (~50 s)
- Ramp the noise up and down: there is a loop, but it shrinks as 1/T when ramped more slowly, so it is just lag.
- Starting from flat or from a perfect hierarchy gives the same state.
- Conclusion: in the base model this is a smooth crossover, not a phase transition.

## 10. Variant: why no transition? (~1 min)
- The culprit is the coin flip between two doves: it keeps injecting randomness, so an egalitarian state can never persist.
- **Variant:** two doves simply walk away (no change), and a hawk needs a perceived advantage θ = 5.
- Then a flat group of all doves can only be disturbed by noise. The formula is a one-agent stability analysis, and it predicts that the flat state is stable below σ_sp = 1.65.
- Expectation: two stable states, so a real, first-order-like transition.

## 11. Nucleation (~1 min)
- A long quiet period: occasional hawk moves, and the small differences fade.
- Then one agent (black) gets a few wins in a row. Once the others see it as different by about θ, it runs away; it can become a despot or a victim.
- Its wins and losses push the rest out of the flat state, and within about one memory time the whole hierarchy has formed.
- This is nucleation, like a droplet in a supersaturated vapour.

## 12. Two outcomes (~50 s)
- Each line is one simulation.
- At σ = 1 the flat groups (blue) never leave 0, and the hierarchies (orange) never dissolve: same rules, different history, different outcome.
- At σ = 1.25 each flat group breaks away at a different, random moment.

## 13. Escape statistics (~1 min)
- **Left:** close to σ_sp the escape happens at an almost fixed time. Deeper in the metastable region it is random and memoryless (exponential).
- **Middle:** the lifetime explodes as the noise drops. At σ = 1 no group escaped in 300 memory times.
- **Right:** larger groups escape *sooner*, roughly as 1/N, because more agents can nucleate. This is the opposite of a thermal first-order transition, where larger systems stay metastable longer.

## 14. Variant hysteresis: same test, opposite answer (~50 s)
- **Why this slide matters:** it answers the question from slide 9 for the variant. The same test that ruled out a transition in the base model now finds one.
- Script: "This is the same test as before. We slowly turn the noise up, then back down. In the original model the loop closed when we ramped slowly, so it was only lag. Here, ramping up from an equal group, nothing happens until the noise is large enough to nucleate, and then the hierarchy appears all at once. Ramping back down, the hierarchy never goes away. On the right: the original model's loop shrinks to nothing, but the variant's levels off, for every group size. So this one is a real, history-dependent transition. Once a hierarchy forms, it doesn't go back."
- On the left panel point only at the low-noise jump. The smooth drop near 2δ/κ is the old crossover, still present at high noise; one sentence at most.
- **No single transition point:** a slower ramp moves the jump from σ ≈ 2.0 to 1.25, because the longer you wait, the more likely a nucleation is.
- **Biology:** hierarchy is a one-way street. Making perception more accurate never brings equality back.
- If asked whether the loop would close after infinite time: strictly yes, but below σ ≈ 1 no group escaped in 300 memory times (slide 13). In practice it stays open, like supercooled water.

## 15. Summary (~1 min)
- Read the five bullets. The punchline is the orange line: the rule between two doves decides whether hierarchy appears gradually or abruptly.
- Leave this slide up for questions.

## Backup: data collapse
- If asked how σ and μ combine: in units of the range 2δ/κ only σκ/δ is left, so every forgetting rate gives the same curve.
- In practice we sweep x by turning σ at fixed μ = 0.01 and δ = 1 (σ = x·δ/κ). That is allowed because the full (μ, σ) grid collapsed; varying μ instead gives the same curves.

## If asked: what are x and its parameters in real animals?
- **δ, the step per contest:** strength of the winner–loser effect, i.e. how much one win raises the chance of winning the next contest (hormonal changes, confidence, bystanders updating their view).
- **κ ≈ μ, forgetting:** how fast that effect fades. In real animals, hours to days; loser effects often last longer. 1/κ ≈ 100 sweeps ≈ the last 200 contests of each animal.
- **σ, perception noise:** how badly animals judge each other's status: unreliable badges, size or posture, many individuals to track, newcomers.
- **d_max = 2δ/κ:** how big a status difference the group can sustain, i.e. the effect of one win times how many wins are remembered.
- **x = σκ/δ = 2σ/d_max:** can the animals read the status differences their memory builds up?
- **The hidden factor is encounter rate.** κ is forgetting per sweep, not per day. If memory fades at rate λ per day and each animal has r contests per day, then κ = 2λ/r, so
  **x ≈ 2 · (assessment error × forgetting rate) / (winner-effect strength × encounter rate).**
- So a stable, peaceful hierarchy needs reliable status signals, long memory, strong winner effects and **frequent encounters**. Denser groups that meet more often should hold hierarchies better (cf. Bonabeau et al., where density mattered; don't claim more than "in the spirit of").
- **In principle measurable:** δ and λ from winner/loser-effect experiments (e.g. the review by Hsu, Earley & Wolf 2006), r from observed contest rates, σ from how often the lower-ranked animal of a known pair escalates.
- **θ in the variant:** the advantage an animal needs to perceive before it escalates, i.e. caution; higher fight costs mean a larger θ. Equality then persists only in cautious species with good perception (σ well below θ).
