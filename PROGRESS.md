# Progress

_Last updated: 2026-11-30 (current status first; dated history below)_

## Current status (2026-11-30, overnight)
**Modal spend:** $74.51 billed this month across all sessions (Pythia-160m session $16.55 of it), plus the runs now
in progress. Worst-case total including everything launched or pending: **$133.58 of $250**. The $125 usable line is a
soft limit (warning only, David 2026-11-30); on paper, at worst case, pre-reg 10 dips $8.58 into the reserve. Account
limit: 10 GPUs at once.

| Experiment | Pre-reg | Status | Headline (pre-registered unless marked) |
|---|---|---|---|
| GPT-2 LoRA gate (calendar swap) | 01 | done | April-August: partial movement in every treatment (S 0.21-0.35 vs controls <= 0.006), outcome F (sub-case not pre-specified); days: no swap, but the day circle is scrambled. `results/gate_decision/` |
| Board models, dense walks | 02 | done | Memorization without maps (Q1 M; 0/96 held-out moves inferred). `results/board_walk_experiment_8x8/` |
| SAE vs BSF on GPT-2 | 03 | done | RQ2 outcome E (with a censoring caveat for days S / geometric B2); featurizer-space swap tracks raw S for both. `results/sae_vs_bsf_decision/` |
| Mod-13 concept formation | 04 | **done** ($10.86) | **No ring in any of 20 runs**; trained sums memorized (99.5-100%), held-out sums not learned (wrap 0-24%, bar 90%); numbers stay on a line. Finding 05; `results/modular_arithmetic_decision/` |
| Pythia-160m circles across pretraining | 05 / 06 | other session | see its commits and `results/pythia_160m_*` |
| Board map-forcing (half the squares hidden) | 07 | done | Held-out moves inferred on all 5 boards (15/15 pairs better than dense twins); flat/cylinder/torus form correct maps incl. seams; Mobius/Klein represented as straight twins. `results/board_map_forcing_8x8/` |
| SAE/BSF training improvements | 08 | **stage 1 running** on Modal (<= $7.93); stage 2 (<= $3.00) launches after its decision | block size 2, sparsity, calendar-enriched data, training tokens, Matryoshka SAE |
| Gate dense-checkpoint timing | 09 | **done** ($8.32) | **Geometry and behaviour start together** (primary Q2: 6 geometry-first / 2 tie / 4 behaviour-first, p = 0.75; both onsets at steps 30-90); half-way points favour geometry (9/2/1, p = 0.02). Finding 04; `results/gate_dense_timing_decision/` |
| Board maps with LoRA on GPT-2 small | 10 | **frozen (tag prereg-10-frozen), smoke test passed, lean campaign running** (10 runs, <= $17.66) | same walks/labels/analysis as 07, 64 new square tokens, 20% WikiText support data; step-0: no board structure in the new tokens |

**Findings (docs/findings/):** 01 counterfactual calendar as cue-keyed relations; 02 GPT-2 has calendar circles but
cannot answer calendar questions; 03 the public SAE captures months as 12 one-month detectors and loses the circle
(addendum: our featurizers' capture plateaus below 90%); **04** calendar geometry and behaviour start together;
**05** fine-tuned GPT-2 memorizes mod 13 without forming a ring.

**Exploratory (not results):** board seam-prediction check (flipped-seam held-out moves: neither the correct nor the
straight-gluing answer); featurizer sparsity check; public-SAE reconstruction on our held-out text.

**Visuals:** videos `results/manifold_videos/`; interactive explorer https://claude.ai/artifact/6ngbymfyUjb5fyaBZH85Me
(gate, board, map-forcing; 2-D/3-D); mod-13 and dense-checkpoint tabs being added; per-checkpoint figure folders on the
Modal Volume (`figures/`).

## Waiting on David
- Nothing blocking. For the morning: whether to rerun the SAE/BSF checkpoint chains with the pre-reg 08 winner (cost
  shown first), a Mobius/Klein follow-up, and interventions (RQ3).

## Next
1. Pre-reg 08: stage-1 decision, then stage 2 (approved).
2. Pre-reg 10: pre-registered summary script written blind before the data are opened; download and decide when the
   runs finish.
3. Explorer: mod-13 and dense-checkpoint tabs; republish.
4. Interventions (proposal RQ3/RQ4) on a manifold that forms during training (map-forcing boards; pre-reg 10 if maps form).

## Update: dataset v2 built, gate pipeline smoke-tested (2026-11-28)
- Gate dataset v2 (proposed Amendment 4) is built and tested; the training loop and metrics use it. The 70-run
  grid and the Modal wrapper are updated (launcher estimate $9.79 from PLACEHOLDER timings; nothing launched).
- First end-to-end local smoke test passed (CPU, 41 s). Step-0 sanity holds: S = 0 and CKA = 1 against the base.
- Tuesday↔Friday at L7: G = 154.3° passes the gap criterion.
- **Caveat (my design, Amendment 1d):** the base-model noise floor resamples the same templates that fit the
  plane, so it is an in-sample check and understates noise. For days the rule picked plane α = 0.1, so the
  noise floor is ~1e-5. This does not change decisions: S_min has a 0.25 floor, and the operative noise band is
  the negative-control training runs (B_S / B_m).
