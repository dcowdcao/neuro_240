# Progress

_Last updated: 2026-11-29 (current status first; dated history below)_

## Current status (2026-11-29, late)
**Modal spend:** ~$46 billed this month across all sessions (this session's experiments ~$34: gate $17.29, SAE/BSF
~$12.35, board map-forcing $4.53, mod-13 smoke $0.10; the rest is the Pythia-160m session). Account limit: 10 GPUs at
once (see COMPUTE_LEDGER.md header).

| Experiment | Pre-reg | Status | Headline (pre-registered unless marked) |
|---|---|---|---|
| GPT-2 LoRA gate (calendar swap) | 01 | done | April-August: partial movement in every treatment (S 0.21-0.35 vs controls <= 0.006), outcome F (sub-case not pre-specified); days: no swap, but the day circle is scrambled. `results/gate_decision/` |
| Board models, dense walks | 02 | done | Memorization without maps (Q1 M; 0/96 held-out moves inferred). `results/board_walk_experiment_8x8/` |
| SAE vs BSF on GPT-2 | 03 | done | RQ2 outcome E (with a censoring caveat for days S / geometric B2); featurizer-space swap tracks raw S for both. `results/sae_vs_bsf_decision/` |
| Mod-13 concept formation | 04 | frozen; option B amendment in progress; launch next (~$13.7 worst case) | step 0: base GPT-2 holds 0..12 on a number line, not a ring |
| Pythia-160m circles across pretraining | 05 / 06 | other session | see its commits and `results/pythia_160m_*` |
| Board map-forcing (half the squares hidden) | 07 | done | Held-out moves inferred on all 5 boards (15/15 pairs better than dense twins); flat/cylinder/torus form correct maps incl. seams; Mobius/Klein represented as straight twins. `results/board_map_forcing_8x8/` |
| SAE/BSF training improvements | 08 | drafting | block size 2, sparsity, calendar-enriched data, training tokens, Matryoshka SAE |

**Findings (docs/findings/):** 01 counterfactual calendar as cue-keyed relations; 02 GPT-2 has calendar circles but
cannot answer calendar questions; 03 the public SAE captures months as 12 one-month detectors and loses the circle
(addendum: our featurizers' capture plateaus below 90%, tracking month-token reconstruction).

**Exploratory (not results):** board seam-prediction check (flipped-seam held-out moves: neither the correct nor the
straight-gluing answer); featurizer sparsity check; public-SAE reconstruction on our held-out text.

**Visuals:** videos `results/manifold_videos/` (gate, board; map-forcing in progress); interactive explorer
https://claude.ai/artifact/6ngbymfyUjb5fyaBZH85Me ; per-checkpoint figure folders on the Modal Volume (`figures/`).

## Waiting on David
- Nothing blocking right now (mod-13 option B chosen; pre-reg 08 and its Modal run approved).

## Next
1. Launch mod-13 (20 runs) after the option-B amendment; then its pre-registered analysis.
2. Freeze and launch pre-reg 08 (SAE/BSF improvements); then rerun the checkpoint chains with the winner (cost shown first).
3. Map-forcing videos/explorer tab; Mobius/Klein follow-up design (local direction labels / more seam data / depth).
4. Interventions (proposal RQ3/RQ4) on a manifold that forms during training (mod-13 or map-forcing boards).

## Update: dataset v2 built, gate pipeline smoke-tested (2026-11-28)
- Gate dataset v2 (proposed Amendment 4) is built and tested; the training loop and metrics use it. The 70-run
  grid and the Modal wrapper are updated (launcher estimate $9.79 from PLACEHOLDER timings; nothing launched).
- First end-to-end local smoke test passed (CPU, 41 s). Step-0 sanity holds: S = 0 and CKA = 1 against the base.
- Tuesday↔Friday at L7: G = 154.3° passes the gap criterion.
- **Caveat (my design, Amendment 1d):** the base-model noise floor resamples the same templates that fit the
  plane, so it is an in-sample check and understates noise. For days the rule picked plane α = 0.1, so the
  noise floor is ~1e-5. This does not change decisions: S_min has a 0.25 floor, and the operative noise band is
  the negative-control training runs (B_S / B_m).
