# Progress

_Last updated: 2026-11-29 (current status first; dated history below)_

## Current status
- **Modal spend: $17.24 of $250** (see `COMPUTE_LEDGER.md`). Nothing is running on Modal.
- **GPT-2 gate, main experiment: done** (54 runs: 36 treatments + 18 controls, all complete). The
  pre-registered decision is in `results/gate_decision/decision_report.md` (run from committed code, clean tree).
  - All 12 treatment conditions learned the counterfactual (3-seed test exact match 0.94-1.00 on critical items).
  - **April<->August (deciding arm), layer L7:** every treatment run moved April and August partway toward each
    other's positions (mean swap score S: LoRA-4 0.26, LoRA-16 0.31, LoRA-64 0.35, full FT 0.21; controls
    <= 0.006). No run completed the swap (no order flips). The movement is uneven between the two months.
    Adopted rule (Amendment 3): **outcome F, sub-case not pre-specified** -> David decides how to proceed.
    Original rule (1c): A.
  - **Tuesday<->Friday (replication):** swap score ~0 (S -0.03 to -0.09) -> **outcome D** under both rules.
    **Correction (2026-11-29):** my first summary said days "didn't move". That is wrong. The pre-registered
    circle-integrity secondaries show fine-tuning **scrambled the day circle** in all 12 treatment runs, with no
    overlap with the 12 controls (cyclic-order fit of the 5 unswapped days 0.13-0.51 vs 0.67-0.85; all 7 days
    0.19-0.40 vs 0.68-0.83). The days geometry changed a lot, just not in the swap direction S measures.
  - July<->August: descriptive only (gap criterion failed).
  - MDS/UMAP figures (L7, one seed per condition + a real-calendar control per concept):
    `results/manifold_embeddings_gate_runs/`.
- **Board experiment (pre-registration 02): done** (15 models, local, $0; pinned worktree 422918c; provenance OK).
  Summary: `results/board_walk_experiment_8x8/preregistered_summary/outcome_table.md`.
  - All 15 models: 100% on seen moves. **Held-out moves: none inferred** (0/48 seam, 0/48 non-seam edges; flat grid
    12-25% walk accuracy vs 1.6% chance, below the 50% bar; glued boards ~0%).
  - **Q1 = M (mixed):** flat grid picks its own board (3/3). No glued board does: own-board correlation at the
    embedding is weak (cylinder 0.24-0.30, Mobius 0.22-0.23, torus 0.18-0.19, Klein 0.16-0.19 vs flat 0.49-0.54) and
    not separable from the alternatives; Mobius/Klein fit their straight-glued twin better in 2/3 seeds.
  - **Q2 = INSUFFICIENT** (only flat grid forms; there behaviour comes first: accuracy step 200, geometry 1000-1750).
  - Exploratory (post hoc): scoring against the TRAINED graph (held-out edges removed) changes rho by <= 0.02, so
    held-out edges do not explain the result (`results/exploratory/board_rsa_against_trained_graph.txt`). After layer 0
    (secondary site, context-mixing confound; step-0 baseline 0.12-0.46) structure is stronger and ordered
    flat > cylinder > Mobius > torus ~ Klein.
  - Figures (seed 0, embed + after layer 0): `results/manifold_embeddings_board_runs/`. Weights and activations at
    all 54 checkpoints: local worktree + Modal Volume `board_runs/board_walk_experiment_8x8/`.
- **SAE vs BSF (tier B+):** pipeline committed; pre-registration 03 is a DRAFT waiting on David's section 8 decisions.

- **PCA / MDS / UMAP at every checkpoint (2026-11-29, $0):** all 54 gate runs (L7, every 100 steps) and all 15 board
  models (54 checkpoints, embedding + after each layer).
  - Videos (in git): `results/manifold_videos/gate/` (60) and `results/manifold_videos/board/` (15).
  - Interactive explorer: https://claude.ai/artifact/6ngbymfyUjb5fyaBZH85Me (source `results/manifold_explorer/`;
    rebuild data with `scripts/build_manifold_explorer_data.py`).
  - One folder per checkpoint + all-checkpoint grids: local and Modal Volume `figures/` (see each figure root's
    `FIGURES_ON_MODAL_VOLUME.md`); not in git because of size (about 2.4 GB).
  - Coordinates + metrics at every checkpoint: `results/manifold_trajectories/`. Glossary: `docs/METRICS_GLOSSARY.md`.
- **Pre-registration 04 (in progress, $0):** concept FORMATION during LoRA: addition mod 13 on number tokens (ring),
  plain addition (line) and a scrambled table (control); a helper agent is drafting it in a separate worktree.

## Waiting on David
- How to treat the gate result (outcome F, sub-case not pre-specified).
- Board follow-up: whether to run a map-forcing variant (see chat 2026-11-29) before interventions.
- Pre-registration 03 section 8 decisions; then a timing run (<= $1) needs "go".
- Design changes #3, #5-#8, #10-#13 (still Proposed); deadline and deliverable format; meaning of "Manifold-Forcing".

## Next
2. SAE/BSF once pre-registration 03 is frozen.
3. Interventions (priority 4) on the board models, timed by the formation step.

## Update: dataset v2 built, gate pipeline smoke-tested (2026-11-28)
- Gate dataset v2 (proposed Amendment 4) is built and tested; the training loop and metrics use it. The 70-run
  grid and the Modal wrapper are updated (launcher estimate $9.79 from PLACEHOLDER timings; nothing launched).
- First end-to-end local smoke test passed (CPU, 41 s). Step-0 sanity holds: S = 0 and CKA = 1 against the base.
- Tuesday↔Friday at L7: G = 154.3° passes the gap criterion.
- **Caveat (my design, Amendment 1d):** the base-model noise floor resamples the same templates that fit the
  plane, so it is an in-sample check and understates noise. For days the rule picked plane α = 0.1, so the
  noise floor is ~1e-5. This does not change decisions: S_min has a 0.25 floor, and the operative noise band is
  the negative-control training runs (B_S / B_m).
