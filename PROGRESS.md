# Progress

_Last updated: 2026-11-28_

## Done
- Read the proposal (`project_neuro_240 (5).pdf`) in full. Sent the first planning reply: understanding,
  concerns, proposed changes, gating plan, repos.
- Repo scaffolding (`src/`, `scripts/`, `configs/`, `results/`, `tests/`), `.gitignore` (excludes
  `third_party/`, venvs, checkpoints, secrets), working branch `gating-and-setup`.
- Pre-registration v1 for Step 0 and the LoRA gate:
  `docs/preregistration/01_step0_baseline_circles_and_lora_gate.md`. Written before any data were looked at.

## In progress
- Python environment (`.venv`, Python 3.11, TransformerLens / SAELens / peft) and CPU/MPS timing benchmarks.
- Reference-code survey and clones into `third_party/` (gitignored; recorded in `third_party/README.md`).
- Literature/citation check of the proposal (`docs/literature_check.md`).
- Board-topology generator (flat grid / cylinder / Möbius / torus / Klein bottle) and unit tests.

## Blocked / waiting on David
- Approval of the proposed design changes (see `DESIGN_CHANGES.md`) and the pre-registration.
- The deadline and final deliverable format: the prompt template had `[DATE]` and `[paper / poster /
  presentation, N pages]` unfilled.
- "go" for any Modal spend. Nothing has been launched.

## Next
1. Step 0 on CPU ($0): baseline month/day circles in GPT-2 small, run as pre-registered.
2. Build the gate pipeline (data, LoRA/full FT, metrics). Smoke-test locally.
3. Ask for "go" with a cost estimate, then run the gate.

## Open decisions for David
- See the "Open questions" list in the latest chat reply; mirrored in `DESIGN_CHANGES.md` under "Pending approval".
