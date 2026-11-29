# Progress

_Last updated: 2026-11-28_

## Done
- Read the proposal in full and sent the first planning reply.
- Environment: `.venv` (Python 3.11, torch 2.15, TransformerLens 3.9.0, SAELens 6.56.5, peft 0.22).
  TransformerLens is pinned below 4 because 4.x removed `HookedTransformer`.
- Pre-registration for Step 0 and the LoRA gate:
  `docs/preregistration/01_step0_baseline_circles_and_lora_gate.md`. Committed before any data were examined.
- Step 0 pipeline (templates, extraction, C1–C3 metrics, figures, script). The smoke test passes. I hid
  its numbers so they couldn't bias anything, and it is not a result.
- Gate data generator (July↔August counterfactual, controls, disjoint template splits).
- HF/peft residual-stream hooks, verified equal to TransformerLens at all 13 sites.
- Board-topology generator (flat grid, cylinder, Möbius, torus, Klein bottle) and random-walk generator
  with held-out edges.
- Tests: 207 passing (`.venv/bin/python -m pytest -q`).
- Literature/citation check (`docs/literature_check.md`).
- Reference repos cloned locally and recorded in `third_party/README.md`.

## In progress
- Gate training loop (HF GPT-2 + peft), the gate metrics module, and the Modal app (image, Volume,
  `--smoke-test`).

## Blocked / waiting on David
- OK to run Step 0 (CPU, $0) with the pre-registration as written, or edits to it first.
- Approval of the proposed design changes in `DESIGN_CHANGES.md`.
- Deadline and deliverable format (the template had `[DATE]` / `[N pages]` unfilled).
- "go" for the gate on Modal (estimate in the chat reply). Nothing has been launched.

## Next
1. Step 0 on CPU, then a results summary and the analysis-site choice.
2. Finish the gate pipeline and smoke-test it locally (CPU/MPS).
3. Ask for "go", then run the gate on Modal and log it in `COMPUTE_LEDGER.md`.
