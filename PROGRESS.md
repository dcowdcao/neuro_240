# Progress

_Last updated: 2026-11-28_

## Done
- Planning reply, environment, scaffolding; 221+ tests passing (`.venv/bin/python -m pytest -q`).
- **Audit of 56ce691:** every item addressed. See `docs/AUDIT_RESPONSES.md` and pre-registration Amendment 1.
  The pre-registration was frozen at tag `prereg-01-frozen`.
- **Step 0** (CPU, $0, run exactly as pre-registered at 408e89a): months PRESENT and days PRESENT in
  GPT-2 small. Results in `results/step0_baseline_calendar_circles/`.
  - GPT-2's baseline calendar behavior is at chance: month successor accuracy 0.04, chance 0.083.
  - The pre-registered rule picked `L0_embed`, which LoRA cannot modify, so I proposed **Amendment 2**:
    same rule, L0 not eligible, which selects **L2**. L2 is confirmed on held-out templates.
- Engels SAE-cluster check (A.4b, secondary): months fails C2 inside the SAE-cluster subspace.
  The raw-residual verdict stands.
- Base-model noise floor at L2: April↔August passes the gap criterion (G = 119.9°). July↔August fails
  it (G = 29.1° < 30°), so its swap score is descriptive only.
- Measured SAE/BSF training speeds on the laptop (MPS). **David chose tier B** (change 15): about $5, budget allocation in `COMPUTE_LEDGER.md`.

## In progress
- Gate fine-tuning loop (`src/training/finetune_gpt2_calendar_gate.py`) and metrics
  (`src/analysis/gate_geometry_metrics.py`). Written, not yet tested or committed.
- A subagent is building the board toy-model pipeline (smoke tests only; no experiments).

## Blocked / waiting on David
- **Amendment 2** approval (analysis site L2).
- Design changes 3–13; deadline and deliverable; meaning of "Manifold-Forcing".
- "go" for any Modal spend. Nothing has been launched; Modal spend so far is $0.

## Next
1. Test the gate pipeline and smoke-test it locally. Then a cost estimate and a request for "go"
   (or a local overnight run).
2. Pre-register the board experiment once the toy pipeline is in.

## Update: dataset v2 built, gate pipeline smoke-tested (2026-11-28)
- Gate dataset v2 (proposed Amendment 4) is built and tested; the training loop and metrics use it. The 70-run
  grid and the Modal wrapper are updated (launcher estimate $9.79 from PLACEHOLDER timings; nothing launched).
- First end-to-end local smoke test passed (CPU, 41 s). Step-0 sanity holds: S = 0 and CKA = 1 against the base.
- Tuesday↔Friday at L7: G = 154.3° passes the gap criterion.
- **Caveat (my design, Amendment 1d):** the base-model noise floor resamples the same templates that fit the
  plane, so it is an in-sample check and understates noise. For days the rule picked plane α = 0.1, so the
  noise floor is ~1e-5. This does not change decisions: S_min has a 0.25 floor, and the operative noise band is
  the negative-control training runs (B_S / B_m).
