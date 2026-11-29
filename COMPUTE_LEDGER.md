# Compute ledger

Budget: **~$250 total Modal spend; it cannot be refilled.** Every Modal launch needs an explicit "go" from
David first. Rule: if a run costs more than 2× its estimate, stop and report.

"Actual cost" is copied from the Modal dashboard (Usage page). It is never estimated or back-filled.
Local CPU/MPS runs on David's laptop are logged too, at $0, so every result can be traced to a run.

## Budget allocation (set 2026-11-28; amounts are estimates, and the launcher enforces the caps)
Hard rule, unchanged: any run costing more than 2× its estimate → stop and tell David.

| id | Item | Allocated | Hard cap | Status |
|---|---|---|---|---|
| `gate` | Gate (both swap arms, controls, LR sweep) | ~$10 | $20 | not started |
| `counterfactual` | More counterfactual experiments (priority 3) | ~$20 | $40 | not started |
| `board` | Board toy models + interventions (priorities 2, 4) | $0 (laptop) | $15 (optional Modal speed-up) | not started |
| `sae_bsf` | SAE/BSF, tier B (priority 5) | ~$5 | $10 | not started |
| `smoke` | Timing runs / smoke tests | ~$2 | $5 | not started |
| | **Reserve (do not touch without asking)** | **≥ $150** | | |

## Runs
Convention (read by `src/utils/modal_budget_guard.py`): `budget item` is an `id` from the allocation table
(`—` for $0 local runs). Modal launchers append a row with actual cost `pending` at launch; replace `pending`
with the dashboard number once it is available. Until then the guard counts the row at its est. cost.

| date | budget item | what ran | where / GPU | runtime | est. cost | actual cost (dashboard) | running total (actual) | notes |
|---|---|---|---|---|---|---|---|---|
| — | — | (nothing run yet) | — | — | — | — | $0.00 | |
