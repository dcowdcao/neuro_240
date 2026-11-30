# Compute ledger

Budget: **~$250 total Modal spend; it cannot be refilled.** Every Modal launch needs an explicit "go" from
David first. Rule: if a run costs more than 2× its estimate, stop and report.
**GPU concurrency limit: at most 10 GPUs running at once, account-wide** (every app and every session combined,
incl. the Pythia-160m work). Keep launchers' `max_containers` so that concurrent launches sum to <= 10; jobs beyond the
limit queue (not billed), so stagger launches and plan wall-clock time accordingly.

"Actual cost" is copied from the Modal dashboard (Usage page). It is never estimated or back-filled.
Local CPU/MPS runs on David's laptop are logged too, at $0, so every result can be traced to a run.

## Budget allocation (set 2026-11-28; amounts are estimates, and the launcher enforces the caps)
Hard rule, unchanged: any run costing more than 2× its estimate → stop and tell David.

| id | Item | Allocated | Hard cap | Status |
|---|---|---|---|---|
| `gate` | Gate (both swap arms, controls, LR sweep) | ~$35 | $60 (raised from $20 by David on 2026-11-29) | in progress |
| `counterfactual` | More counterfactual experiments (priority 3) | ~$20 | $40 | not started |
| `board` | Board toy models + interventions (priorities 2, 4) | $0 (laptop) | $15 (optional Modal speed-up) | not started |
| `sae_bsf` | SAE/BSF, tier B+ (priority 5; raised from tier B by David, 2026-11-29) | ~$15 | $25 | not started |
| `pythia_sae_bsf` | SAE/BSF at all 154 Pythia-160m checkpoints, L7 (pre-registration 06; David said go on 2026-11-29 after an estimate of $20-26, up to $38 if early checkpoints need more) | ~$32 typical ($26-43 depending on the selected sparsity; cost model in `src/featurizers/pythia_modal_launch_plan.py`) | $70 (raised from $40 by David on 2026-11-29, after the revised estimate of $26-43 typical and $48-69 worst case: "thats okay, run it on modal") | not started |
| `smoke` | Timing runs / smoke tests | ~$2 | $5 | not started |
| | **Reserve (do not touch without asking)** | **≥ $150** | | |

## Runs
Convention (read by `src/utils/modal_budget_guard.py`): `budget item` is an `id` from the allocation table
(`—` for $0 local runs). Modal launchers append a row with actual cost `pending` at launch; replace `pending`
with the dashboard number once it is available. Until then the guard counts the row at its est. cost.

| date | budget item | what ran | where / GPU | runtime | est. cost | actual cost (dashboard) | running total (actual) | notes |
|---|---|---|---|---|---|---|---|---|
| — | — | (nothing run yet) | — | — | — | — | $0.00 | |
| 2026-11-28 | smoke | gate SMOKE TEST: 2 run(s), only=(default) | Modal / A100-40GB | 0.40 + 0.49 min wall clock | $0.14 | $0.044 (`modal billing report --for today --show-resources`, 2026-11-29 ~04:25 UTC: A100 $0.0397, CPU $0.0037, memory $0.0004, egress $0.0004; covers the image build, the dry pass, and the run; recheck once the hour closes) | $0.044 | launch record results/gate_runs_launch_records/20261129T042104Z_SMOKE_TEST.json; commit 3a9817b; app ap-mvKVDqctnestXNBWj2kHxZ |
| 2026-11-28 | gate | gate runs: 24 run(s), only=lr_sweep__* | Modal / A100-40GB | 3.98-4.54 min/run wall clock (24 runs, 8 parallel) | $3.36 | $3.87 (`modal billing report`, app ap-REL5HG5UHzfMcQfqqDiSJn, final after the billing hour closed; 1.15x estimate) | $3.92 | launch record results/gate_runs_launch_records/20261129T042417Z.json; commit a608769 |
| 2026-11-28 | gate | gate runs: 2 run(s), only=diagnostic__* | Modal / A100 | 3.28 + 3.74 min wall clock (early-stopped at steps 1000 / 1400) | $2.45 | $0.28 (`modal billing report`, app ap-7xkfuUkMxakHP8rSOjHrhR) | $4.20 | est. = worst case (typical $0.84); launch record results/gate_runs_launch_records/20261129T044939Z.json; commit 381c6bd |
| 2026-11-29 | gate | gate runs: 2 run(s), only=diagnostic_v2__* | Modal / A100 | 3.58 + 3.02 min wall clock (early-stopped at step 1000; best validation at step 200) | $2.45 | $0.27 (`modal billing report`, app ap-gI2QjCYo76Hfk2pcRlieAb) | $4.47 | est. = worst case (typical $0.84); launch record results/gate_runs_launch_records/20261129T050706Z.json; commit 094c429 |
| 2026-11-29 | gate | gate runs: 2 run(s), only=diagnostic_v3__* | Modal / A100 | 3.87 + 3.69 min wall clock (early-stopped at step 700; best validation at step 200) | $2.45 | $0.29 (`modal billing report`, app ap-casgwMo8NI6BG5K8fplX2L) | $4.76 | est. = worst case (typical $0.84); launch record results/gate_runs_launch_records/20261129T054328Z.json; commit 62807e3 |
| 2026-11-29 | gate | gate runs: 24 run(s), only=lr_sweep_v2__* | Modal / A100 | 24 runs, 3.6-5.9 min each (early-stopped at steps 700-1800; 8 in parallel) | $29.38 | $3.75 (`modal billing report`, app ap-5zZYw68rpQs3QoF5YsstZX) | $8.51 | est. = worst case (typical $10.07); launch record results/gate_runs_launch_records/20261129T055354Z.json; commit ac61172 |
| 2026-11-29 | gate | gate runs: 36 run(s), only=seeds__T-* | Modal / A100 | 36 runs (8 parallel), about 22 min wall clock | $44.07 | $6.30 (`modal billing report`, app ap-fH7AjTdpgOVFjV30Cww3Fh; recheck once the billing hour closes) | $14.80 | est. = worst case (typical $15.11); launch record results/gate_runs_launch_records/20261129T073346Z.json; commit 07f6346 |
| 2026-11-29 | gate | gate runs: 18 run(s), only=seeds__NC-* | Modal / A100 | 18 control runs (8 parallel), about 11 min wall clock | $22.04 | $2.42 (`modal billing report`, app ap-tvzrN8HfelDlF7GV0bKHuu; recheck once the billing hour closes) | $17.24 | est. = worst case (typical $7.56); launch record results/gate_runs_launch_records/20261129T080358Z.json; commit 9e8b731 |
| 2026-11-29 | smoke | SAE/BSF timing: 2 job(s), jobs=(all) | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | about 7 min (GPU) + CPU metrics job | $0.66 | $0.25 (`modal billing report`, app ap-jksZ5HFrM8p7AaYbHEjDgQ; recheck after the billing hour closes) | $17.52 | est. = worst case = sum of job timeouts (typical $0.31); launch record results/featurizers_gpt2_launch_records/20261129T192240Z_TIMING_RUN.json; commit 4f969a3 |
| 2026-11-29 | sae_bsf | SAE/BSF preregistered: 1 job(s), jobs=G1_sweep | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | 6 fits, about 46 min (A100) | $3.02 | $1.77 (`modal billing report`, app ap-wkk4XH8g4i68NNjT2yqg5E) | $19.40 (billing total incl. smoke rows) | est. = worst case = sum of job timeouts (typical $1.91); launch record results/featurizers_gpt2_launch_records/20261129T193610Z.json; commit f360442 |
| 2026-11-29 | smoke | pre-reg 04 SMOKE TEST: 2 run(s), only=(default) | Modal / A100 | about 1 min per run (2 runs) | $0.21 | $0.07 (`modal billing report`, app ap-0IhBm1hBvM3JdbjM2cfxET) | $17.66 | est. = worst case (typical $0.21); launch record results/modular_arithmetic_launch_records/20261129T193650Z_SMOKE_TEST.json; commit f360442 |
| 2026-11-29 | sae_bsf | SAE/BSF preregistered: 23 job(s), jobs=(all) | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | 12 GPU jobs (<= 10 at once) + 11 CPU metrics jobs, about 2.3 h wall clock | $20.40 | $10.24 (`modal billing report`, app ap-ZtSqZDx0geZeCwBFuIVjuq) | $37.88 (billing total, all sessions) | est. = worst case = sum of job timeouts (typical $12.41); launch record results/featurizers_gpt2_launch_records/20261130T011524Z.json; commit f6001cc |
| 2026-11-29 | smoke | Pythia-160m SAE/BSF SMOKE TEST: jobs=P1_sweep,P3_seeds,P4_chain,P5_cold,P6_null | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | 5 GPU jobs of 12-28 s in the container + 4 CPU metric calls | $3.96 | $0.10 (`modal billing report --for today`, app ap-ciz24b7ZLgb2VbADt6F1L4, read 2026-11-29 21:35 EST) | not computed (other rows still pending) | est. = worst case = sum of job timeouts (typical $0.58); launch record results/featurizers_pythia_160m_launch_records/20261130T013012Z_SMOKE_TEST.json; commit f55e2a6; smoke test passed |
| 2026-11-29 | pythia_sae_bsf | Pythia-160m SAE/BSF pre-reg 06: jobs=P1_sweep | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | 42.4 min in the container (6 fits of 30M tokens) + 1 CPU metric call | $3.25 | $1.69 (`modal billing report --for today`, app ap-wbrF5yS9jyZVsTpiNpvwuI, read 2026-11-29 21:35 EST; recheck after the billing hour closes) | not computed (other rows still pending) | est. = worst case = sum of job timeouts (typical $2.06); launch record results/featurizers_pythia_160m_launch_records/20261130T013808Z.json; commit 0b67c2c; 0.82x the typical estimate |
| 2026-11-29 | smoke | board map-forcing (pre-reg 07) smoke: 1 run(s), only=(default) | Modal / A100 (2 cores, 8 GiB), <= 8 at once | 0.3 min | $0.19 | $0.02 (app ap-alDE9BpyLJxVMtn26FF1dd) | $37.18 (billing total, all sessions) | est. = worst case (typical $0.11); launch record results/board_map_forcing_launch_records/20261130T020528Z_SMOKE_TEST.json; commit d769f75 |
| 2026-11-29 | board | board map-forcing (pre-reg 07) validity_check: 2 run(s), only=(default) | Modal / A100 (2 cores, 8 GiB), <= 8 at once | 6.3 + 7.8 min (2 runs) | $1.88 | $0.59 (app ap-3mk67jKmLyjHpCEcNgOof4) | $37.18 (billing total, all sessions) | est. = worst case (typical $0.90); launch record results/board_map_forcing_launch_records/20261130T020625Z_VALIDITY_CHECK.json; commit cace175 |
| 2026-11-29 | pythia_sae_bsf | Pythia-160m SAE/BSF pre-reg 06: jobs=P3_seeds,P4_chain,P5_cold,P6_null | Modal / A100-40GB (2 cores, 16 GiB) + CPU containers | pending | $52.15 | pending | pending | est. = worst case = sum of job timeouts (typical $29.79); launch record results/featurizers_pythia_160m_launch_records/20261130T023122Z.json; commit 06fdffc |
| 2026-11-29 | board | board map-forcing (pre-reg 07) campaign: 15 run(s), only=(default) | Modal / A100 (2 cores, 8 GiB), <= 8 at once | 15 runs, 5.2-9.3 min each, 2 waves | $12.41 | $3.92 (app ap-fEPYQw0GxCORDCUvhIUtZK; recheck after the billing hour) | $37.18 (billing total, all sessions) | est. = worst case (typical $6.77); launch record results/board_map_forcing_launch_records/20261130T021511Z.json; commit 301fb64 |
