"""ModularRunConfig settings shared by the local runner (scripts/run_modular_arithmetic_condition_locally.py) and the
Modal launcher (modal_apps/run_modular_arithmetic_on_modal.py), so the two cannot drift apart. Standard library only.

Pre-registration 04 (DRAFT), section 2.4: the gate's Amendment 7c/9/11 training protocol (answer-only loss + 1.0 x
WikiText CE, 24 relation + 8 WikiText rows per batch, 50 warmup steps then constant LR, AdamW weight decay 0,
weights and activations at every checkpoint), but a FIXED 3,000-step budget with dense checkpoints instead of early
stopping.
"""

from __future__ import annotations

PREREGISTRATION_04_SETTINGS = dict(
    num_steps=3000, checkpoint_steps=None,  # None = dense: every 10 to 200, every 25 to 500, every 100 to 3000
    relation_examples_per_batch=24, wikitext_chunks_per_batch=8, wikitext_chunk_tokens=64, wikitext_loss_weight=1.0,
    warmup_steps=50, weight_decay=0.0, num_wikitext_validation_chunks=200, max_statements_per_scoring_set=None,
    save_weights_every_checkpoint=True, save_predictions_every_checkpoint=True,
)

# LOCAL pipeline check only (CPU; results are not data). Four checkpoints, every output type exercised.
SMOKE_OVERRIDES = dict(
    num_steps=6, checkpoint_steps=[0, 2, 4, 6], relation_examples_per_batch=4, wikitext_chunks_per_batch=2,
    warmup_steps=2, num_wikitext_validation_chunks=4, max_statements_per_scoring_set=24,
)

# MODAL smoke test = a TIMING run (results are not data): full-size batches, every scoring statement, full geometry and
# weights, but only 20 steps and 3 checkpoints. The container returns per-checkpoint timings, and the launcher
# extrapolates them to a full run (extrapolate_full_run_minutes), replacing the estimate before the main launch.
MODAL_TIMING_SMOKE_OVERRIDES = dict(num_steps=20, checkpoint_steps=[0, 10, 20], warmup_steps=2)

# Learning rates reused from the gate's months selection (configs/gate_run_grid.yaml, selected_learning_rates.months);
# contingency sweep grids from the gate's Amendment 7c (pre-registration 04 draft, section 2.5).
STARTING_LEARNING_RATES = {"lora4": 1.0e-3, "lora16": 1.0e-3, "lora64": 3.0e-4, "full": 3.0e-5}
CONTINGENCY_SWEEP_LEARNING_RATES = {"lora": (3.0e-4, 1.0e-3, 3.0e-3), "full": (3.0e-5, 1.0e-4, 3.0e-4)}
