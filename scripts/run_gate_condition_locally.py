"""Run ONE gate condition on this machine (CPU/MPS), then compute its geometry metrics.

Used for the $0 local smoke test of the full pipeline, and optionally for local (non-Modal) runs.
Usage:
  .venv/bin/python scripts/run_gate_condition_locally.py --method lora --lora-rank 64 --data-condition counterfactual \
      --swap-arm april_august --learning-rate 3e-4 --seed 0 --smoke-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.gate_geometry_metrics import compute_geometry_metrics_for_run_directory  # noqa: E402
from src.training.finetune_gpt2_calendar_gate import GateRunConfig, run_gate_finetuning  # noqa: E402
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

SMOKE_OVERRIDES = dict(num_steps=6, eval_every_steps=3, relation_examples_per_batch=4, wikitext_chunks_per_batch=4,
                       num_wikitext_validation_chunks=10)
# Pre-registration 01, Amendment 7.
AMENDMENT7_SETTINGS = dict(
    loss_mode="answer_only_separate_means", wikitext_loss_weight=1.0, relation_examples_per_batch=24,
    wikitext_chunks_per_batch=8, early_stopping=True, early_stopping_patience_evaluations=5,
    early_stopping_min_delta=0.01, early_stopping_min_steps=1000, num_steps=10000, warmup_steps=50,
    eval_every_steps=100, geometry_every_steps=500,
)
AMENDMENT7_SMOKE_OVERRIDES = dict(num_steps=12, eval_every_steps=2, geometry_every_steps=4, early_stopping_min_steps=2,
                                  early_stopping_patience_evaluations=2, relation_examples_per_batch=6,
                                  wikitext_chunks_per_batch=2, warmup_steps=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["lora", "full"], required=True)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--data-condition", choices=["counterfactual", "true_order", "unrelated_capitals"], required=True)
    parser.add_argument("--swap-arm", default="april_august")
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--amendment7", action="store_true",
                        help="answer-only separate-means loss, 24 relation + 8 WikiText per batch, early stopping")
    args = parser.parse_args()

    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    rank_tag = f"{args.method}{args.lora_rank or ''}"
    run_name = f"local__{args.data_condition}__{args.swap_arm}__{rank_tag}__lr{args.learning_rate:g}__seed{args.seed}"
    if args.smoke_test:
        run_name += "_SMOKE_TEST"
    config = GateRunConfig(
        run_name=run_name, method=args.method, lora_rank=args.lora_rank, data_condition=args.data_condition,
        swap_arm=args.swap_arm, learning_rate=args.learning_rate, seed=args.seed, device=args.device,
        save_final_weights=not args.smoke_test,
        **{
            **(AMENDMENT7_SETTINGS if args.amendment7 else {}),
            **(SMOKE_OVERRIDES if args.smoke_test else {}),
            **(AMENDMENT7_SMOKE_OVERRIDES if (args.smoke_test and args.amendment7) else {}),
        },
    )
    output_dir = REPO_ROOT / "results" / ("gate_runs_SMOKE_TEST" if args.smoke_test else "gate_runs_local") / run_name
    summary = run_gate_finetuning(config, output_dir, provenance)
    records = compute_geometry_metrics_for_run_directory(output_dir)
    print(json.dumps({"run": summary, "num_geometry_checkpoints": len(records), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
