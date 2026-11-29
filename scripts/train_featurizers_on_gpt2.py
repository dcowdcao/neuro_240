"""Train BatchTopK SAEs and Vanilla BSFs on GPT-2 L7 activations and measure concept-manifold capture
(pre-registration 03, docs/preregistration/03_sae_vs_bsf_concept_manifolds.md).

Stages (run in this order; each refuses to run out of order):
  sweep       base GPT-2: fit SAE (k = 3 l) and BSF (l active blocks) for every l in --active-blocks on
              --num-train-tokens OpenWebText tokens; write held-out FVU / dead fraction; apply the
              pre-registered sparsity rule -> sparsity_selection.json. NO manifold metric is computed.
  seeds       base GPT-2, selected l only: the extra featurizer seeds (--seeds 1 2).
  manifold    base GPT-2, selected l: months / days capture, geometry preservation, plane alignment.
  checkpoint  one gate checkpoint dir (checkpoint_weights/step<NNNNN>/): warm-start from --warm-start-from,
              train on the first --num-train-tokens training tokens, then reconstruction + manifold metrics.

Outputs under --output-dir (default results/featurizers_gpt2/): token_sets.npz, featurizer_states/*.pt
(gitignored), fits/*.json (training curve + held-out reconstruction), manifold_metrics/*.json,
sparsity_selection.json, run_provenance.json.

--smoke-test: a pipeline check in results/featurizers_gpt2_SMOKE_TEST/ on the UNMODIFIED base GPT-2 with tiny
dictionaries and token counts (< 2 min on a laptop). It runs every stage; the checkpoint stage uses a LoRA
adapter with B = 0 (i.e. the base model) written into the smoke directory. It prints only timings and paths,
never metric values.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.featurizer_manifold_metrics import (  # noqa: E402
    analyze_featurizer_on_calendar_concept,
    plateau_check,
    select_matched_sparsity,
)
from src.featurizers.activation_caching import (  # noqa: E402
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_TEXT_SOURCE_ORDER,
    GPT2_FEATURIZER_SITE,
    Gpt2ActivationStream,
    build_gpt2_token_sets,
    cache_calendar_concept_activations,
    cache_gpt2_residual_activations,
    load_gpt2_for_featurizers,
)
from src.featurizers.training import (  # noqa: E402
    evaluate_reconstruction,
    load_featurizer_from_state,
    matched_featurizer_pair,
    train_featurizer,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

KINDS = ("batchtopk_sae", "vanilla_bsf")
SMOKE_SETTINGS = dict(
    num_train_tokens=12_700, num_heldout_tokens=3_175, active_blocks=[2], num_blocks=32, num_sae_latents=96,
    batch_size=512, steps=None, num_permutations_c1=20, num_bootstrap_c2=20, num_permutations_c3=5,
    random_baseline_seeds=1, checkpoint_train_tokens=6_350, max_units=16,
)


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return name


def state_path(output_dir: Path, label: str) -> Path:
    return output_dir / "featurizer_states" / f"{label}.pt"


def fit_label(kind: str, active_blocks: int, seed: int, prefix: str = "base") -> str:
    return f"{prefix}__{kind}__l{active_blocks}__seed{seed}"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def load_or_build_token_sets(args, tokenizer) -> dict:
    path = args.output_dir / "token_sets.npz"
    if path.exists():
        payload = np.load(path, allow_pickle=False)
        meta = json.loads(str(payload["metadata"]))
        return {"train": payload["train"], "heldout": payload["heldout"], **meta}
    started = time.time()
    token_sets = build_gpt2_token_sets(tokenizer, args.num_train_tokens, args.num_heldout_tokens, args.context_length,
                                       tuple(args.text_source_order))
    meta = {key: token_sets[key] for key in ("source_used", "source_errors", "context_length", "bos_position_excluded")}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=token_sets["train"], heldout=token_sets["heldout"], metadata=json.dumps(meta))
    print(f"[featurizers-gpt2] token sets from {meta['source_used']} in {time.time() - started:.1f} s -> {path}", flush=True)
    return token_sets


def training_activations(args, model, train_sequences: np.ndarray, seed: int):
    """In-memory [N, d] tensor if it fits under --max-in-memory-gb, else a streaming source."""
    num_activations = train_sequences.shape[0] * (train_sequences.shape[1] - 1)
    if num_activations * model.cfg.d_model * 4 / 1e9 <= args.max_in_memory_gb:
        return cache_gpt2_residual_activations(model, train_sequences, args.site, output_device=args.device)
    return Gpt2ActivationStream(model, train_sequences, seed=seed, site=args.site)


def steps_for(args, num_tokens: int) -> int:
    return args.steps if args.steps else max(1, num_tokens // args.batch_size)


def fit_one(args, activations, heldout, spec, seed, warm_start_state=None, num_tokens=None):
    steps = steps_for(args, num_tokens if num_tokens is not None else args.num_train_tokens)
    result = train_featurizer(
        activations, spec.kind, spec.num_units, spec.active_units, steps, args.lr, seed, warm_start_state,
        block_size=args.block_size, batch_size=args.batch_size, device=args.device, heldout_activations=heldout,
        log_every=max(1, steps // 50), eval_every=max(1, steps // 10),
    )
    reconstruction = evaluate_reconstruction(result.featurizer, result.normalizer, heldout)
    return result, reconstruction


def save_fit(args, label: str, result, reconstruction: dict, extra: dict) -> None:
    path = state_path(args.output_dir, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result.state(), path)
    write_json(args.output_dir / "fits" / f"{label}.json", {
        "label": label, "spec": result.spec.to_dict(), "settings": result.settings, "steps_trained": result.steps_trained,
        "tokens_seen": result.tokens_seen, "runtime_seconds": result.runtime_seconds,
        "heldout_reconstruction": reconstruction, "plateau_check": plateau_check(result.training_curve),
        "training_curve": result.training_curve, **extra,
    })


def stage_sweep(args, model, token_sets, heldout) -> None:
    activations = training_activations(args, model, token_sets["train"], args.seed)
    by_level = {}
    for level in args.active_blocks:
        specs = matched_featurizer_pair(model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
        by_level[level] = {}
        for kind in KINDS:
            started = time.time()
            result, reconstruction = fit_one(args, activations, heldout, specs[kind], args.seed)
            save_fit(args, fit_label(kind, level, args.seed), result, reconstruction, {"model": "base", "text_source": token_sets["source_used"]})
            by_level[level][kind] = reconstruction
            print(f"[featurizers-gpt2] sweep {kind} l={level}: {result.steps_trained} steps in {time.time() - started:.1f} s", flush=True)
    selection = select_matched_sparsity(by_level, args.max_fvu, args.max_dead_fraction)
    selection["seed"] = args.seed
    write_json(args.output_dir / "sparsity_selection.json", selection)
    print(f"[featurizers-gpt2] sparsity selection written -> {args.output_dir / 'sparsity_selection.json'}", flush=True)


def read_selection(args) -> int:
    path = args.output_dir / "sparsity_selection.json"
    if not path.exists():
        sys.exit(f"{path} is missing: run --stage sweep first (sparsity is selected before any manifold metric).")
    return int(json.loads(path.read_text())["selected_active_blocks"])


def stage_seeds(args, model, token_sets, heldout) -> None:
    level = read_selection(args)
    specs = matched_featurizer_pair(model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
    for seed in args.seeds:
        activations = training_activations(args, model, token_sets["train"], seed)
        for kind in KINDS:
            started = time.time()
            result, reconstruction = fit_one(args, activations, heldout, specs[kind], seed)
            save_fit(args, fit_label(kind, level, seed), result, reconstruction, {"model": "base", "text_source": token_sets["source_used"]})
            print(f"[featurizers-gpt2] seed {seed} {kind} l={level}: {time.time() - started:.1f} s", flush=True)


def manifold_metrics_for(args, featurizer, normalizer, concept_activations: dict) -> dict:
    return {
        concept: analyze_featurizer_on_calendar_concept(
            featurizer, normalizer, values, max_units=args.max_units, num_permutations_c1=args.num_permutations_c1,
            num_bootstrap_c2=args.num_bootstrap_c2, num_permutations_c3=args.num_permutations_c3,
            num_random_baseline_seeds=args.random_baseline_seeds, seed=0,
        )
        for concept, values in concept_activations.items()
    }


def stage_manifold(args, model) -> None:
    level = read_selection(args)
    concept_activations = cache_calendar_concept_activations(model, args.site)
    for seed in [args.seed, *args.seeds]:
        for kind in KINDS:
            label = fit_label(kind, level, seed)
            if not state_path(args.output_dir, label).exists():
                continue
            started = time.time()
            featurizer, normalizer, _ = load_featurizer_from_state(torch.load(state_path(args.output_dir, label), weights_only=False), args.device)
            write_json(args.output_dir / "manifold_metrics" / f"{label}.json",
                       {"label": label, "model": "base", **manifold_metrics_for(args, featurizer, normalizer, concept_activations)})
            print(f"[featurizers-gpt2] manifold metrics {label}: {time.time() - started:.1f} s", flush=True)


def stage_checkpoint(args, model, token_sets, heldout) -> None:
    if args.warm_start_from is None or args.checkpoint_dir is None:
        sys.exit("--stage checkpoint needs --checkpoint-dir and --warm-start-from")
    warm_start = torch.load(args.warm_start_from, weights_only=False)
    from src.featurizers.training import FeaturizerSpec

    spec = FeaturizerSpec(**warm_start["spec"])
    per_sequence = token_sets["train"].shape[1] - 1
    train_sequences = token_sets["train"][: -(-args.checkpoint_train_tokens // per_sequence)]  # the FIRST tokens, always
    activations = training_activations(args, model, train_sequences, args.seed)
    started = time.time()
    result, reconstruction = fit_one(args, activations, heldout, spec, args.seed, warm_start, args.checkpoint_train_tokens)
    label = args.checkpoint_label or f"{Path(args.checkpoint_dir).parent.parent.name}__{Path(args.checkpoint_dir).name}__{spec.kind}"
    save_fit(args, label, result, reconstruction, {"model": str(args.checkpoint_dir), "warm_start_from": str(args.warm_start_from)})
    concept_activations = cache_calendar_concept_activations(model, args.site)
    write_json(args.output_dir / "manifold_metrics" / f"{label}.json",
               {"label": label, "model": str(args.checkpoint_dir), **manifold_metrics_for(args, result.featurizer, result.normalizer, concept_activations)})
    print(f"[featurizers-gpt2] checkpoint fit + metrics {label}: {time.time() - started:.1f} s", flush=True)


def write_smoke_checkpoint(directory: Path) -> Path:
    """A LoRA adapter with B = 0 on base GPT-2 (functionally the UNMODIFIED base model), saved like the gate does."""
    from peft import get_peft_model

    from src.models.load_gpt2_into_transformer_lens import build_gpt2_lora_config, load_base_gpt2_hf_model

    checkpoint = directory / "smoke_run" / "checkpoint_weights" / "step00100"
    if not (checkpoint / "adapter_config.json").exists():
        peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4))
        peft_model.save_pretrained(checkpoint)
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("sweep", "seeds", "manifold", "checkpoint"), default="sweep")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="gate checkpoint_weights/step<NNNNN>/ (stage checkpoint)")
    parser.add_argument("--checkpoint-label", type=str, default=None)
    parser.add_argument("--warm-start-from", type=Path, default=None, help="featurizer state .pt (stage checkpoint)")
    parser.add_argument("--site", default=GPT2_FEATURIZER_SITE)
    parser.add_argument("--num-train-tokens", type=int, default=30_000_000)
    parser.add_argument("--checkpoint-train-tokens", type=int, default=5_000_000)
    parser.add_argument("--num-heldout-tokens", type=int, default=1_000_000)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--text-source-order", nargs="+", default=list(DEFAULT_TEXT_SOURCE_ORDER))
    parser.add_argument("--active-blocks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--num-blocks", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--num-sae-latents", type=int, default=6144)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=None, help="default: tokens // batch size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2], help="extra featurizer seeds (stage seeds)")
    parser.add_argument("--max-fvu", type=float, default=0.20)
    parser.add_argument("--max-dead-fraction", type=float, default=0.10)
    parser.add_argument("--max-units", type=int, default=64)
    parser.add_argument("--num-permutations-c1", type=int, default=10_000)
    parser.add_argument("--num-bootstrap-c2", type=int, default=2_000)
    parser.add_argument("--num-permutations-c3", type=int, default=1_000)
    parser.add_argument("--random-baseline-seeds", type=int, default=5)
    parser.add_argument("--max-in-memory-gb", type=float, default=8.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    started = time.time()
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    if args.smoke_test:
        for key, value in SMOKE_SETTINGS.items():
            setattr(args, key, value)
        args.seeds = []
    args.device = resolve_device(args.device)
    default_dir = REPO_ROOT / "results" / ("featurizers_gpt2_SMOKE_TEST" if args.smoke_test else "featurizers_gpt2")
    args.output_dir = args.output_dir or default_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / f"run_provenance__{args.stage}{'__smoke' if args.smoke_test else ''}.json",
               {"provenance": provenance, "arguments": {k: str(v) for k, v in vars(args).items()}})

    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    token_sets = load_or_build_token_sets(args, tokenizer)
    stages = ("sweep", "manifold", "checkpoint") if args.smoke_test else (args.stage,)
    timings = {}
    for stage in stages:
        stage_started = time.time()
        if stage == "checkpoint" and args.smoke_test:
            args.checkpoint_dir = write_smoke_checkpoint(args.output_dir)
            args.warm_start_from = state_path(args.output_dir, fit_label("vanilla_bsf", args.active_blocks[0], args.seed))
        model = load_gpt2_for_featurizers(args.checkpoint_dir if stage == "checkpoint" else None, device=args.device)
        heldout = cache_gpt2_residual_activations(model, token_sets["heldout"], args.site)
        {"sweep": lambda: stage_sweep(args, model, token_sets, heldout),
         "seeds": lambda: stage_seeds(args, model, token_sets, heldout),
         "manifold": lambda: stage_manifold(args, model),
         "checkpoint": lambda: stage_checkpoint(args, model, token_sets, heldout)}[stage]()
        timings[stage] = time.time() - stage_started
        del model
    timings["total"] = time.time() - started
    write_json(args.output_dir / f"timings__{args.stage}{'__smoke' if args.smoke_test else ''}.json",
               {"timings_seconds": timings, "device": args.device, "text_source": token_sets["source_used"]})
    print(f"[featurizers-gpt2] done in {timings['total']:.1f} s ({args.device}); timings: "
          + ", ".join(f"{k}={v:.1f}s" for k, v in timings.items()), flush=True)


if __name__ == "__main__":
    main()
