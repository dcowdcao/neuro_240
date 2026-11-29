"""Train BatchTopK SAEs and Vanilla BSFs on board-walk model checkpoints and measure node-manifold capture
(pre-registration 03, docs/preregistration/03_sae_vs_bsf_concept_manifolds.md, section 2.2).

Stages (each refuses to run out of order):
  sweep       one model, FINAL checkpoint: SAE (k = 3 l) and BSF (l blocks) for each l in --active-blocks;
              held-out FVU / dead fraction only -> <output>/<topology>_seed<k>/sparsity_sweep.json.
  select      median over the sweep models (default: seed 0 of each topology) per (l, featurizer), then the
              pre-registered rule -> <output>/sparsity_selection.json. Reads no manifold metric.
  trajectory  one model, every checkpoint (or --steps): cold-start fits at the selected l, featurizer seed
              --featurizer-seed; reconstruction + manifold metrics per checkpoint; extra featurizer seeds
              (--extra-featurizer-seeds) at the final checkpoint only.

Featurizer data: fresh walks on the model's training graph from a seed stream disjoint from pre-registration
02 (activation_caching.build_board_featurizer_walks), the same walks at every checkpoint of a model.
Manifold points: node representations from the pre-registration 02 validation walks at --site
(default: the primary site, blocks.0.hook_resid_pre).

--smoke-test: builds an UNTRAINED tiny model (the board run script's smoke config), saves it as step 0 in
results/featurizers_board_SMOKE_TEST/, and runs sweep -> select -> trajectory on it with tiny featurizers.
It never reads results/board_walk_experiment_8x8*. Prints only timings and paths, never metric values.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_board_walk_experiment import SMOKE_TEST_OVERRIDES, deep_update  # noqa: E402
from src.analysis.featurizer_manifold_metrics import (  # noqa: E402
    analyze_featurizer_on_board_nodes,
    plateau_check,
    select_matched_sparsity,
)
from src.featurizers.activation_caching import (  # noqa: E402
    build_board_featurizer_walks,
    cache_board_residual_activations,
    collect_board_node_occurrence_activations,
)
from src.featurizers.training import evaluate_reconstruction, matched_featurizer_pair, train_featurizer  # noqa: E402
from src.models.build_board_walk_transformer import (  # noqa: E402
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
)
from src.training.train_board_walk_transformer import (  # noqa: E402
    build_board_walk_datasets,
    checkpoint_path_for_step,
    derive_run_seeds,
    load_board_walk_checkpoint,
    resolve_device,
    save_board_walk_checkpoint,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

KINDS = ("batchtopk_sae", "vanilla_bsf")
SMOKE_FEATURIZER_SETTINGS = dict(
    active_blocks=[2], num_blocks=16, num_sae_latents=48, featurizer_steps=20, batch_size=256, num_train_walks=200,
    num_heldout_walks=50, num_permutations=10, num_bootstrap=10, random_baseline_seeds=1, max_units=8,
    extra_featurizer_seeds=[1],
)
SMOKE_DATA_OVERRIDES = {"data": {"num_validation_walks": 512}}  # so every square occurs in the representation walks


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def build_datasets(config: dict, topology: str, seed: int):
    data = config["data"]
    return build_board_walk_datasets(
        topology=topology, board_size=int(data["board_size"]), num_train_walks=int(data["num_train_walks"]),
        walk_length_in_moves=int(data["walk_length_in_moves"]), num_held_out_edges=int(data["num_held_out_edges"]),
        num_test_walks_per_held_out_directed_edge=int(data["num_test_walks_per_held_out_directed_edge"]),
        num_validation_walks=int(data["num_validation_walks"]), seed=seed, seam_edge_fraction=float(data["seam_edge_fraction"]),
    )


def available_checkpoint_steps(run_directory: Path) -> list[int]:
    return sorted(int(path.stem.split("_")[1]) for path in (run_directory / "checkpoints").glob("step_*.pt"))


class ModelContext:
    """Everything that is fixed for one (topology, seed) model: datasets, featurizer walks."""

    def __init__(self, args, config: dict, topology: str, seed: int):
        self.board_size = int(config["data"]["board_size"])
        self.topology = topology
        self.datasets = build_datasets(config, topology, seed)
        self.featurizer_train_walks, self.featurizer_heldout_walks = build_board_featurizer_walks(
            topology, self.board_size, int(config["data"]["walk_length_in_moves"]), self.datasets.square_labels,
            self.datasets.metadata["held_out_undirected_edges"], args.num_train_walks, args.num_heldout_walks, seed,
        )
        self.first_position = int(config["geometry"].get("first_position_to_include", 1))


def fit_featurizers_at_checkpoint(args, context: ModelContext, model, levels, seed: int, with_manifold_metrics: bool) -> dict:
    site = args.site
    train = cache_board_residual_activations(model, context.featurizer_train_walks, [site])[site]
    heldout = cache_board_residual_activations(model, context.featurizer_heldout_walks, [site])[site]
    occurrences = None
    if with_manifold_metrics:
        occurrences = collect_board_node_occurrence_activations(
            model, context.datasets.validation_sequences, context.datasets.square_labels, context.board_size, site,
            first_position_to_include=context.first_position,
        )
    records = {}
    for level in levels:
        specs = matched_featurizer_pair(model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
        for kind in KINDS:
            started = time.time()
            result = train_featurizer(
                train, kind, specs[kind].num_units, specs[kind].active_units, args.featurizer_steps, args.lr, seed,
                block_size=args.block_size, batch_size=args.batch_size, device=args.device, heldout_activations=heldout,
                log_every=max(1, args.featurizer_steps // 20), eval_every=max(1, args.featurizer_steps // 5),
            )
            record = {"spec": result.spec.to_dict(), "settings": result.settings, "steps_trained": result.steps_trained,
                      "heldout_reconstruction": evaluate_reconstruction(result.featurizer, result.normalizer, heldout),
                      "plateau_check": plateau_check(result.training_curve),
                      "training_curve": result.training_curve, "fit_seconds": time.time() - started}
            if with_manifold_metrics:
                metrics_started = time.time()
                record["manifold_metrics"] = analyze_featurizer_on_board_nodes(
                    result.featurizer, result.normalizer, occurrences[0], occurrences[1], context.board_size, context.topology,
                    max_units=args.max_units, num_permutations=args.num_permutations, num_bootstrap=args.num_bootstrap,
                    num_random_baseline_seeds=args.random_baseline_seeds, seed=seed,
                )
                record["metrics_seconds"] = time.time() - metrics_started
            records[(level, kind)] = (record, result)
    return records


def save_featurizer_state(directory: Path, name: str, result) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(result.state(), directory / f"{name}.pt")


def stage_sweep(args, config, run_directory: Path, model_output: Path) -> None:
    steps = available_checkpoint_steps(run_directory)
    final_step = steps[-1]
    context = ModelContext(args, config, args.topology, args.seed)
    model, _ = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", final_step), device=args.device)
    records = fit_featurizers_at_checkpoint(args, context, model, args.active_blocks, args.featurizer_seed, with_manifold_metrics=False)
    sweep = {"topology": args.topology, "seed": args.seed, "checkpoint_step": final_step, "site": args.site, "by_level": {}}
    for (level, kind), (record, result) in records.items():
        sweep["by_level"].setdefault(str(level), {})[kind] = record["heldout_reconstruction"]
        write_json(model_output / "sweep_fits" / f"step_{final_step:06d}__{kind}__l{level}.json", record)
    write_json(model_output / "sparsity_sweep.json", sweep)
    print(f"[featurizers-board] sweep written -> {model_output / 'sparsity_sweep.json'}", flush=True)


def stage_select(args, output_root: Path) -> None:
    sweeps = []
    for name in args.sweep_models:
        path = output_root / name / "sparsity_sweep.json"
        if not path.exists():
            sys.exit(f"{path} is missing: run --stage sweep for {name} first")
        sweeps.append(json.loads(path.read_text()))
    levels = sorted({int(level) for sweep in sweeps for level in sweep["by_level"]})
    median_by_level = {
        level: {kind: {metric: statistics.median(float(s["by_level"][str(level)][kind][metric]) for s in sweeps)
                       for metric in ("fvu", "dead_fraction")} for kind in KINDS}
        for level in levels
    }
    selection = select_matched_sparsity(median_by_level, args.max_fvu, args.max_dead_fraction)
    selection.update(sweep_models=list(args.sweep_models), median_reconstruction_by_level={str(k): v for k, v in median_by_level.items()})
    write_json(output_root / "sparsity_selection.json", selection)
    print(f"[featurizers-board] sparsity selection written -> {output_root / 'sparsity_selection.json'}", flush=True)


def stage_trajectory(args, config, run_directory: Path, model_output: Path, output_root: Path) -> None:
    selection_path = output_root / "sparsity_selection.json"
    if not selection_path.exists():
        sys.exit(f"{selection_path} is missing: run --stage select first (sparsity is selected before any manifold metric)")
    level = int(json.loads(selection_path.read_text())["selected_active_blocks"])
    steps = available_checkpoint_steps(run_directory) if args.steps is None else sorted(args.steps)
    context = ModelContext(args, config, args.topology, args.seed)
    for step in steps:
        started = time.time()
        model, loaded_step = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", step), device=args.device)
        assert loaded_step == step
        seeds = [args.featurizer_seed] + (list(args.extra_featurizer_seeds) if step == steps[-1] else [])
        for seed in seeds:
            records = fit_featurizers_at_checkpoint(args, context, model, [level], seed, with_manifold_metrics=True)
            for (_, kind), (record, result) in records.items():
                name = f"step_{step:06d}__{kind}__l{level}__fseed{seed}"
                record.update(topology=args.topology, seed=args.seed, checkpoint_step=step, site=args.site, featurizer_seed=seed)
                write_json(model_output / "trajectory" / f"{name}.json", record)
                save_featurizer_state(model_output / "featurizer_states", name, result)
        print(f"[featurizers-board] step {step}: {len(seeds)} featurizer seed(s) x 2 kinds in {time.time() - started:.1f} s", flush=True)


def prepare_smoke_run(config: dict, run_directory: Path, topology: str, seed: int) -> None:
    """Save an UNTRAINED tiny model (smoke architecture, the run's init seed) as checkpoint step 0."""
    datasets = build_datasets(config, topology, seed)
    model_config = config["model"]
    architecture = BoardWalkTransformerArchitecture(
        vocab_size=datasets.vocabulary.vocab_size, n_ctx=datasets.train_sequences.shape[1],
        n_layers=int(model_config["n_layers"]), d_model=int(model_config["d_model"]),
        n_heads=int(model_config["n_heads"]), d_mlp=int(model_config["d_mlp"]),
    )
    model = build_board_walk_transformer_from_architecture(architecture, seed=derive_run_seeds(seed)["model_init"], device="cpu")
    save_board_walk_checkpoint(model, architecture, 0, checkpoint_path_for_step(run_directory / "checkpoints", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml")
    parser.add_argument("--stage", choices=("sweep", "select", "trajectory"), default="sweep")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--topology", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="default: results/<experiment>/<topology>_seed<k>")
    parser.add_argument("--output-root", type=Path, default=None, help="default: results/featurizers_board/<experiment>")
    parser.add_argument("--site", default=None, help="default: the config's geometry.primary_site")
    parser.add_argument("--steps", type=int, nargs="*", default=None, help="checkpoint steps (default: all)")
    parser.add_argument("--active-blocks", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--num-blocks", type=int, default=341)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--num-sae-latents", type=int, default=1024)
    parser.add_argument("--featurizer-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--featurizer-seed", type=int, default=0)
    parser.add_argument("--extra-featurizer-seeds", type=int, nargs="*", default=[1, 2])
    parser.add_argument("--num-train-walks", type=int, default=30_000)
    parser.add_argument("--num-heldout-walks", type=int, default=3_000)
    parser.add_argument("--sweep-models", nargs="*", default=None, help="default: <topology>_seed0 for every topology")
    parser.add_argument("--max-fvu", type=float, default=0.10)
    parser.add_argument("--max-dead-fraction", type=float, default=0.50)
    parser.add_argument("--max-units", type=int, default=64)
    parser.add_argument("--num-permutations", type=int, default=1000)
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--random-baseline-seeds", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    started = time.time()
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    config = yaml.safe_load(args.config.read_text())
    if args.smoke_test:
        config = deep_update(deep_update(config, SMOKE_TEST_OVERRIDES), SMOKE_DATA_OVERRIDES)
        for key, value in SMOKE_FEATURIZER_SETTINGS.items():
            setattr(args, key, value)
    args.device = resolve_device(args.device)
    args.topology = args.topology or config["data"]["topologies"][0]
    args.seed = int(args.seed if args.seed is not None else config["data"]["seeds"][0])
    args.site = args.site or config["geometry"]["primary_site"]
    experiment = config["experiment_name"]
    model_name = f"{args.topology}_seed{args.seed}"
    if args.smoke_test:
        output_root = REPO_ROOT / "results" / "featurizers_board_SMOKE_TEST" / experiment
        run_directory = output_root / model_name / "smoke_untrained_model"
        args.sweep_models = [model_name]
        prepare_smoke_run(config, run_directory, args.topology, args.seed)
    else:
        output_root = args.output_root or REPO_ROOT / "results" / "featurizers_board" / experiment
        run_directory = args.run_dir or REPO_ROOT / "results" / experiment / model_name
        args.sweep_models = args.sweep_models or [f"{topology}_seed0" for topology in config["data"]["topologies"]]
    model_output = output_root / model_name
    write_json(model_output / f"run_provenance__{args.stage}{'__smoke' if args.smoke_test else ''}.json",
               {"provenance": provenance, "arguments": {k: str(v) for k, v in vars(args).items()}})

    timings = {}
    for stage in (("sweep", "select", "trajectory") if args.smoke_test else (args.stage,)):
        stage_started = time.time()
        if stage == "sweep":
            stage_sweep(args, config, run_directory, model_output)
        elif stage == "select":
            stage_select(args, output_root)
        else:
            stage_trajectory(args, config, run_directory, model_output, output_root)
        timings[stage] = time.time() - stage_started
    timings["total"] = time.time() - started
    write_json(model_output / f"timings__{args.stage}{'__smoke' if args.smoke_test else ''}.json",
               {"timings_seconds": timings, "device": args.device})
    print(f"[featurizers-board] done in {timings['total']:.1f} s ({args.device}); timings: "
          + ", ".join(f"{k}={v:.1f}s" for k, v in timings.items()), flush=True)


if __name__ == "__main__":
    main()
