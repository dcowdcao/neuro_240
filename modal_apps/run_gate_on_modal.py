"""Run the GPT-2 LoRA-gate fine-tuning grid (pre-registration 01, Part B; v2 data = Amendment 4) on Modal A100s.

Every launch needs an explicit "go" from David (COMPUTE_LEDGER.md). This entrypoint enforces that mechanically:
it prints each run's GPU, expected minutes and cost, the total, and the remaining budget, and then REFUSES to
launch unless `--confirm-estimate-usd` equals the printed total (rounded to cents). Other refusals: any run whose
learning rate is still SELECTED_FROM_SWEEP (tracked per concept: months, days_of_week); a non-smoke launch from a dirty tracked tree; a launch the budget
guard (src/utils/modal_budget_guard.py) says would exceed the item's hard cap or the non-reserve total.

  .venv/bin/modal run modal_apps/run_gate_on_modal.py --smoke-test                       # print estimate only
  .venv/bin/modal run modal_apps/run_gate_on_modal.py --smoke-test --confirm-estimate-usd 0.14
  .venv/bin/modal run modal_apps/run_gate_on_modal.py --only 'lr_sweep__*'               # print estimate only
  .venv/bin/modal run modal_apps/run_gate_on_modal.py --only 'lr_sweep__*' --confirm-estimate-usd <total>

Results go to the Modal Volume `neuro240-results` at gate_runs/<run_name>/ (smoke runs: <run_name>_SMOKE_TEST).
After each pre-registered (non-smoke) run, the container also writes geometry_metrics_by_checkpoint.jsonl via
src.analysis.gate_geometry_metrics.compute_geometry_metrics_for_run_directory, when that function exists.
Fetch with `modal volume get neuro240-results gate_runs/<run_name> results/gate_runs/`.
At launch a pending row is appended to COMPUTE_LEDGER.md and a launch record is written to
results/gate_runs_launch_records/<timestamp>.json. No metric values are printed or recorded here (only timing
and paths), so a pipeline check cannot bias anything.

Only `modal` and the standard library are imported at module level: this file is also imported inside the
image-build container (for the pre-download step) before `src` is added to the image.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import fnmatch
import json
import re
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # so `src` resolves locally for add_local_python_source and the entrypoint

APP_NAME = "neuro240-gate"
GATE_GPU = "A100"  # Modal's "A100" = A100 40 GB
MAX_CONCURRENT_CONTAINERS = 8
SMOKE_TEST_TIMEOUT_SECONDS = 5 * 60
FULL_RUN_TIMEOUT_SECONDS = 15 * 60
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
HF_CACHE_DIR = "/hf_cache"
SELECTED_FROM_SWEEP = "SELECTED_FROM_SWEEP"
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
GEOMETRY_METRICS_FUNCTION_NAME = "compute_geometry_metrics_for_run_directory"
GEOMETRY_METRICS_FILENAME = "geometry_metrics_by_checkpoint.jsonl"
# GateRunConfig.data_condition values (pre-registration Amendment 4).
DATA_CONDITIONS = ("counterfactual", "true_order", "unrelated_capitals")
DEFAULT_GRID_PATH = "configs/gate_run_grid.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "gate_runs_launch_records"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
# Pinned in requirements.txt but not needed to run the gate in the container (and ripser may need a compiler).
EXCLUDED_FROM_GATE_CONTAINER = {"modal", "pytest", "ripser", "matplotlib", "seaborn", "sae-lens"}


# ----------------------------------------------------------------------------------------- image + volume

def pinned_requirements_for_gate_container(requirements_path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Exact pins from requirements.txt minus EXCLUDED_FROM_GATE_CONTAINER. Empty inside a Modal container,
    where requirements.txt is absent and the image is already built (it is never rebuilt there)."""
    if not requirements_path.exists():
        return []
    pins = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name = re.split(r"[=<>!~\[ ]", requirement, maxsplit=1)[0].lower()
        if name not in EXCLUDED_FROM_GATE_CONTAINER:
            pins.append(requirement)
    return pins


def _predownload_gpt2_and_wikitext2() -> None:
    """Image build step: cache everything a gate run loads from the HF Hub, so runs need no network."""
    from datasets import load_dataset
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    GPT2TokenizerFast.from_pretrained("gpt2")
    GPT2LMHeadModel.from_pretrained("gpt2")
    HookedTransformer.from_pretrained("gpt2", device="cpu")  # also caches the config/tokenizer files TL requests
    for split in ("train", "validation"):
        load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)


gate_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*pinned_requirements_for_gate_container())  # torch from PyPI on Linux = CUDA build
    .env({"HF_HOME": HF_CACHE_DIR})
    .run_function(_predownload_gpt2_and_wikitext2)
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("src")  # mounted at container start (must stay the last image step)
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=gate_image)


# ----------------------------------------------------------------------------------------- remote functions

def _geometry_metrics_function():
    """compute_geometry_metrics_for_run_directory if src.analysis.gate_geometry_metrics defines it, else None."""
    import src.analysis.gate_geometry_metrics as gate_geometry_metrics

    return getattr(gate_geometry_metrics, GEOMETRY_METRICS_FUNCTION_NAME, None)


def _compute_geometry_metrics_and_commit(output_dir: Path) -> dict:
    """Post-run geometry metrics (non-smoke runs). A failure here is reported, not raised: the training outputs are
    already committed, and a later relaunch of the same run recomputes the missing metrics (see the skip path)."""
    function = _geometry_metrics_function()
    if function is None:
        return {"geometry_metrics_status": f"skipped: {GEOMETRY_METRICS_FUNCTION_NAME} not defined"}
    started = time.time()
    try:
        records = function(output_dir)
        status = {"geometry_metrics_status": "completed", "geometry_metrics_checkpoints": len(records)}
    except Exception as error:  # noqa: BLE001 -- surfaced in the launch record
        (output_dir / GEOMETRY_METRICS_FILENAME).unlink(missing_ok=True)  # partial file would block the recompute
        status = {"geometry_metrics_status": "failed", "geometry_metrics_error": f"{type(error).__name__}: {error}"}
    finally:
        results_volume.commit()
    return {**status, "geometry_metrics_seconds": round(time.time() - started, 2)}


def _run_gate_condition_in_container(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    import os

    import torch

    from src.training.finetune_gpt2_calendar_gate import GateRunConfig, run_gate_finetuning

    started = time.time()
    config = GateRunConfig(**{**config_dict, "device": "cuda"})
    if smoke_test != config.run_name.endswith(SMOKE_TEST_SUFFIX):
        raise ValueError(f"smoke_test={smoke_test} but run_name={config.run_name!r} (smoke runs end in {SMOKE_TEST_SUFFIX})")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the container")
    output_dir = Path(RESULTS_MOUNT) / "gate_runs" / config.run_name
    result = {"run_name": config.run_name, "output_dir_on_volume": str(output_dir.relative_to(RESULTS_MOUNT)),
              "gpu_name": torch.cuda.get_device_name(0)}
    if not smoke_test and (output_dir / "run_complete.json").exists():
        geometry = {}
        if not (output_dir / GEOMETRY_METRICS_FILENAME).exists():  # e.g. metrics failed or were added later
            geometry = _compute_geometry_metrics_and_commit(output_dir)
        return {**result, **geometry, "status": "skipped_already_complete", "wall_clock_seconds": time.time() - started}

    container_provenance = {
        **provenance,
        "modal": {"app": APP_NAME, "gpu_name": result["gpu_name"], "torch_version": torch.__version__,
                  "torch_cuda_version": torch.version.cuda, "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                  "smoke_test": smoke_test},
    }
    try:
        summary = run_gate_finetuning(config, output_dir, container_provenance)
    finally:
        results_volume.commit()  # persist partial outputs too, for debugging a failed run
    geometry = {} if smoke_test else _compute_geometry_metrics_and_commit(output_dir)
    checkpoint_timing = []
    behaviour_log = output_dir / "behaviour_by_checkpoint.jsonl"
    if behaviour_log.exists():  # timing only; metric values are deliberately not returned
        for line in behaviour_log.read_text().splitlines():
            record = json.loads(line)
            checkpoint_timing.append([record["step"], round(record["seconds_elapsed"], 2)])
    return {**result, **summary, **geometry, "status": "completed",
            "checkpoint_step_and_seconds_elapsed": checkpoint_timing,
            "wall_clock_seconds": time.time() - started}


_REMOTE_FUNCTION_OPTIONS = dict(
    gpu=GATE_GPU, volumes={RESULTS_MOUNT: results_volume}, retries=0, max_containers=MAX_CONCURRENT_CONTAINERS
)


@app.function(timeout=SMOKE_TEST_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_gate_condition_smoke(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Smoke-test runs: capped at 5 minutes (timeout covers container startup + execution)."""
    return _run_gate_condition_in_container(config_dict, smoke_test, provenance)


@app.function(timeout=FULL_RUN_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_gate_condition(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Pre-registered runs (training + geometry metrics): capped at 15 minutes."""
    return _run_gate_condition_in_container(config_dict, smoke_test, provenance)


# ----------------------------------------------------------------------------------------- run grid (pure)

def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_gate_run_grid(path: str | Path = DEFAULT_GRID_PATH) -> dict:
    import yaml

    return yaml.safe_load(resolve_repo_path(path).read_text())


def _format_learning_rate(learning_rate: float) -> str:
    return f"{learning_rate:.0e}"  # 3e-04


def _as_learning_rate(value) -> float | str:
    if value == SELECTED_FROM_SWEEP:
        return SELECTED_FROM_SWEEP
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"learning rate must be a number or {SELECTED_FROM_SWEEP}, got {value!r}")
    return float(value)


def _swap_arm_concepts() -> dict[str, str]:
    from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

    return {arm: concept for arm, (concept, _pair, _order) in SWAP_ARMS.items()}


def _sweep_learning_rates(grid: dict) -> dict[tuple[str, str], set[float]]:
    """(concept, condition) -> the LRs swept for it; a selected LR must be one of these."""
    swept: dict[tuple[str, str], set[float]] = {}
    for block in grid["phases"].values():
        for b in block:
            if "learning_rates" in b:
                for condition in b["conditions"]:
                    swept.setdefault((b["concept"], condition), set()).update(float(lr) for lr in b["learning_rates"])
    return swept


def expand_gate_run_grid(grid: dict) -> list[dict]:
    """One dict per run: run_name, phase, condition, concept, gpu, expected_minutes, budget_item, config
    (GateRunConfig kwargs). Learning rates of `learning_rate: SELECTED_FROM_SWEEP` blocks resolve from
    selected_learning_rates[<learning_rate_concept>][<condition's learning_rate_from>] and stay
    SELECTED_FROM_SWEEP until filled in (the launcher refuses such runs)."""
    conditions, selected = grid["conditions"], grid["selected_learning_rates"]
    arm_concepts, swept = _swap_arm_concepts(), _sweep_learning_rates(grid)
    runs = []
    for phase, blocks in grid["phases"].items():
        for block in blocks:
            if ("learning_rates" in block) == ("learning_rate" in block):
                raise ValueError(f"{phase} block needs exactly one of learning_rates / learning_rate: {block}")
            concept, swap_arm = block["concept"], block["swap_arm"]
            if arm_concepts.get(swap_arm) != concept:
                raise ValueError(f"swap_arm {swap_arm!r} is not an arm of concept {concept!r}: {block}")
            learning_rate_concept = block.get("learning_rate_concept", concept)
            if learning_rate_concept not in selected:
                raise ValueError(f"no selected_learning_rates for concept {learning_rate_concept!r}: {block}")
            arm_label = block.get("arm_label", swap_arm)
            for condition in block["conditions"]:
                spec = conditions[condition]
                if spec["data_condition"] not in DATA_CONDITIONS:
                    raise ValueError(f"{condition}: data_condition must be one of {DATA_CONDITIONS}, got {spec}")
                if "learning_rates" in block:
                    learning_rates = [(_as_learning_rate(lr), True) for lr in block["learning_rates"]]
                else:
                    if block["learning_rate"] != SELECTED_FROM_SWEEP:
                        raise ValueError(f"seeds blocks take learning_rate: {SELECTED_FROM_SWEEP}, got {block}")
                    source = spec["learning_rate_from"]
                    learning_rate = _as_learning_rate(selected[learning_rate_concept][source])
                    if learning_rate != SELECTED_FROM_SWEEP and learning_rate not in swept.get(
                            (learning_rate_concept, source), set()):
                        raise ValueError(f"selected_learning_rates.{learning_rate_concept}.{source} = {learning_rate} "
                                         f"is not one of its sweep LRs {sorted(swept.get((learning_rate_concept, source), []))}")
                    learning_rates = [(learning_rate, False)]
                for learning_rate, lr_in_name in learning_rates:
                    for seed in block["seeds"]:
                        lr_part = f"__lr{_format_learning_rate(learning_rate)}" if lr_in_name else ""
                        run_name = f"{phase}__{condition}__{arm_label}{lr_part}__seed{seed}"
                        config = {
                            **grid["shared_run_config"],
                            "run_name": run_name,
                            "method": spec["method"],
                            "data_condition": spec["data_condition"],
                            "swap_arm": swap_arm,
                            "lora_rank": spec["lora_rank"],
                            "learning_rate": learning_rate,
                            "seed": int(seed),
                            "extra": {"phase": phase, "condition": condition, "concept": concept,
                                      "arm_label": arm_label, "learning_rate_from": spec["learning_rate_from"],
                                      "learning_rate_concept": learning_rate_concept},
                        }
                        runs.append({
                            "run_name": run_name, "phase": phase, "condition": condition, "concept": concept,
                            "gpu": grid["gpu"], "expected_minutes": float(grid["expected_minutes_per_run"]),
                            "budget_item": grid["budget_item"], "config": config,
                        })
    names = [r["run_name"] for r in runs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate run names in the grid: {duplicates}")
    return runs


def select_runs(runs: list[dict], only: str) -> list[dict]:
    """`only` = comma-separated fnmatch patterns on run_name ('' = all). A pattern matching nothing is an error."""
    patterns = [p.strip() for p in only.split(",") if p.strip()]
    if not patterns:
        return list(runs)
    unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(r["run_name"], p) for r in runs)]
    if unmatched:
        raise SystemExit(f"--only pattern(s) matched no run: {unmatched}")
    return [r for r in runs if any(fnmatch.fnmatchcase(r["run_name"], p) for p in patterns)]


def make_smoke_test_runs(grid: dict, base_runs: list[dict], learning_rate_overrides: dict | None = None) -> list[dict]:
    """Smoke copies of base_runs: _SMOKE_TEST names, tiny config, smoke budget item. learning_rate_overrides
    (run_name -> LR) lets a smoke run of a seeds-phase control use a fixed LR; smoke results are not data."""
    smoke = grid["smoke_test"]
    learning_rate_overrides = learning_rate_overrides or {}
    smoke_runs = []
    for run in base_runs:
        learning_rate = learning_rate_overrides.get(run["run_name"])
        run = copy.deepcopy(run)
        run["run_name"] += SMOKE_TEST_SUFFIX
        run["config"]["run_name"] = run["run_name"]
        run["config"].update(smoke["config_overrides"])
        if learning_rate is not None:
            run["config"]["learning_rate"] = _as_learning_rate(learning_rate)
        run["expected_minutes"] = float(smoke["expected_minutes_per_run"])
        run["budget_item"] = smoke["budget_item"]
        smoke_runs.append(run)
    return smoke_runs


def plan_gate_launch(grid: dict, smoke_test: bool, only: str) -> list[dict]:
    runs = expand_gate_run_grid(grid)
    if smoke_test and not only.strip():
        by_name = {r["run_name"]: r for r in runs}
        entries = grid["smoke_test"]["runs"]
        missing = [e["run_name"] for e in entries if e["run_name"] not in by_name]
        if missing:
            raise ValueError(f"smoke_test.runs not in the grid: {missing}")
        overrides = {e["run_name"]: e["learning_rate"] for e in entries if "learning_rate" in e}
        return make_smoke_test_runs(grid, [by_name[e["run_name"]] for e in entries], overrides)
    selected = select_runs(runs, only)
    return make_smoke_test_runs(grid, selected) if smoke_test else selected


def runs_with_unselected_learning_rate(runs: list[dict]) -> list[str]:
    return [r["run_name"] for r in runs if r["config"]["learning_rate"] == SELECTED_FROM_SWEEP]


def refuse_unselected_learning_rates(runs: list[dict]) -> None:
    unselected = runs_with_unselected_learning_rate(runs)
    if unselected:
        by_name = {r["run_name"]: r for r in runs}
        missing = sorted({f"selected_learning_rates.{by_name[n]['config']['extra'].get('learning_rate_concept', '?')}."
                          f"{by_name[n]['config']['extra'].get('learning_rate_from', '?')}" for n in unselected})
        raise SystemExit(
            f"Refusing to launch: {len(unselected)} run(s) still have learning_rate {SELECTED_FROM_SWEEP} "
            f"(fill in {missing} in the grid after that concept's LR sweep, and commit): {unselected}"
        )


def estimate_summary(runs: list[dict]) -> dict:
    """The launcher's printed totals, without touching Modal: run count, GPU-minutes, USD (overall and by phase)."""
    by_phase: dict[str, dict] = {}
    for run in runs:
        entry = by_phase.setdefault(run["phase"], {"runs": 0, "gpu_minutes": 0.0, "usd": 0.0})
        entry["runs"] += 1
        entry["gpu_minutes"] += run["expected_minutes"]
        entry["usd"] += estimated_run_cost_usd(run)
    for entry in by_phase.values():
        entry["usd"] = round(entry["usd"], 2)
    return {"runs": len(runs), "gpu_minutes": sum(r["expected_minutes"] for r in runs),
            "total_usd": total_estimate_usd(runs), "by_phase": by_phase}


def estimated_run_cost_usd(run: dict) -> float:
    from src.utils.modal_budget_guard import A100_40GB_USD_PER_SECOND, gpu_minutes_to_usd

    if run["gpu"] != GATE_GPU:
        raise ValueError(f"grid gpu {run['gpu']!r} differs from the Modal function's gpu {GATE_GPU!r}")
    return gpu_minutes_to_usd(run["expected_minutes"], A100_40GB_USD_PER_SECOND)


def total_estimate_usd(runs: list[dict]) -> float:
    return round(sum(estimated_run_cost_usd(r) for r in runs), 2)


def confirmation_matches_estimate(confirm_estimate_usd: float, total_usd: float) -> bool:
    return total_usd > 0 and round(confirm_estimate_usd * 100) == round(total_usd * 100)


# ----------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(
    grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False, only: str = "", confirm_estimate_usd: float = 0.0
) -> None:
    from src.utils.modal_budget_guard import (
        A100_40GB_USD_PER_SECOND,
        append_pending_launch_row,
        compute_budget_check,
    )
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    grid_config = load_gate_run_grid(grid)
    runs = plan_gate_launch(grid_config, smoke_test, only)
    if not runs:
        raise SystemExit("No runs selected.")
    budget_items = sorted({r["budget_item"] for r in runs})
    if len(budget_items) != 1:
        raise SystemExit(f"one launch must use one budget item, got {budget_items}")
    budget_item, total_usd = budget_items[0], total_estimate_usd(runs)

    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED RUNS'}: {len(runs)} run(s) from {grid}")
    print(f"price: ${A100_40GB_USD_PER_SECOND}/s for {GATE_GPU} (GPU only; container CPU/RAM billed on top)")
    for run in runs:
        lr = run["config"]["learning_rate"]
        print(f"  {run['run_name']:<62} gpu={run['gpu']:<5} lr={lr!s:<20} "
              f"expected {run['expected_minutes']:.1f} min  ${estimated_run_cost_usd(run):.2f}")
    print(f"TOTAL ESTIMATE: ${total_usd:.2f}  ({sum(r['expected_minutes'] for r in runs):.1f} GPU-minutes)")

    budget = compute_budget_check(budget_item, total_usd)
    for line in budget.summary_lines():
        print("  " + line)

    refuse_unselected_learning_rates(runs)
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, total_usd):
        raise SystemExit(
            f"Not launching: pass --confirm-estimate-usd {total_usd:.2f} to confirm this estimate "
            f"(got {confirm_estimate_usd:.2f}). Only do this after David has said 'go' for it."
        )

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{SMOKE_TEST_SUFFIX if smoke_test else ''}.json"
    record = {
        "app": APP_NAME, "smoke_test": smoke_test, "grid": str(grid), "only": only, "gpu": GATE_GPU,
        "usd_per_gpu_second": A100_40GB_USD_PER_SECOND, "budget_item": budget_item,
        "estimated_total_usd": total_usd, "confirm_estimate_usd": confirm_estimate_usd,
        "budget_before_launch": {**dataclasses.asdict(budget), "violations": budget.violations},
        "git_commit": provenance["git_commit"], "provenance": provenance,
        "results_volume": RESULTS_VOLUME_NAME,
        "runs": [{"run_name": r["run_name"], "expected_minutes": r["expected_minutes"],
                  "estimated_usd": round(estimated_run_cost_usd(r), 4), "config": r["config"]} for r in runs],
        "status": "launching",
    }
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        budget_item,
        what_ran=f"gate {'SMOKE TEST' if smoke_test else 'runs'}: {len(runs)} run(s), only={only or '(default)'}",
        where_gpu=f"Modal / {GATE_GPU}",
        estimated_cost_usd=total_usd,
        notes=f"launch record {record_path.relative_to(REPO_ROOT)}; commit {provenance['git_commit'][:7]}",
    )
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")

    remote_function = run_one_gate_condition_smoke if smoke_test else run_one_gate_condition
    launch_started = time.time()
    results = []
    for run, result in zip(runs, remote_function.starmap(
        [(r["config"], smoke_test, provenance) for r in runs], return_exceptions=True
    )):
        if isinstance(result, BaseException):
            result = {"run_name": run["run_name"], "status": "failed", "error": f"{type(result).__name__}: {result}"}
        results.append(result)
        wall = result.get("wall_clock_seconds")
        print(f"  {result['run_name']}: {result['status']}"
              + (f", {wall / 60:.2f} min wall clock" if wall is not None else f" ({result.get('error')})"))
        if wall is not None and wall > 2 * 60 * run["expected_minutes"]:
            print(f"  WARNING: {run['run_name']} took more than 2x its expected minutes: stop and tell David.")

    record.update(status="finished", results=results, launch_wall_clock_seconds=time.time() - launch_started,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(record, indent=2))
    print(f"done; launch record updated: {record_path}")
    if smoke_test:
        num_full_checkpoints = grid_config["shared_run_config"]["num_steps"] // grid_config["shared_run_config"][
            "eval_every_steps"] + 1
        for result in results:
            timing = result.get("checkpoint_step_and_seconds_elapsed") or []
            if result.get("status") == "completed" and len(timing) > 1:
                per_checkpoint = result["total_seconds"] / len(timing)
                print(f"  {result['run_name']}: {per_checkpoint:.1f} s per checkpoint (upper bound) -> a full run "
                      f"needs roughly {num_full_checkpoints * per_checkpoint / 60:.1f} min for its "
                      f"{num_full_checkpoints} checkpoints, plus 1000 full-batch training steps (not measured here)")
