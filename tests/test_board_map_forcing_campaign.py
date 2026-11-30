"""Pre-registration 07 campaign infrastructure: run-script hooks used by the Modal launcher, the CPU-vs-device
equivalence check, the Modal launcher's plan and refusals, the volume download helper, and the map-forcing summary.
Nothing here contacts Modal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.training.board_walk_device_equivalence import compare_board_walk_model_across_devices
from src.training.train_board_walk_transformer import (
    build_board_walk_datasets,
    evaluate_sparse_observation_board_walk_model,
)
from src.models.build_board_walk_transformer import build_board_walk_transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"


def load_run_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- run-script hooks

def test_run_script_main_calls_on_checkpoint_and_records_the_launcher_git_state(tmp_path):
    run_script = load_run_script()
    steps_seen = []
    git_state = {"git_commit": "a" * 40, "git_dirty": False, "git_status_porcelain": []}
    summary = run_script.main(
        ["--config", str(CAMPAIGN_CONFIG_PATH), "--smoke-test", "--topology", "mobius", "--results-root", str(tmp_path),
         "--recorded-git-state", json.dumps(git_state)],
        on_checkpoint=steps_seen.append,
    )
    checkpoints = summary["checkpoint_steps"]
    assert steps_seen == checkpoints + checkpoints  # after each training checkpoint, then after each geometry record
    assert summary["git_commit"] == "a" * 40 and summary["git_dirty"] is False
    assert summary["git_state_source"].startswith("recorded by the launcher")
    assert summary["device"] == "cpu"  # smoke overrides
    run_directory = next(tmp_path.glob("*_SMOKE_TEST/mobius_seed0"))
    assert json.loads((run_directory / "run_summary.json").read_text()) == json.loads(json.dumps(summary))


def test_skip_geometry_writes_behaviour_only(tmp_path):
    run_script = load_run_script()
    summary = run_script.main(["--config", str(CAMPAIGN_CONFIG_PATH), "--smoke-test", "--topology", "klein_bottle",
                               "--seed", "100", "--results-root", str(tmp_path), "--skip-geometry"])
    run_directory = next(tmp_path.glob("*_SMOKE_TEST/klein_bottle_seed100"))
    assert summary["geometry_skipped"] is True and summary["geometry_runtime_seconds"] is None
    assert not (run_directory / "geometry_metrics.jsonl").exists()
    assert not (run_directory / "node_representations").exists()
    assert (run_directory / "evaluation_records.jsonl").exists() and (run_directory / "checkpoints").is_dir()
    assert "geometry_skipped" not in run_script.main(  # the default run has no such key (pre-registration 02 unchanged)
        ["--config", str(REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml"), "--smoke-test",
         "--results-root", str(tmp_path / "dense")])


def test_sparse_evaluation_reports_per_edge_single_move_counts():
    datasets = build_board_walk_datasets("torus", 8, 200, 12, 8, 6, 40, seed=0, sequence_format="sparse_observation",
                                         observation_probability=0.5)
    model = build_board_walk_transformer(datasets.vocabulary.vocab_size, datasets.train_sequences.shape[1], n_layers=1,
                                         d_model=16, n_heads=2, d_mlp=32, seed=0)
    record = evaluate_sparse_observation_board_walk_model(model, datasets, batch_size=64)
    for infix, bins_key in (("", "held_out_edge_accuracy_by_moves_since_last_shown_square"),
                            ("mid_path_", "held_out_mid_path_edge_accuracy_by_moves_since_last_shown_square")):
        counts = record[f"held_out_{infix}edge_run_length_1_correct_and_total_by_directed_edge"]
        assert set(counts) == set(record[f"held_out_{infix}edge_accuracy_by_directed_edge"])
        total_single = sum(total for _correct, total in counts.values())
        assert total_single == record[bins_key].get("1", {"num_predictions": 0})["num_predictions"]
        assert all(0 <= correct <= total <= 6 for correct, total in counts.values())
    assert sum(total for _c, total in record["held_out_mid_path_edge_run_length_1_correct_and_total_by_directed_edge"].values()) == 0


# --------------------------------------------------------------------------- device equivalence

def test_device_equivalence_check_is_exact_cpu_against_cpu():
    config = yaml.safe_load(CAMPAIGN_CONFIG_PATH.read_text())
    result = compare_board_walk_model_across_devices("cpu", config["model"], num_steps=3)
    assert result["matches"] and result["max_abs_logit_difference"] == 0.0
    assert result["max_abs_loss_trajectory_difference"] == 0.0 and result["sequence_format"] == "sparse_observation"


# --------------------------------------------------------------------------- Modal launcher (no Modal contact)

from modal_apps import run_board_campaign_on_modal as launcher  # noqa: E402
from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, append_pending_launch_row, parse_budget_caps  # noqa: E402

CONTAINER_USD_PER_SECOND = 0.000583 + 2 * 0.0000131 + 8 * 0.00000222
CLEAN = {"git_commit": "0" * 40, "git_tree_dirty": False, "git_dirty_paths": [], "git_untracked_paths": []}
DIRTY = {"git_commit": "0" * 40, "git_tree_dirty": True, "git_dirty_paths": ["x.py"], "git_untracked_paths": []}


def campaign_config(preregistered: bool = True) -> dict:
    config = yaml.safe_load(CAMPAIGN_CONFIG_PATH.read_text())
    config["preregistered"] = preregistered
    return config


def ledger_copy(tmp_path, board_spent_usd: float = 0.0) -> Path:
    path = tmp_path / f"COMPUTE_LEDGER_{board_spent_usd}.md"
    path.write_text(COMPUTE_LEDGER_PATH.read_text())
    if board_spent_usd:
        append_pending_launch_row("board", "earlier board launch", "Modal / A100", board_spent_usd, ledger_path=path)
    return path


def write_validity_record(directory: Path, valid=(True, True), matches=True, status="finished", name="20261129T200000Z") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    results = [{"run_name": f"{topology}_seed100", "status": "completed", "behaviour": {"valid": ok},
                "cuda_cpu_equivalence": {"matches": matches}} for topology, ok in zip(("mobius", "klein_bottle"), valid)]
    path = directory / f"{name}_VALIDITY_CHECK.json"
    path.write_text(json.dumps({"status": status, "results": results}))
    return path


def prepare(tmp_path, mode="campaign", config=None, provenance=CLEAN, confirm=None, records=None, only="",
            max_containers=8, ledger_path=None, **kwargs):
    config = config or campaign_config()
    worst = launcher.estimate_summary(launcher.plan_board_jobs(mode, config, only))["worst_case_total_usd"]
    return launcher.prepare_launch(
        mode=mode, config=config, only=only, max_containers=max_containers, provenance=provenance,
        confirm_estimate_usd=worst if confirm is None else confirm, ledger_path=ledger_path or ledger_copy(tmp_path),
        launch_records_dir=records or tmp_path / "records", out=lambda _line: None, **kwargs)


def test_launcher_imports_only_modal_and_the_standard_library_at_module_level():
    import ast

    tree = ast.parse((REPO_ROOT / "modal_apps" / "run_board_campaign_on_modal.py").read_text())
    top_level = {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    top_level |= {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert top_level <= {"__future__", "dataclasses", "datetime", "fnmatch", "json", "math", "re", "sys", "time", "pathlib", "modal"}


def test_campaign_plan_is_15_cuda_runs_written_under_board_runs():
    jobs = launcher.plan_board_jobs("campaign", campaign_config())
    assert [job["run_name"] for job in jobs[:5]] == [f"{t}_seed0" for t in ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")]
    assert len(jobs) == 15 and {job["seed"] for job in jobs} == {0, 1, 2}
    for job in jobs:
        assert job["run_directory_on_volume"] == f"board_runs/board_map_forcing_8x8/{job['topology']}_seed{job['seed']}"
        argv = job["argv"]
        assert argv[argv.index("--device") + 1] == "cuda"
        assert argv[argv.index("--config") + 1] == "/root/configs/board_map_forcing_8x8.yaml"
        assert argv[argv.index("--results-root") + 1] == "/results/board_runs"
        assert "--skip-geometry" not in argv and "--smoke-test" not in argv and job["budget_item"] == "board"
    assert [job["run_name"] for job in launcher.plan_board_jobs("campaign", campaign_config(), "torus_*")] == \
        ["torus_seed0", "torus_seed1", "torus_seed2"]
    with pytest.raises(SystemExit):
        launcher.plan_board_jobs("campaign", campaign_config(), "sphere_*")


def test_validity_check_plan_is_mobius_and_klein_bottle_at_seed_100_behaviour_only():
    jobs = launcher.plan_board_jobs("validity_check", campaign_config())
    assert [(job["topology"], job["seed"]) for job in jobs] == [("mobius", 100), ("klein_bottle", 100)]
    for job in jobs:
        assert "--skip-geometry" in job["argv"] and "--smoke-test" not in job["argv"] and job["budget_item"] == "board"
        assert job["run_directory_on_volume"] == f"board_runs/validity_check/board_map_forcing_8x8/{job['topology']}_seed100"
    smoke = launcher.plan_board_jobs("smoke", campaign_config())
    assert len(smoke) == 1 and "--smoke-test" in smoke[0]["argv"] and smoke[0]["budget_item"] == "smoke"
    assert smoke[0]["run_directory_on_volume"] == "board_runs/smoke_tests/board_map_forcing_8x8_SMOKE_TEST/torus_seed0"


def test_prices_worst_cases_and_the_board_cap():
    assert launcher.container_usd_per_second() == pytest.approx(CONTAINER_USD_PER_SECOND)
    config = campaign_config()
    campaign = launcher.estimate_summary(launcher.plan_board_jobs("campaign", config))
    validity = launcher.estimate_summary(launcher.plan_board_jobs("validity_check", config))
    assert campaign["worst_case_total_usd"] == round(15 * 22 * 60 * CONTAINER_USD_PER_SECOND, 2) == 12.41
    assert validity["worst_case_total_usd"] == round(2 * 25 * 60 * CONTAINER_USD_PER_SECOND, 2) == 1.88
    assert campaign["typical_total_usd"] <= campaign["worst_case_total_usd"]
    board_cap = parse_budget_caps(COMPUTE_LEDGER_PATH.read_text())["board"]
    assert campaign["worst_case_total_usd"] + validity["worst_case_total_usd"] <= board_cap


def test_wall_clock_counts_waves_and_cost_does_not_depend_on_the_cap():
    jobs = launcher.plan_board_jobs("campaign", campaign_config())
    default = launcher.estimate_summary(jobs)
    assert default["max_containers"] == 8 and default["waves"] == 2
    assert default["typical_wall_clock_minutes"] == 2 * 12.0 and default["worst_case_wall_clock_minutes"] == 2 * 22.0
    three_waves = launcher.estimate_summary(jobs, max_containers=5)
    assert three_waves["waves"] == 3 and three_waves["worst_case_total_usd"] == default["worst_case_total_usd"]
    assert launcher.estimate_summary(launcher.plan_board_jobs("validity_check", campaign_config()))["waves"] == 1
    assert any("2 wave(s) of <= 8 containers" in line for line in launcher.estimate_lines(jobs))


def test_validity_check_launch_is_ready_with_the_exact_worst_case(tmp_path):
    prepared = prepare(tmp_path, mode="validity_check")
    assert prepared.estimate["worst_case_total_usd"] == 1.88 and len(prepared.jobs) == 2
    with pytest.raises(SystemExit, match="--confirm-estimate-usd 1.88"):
        prepare(tmp_path, mode="validity_check", confirm=1.87)


def test_refusals_preregistration_dirty_tree_container_cap_and_budget(tmp_path):
    with pytest.raises(SystemExit, match="preregistered: false"):
        prepare(tmp_path, mode="validity_check", config=campaign_config(preregistered=False))
    assert prepare(tmp_path, mode="smoke", config=campaign_config(preregistered=False), provenance=DIRTY).mode == "smoke"
    with pytest.raises(SystemExit, match="dirty"):
        prepare(tmp_path, mode="validity_check", provenance=DIRTY)
    for cap in (0, 11):
        with pytest.raises(SystemExit, match="max-containers"):
            prepare(tmp_path, mode="validity_check", max_containers=cap)
    with pytest.raises(SystemExit, match="budget guard"):
        prepare(tmp_path, mode="validity_check", ledger_path=ledger_copy(tmp_path, board_spent_usd=14.0))


def test_campaign_needs_a_passed_validity_check(tmp_path):
    records = tmp_path / "records"
    with pytest.raises(SystemExit, match="no finished validity check"):
        prepare(tmp_path, records=records)
    write_validity_record(records, valid=(True, False), name="20261129T200000Z")
    with pytest.raises(SystemExit, match="klein_bottle: seen-move accuracy below 0.9"):
        prepare(tmp_path, records=records)
    overridden = prepare(tmp_path, records=records, override_validity_gate=True)
    assert overridden.validity_gate["passed"] is False and len(overridden.jobs) == 15
    write_validity_record(records, valid=(True, True), matches=False, name="20261129T210000Z")
    with pytest.raises(SystemExit, match="CUDA differs from CPU"):
        prepare(tmp_path, records=records)
    write_validity_record(records, name="20261129T220000Z")
    write_validity_record(records, valid=(False, False), status="launching", name="20261129T230000Z")  # unfinished: ignored
    ready = prepare(tmp_path, records=records)
    assert ready.validity_gate["passed"] and ready.estimate["worst_case_total_usd"] == 12.41
    # the campaign's worst case still fits the board cap with the validity check's pending row counted
    assert prepare(tmp_path, records=records, ledger_path=ledger_copy(tmp_path, board_spent_usd=1.88)).budget.violations == []


def test_validity_behaviour_and_printing_reveal_metrics_only_for_the_validity_check():
    final = {"step": 20000, "validation_destination_accuracy": 0.95, "held_out_edge_accuracy": 0.5,
             "held_out_seam_edge_accuracy": 0.4, "held_out_non_seam_edge_accuracy": 0.6, "held_out_mid_path_edge_accuracy": 0.7,
             "held_out_mid_path_seam_edge_accuracy": 0.65, "held_out_mid_path_non_seam_edge_accuracy": 0.75}
    behaviour = launcher.validity_check_behaviour(final)
    assert behaviour["valid"] and not launcher.validity_check_behaviour({**final, "validation_destination_accuracy": 0.89})["valid"]
    lines = []
    result = {"run_name": "mobius_seed100", "status": "completed", "wall_clock_seconds": 600.0, "behaviour": behaviour,
              "cuda_cpu_equivalence": {"matches": True}}
    launcher.print_result_line(result, launcher.plan_board_jobs("validity_check", campaign_config())[0], out=lines.append)
    assert any("seen-move accuracy 0.9500 -> VALID" in line for line in lines)
    lines.clear()
    campaign_job = launcher.plan_board_jobs("campaign", campaign_config())[0]
    launcher.print_result_line({**result, "run_name": "flat_grid_seed0"}, campaign_job, out=lines.append)
    assert lines == ["  flat_grid_seed0: completed, 10.00 min wall clock"]


def test_container_pins_keep_the_board_dependencies():
    pins = launcher.pinned_requirements_for_board_container()
    names = {pin.split("==")[0] for pin in pins}
    assert {"torch", "transformer-lens", "ripser", "scipy", "numpy", "pyyaml"} <= names
    assert not names & {"modal", "pytest", "matplotlib", "sae-lens"}
    assert all("==" in pin for pin in pins)


# --------------------------------------------------------------------------- download helper

def load_download_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_board_campaign", REPO_ROOT / "scripts" / "download_board_campaign_from_modal_volume.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_plan_matches_the_launcher_and_the_summary_layout(tmp_path):
    downloader = load_download_script()
    config = campaign_config()
    entries = downloader.plan_downloads(config, results_root=tmp_path)
    assert len(entries) == 15 * (5 + 2)
    remote_runs = {job["run_directory_on_volume"] for job in launcher.plan_board_jobs("campaign", config)}
    assert {entry["remote"].rsplit("/", 1)[0] for entry in entries} == remote_runs
    assert all(entry["local"].parent == tmp_path / "board_map_forcing_8x8" / entry["run"] for entry in entries)
    assert not any("checkpoints" in entry["remote"] for entry in entries)
    with_weights = downloader.plan_downloads(config, include_checkpoints=True, results_root=tmp_path)
    assert sum("checkpoints" in entry["remote"] for entry in with_weights) == 15
    validity = downloader.plan_downloads(config, validity_check=True, results_root=tmp_path)
    assert {entry["remote"].rsplit("/", 1)[0] for entry in validity} == \
        {job["run_directory_on_volume"] for job in launcher.plan_board_jobs("validity_check", config)}
    assert all(entry["kind"] == "file" and "geometry" not in entry["remote"] for entry in validity)


@pytest.mark.parametrize("nested", [True, False])
def test_download_relocates_either_folder_layout_and_skips_unfinished_runs(tmp_path, nested):
    import subprocess

    downloader = load_download_script()
    calls = []

    def fake_modal(arguments):
        calls.append(arguments)
        remote, local = arguments[-2], Path(arguments[-1])
        if remote.startswith("board_runs/board_map_forcing_8x8/torus_seed1/"):
            raise subprocess.CalledProcessError(1, "modal", stderr="not found")
        if remote.endswith(("node_representations", "persistence_diagrams")):
            folder = local / Path(remote).name if nested else local
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "step_000000.npz").write_bytes(b"x")
        else:
            local.write_text("{}")

    entries = [e for e in downloader.plan_downloads(campaign_config(), results_root=tmp_path) if e["run"] in ("torus_seed0", "torus_seed1")]
    outcome = downloader.download(entries, runner=fake_modal)
    assert outcome["missing_runs"] == ["torus_seed1"] and outcome["fetched_files_by_run"] == {"torus_seed0": 7}
    run_directory = tmp_path / "board_map_forcing_8x8" / "torus_seed0"
    assert (run_directory / "node_representations" / "step_000000.npz").exists()
    assert not (run_directory / "node_representations" / "node_representations").exists()
    assert all(call[:3] == ["volume", "get", "--force"] for call in calls)
