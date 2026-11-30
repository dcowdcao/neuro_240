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
