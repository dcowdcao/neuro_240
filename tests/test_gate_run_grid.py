"""The gate run grid (configs/gate_run_grid.yaml) against pre-registration 01 B.4 + Amendment 1b, and the
launch safeguards in modal_apps/run_gate_on_modal.py. Nothing here contacts Modal."""

import copy
from collections import Counter
from dataclasses import fields

import pytest

from modal_apps import run_gate_on_modal as gate_app
from src.training.finetune_gpt2_calendar_gate import GateRunConfig

# B.4 condition table, written out independently of the YAML.
EXPECTED_CONDITIONS = {
    "T-lora4": ("lora", 4, "counterfactual"),
    "T-lora16": ("lora", 16, "counterfactual"),
    "T-lora64": ("lora", 64, "counterfactual"),
    "T-full": ("full", None, "counterfactual"),
    "NC-unrel-full": ("full", None, "unrelated"),
    "NC-unrel-lora64": ("lora", 64, "unrelated"),
    "NC-true-full": ("full", None, "true_calendar"),
    "NC-true-lora64": ("lora", 64, "true_calendar"),
}
TREATMENTS = ["T-lora4", "T-lora16", "T-lora64", "T-full"]
NEGATIVE_CONTROLS = ["NC-unrel-full", "NC-unrel-lora64", "NC-true-full", "NC-true-lora64"]
SELECTED = {"T-lora4": 3.0e-4, "T-lora16": 1.0e-4, "T-lora64": 1.0e-3, "T-full": 3.0e-5}


@pytest.fixture(scope="module")
def grid():
    return gate_app.load_gate_run_grid()


@pytest.fixture(scope="module")
def runs(grid):
    return gate_app.expand_gate_run_grid(grid)


def grid_with_selected_learning_rates(grid):
    filled = copy.deepcopy(grid)
    filled["selected_learning_rates"] = dict(SELECTED)
    return filled


def test_grid_has_44_uniquely_named_runs(runs):
    assert len(runs) == 44
    assert len({r["run_name"] for r in runs}) == 44
    assert all(r["config"]["run_name"] == r["run_name"] for r in runs)
    assert Counter(r["phase"] for r in runs) == {"lr_sweep": 12, "seeds": 32}


def test_condition_maps_to_method_rank_and_data(runs):
    assert {r["condition"] for r in runs} == set(EXPECTED_CONDITIONS)
    for run in runs:
        config = run["config"]
        assert (config["method"], config["lora_rank"], config["data_condition"]) == EXPECTED_CONDITIONS[run["condition"]]


def test_shared_training_settings_match_b4(runs):
    for run in runs:
        config = run["config"]
        assert config["num_steps"] == 1000 and config["eval_every_steps"] == 50
        assert config["relation_examples_per_batch"] + config["wikitext_chunks_per_batch"] == 32
        assert config["wikitext_chunk_tokens"] == 64 and config["max_relation_tokens"] == 64
        assert config["warmup_fraction"] == 0.05 and config["num_wikitext_validation_chunks"] == 200


def test_lr_sweep(runs):
    sweep = [r for r in runs if r["phase"] == "lr_sweep"]
    assert {r["condition"] for r in sweep} == set(TREATMENTS)
    assert all(r["config"]["seed"] == 0 and r["config"]["swap_arm"] == "april_august" for r in sweep)
    learning_rates = {c: sorted(r["config"]["learning_rate"] for r in sweep if r["condition"] == c) for c in TREATMENTS}
    for condition in ("T-lora4", "T-lora16", "T-lora64"):
        assert learning_rates[condition] == [1e-4, 3e-4, 1e-3]
    assert learning_rates["T-full"] == [1e-5, 3e-5, 1e-4]


def test_seed_phase_arms_and_seeds(runs):
    seeds = [r for r in runs if r["phase"] == "seeds"]
    primary = [r for r in seeds if r["condition"] in TREATMENTS and r["config"]["swap_arm"] == "april_august"]
    secondary = [r for r in seeds if r["config"]["swap_arm"] == "july_august"]
    assert Counter((r["condition"], r["config"]["seed"]) for r in primary) == {(c, s): 1 for c in TREATMENTS for s in (1, 2)}
    assert Counter((r["condition"], r["config"]["seed"]) for r in secondary) == {
        (c, s): 1 for c in TREATMENTS for s in (0, 1, 2)}
    # The primary arm's seed 0 is the sweep run at the selected LR, so it is not repeated in the seeds phase.
    assert not any(r["config"]["seed"] == 0 and r["config"]["swap_arm"] == "april_august" and
                   r["condition"] in TREATMENTS for r in seeds)


def test_negative_controls_are_shared_across_arms_not_duplicated(runs):
    controls = [r for r in runs if r["condition"] in NEGATIVE_CONTROLS]
    assert Counter((r["condition"], r["config"]["seed"]) for r in controls) == {
        (c, s): 1 for c in NEGATIVE_CONTROLS for s in (0, 1, 2)}
    assert all(r["phase"] == "seeds" and "__both_arms__" in r["run_name"] for r in controls)
    assert not any(r["config"]["swap_arm"] == "july_august" for r in controls)


def test_every_run_builds_a_valid_gate_run_config(grid):
    known_fields = {f.name for f in fields(GateRunConfig)}
    for run in gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid)):
        assert set(run["config"]) <= known_fields
        config = GateRunConfig(**run["config"])
        assert config.device == "cpu"  # the Modal function sets "cuda"; the grid never picks a device


def test_expected_minutes_placeholder_and_gpu(grid, runs):
    assert grid["expected_minutes_per_run"] == 4.0
    assert "PLACEHOLDER until the smoke test measures it" in gate_app.resolve_repo_path(
        gate_app.DEFAULT_GRID_PATH).read_text()
    assert all(r["gpu"] == gate_app.GATE_GPU == "A100" and r["budget_item"] == "gate" for r in runs)


def test_runs_with_selected_from_sweep_are_refused(runs):
    seeds = [r for r in runs if r["phase"] == "seeds"]
    assert set(gate_app.runs_with_unselected_learning_rate(runs)) == {r["run_name"] for r in seeds}
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):
        gate_app.refuse_unselected_learning_rates(seeds)
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):  # one unresolved run blocks the whole launch
        gate_app.refuse_unselected_learning_rates([r for r in runs if r["phase"] == "lr_sweep"] + seeds[:1])
    gate_app.refuse_unselected_learning_rates([r for r in runs if r["phase"] == "lr_sweep"])  # does not raise


def test_filled_learning_rates_resolve_with_matched_controls(grid, runs):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    assert [r["run_name"] for r in filled] == [r["run_name"] for r in runs]  # names do not depend on the LR
    gate_app.refuse_unselected_learning_rates(filled)
    for run in filled:
        if run["phase"] != "seeds":
            continue
        matched = {"NC-unrel-full": "T-full", "NC-true-full": "T-full",
                   "NC-unrel-lora64": "T-lora64", "NC-true-lora64": "T-lora64"}.get(run["condition"], run["condition"])
        assert run["config"]["learning_rate"] == SELECTED[matched]


def test_smoke_test_plan(grid):
    smoke = gate_app.plan_gate_launch(grid, smoke_test=True, only="")
    assert len(smoke) == 2 and {r["config"]["method"] for r in smoke} == {"lora", "full"}
    for run in smoke:
        assert run["run_name"].endswith(gate_app.SMOKE_TEST_SUFFIX) and run["config"]["run_name"] == run["run_name"]
        assert run["budget_item"] == "smoke"
        for key, value in {"num_steps": 6, "eval_every_steps": 3, "relation_examples_per_batch": 4,
                           "wikitext_chunks_per_batch": 4, "num_wikitext_validation_chunks": 10}.items():
            assert run["config"][key] == value
    assert gate_app.total_estimate_usd(smoke) == pytest.approx(round(2 * 2.0 * 60 * 0.000583, 2))
    assert gate_app.SMOKE_TEST_TIMEOUT_SECONDS == 300 and gate_app.FULL_RUN_TIMEOUT_SECONDS == 900


def test_only_patterns_select_runs_and_reject_typos(runs):
    assert len(gate_app.select_runs(runs, "lr_sweep__*")) == 12
    assert len(gate_app.select_runs(runs, "seeds__*july_august*, seeds__NC-*")) == 24
    assert len(gate_app.select_runs(runs, "")) == 44
    with pytest.raises(SystemExit, match="matched no run"):
        gate_app.select_runs(runs, "lr_sweep__*, lr-sweep__*")


def test_confirm_estimate_must_equal_total_to_the_cent(runs):
    sweep = [r for r in runs if r["phase"] == "lr_sweep"]
    total = gate_app.total_estimate_usd(sweep)
    assert total == pytest.approx(round(12 * 4.0 * 60 * 0.000583, 2))
    assert gate_app.confirmation_matches_estimate(total, total)
    assert gate_app.confirmation_matches_estimate(float(f"{total:.2f}"), total)
    assert not gate_app.confirmation_matches_estimate(0.0, total)
    assert not gate_app.confirmation_matches_estimate(total + 0.01, total)
    assert not gate_app.confirmation_matches_estimate(total - 0.01, total)
    assert not gate_app.confirmation_matches_estimate(0.0, 0.0)


def test_container_pins_are_exact_and_come_from_requirements_txt():
    pins = gate_app.pinned_requirements_for_gate_container()
    requirement_lines = [line.split("#", 1)[0].strip() for line in gate_app.REQUIREMENTS_PATH.read_text().splitlines()]
    requirement_lines = [line for line in requirement_lines if line]
    assert all("==" in pin for pin in pins) and set(pins) <= set(requirement_lines)
    names = {pin.split("==")[0] for pin in pins}
    assert {"torch", "transformer-lens", "peft", "transformers", "datasets", "numpy"} <= names
    assert not names & gate_app.EXCLUDED_FROM_GATE_CONTAINER
    assert len(pins) + len(gate_app.EXCLUDED_FROM_GATE_CONTAINER) == len(requirement_lines)
