"""The gate run grid (configs/gate_run_grid.yaml) against pre-registration 01 B.4 + Amendments 1b and 4, and the
launch safeguards in modal_apps/run_gate_on_modal.py. Nothing here contacts Modal."""

import copy
from collections import Counter
from dataclasses import fields

import pytest

from modal_apps import run_gate_on_modal as gate_app
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
from src.training.finetune_gpt2_calendar_gate import GateRunConfig

# B.4 condition table with Amendment 4 data conditions, written out independently of the YAML.
EXPECTED_CONDITIONS = {
    "T-lora4": ("lora", 4, "counterfactual"),
    "T-lora16": ("lora", 16, "counterfactual"),
    "T-lora64": ("lora", 64, "counterfactual"),
    "T-full": ("full", None, "counterfactual"),
    "NC-true-full": ("full", None, "true_order"),
    "NC-true-lora64": ("lora", 64, "true_order"),
    "NC-unrel-full": ("full", None, "unrelated_capitals"),
    "NC-unrel-lora64": ("lora", 64, "unrelated_capitals"),
}
TREATMENTS = ["T-lora4", "T-lora16", "T-lora64", "T-full"]
NC_TRUE = ["NC-true-full", "NC-true-lora64"]
NC_UNREL = ["NC-unrel-full", "NC-unrel-lora64"]
MATCHED_TREATMENT = {"NC-true-full": "T-full", "NC-unrel-full": "T-full",
                     "NC-true-lora64": "T-lora64", "NC-unrel-lora64": "T-lora64"}
# Deliberately different per concept, so a cross-concept mix-up is detectable.
SELECTED = {
    "months": {"T-lora4": 3.0e-4, "T-lora16": 1.0e-4, "T-lora64": 1.0e-3, "T-full": 3.0e-5},
    "days_of_week": {"T-lora4": 1.0e-3, "T-lora16": 3.0e-4, "T-lora64": 1.0e-4, "T-full": 1.0e-4},
}
PRIMARY_ARM = {"months": "april_august", "days_of_week": "tuesday_friday"}


@pytest.fixture(scope="module")
def grid():
    return gate_app.load_gate_run_grid()


@pytest.fixture(scope="module")
def runs(grid):
    return gate_app.expand_gate_run_grid(grid)


def grid_with_selected_learning_rates(grid, concepts=("months", "days_of_week")):
    filled = copy.deepcopy(grid)
    for concept in concepts:
        filled["selected_learning_rates"][concept] = dict(SELECTED[concept])
    return filled


def key(run):
    return run["condition"], run["config"]["swap_arm"], run["config"]["seed"]


def test_grid_has_70_uniquely_named_runs(runs):
    assert len(runs) == 70
    assert len({r["run_name"] for r in runs}) == 70
    assert all(r["config"]["run_name"] == r["run_name"] for r in runs)
    assert Counter(r["phase"] for r in runs) == {"lr_sweep": 24, "seeds": 46}


def test_condition_maps_to_method_rank_data_and_swap_arm(runs):
    assert {r["condition"] for r in runs} == set(EXPECTED_CONDITIONS)
    for run in runs:
        config = run["config"]
        assert (config["method"], config["lora_rank"], config["data_condition"]) == EXPECTED_CONDITIONS[run["condition"]]
        assert config["data_condition"] in gate_app.DATA_CONDITIONS
        assert SWAP_ARMS[config["swap_arm"]][0] == run["concept"] == config["extra"]["concept"]
    assert {r["config"]["swap_arm"] for r in runs} == set(SWAP_ARMS) == {"april_august", "july_august", "tuesday_friday"}


def test_shared_training_settings_match_b4(runs):
    for run in runs:
        config = run["config"]
        assert config["num_steps"] == 1000 and config["eval_every_steps"] == 50
        assert config["relation_examples_per_batch"] + config["wikitext_chunks_per_batch"] == 32
        assert config["wikitext_chunk_tokens"] == 64 and config["max_relation_tokens"] == 64
        assert config["warmup_fraction"] == 0.05 and config["num_wikitext_validation_chunks"] == 200


@pytest.mark.parametrize("concept", ["months", "days_of_week"])
def test_lr_sweep_per_concept_on_its_primary_arm(runs, concept):
    sweep = [r for r in runs if r["phase"] == "lr_sweep" and r["concept"] == concept]
    assert len(sweep) == 12 and {r["condition"] for r in sweep} == set(TREATMENTS)
    assert all(r["config"]["seed"] == 0 and r["config"]["swap_arm"] == PRIMARY_ARM[concept] for r in sweep)
    assert all(r["config"]["data_condition"] == "counterfactual" for r in sweep)
    learning_rates = {c: sorted(r["config"]["learning_rate"] for r in sweep if r["condition"] == c) for c in TREATMENTS}
    for condition in ("T-lora4", "T-lora16", "T-lora64"):
        assert learning_rates[condition] == [1e-4, 3e-4, 1e-3]
    assert learning_rates["T-full"] == [1e-5, 3e-5, 1e-4]


def test_seed_phase_treatment_arms_and_seeds(runs):
    seeds = [r for r in runs if r["phase"] == "seeds" and r["condition"] in TREATMENTS]
    expected = Counter({(c, "april_august", s): 1 for c in TREATMENTS for s in (1, 2)})
    expected.update({(c, "july_august", s): 1 for c in TREATMENTS for s in (0, 1, 2)})
    expected.update({(c, "tuesday_friday", s): 1 for c in TREATMENTS for s in (1, 2)})
    assert Counter(key(r) for r in seeds) == expected
    assert len(seeds) == 28
    # Each primary arm's seed 0 is the sweep run at the selected LR, so it is not repeated in the seeds phase.
    assert not any(r["config"]["seed"] == 0 and r["config"]["swap_arm"] in PRIMARY_ARM.values() for r in seeds)


def test_true_order_controls_are_per_concept(runs):
    controls = [r for r in runs if r["condition"] in NC_TRUE]
    assert Counter((r["condition"], r["concept"], r["config"]["seed"]) for r in controls) == {
        (c, concept, s): 1 for c in NC_TRUE for concept in ("months", "days_of_week") for s in (0, 1, 2)}
    for run in controls:
        assert run["phase"] == "seeds" and run["config"]["swap_arm"] == PRIMARY_ARM[run["concept"]]
        assert f"__{run['concept']}__" in run["run_name"]


def test_unrelated_controls_run_once_shared_by_both_concepts(runs):
    controls = [r for r in runs if r["condition"] in NC_UNREL]
    assert Counter((r["condition"], r["config"]["seed"]) for r in controls) == {(c, s): 1 for c in NC_UNREL for s in (0, 1, 2)}
    for run in controls:
        assert run["phase"] == "seeds" and "__all_concepts__" in run["run_name"]
        assert run["config"]["swap_arm"] == "april_august"
        assert run["config"]["extra"]["learning_rate_concept"] == "months"
    assert not any(r["config"]["data_condition"] == "unrelated_capitals" and r["concept"] == "days_of_week" for r in runs)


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


def test_selected_learning_rates_start_unresolved_per_concept(grid):
    assert grid["selected_learning_rates"] == {
        concept: {t: gate_app.SELECTED_FROM_SWEEP for t in TREATMENTS} for concept in ("months", "days_of_week")}


def test_runs_with_selected_from_sweep_are_refused(runs):
    sweep = [r for r in runs if r["phase"] == "lr_sweep"]
    seeds = [r for r in runs if r["phase"] == "seeds"]
    assert set(gate_app.runs_with_unselected_learning_rate(runs)) == {r["run_name"] for r in seeds}
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):
        gate_app.refuse_unselected_learning_rates(seeds)
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):  # one unresolved run blocks the whole launch
        gate_app.refuse_unselected_learning_rates(sweep + seeds[:1])
    gate_app.refuse_unselected_learning_rates(sweep)  # does not raise


def test_unresolved_learning_rates_are_refused_per_concept(grid):
    months_only = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid, concepts=("months",)))
    seeds = [r for r in months_only if r["phase"] == "seeds"]
    unresolved = set(gate_app.runs_with_unselected_learning_rate(months_only))
    # Months filled: months treatments, NC-true (months) and NC-unrel (months LRs) resolve; days runs do not.
    assert unresolved == {r["run_name"] for r in seeds if r["concept"] == "days_of_week"}
    assert len(unresolved) == 14
    gate_app.refuse_unselected_learning_rates([r for r in seeds if r["concept"] == "months"])
    with pytest.raises(SystemExit, match=r"selected_learning_rates\.days_of_week\.T-full"):
        gate_app.refuse_unselected_learning_rates(seeds)

    days_only = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid, concepts=("days_of_week",)))
    unresolved = set(gate_app.runs_with_unselected_learning_rate(days_only))
    assert unresolved == {r["run_name"] for r in days_only if r["phase"] == "seeds" and r["concept"] == "months"}
    assert any("NC-unrel" in name for name in unresolved)  # NC-unrel waits for the MONTHS sweep
    with pytest.raises(SystemExit, match=r"selected_learning_rates\.months\."):
        gate_app.refuse_unselected_learning_rates([r for r in days_only if "NC-unrel" in r["run_name"]])


def test_filled_learning_rates_resolve_per_concept_with_matched_controls(grid, runs):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    assert [r["run_name"] for r in filled] == [r["run_name"] for r in runs]  # names do not depend on the LR
    gate_app.refuse_unselected_learning_rates(filled)
    for run in filled:
        if run["phase"] != "seeds":
            continue
        lr_concept = "months" if run["condition"] in NC_UNREL else run["concept"]
        matched = MATCHED_TREATMENT.get(run["condition"], run["condition"])
        assert run["config"]["learning_rate"] == SELECTED[lr_concept][matched]


def test_selected_learning_rate_must_be_a_sweep_value(grid):
    bad = grid_with_selected_learning_rates(grid)
    bad["selected_learning_rates"]["days_of_week"]["T-full"] = 3.0e-4  # a LoRA sweep value, not a full-FT one
    with pytest.raises(ValueError, match="not one of its sweep LRs"):
        gate_app.expand_gate_run_grid(bad)


def test_swap_arm_must_belong_to_the_block_concept(grid):
    bad = copy.deepcopy(grid)
    bad["phases"]["seeds"][0]["swap_arm"] = "tuesday_friday"  # a days arm in a months block
    with pytest.raises(ValueError, match="is not an arm of concept"):
        gate_app.expand_gate_run_grid(bad)


def test_smoke_test_plan(grid):
    smoke = gate_app.plan_gate_launch(grid, smoke_test=True, only="")
    assert [(r["condition"], r["config"]["data_condition"], r["config"]["swap_arm"]) for r in smoke] == [
        ("T-lora64", "counterfactual", "april_august"), ("NC-unrel-full", "unrelated_capitals", "april_august")]
    assert [r["config"]["lora_rank"] for r in smoke] == [64, None]
    gate_app.refuse_unselected_learning_rates(smoke)  # the control's smoke entry sets a fixed LR
    for run in smoke:
        assert run["run_name"].endswith(gate_app.SMOKE_TEST_SUFFIX) and run["config"]["run_name"] == run["run_name"]
        assert run["budget_item"] == "smoke"
        for key_, value in {"num_steps": 6, "eval_every_steps": 3, "relation_examples_per_batch": 4,
                            "wikitext_chunks_per_batch": 4, "num_wikitext_validation_chunks": 10}.items():
            assert run["config"][key_] == value
        GateRunConfig(**run["config"])
    assert gate_app.total_estimate_usd(smoke) == pytest.approx(round(2 * 2.0 * 60 * 0.000583, 2))
    assert gate_app.SMOKE_TEST_TIMEOUT_SECONDS == 300 and gate_app.FULL_RUN_TIMEOUT_SECONDS == 900
    # The grid itself is untouched by the smoke LR override.
    assert gate_app.runs_with_unselected_learning_rate(
        [r for r in gate_app.expand_gate_run_grid(grid) if r["run_name"] == "seeds__NC-unrel-full__all_concepts__seed0"])


def test_only_patterns_select_runs_and_reject_typos(runs):
    assert len(gate_app.select_runs(runs, "lr_sweep__*")) == 24
    assert len(gate_app.select_runs(runs, "lr_sweep__*__april_august__*")) == 12
    assert len(gate_app.select_runs(runs, "lr_sweep__*__tuesday_friday__*")) == 12
    assert len(gate_app.select_runs(runs, "seeds__*july_august*, seeds__NC-*")) == 12 + 18
    assert len(gate_app.select_runs(runs, "")) == 70
    with pytest.raises(SystemExit, match="matched no run"):
        gate_app.select_runs(runs, "lr_sweep__*, lr-sweep__*")


def test_confirm_estimate_must_equal_total_to_the_cent(runs):
    sweep = [r for r in runs if r["phase"] == "lr_sweep"]
    total = gate_app.total_estimate_usd(sweep)
    assert total == pytest.approx(round(24 * 4.0 * 60 * 0.000583, 2))
    assert gate_app.confirmation_matches_estimate(total, total)
    assert gate_app.confirmation_matches_estimate(float(f"{total:.2f}"), total)
    assert not gate_app.confirmation_matches_estimate(0.0, total)
    assert not gate_app.confirmation_matches_estimate(total + 0.01, total)
    assert not gate_app.confirmation_matches_estimate(total - 0.01, total)
    assert not gate_app.confirmation_matches_estimate(0.0, 0.0)


def test_estimate_summary_of_the_full_grid(runs):
    summary = gate_app.estimate_summary(runs)
    assert summary["runs"] == 70 and summary["gpu_minutes"] == 280.0
    assert summary["total_usd"] == pytest.approx(round(70 * 4.0 * 60 * 0.000583, 2))
    assert {p: e["runs"] for p, e in summary["by_phase"].items()} == {"lr_sweep": 24, "seeds": 46}


def test_geometry_metrics_hook_is_optional():
    function = gate_app._geometry_metrics_function()
    assert function is None or function.__name__ == gate_app.GEOMETRY_METRICS_FUNCTION_NAME


def test_container_pins_are_exact_and_come_from_requirements_txt():
    pins = gate_app.pinned_requirements_for_gate_container()
    requirement_lines = [line.split("#", 1)[0].strip() for line in gate_app.REQUIREMENTS_PATH.read_text().splitlines()]
    requirement_lines = [line for line in requirement_lines if line]
    assert all("==" in pin for pin in pins) and set(pins) <= set(requirement_lines)
    names = {pin.split("==")[0] for pin in pins}
    assert {"torch", "transformer-lens", "peft", "transformers", "datasets", "numpy"} <= names
    assert not names & gate_app.EXCLUDED_FROM_GATE_CONTAINER
    assert len(pins) + len(gate_app.EXCLUDED_FROM_GATE_CONTAINER) == len(requirement_lines)
