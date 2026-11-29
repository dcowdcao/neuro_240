"""Decision rules of pre-registration 04 (DRAFT; docs/preregistration/04_modular_arithmetic_concept_formation.md).

Pure functions over per-checkpoint records, plus `compute_modular_geometry_metrics_for_run_directory` (I/O). The
formation-step logic, seed aggregation and the sign test are pre-registration 02's own functions
(src/analysis/board_walk_preregistered_decisions.py), reused unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.analysis.board_walk_preregistered_decisions import (
    NONE,
    aggregate_over_seeds,
    at_least_majority,
    classify_order,
    classify_q2_outcome,
    first_crossing_step,
    first_persistent_step,
    log10_lag,
)
from src.analysis.modular_arithmetic_geometry_metrics import PRIMARY_SITE, cheap_ring_metrics, ring_metrics

VALIDITY_THRESHOLD = 0.90  # trained facts, test frames, exact match, final checkpoint
# Held-out facts in the scored train frames (cost option C2: the first 4 of 16, every fact and core), exact match, BOTH
# wrap strata, final checkpoint.
GENERALIZATION_THRESHOLD = 0.90
PARTIAL_GENERALIZATION_THRESHOLD = 0.50  # descriptive only (below mod13's Latin-elimination chance of 0.577)
VALIDITY_METRIC = "exact_match__trained_facts__test_frames"
GENERALIZATION_METRICS = ("exact_match__held_out_facts__train_frames__sum_wraps",
                          "exact_match__held_out_facts__train_frames__sum_does_not_wrap")
GEOMETRY_METRICS_FILENAME = "geometry_metrics_by_checkpoint.jsonl"
PROMPT_FAMILIES = {"neutral": "number_activations", "task_context": "number_activations_task_context"}
# Controls are run with LoRA-16 and full fine-tuning only; LoRA-4 and LoRA-64 are judged against the LoRA-16 controls.
MATCHED_CONTROL_METHOD = {"lora4": "lora16", "lora16": "lora16", "lora64": "lora16", "full": "full"}


# --------------------------------------------------------------------------------------------- geometry over a run

def compute_modular_geometry_metrics_for_run_directory(run_directory, primary_site: str = PRIMARY_SITE,
                                                       rsa_permutations: int = 1000, bootstrap_resamples: int = 1000,
                                                       probe_permutations: int = 200) -> list[dict]:
    """For every geometry_step<N>.npz: full ring statistics (section 4.2) at the primary site for both prompt families,
    point estimates at every site. Writes geometry_metrics_by_checkpoint.jsonl. Resampling seeds are fixed per step."""
    run_directory = Path(run_directory)
    records = []
    for path in sorted(run_directory.glob("geometry_step*.npz")):
        step = int(path.stem.replace("geometry_step", ""))
        with np.load(path) as data:
            sites = [str(s) for s in data["site_names"]]
            primary_index = sites.index(primary_site)
            record = {"step": step, "primary_site": primary_site}
            for family, key in PROMPT_FAMILIES.items():
                activations = data[key]
                record[f"primary__{family}"] = ring_metrics(
                    activations[primary_index], rsa_permutations=rsa_permutations,
                    bootstrap_resamples=bootstrap_resamples, probe_permutations=probe_permutations, seed=step)
                record[f"all_sites__{family}"] = {site: cheap_ring_metrics(activations[i]) for i, site in enumerate(sites)}
        records.append(record)
    with (run_directory / GEOMETRY_METRICS_FILENAME).open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return records


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------------------------- one run

def is_generalized(behaviour_record: dict, threshold: float = GENERALIZATION_THRESHOLD) -> bool:
    return all(behaviour_record[metric] >= threshold for metric in GENERALIZATION_METRICS)


def summarize_run(behaviour_records: list[dict], geometry_records: list[dict]) -> dict:
    """Section 4.3 / 5: validity, ring and generalization at the final checkpoint; formation step F, accuracy step A
    and generalization step G (all with persistence, pre-registration 02's rule) and their orders."""
    behaviour = sorted(behaviour_records, key=lambda r: r["step"])
    geometry = sorted(geometry_records, key=lambda r: r["step"])
    final_behaviour, final_geometry = behaviour[-1], geometry[-1]
    if final_behaviour["step"] != final_geometry["step"]:
        raise ValueError("behaviour and geometry must end at the same checkpoint")
    behaviour_steps = [r["step"] for r in behaviour]
    geometry_steps = [r["step"] for r in geometry]
    ring_flags = [r["primary__neutral"]["RING_PRESENT"] for r in geometry]
    task_ring_flags = [r["primary__task_context"]["RING_PRESENT"] for r in geometry]
    accuracy_flags = [r[VALIDITY_METRIC] >= VALIDITY_THRESHOLD for r in behaviour]
    generalization_flags = [is_generalized(r) for r in behaviour]
    formation_step = first_persistent_step(geometry_steps, ring_flags)
    accuracy_step = first_persistent_step(behaviour_steps, accuracy_flags)
    generalization_step = first_persistent_step(behaviour_steps, generalization_flags)
    valid = final_behaviour[VALIDITY_METRIC] >= VALIDITY_THRESHOLD
    return {
        "final_step": final_behaviour["step"],
        "valid": bool(valid),
        "ring_at_final": bool(valid and ring_flags[-1]),
        "ring_at_final_task_context": bool(valid and task_ring_flags[-1]),
        "generalized_at_final": bool(valid and generalization_flags[-1]),
        "ring_at_step_0": bool(ring_flags[0]),
        "formation_step": formation_step,
        "formation_step_task_context": first_persistent_step(geometry_steps, task_ring_flags),
        "formation_first_crossing_step": first_crossing_step(geometry_steps, ring_flags),
        "accuracy_step": accuracy_step,
        "generalization_step": generalization_step,
        "order_formation_vs_accuracy": classify_order(formation_step, accuracy_step),
        "order_formation_vs_generalization": classify_order(formation_step, generalization_step),
        "log10_lag_formation_vs_accuracy": log10_lag(formation_step, accuracy_step),
        "log10_lag_formation_vs_generalization": log10_lag(formation_step, generalization_step),
        "final_trained_facts_test_frames_exact": final_behaviour[VALIDITY_METRIC],
        "final_held_out_exact_by_stratum": {m: final_behaviour[m] for m in GENERALIZATION_METRICS},
        "final_max_ring_rho": final_geometry["primary__neutral"]["max_ring_rho"],
        "final_ring_minus_line": final_geometry["primary__neutral"]["ring_minus_line"],
        "step0_max_ring_rho": geometry[0]["primary__neutral"]["max_ring_rho"],
        "step0_ring_minus_line": geometry[0]["primary__neutral"]["ring_minus_line"],
    }


# --------------------------------------------------------------------------------------------- conditions and outcomes

def control_shows(seed_flags: list[bool]) -> bool:
    """A CONTROL condition shows an effect if MORE THAN A THIRD of its seeds do: >= 2 of 3 seeds (identical to
    MAJORITY), or >= 1 of 2 seeds (cost option C2 runs controls with 2 seeds; ALL/MAJORITY/NONE would ignore a single
    ringed seed of 2, which would weaken the specificity test). Missing seeds count as not showing it."""
    return bool(seed_flags) and sum(bool(flag) for flag in seed_flags) / len(seed_flags) > 1 / 3


def condition_levels(per_seed: list[dict]) -> dict:
    """ALL / MAJORITY / NONE over the seeds (invalid or missing seeds count as failing), plus the per-seed flags that
    control_shows needs."""
    flags = {key: [bool(s[field]) for s in per_seed] for key, field in (
        ("validity", "valid"), ("ring", "ring_at_final"), ("ring_task_context", "ring_at_final_task_context"),
        ("generalization", "generalized_at_final"))}
    return {**{key: aggregate_over_seeds(values) for key, values in flags.items()},
            **{f"{key}_seed_flags": values for key, values in flags.items()}}


def classify_ring_outcome(mod13_levels: dict, matched_control_levels: list[dict]) -> str:
    """Q1 for one mod13 method (checked in order): E protocol failure; RING (mod13 ring >= MAJORITY and no matched
    control shows a ring, control_shows); RING_ALSO_IN_CONTROL; NO_RING (with sub-label _TASK_CONTEXT_ONLY when only
    the secondary prompt family shows it)."""
    if mod13_levels["validity"] == NONE:
        return "E_PROTOCOL_FAILURE"
    if at_least_majority(mod13_levels["ring"]):
        if not any(control_shows(levels["ring_seed_flags"]) for levels in matched_control_levels):
            return "RING"
        return "RING_ALSO_IN_CONTROL"
    if at_least_majority(mod13_levels["ring_task_context"]):
        return "NO_RING_TASK_CONTEXT_ONLY"
    return "NO_RING"


def classify_generalization_outcome(mod13_levels: dict, scrambled_levels: dict) -> str:
    """Q2 for one mod13 method: how held-out-fact generalization relates to the ring, and whether it is specific to
    the cyclic structure (the scrambled table has the same Latin-elimination chance but no group structure)."""
    if mod13_levels["validity"] == NONE:
        return "E_PROTOCOL_FAILURE"
    ring, generalizes = at_least_majority(mod13_levels["ring"]), at_least_majority(mod13_levels["generalization"])
    label = {(True, True): "RING_AND_GENERALIZATION", (False, True): "GENERALIZATION_WITHOUT_RING",
             (True, False): "RING_WITHOUT_GENERALIZATION", (False, False): "NEITHER"}[(ring, generalizes)]
    if generalizes and control_shows(scrambled_levels["generalization_seed_flags"]):
        label += "__ALSO_IN_SCRAMBLED_CONTROL"
    return label


def classify_timing_outcome(mod13_run_summaries: list[dict], against: str = "accuracy") -> dict:
    """Q3: pre-registration 02's pooled sign test (D2) of formation vs accuracy (or generalization) steps."""
    key = "order_formation_vs_accuracy" if against == "accuracy" else "order_formation_vs_generalization"
    return classify_q2_outcome([summary[key] for summary in mod13_run_summaries])


def classify_lora_vs_full_outcome(ring_outcome_by_method: dict[str, str]) -> str:
    """Q4 (gate-style A-E): which methods form a structure-specific ring in the mod13 arm."""
    if ring_outcome_by_method.get("full") == "E_PROTOCOL_FAILURE":
        return "L-E_FULL_FT_INVALID"
    lora_ring = any(ring_outcome_by_method.get(m) == "RING" for m in ("lora4", "lora16", "lora64"))
    full_ring = ring_outcome_by_method.get("full") == "RING"
    return {(True, True): "L-A_LORA_AND_FULL_FORM_THE_RING", (False, True): "L-B_ONLY_FULL_FT_FORMS_THE_RING",
            (True, False): "L-C_ONLY_LORA_FORMS_THE_RING", (False, False): "L-D_NEITHER_FORMS_THE_RING"}[(lora_ring, full_ring)]
