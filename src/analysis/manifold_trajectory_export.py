"""Per-checkpoint 2-D PCA / MDS / UMAP coordinates (+ per-checkpoint metrics) for videos and the explorer page.

The coordinates come from exactly the embedding code of the static figures
(`src/analysis/plot_manifold_embeddings.py`: `_embed_cyclic`, `_embed_board`; seed 0, each checkpoint embedded on
its own). One difference, for animation: every frame is Procrustes-aligned (rotation/reflection, no scaling) to the
PREVIOUS checkpoint's aligned frame, so consecutive frames are directly comparable. The static trajectory grids align
every panel to step 0 instead. This module is descriptive; nothing in it enters a pre-registered decision.

Output (one JSON per run) - see `export_gate_run` / `export_board_run` for the exact fields.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.analysis.circular_geometry_metrics import centered_value_centroids
from src.analysis.manifold_embeddings import procrustes_align_to_reference
from src.analysis.plot_manifold_embeddings import _embed_board, _embed_cyclic
from src.data.board_topologies import list_seam_crossing_edges, list_undirected_edges
from src.data.calendar_prompt_templates import CONCEPT_NAMES
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

GATE_PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7, pre-registration 01 Amendment 6
GATE_ACTIVATION_KEY_BY_CONCEPT = {"months": "month_activations", "days_of_week": "day_activations"}
PRIMARY_ARM_BY_CONCEPT = {"months": "april_august", "days_of_week": "tuesday_friday"}
BOARD_SITES = ("blocks.0.hook_resid_pre", "blocks.0.hook_resid_post", "blocks.1.hook_resid_post")
BOARD_SITE_LABELS = {"blocks.0.hook_resid_pre": "embedding", "blocks.0.hook_resid_post": "after layer 1",
                     "blocks.1.hook_resid_post": "after layer 2"}
METHODS = ("pca", "mds", "umap")
GATE_RUN_NAME = re.compile(r"^(?P<phase>[a-z_0-9]+)__(?P<condition>[A-Za-z0-9-]+)__(?P<target>[a-z_]+)__seed(?P<seed>\d+)$")


def _rounded(array: np.ndarray, decimals: int = 4) -> list:
    return np.round(np.asarray(array, dtype=np.float64), decimals).tolist()


def sequentially_aligned(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Center the first frame; Procrustes-align each later frame to the previous ALIGNED frame (no scaling)."""
    if not frames:
        return []
    aligned = [np.asarray(frames[0], dtype=np.float64) - np.asarray(frames[0], dtype=np.float64).mean(axis=0)]
    for frame in frames[1:]:
        aligned.append(procrustes_align_to_reference(aligned[-1], frame, allow_reflection=True))
    return aligned


def _fidelity_dict(fidelity) -> dict:
    """Fidelity of one frame; the picture RSAs are named after the embedding's dimension (rsa_2d_* or rsa_3d_*)."""
    dimension = f"{getattr(fidelity, 'embedding_dimensions', 2)}d"
    return {
        "trustworthiness": fidelity.trustworthiness,
        "stress_1": fidelity.stress_1,
        f"rsa_{dimension}_vs_full": fidelity.rsa_to_original,
        f"rsa_{dimension}_vs_reference": fidelity.rsa_embedding_to_reference,
        "rsa_full_vs_reference": fidelity.rsa_original_to_reference,
    }


EMBEDDING_DIMENSIONS = (2, 3)  # 2-D entries keep the "<site or view>|<method>" key; 3-D entries add "|3d"
DECIMALS_BY_DIMENSION = {2: 4, 3: 3}  # 3-D coordinates are rounded further to keep the files small


def embedding_key(prefix: str, method: str, dimensions: int) -> str:
    return f"{prefix}|{method}" if dimensions == 2 else f"{prefix}|{method}|{dimensions}d"


# --------------------------------------------------------------------------- gate (GPT-2 calendar runs)

def gate_run_concepts(run_name: str) -> list[str]:
    target = GATE_RUN_NAME.match(run_name).group("target")
    if target in SWAP_ARMS:
        return [SWAP_ARMS[target][0]]
    if target in GATE_ACTIVATION_KEY_BY_CONCEPT:
        return [target]
    return ["months", "days_of_week"]  # all_concepts (unrelated-data controls)


def _gate_step_metrics(behaviour: dict, geometry: dict, concept: str, arm: str) -> dict:
    site = geometry.get("sites", {}).get(GATE_PRIMARY_SITE, {}).get(concept, {})
    pair = site.get(arm, {})
    s_per_value = pair.get("S_per_value") or [None, None]
    return {
        "counterfactual_test_exact_match": behaviour.get(f"exact_match__cf_test__{arm}__answer_differs_from_true_order"),
        "counterfactual_validation_exact_match": behaviour.get(
            f"exact_match__cf_validation__{arm}__answer_differs_from_true_order"),
        "real_calendar_test_exact_match": behaviour.get("exact_match__true_test"),
        "wikitext_perplexity": behaviour.get("wikitext2_validation_perplexity"),
        "train_loss": behaviour.get("mean_train_loss_since_last_checkpoint"),
        "swap_score_S": pair.get("S"),
        "swap_fraction_first": s_per_value[0],
        "swap_fraction_second": s_per_value[1],
        "order_flipped": pair.get("order_flipped"),
        "distance_ratio_R": pair.get("R"),
        "delta_rho_local": pair.get("delta_rho_local"),
        "cyclic_fit_unmoved": pair.get("rho_cyclic_unmoved_values"),
        "cyclic_fit_all": site.get("rho_cyclic_all"),
        "cka_vs_base": site.get("linear_cka_vs_base"),
        "pc12_variance": site.get("pc12_variance"),
    }


def _read_jsonl_by_step(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {record["step"]: record for record in records}


def export_gate_run(geometry_directory: Path, synced_run_directory: Path, views=("centroids", "prompts"),
                    methods=METHODS, seed: int = 0, dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """geometry_directory: geometry_step*.npz of one gate run; synced_run_directory: data/gate_runs/<run>/.
    Embeddings are keyed "<view>|<method>" (2-D) and "<view>|<method>|3d" (3-D)."""
    run_name = synced_run_directory.name
    parsed = GATE_RUN_NAME.match(run_name).groupdict()
    files = sorted(geometry_directory.glob("geometry_step*.npz"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    steps = [int(re.search(r"(\d+)", path.stem).group(1)) for path in files]
    concepts = gate_run_concepts(run_name)
    activations = {concept: [] for concept in concepts}
    for path in files:
        with np.load(path) as data:
            names = [str(n) for n in data["site_names"]]
            index = names.index(GATE_PRIMARY_SITE)
            for concept in concepts:
                activations[concept].append(np.array(data[GATE_ACTIVATION_KEY_BY_CONCEPT[concept]][index], dtype=np.float64))
    behaviour = _read_jsonl_by_step(synced_run_directory / "behaviour_by_checkpoint.jsonl")
    geometry = _read_jsonl_by_step(synced_run_directory / "geometry_metrics_by_checkpoint.jsonl")
    complete = json.loads((synced_run_directory / "run_complete.json").read_text())
    target = parsed["target"]

    concept_payloads = {}
    for concept in concepts:
        arm = target if target in SWAP_ARMS else PRIMARY_ARM_BY_CONCEPT[concept]
        highlight = list(SWAP_ARMS[target][1]) if target in SWAP_ARMS else []
        embeddings = {}
        for view in views:
            for method in methods:
                for n_components in dimensions:
                    frames, fidelities, value_index = [], [], None
                    for points in activations[concept]:
                        view_points = centered_value_centroids(points) if view == "centroids" else points
                        coordinates, value_index, _, fidelity = _embed_cyclic(view_points, method, seed, None, n_components)
                        frames.append(coordinates)
                        fidelities.append(_fidelity_dict(fidelity))
                    embeddings[embedding_key(view, method, n_components)] = {
                        "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                        "fidelity": fidelities,
                        "value_index": None if view == "centroids" else value_index.tolist(),
                    }
        concept_payloads[concept] = {
            "labels": list(CONCEPT_NAMES[concept]),
            "highlight_pair": highlight,
            "metrics_arm": arm,
            "metrics": [_gate_step_metrics(behaviour.get(step, {}), geometry.get(step, {}), concept, arm) for step in steps],
            "embeddings": embeddings,
        }
    return {
        "experiment": "gate",
        "activation_space": "raw_activations",
        "run": run_name,
        "condition": parsed["condition"],
        "target": target,
        "seed": int(parsed["seed"]),
        "site": GATE_PRIMARY_SITE,
        "site_label": "L7",
        "steps": steps,
        "best_step": complete.get("best_step"),
        "final_step": complete.get("final_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "concepts": concept_payloads,
    }


# --------------------------------------------------------------------------- board models

def export_board_run(run_directory: Path, per_model_summary_path: Path | None, sites=BOARD_SITES, methods=METHODS,
                     seed: int = 0, experiment: str = "board", dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """``experiment``: "board" (pre-registration 02) or "board_map_forcing" (pre-registration 07; same fields, plus the
    mid-path held-out accuracy in the metrics). Embeddings are keyed "<site>|<method>" (2-D) and "<site>|<method>|3d"."""
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    topology, board_size = metadata["topology"], int(metadata["board_size"])
    files = sorted((run_directory / "node_representations").glob("step_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    steps = [int(path.stem.split("_")[1]) for path in files]
    points_by_site = {site: [] for site in sites}
    for path in files:
        with np.load(path) as data:
            for site in sites:
                points_by_site[site].append(np.array(data[f"site::{site}"], dtype=np.float64))
    evaluations = _read_jsonl_by_step(run_directory / "evaluation_records.jsonl")
    rsa_by_step = {}
    summary = {}
    if per_model_summary_path is not None and per_model_summary_path.exists():
        summary = json.loads(per_model_summary_path.read_text())
        rsa_by_step = {entry["step"]: entry for entry in summary.get("primary_site_by_checkpoint", [])}

    embeddings = {}
    for site in sites:
        for method in methods:
            for n_components in dimensions:
                frames, fidelities, skipped = [], [], []
                for step, points in zip(steps, points_by_site[site]):
                    if not np.all(np.isfinite(points)):
                        skipped.append(step)
                        frames.append(None)
                        fidelities.append(None)
                        continue
                    coordinates, fidelity = _embed_board(points, topology, board_size, method, seed, None, n_components)
                    frames.append(coordinates)
                    fidelities.append(_fidelity_dict(fidelity))
                present = [frame for frame in frames if frame is not None]
                aligned = iter(sequentially_aligned(present))
                embeddings[embedding_key(site, method, n_components)] = {
                    "frames": [None if frame is None else _rounded(next(aligned), DECIMALS_BY_DIMENSION[n_components])
                               for frame in frames],
                    "fidelity": fidelities,
                    "skipped_steps": skipped,
                }

    def step_metrics(step: int) -> dict:
        evaluation = evaluations.get(step, {})
        rsa = rsa_by_step.get(step, {})
        global_rsa = rsa.get("global", {})
        seam = rsa.get("seam") or {}
        return {
            "validation_accuracy": evaluation.get("validation_destination_accuracy"),
            "held_out_accuracy": evaluation.get("held_out_edge_accuracy"),
            "held_out_seam_accuracy": evaluation.get("held_out_seam_edge_accuracy"),
            "held_out_non_seam_accuracy": evaluation.get("held_out_non_seam_edge_accuracy"),
            "rho_own_board": (global_rsa.get("rho_by_candidate") or {}).get(topology),
            "rho_by_candidate": global_rsa.get("rho_by_candidate"),
            "margin": global_rsa.get("margin"),
            "margin_lower": global_rsa.get("margin_bootstrap_lower"),
            "own_board_selected": rsa.get("selected"),
            "seam_difference": seam.get("difference"),
            "seam_selected": rsa.get("seam_selected"),
            **({"held_out_mid_path_accuracy": evaluation.get("held_out_mid_path_edge_accuracy")}
               if experiment == "board_map_forcing" else {}),
        }

    q2 = summary.get("q2", {})
    return {
        "experiment": experiment,
        "activation_space": "raw_activations",
        "run": run_directory.name,
        "topology": topology,
        "seed": int(metadata["seed"]),
        "board_size": board_size,
        "steps": steps,
        "sites": list(sites),
        "site_labels": {site: BOARD_SITE_LABELS.get(site, site) for site in sites},
        "edges": [list(edge) for edge in list_undirected_edges(topology, board_size)],
        "seam_edges": [list(edge) for edge in list_seam_crossing_edges(topology, board_size)],
        "held_out_edges": metadata.get("held_out_undirected_edges", []),
        "formation_step": q2.get("formation_step"),
        "accuracy_step": q2.get("accuracy_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "metrics": [step_metrics(step) for step in steps],
        "embeddings": embeddings,
    }
