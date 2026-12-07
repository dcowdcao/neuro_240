"""EXPLORATORY (not pre-registered): which unit "owns" which part of a concept manifold in GPT-2 small, for raw
activation dimensions, SAE latents and BSF blocks.

Concepts:
  months    base GPT-2 small, layer 7 (blocks.6.hook_resid_post): the 12 month names in the 24 Step-0 templates
            (results/gate_geometry_cache/..., step 0);
  numbers   base GPT-2 small, layer 7: the numbers 0-12 in the 16 task-context templates of pre-registration 04
            (data/modular_arithmetic_runs/..., step 0 = the base model);
  board     the 64 squares of the torus board in the from-scratch map-forcing model of pre-registration 07 (seed 0,
            step 20,000), at its embedding site blocks.0.hook_resid_pre (results/board_map_forcing_8x8/.../
            node_representations), one point per square. Its SAE / BSF are pre-registration 03 Amendment 2's fits on the
            same model, checkpoint and site (BatchTopK SAE, 1,024 latents; vanilla BSF, 341 blocks of 3; l = 8, seed 0;
            results/featurizers_board/...). No public SAE exists for this model. Drawn in 3-D on the board view of
            plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py (plane of the column centroids + main row
            direction, a rigid projection; camera 50 degrees up, azimuth with the fewest crossing board edges).
Representations, each with a pool of POOL units:
  raw activations  the POOL / 2 residual-stream dimensions that best separate the values (between-value variance /
                   within-value variance), each read in both directions (a raw dimension has no sign preference);
                   a dimension's firing on a prompt = how far above (or below) its mean over the concept's prompts it is,
                   in standard deviations, clipped at 0;
  public SAE       gpt2-small-res-jb (blocks.7.hook_resid_pre = our L7), raw inputs;
  our SAE          pre-registration 08 winner sae_k48_owt;
  our BSF          pre-registration 08 winner bsf3_l16_owt (a block's firing = the L2 norm of its 3 codes).
  For the featurizers the pool is the first POOL units of their pre-registered statistical support for the concept
  (calendar_capture_supports), encoded with each featurizer's own input normaliser.

Ownership (one rule for every representation): each prompt is owned by the pool unit that fires most on it. A unit
owns the values for which it owns at least one prompt. Agreement = for each value, the share of its prompts owned by
the value's most common owner, averaged over values (1 = every prompt of a value goes to the same unit).

Figure (interim-report / Othello_Rules style, no titles):
  A, F: the concept manifold itself (months, numbers 0-12): the prompts in the top-2 PCA of the value centroids,
  coloured by their own value. B-E (months) and G-J (numbers): the same points, each prompt coloured by
  its owner (owners of at least WHOLE_MANIFOLD_FRACTION of the values in dark gray; the others in Okabe-Ito colours
  handed out along the manifold, so neighbouring owners differ). K-O: the same for the board (the manifold coloured by
  board column, board edges in gray), with ownership drawn on the 8 x 8 board laid flat (the torus cut open; owners
  whose squares touch get different colours). P, Q, R: values owned by each owning unit, per representation.
Outputs: figures/exploratory/gpt2_concept_manifold_unit_ownership_L7.{pdf,png} and
         results/exploratory/unit_ownership_of_gpt2_concept_manifolds.json.
Run from the repo root: .venv/bin/python scripts/exploratory/plot_unit_ownership_of_gpt2_concept_manifolds.py
(laptop CPU, under a minute; cached activations and featurizer weights only).
"""

from __future__ import annotations

import colorsys
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "interim_report_figures"))
import interim_figure_style as style  # noqa: E402
from interim_figure_style import plt  # noqa: E402
from src.analysis.featurizer_manifold_metrics import calendar_capture_supports  # noqa: E402
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference  # noqa: E402
from src.featurizers.training import load_featurizer_from_state  # noqa: E402

SITE_INDEX = 7  # blocks.6.hook_resid_post
CONCEPTS = {
    "months": {"path": REPOSITORY_ROOT / "results/gate_geometry_cache/seeds__T-lora16__april_august__seed0/geometry_step00000.npz",
               "key": "month_activations", "cyclic": True,
               "labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
               "row_label": "months"},
    "numbers": {"path": REPOSITORY_ROOT / "data/modular_arithmetic_runs/main__mod13__full__seed0/geometry_step00000.npz",
                "key": "number_activations_task_context", "cyclic": False,
                "labels": [str(n) for n in range(13)], "row_label": "numbers 0–12"},
}
FEATURIZER_STATES = {
    "sae": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__batchtopk_sae__l16__seed0.pt",
    "bsf": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__vanilla_bsf__l16__seed0.pt",
}
BOARD = {"topology": "torus", "seed": 0, "step": 20000, "row_label": "board (torus;\nfrom-scratch model)",
         "nodes": REPOSITORY_ROOT / "results/board_map_forcing_8x8/torus_seed0/node_representations/step_020000.npz",
         "site_key": "site::blocks.0.hook_resid_pre",
         "featurizers": {"sae": REPOSITORY_ROOT / "results/featurizers_board/board_map_forcing_8x8/torus_seed0/featurizer_states/step_020000__sae_batchtopk__l8__fseed0.pt",
                         "bsf": REPOSITORY_ROOT / "results/featurizers_board/board_map_forcing_8x8/torus_seed0/featurizer_states/step_020000__bsf_vanilla__l8__fseed0.pt"}}
REPRESENTATIONS = ["raw", "public_sae", "sae", "bsf"]
REPRESENTATION_LABELS = {"raw": "raw activations\n(residual dimensions)", "public_sae": "public SAE\n(latents)",
                         "sae": "our SAE\n(latents)", "bsf": "our BSF\n(3-dim blocks)"}
REPRESENTATION_SHORT = {"raw": "raw", "public_sae": "public SAE", "sae": "our SAE", "bsf": "our BSF"}
REPRESENTATION_COLORS = {"raw": style.BLACK, "public_sae": style.SKY_BLUE, "sae": style.BLUE, "bsf": style.VERMILLION}
POOL = 16
WHOLE_MANIFOLD_FRACTION = 0.75
WHOLE_MANIFOLD_COLOR = "#4D4D4D"
OUTPUT_FIGURE = REPOSITORY_ROOT / "figures" / "exploratory" / "gpt2_concept_manifold_unit_ownership_L7"
OUTPUT_NUMBERS = REPOSITORY_ROOT / "results" / "exploratory" / "unit_ownership_of_gpt2_concept_manifolds.json"


def load_featurizers(states: dict = FEATURIZER_STATES, with_public_sae: bool = True) -> dict:
    featurizers = {"public_sae": load_pretrained_sae_reference("cpu")} if with_public_sae else {}
    for name, path in states.items():
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(path, weights_only=False), "cpu")
        featurizer.eval()
        featurizers[name] = (featurizer, normalizer)
    return featurizers


def raw_dimension_firing(activations: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """[values, templates, POOL] firing of the POOL signed raw dimensions that best separate the values."""
    flat = activations.reshape(-1, activations.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0) + 1e-9
    separation = activations.mean(axis=1).var(axis=0) / (activations.var(axis=1).mean(axis=0) + 1e-9)
    standardized = (activations - mean) / std
    firing, names = [], []
    for dimension in np.argsort(-separation)[: POOL // 2]:
        for sign, symbol in ((1, "+"), (-1, "−")):
            firing.append(np.maximum(0.0, sign * standardized[:, :, dimension]))
            names.append(f"dimension {dimension} ({symbol})")
    return np.stack(firing, axis=-1), names


def featurizer_firing(featurizer, normalizer, activations: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """[values, templates, POOL] firing (code magnitude) of the featurizer's first POOL support units."""
    values, templates, _ = activations.shape
    codes, _geometric, statistical = calendar_capture_supports(featurizer, normalizer, activations.astype(np.float32))
    units = statistical.selected_units[:POOL]
    firing = np.linalg.norm(codes[:, units, :], axis=-1).reshape(values, templates, len(units))
    return firing, [str(unit) for unit in units]


def ownership(firing: np.ndarray) -> dict:
    owner = firing.argmax(axis=-1)  # [values, templates]
    owned_values = {}
    for value in range(firing.shape[0]):
        for unit in set(owner[value].tolist()):
            owned_values.setdefault(int(unit), set()).add(value)
    agreement = float(np.mean([Counter(owner[value].tolist()).most_common(1)[0][1] / firing.shape[1]
                               for value in range(firing.shape[0])]))
    return {"owner": owner, "owned_values": {unit: sorted(values) for unit, values in owned_values.items()},
            "agreement": agreement}


OWNER_PALETTE = [style.ORANGE, style.BLUE, style.GREEN, style.VERMILLION, style.SKY_BLUE, style.PURPLE, style.YELLOW]


def owner_colors(owned_values: dict, concept: dict) -> dict:
    """Owners of >= WHOLE_MANIFOLD_FRACTION of the values: dark gray. The others: Okabe-Ito colours handed out in the
    order of the centre of the values they own along the manifold, so neighbouring owners get different colours."""
    count = len(concept["labels"])

    def centre(values):
        if concept["cyclic"]:
            return np.angle(np.mean(np.exp(2j * np.pi * np.asarray(values) / count))) % (2 * np.pi)
        return float(np.mean(values))

    partial = sorted((unit for unit, values in owned_values.items() if len(values) < WHOLE_MANIFOLD_FRACTION * count),
                     key=lambda unit: centre(owned_values[unit]))
    colors = {unit: OWNER_PALETTE[index % len(OWNER_PALETTE)] for index, unit in enumerate(partial)}
    colors.update({unit: WHOLE_MANIFOLD_COLOR for unit in owned_values if unit not in colors})
    return colors


def value_colors(concept: dict) -> list:
    """Months: evenly spaced hues round the colour wheel (cyclic). Numbers: viridis, as in the mod-13 figures."""
    count = len(concept["labels"])
    if concept["cyclic"]:
        return [colorsys.hls_to_rgb((0.58 + index / count) % 1.0, 0.50, 0.55) for index in range(count)]
    return [plt.get_cmap("viridis")(index / (count - 1)) for index in range(count)]


def tidy_manifold_axis(axis) -> None:
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.12)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


def draw_concept_manifold_panel(axis, prompts_2d, centroids_2d, concept) -> None:
    """The concept manifold itself: every prompt coloured by its own value, centroids joined in value order."""
    colors = value_colors(concept)
    order = list(range(len(centroids_2d))) + ([0] if concept["cyclic"] else [])
    axis.plot(*centroids_2d[order].T, color=style.GRAY, linewidth=0.6, zorder=1)
    for value in range(prompts_2d.shape[0]):
        axis.scatter(*prompts_2d[value].T, s=4.5, color=colors[value], linewidths=0, zorder=2)
    axis.scatter(*centroids_2d.T, s=12, c=colors, edgecolors="#222222", linewidths=0.5, zorder=3)
    center = centroids_2d.mean(axis=0)
    labelled = range(len(centroids_2d)) if concept["cyclic"] else (0, 3, 6, 12)
    for value in labelled:
        outward = (centroids_2d[value] - center) / np.linalg.norm(centroids_2d[value] - center)
        axis.annotate(concept["labels"][value], centroids_2d[value], xytext=tuple(9.0 * outward),
                      textcoords="offset points", ha="center", va="center", fontsize=4.8, color="#222222", zorder=4)
    tidy_manifold_axis(axis)


def draw_ownership_panel(axis, prompts_2d, centroids_2d, result, concept) -> None:
    order = list(range(len(centroids_2d))) + ([0] if concept["cyclic"] else [])
    axis.plot(*centroids_2d[order].T, color=style.LIGHT_GRAY, linewidth=0.6, zorder=1)
    unit_colors = owner_colors(result["owned_values"], concept)
    for value in range(prompts_2d.shape[0]):
        axis.scatter(*prompts_2d[value].T, s=4.5, c=[unit_colors[int(u)] for u in result["owner"][value]],
                     linewidths=0, zorder=2)
    center = centroids_2d.mean(axis=0)
    landmarks = (0, 3, 6, 9) if concept["cyclic"] else (0, 6, 12)
    for value in landmarks:
        outward = (centroids_2d[value] - center) / np.linalg.norm(centroids_2d[value] - center)
        axis.annotate(concept["labels"][value], centroids_2d[value], xytext=tuple(9.0 * outward),
                      textcoords="offset points", ha="center", va="center", fontsize=5, color="#222222", zorder=3)
    tidy_manifold_axis(axis)


def draw_values_owned_panel(axis, results_for_concept: dict, count: int, value_word: str) -> None:
    jitter = np.random.default_rng(0)
    for position, name in enumerate(REPRESENTATIONS):
        if name not in results_for_concept:
            continue
        sizes = np.array([len(values) for values in results_for_concept[name]["owned_values"].values()])
        axis.scatter(position + jitter.uniform(-0.18, 0.18, len(sizes)), sizes, s=9, color=REPRESENTATION_COLORS[name],
                     linewidths=0, alpha=0.85, zorder=3)
    axis.axhline(count, color=style.GRAY, linestyle="--", linewidth=0.7, zorder=1)
    axis.set_xticks(range(len(REPRESENTATIONS)))
    axis.set_xticklabels([REPRESENTATION_SHORT[name] if name in results_for_concept else "" for name in REPRESENTATIONS],
                         rotation=30, ha="right", rotation_mode="anchor")
    for tick, name in zip(axis.get_xticklabels(), REPRESENTATIONS):
        tick.set_color(REPRESENTATION_COLORS[name])
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="x", visible=False)
    axis.set_ylim(0, count * 1.08)
    axis.set_yticks([1, count // 2, count])
    axis.set_ylabel(f"{value_word} owned\nper unit")


def board_owner_colors(owner_by_square: np.ndarray, edges: np.ndarray) -> dict:
    """Owner colours on the board: owners whose squares touch (share a board edge) get different Okabe-Ito colours
    (greedy colouring, largest region first); owners of >= WHOLE_MANIFOLD_FRACTION of the squares stay dark gray."""
    owners = sorted(set(owner_by_square.tolist()), key=lambda unit: -(owner_by_square == unit).sum())
    touching = {unit: set() for unit in owners}
    for first, second in edges:
        a, b = int(owner_by_square[first]), int(owner_by_square[second])
        if a != b:
            touching[a].add(b)
            touching[b].add(a)
    colors = {}
    for unit in owners:
        if (owner_by_square == unit).sum() >= WHOLE_MANIFOLD_FRACTION * len(owner_by_square):
            colors[unit] = WHOLE_MANIFOLD_COLOR
            continue
        used = {colors[other] for other in touching[unit] if other in colors}
        colors[unit] = next((c for c in OWNER_PALETTE if c not in used), OWNER_PALETTE[len(colors) % len(OWNER_PALETTE)])
    return colors


def draw_flat_board(axis, square_colors, owner_by_square) -> None:
    """The 8 x 8 board laid flat (row 1 at the top, column 1 at the left), each square in its owner's colour, with a
    dark line between neighbouring squares that belong to different units (the outline of each unit's region)."""
    for square, color in enumerate(square_colors):
        row, column = divmod(square, 8)
        axis.add_patch(plt.Rectangle((column, 7 - row), 1, 1, facecolor=color, edgecolor="white", linewidth=0.4))
    for square in range(64):
        row, column = divmod(square, 8)
        if column < 7 and owner_by_square[square] != owner_by_square[square + 1]:
            axis.plot([column + 1, column + 1], [7 - row, 8 - row], color="#222222", linewidth=0.9, solid_capstyle="butt")
        if row < 7 and owner_by_square[square] != owner_by_square[square + 8]:
            axis.plot([column, column + 1], [7 - row, 7 - row], color="#222222", linewidth=0.9, solid_capstyle="butt")
    axis.add_patch(plt.Rectangle((0, 0), 8, 8, facecolor="none", edgecolor="#222222", linewidth=0.9))
    axis.set_xlim(-0.3, 8.3)
    axis.set_ylim(-0.3, 8.3)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)


def board_view():
    """board_view_basis and clearest_camera from the GPT-2 board figure script (same 3-D view as there)."""
    import importlib.util
    path = REPOSITORY_ROOT / "scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py"
    spec = importlib.util.spec_from_file_location("gpt2_board_figure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.board_view_basis, module.clearest_camera


def draw_board_points(axis, points, edges, colors, camera) -> None:
    for first, second in edges:
        axis.plot(*points[[first, second]].T, color="#C8C8C8", linewidth=0.35, zorder=1)
    axis.scatter(*points.T, c=colors, s=7, edgecolors="white", linewidths=0.25, depthshade=False, zorder=2)
    axis.view_init(elev=camera[0], azim=camera[1])
    axis.set_proj_type("ortho")
    axis.set_box_aspect(np.ptp(points, axis=0), zoom=1.25)
    axis.set_axis_off()


def calendar_row(figure, maps, row, concept_name, concept, featurizers, numbers_out) -> dict:
    activations = np.load(concept["path"])[concept["key"]][SITE_INDEX].astype(np.float64)  # [values, templates, 768]
    centroids = activations.mean(axis=1)
    mean = centroids.mean(axis=0)
    basis = np.linalg.svd(centroids - mean, full_matrices=False)[2][:2]
    centroids_2d, prompts_2d = (centroids - mean) @ basis.T, (activations - mean) @ basis.T
    manifold_axis = figure.add_subplot(maps[row, 0])
    draw_concept_manifold_panel(manifold_axis, prompts_2d, centroids_2d, concept)
    manifold_axis.set_ylabel(concept["row_label"], fontweight="bold", fontsize=6.5, labelpad=4)
    style.panel_label(manifold_axis, PANEL_LETTERS[row * 5], x_offset=0.0, y_offset=0.98)
    results = {}
    for column, name in enumerate(REPRESENTATIONS, start=1):
        firing, unit_names = (raw_dimension_firing(activations) if name == "raw"
                              else featurizer_firing(*featurizers[name], activations))
        result = ownership(firing)
        results[name] = result
        axis = figure.add_subplot(maps[row, column])
        draw_ownership_panel(axis, prompts_2d, centroids_2d, result, concept)
        style.panel_label(axis, PANEL_LETTERS[row * 5 + column], x_offset=0.0, y_offset=0.98)
        report(concept_name, name, result, unit_names, concept["labels"], numbers_out)
    return results


def board_row(figure, maps, row, numbers_out) -> dict:
    from src.data.board_topologies import list_undirected_edges
    view_basis, clearest_camera = board_view()
    nodes = np.load(BOARD["nodes"])[BOARD["site_key"]].astype(np.float64)  # [64, d], square index = row * 8 + column
    activations = nodes[:, None, :]  # one point per square
    centred = nodes - nodes.mean(axis=0)
    points = centred @ view_basis(centred).T
    edges = np.array(list_undirected_edges(BOARD["topology"], 8))
    camera = clearest_camera(points, edges)
    labels = [f"row {r + 1}, column {c + 1}" for r in range(8) for c in range(8)]
    concept = {"labels": labels, "cyclic": False}
    column_colors = [plt.get_cmap("viridis")(c / 7) for c in np.arange(64) % 8]
    featurizers = load_featurizers(BOARD["featurizers"], with_public_sae=False)

    def board_axis(column):
        cell = maps[row, column]
        return figure.add_subplot(cell, projection="3d")

    manifold_axis = board_axis(0)
    draw_board_points(manifold_axis, points, edges, column_colors, camera)
    manifold_axis.text2D(-0.08, 0.5, BOARD["row_label"], transform=manifold_axis.transAxes, rotation=90, ha="center",
                         va="center", fontsize=6.5, fontweight="bold")
    manifold_axis.text2D(0.5, -0.04, "the concept manifold (3-D view;\ncolour = board column)", transform=manifold_axis.transAxes,
                         ha="center", va="top", fontsize=6, fontweight="bold")
    manifold_axis.text2D(0.0, 0.98, f"{PANEL_LETTERS[row * 5]}.", transform=manifold_axis.transAxes, fontsize=8,
                         fontweight="bold", ha="left", va="bottom", color="#111111")
    results = {}
    for column, name in enumerate(REPRESENTATIONS, start=1):
        if name == "public_sae":
            axis = figure.add_subplot(maps[row, column])
            axis.set_axis_off()
            axis.text(0.5, 0.5, "no public SAE\nfor this model", ha="center", va="center", fontsize=5.5, color="#444444",
                      transform=axis.transAxes)
        else:
            firing, unit_names = (raw_dimension_firing(activations) if name == "raw"
                                  else featurizer_firing(*featurizers[name], activations))
            result = ownership(firing)
            results[name] = result
            colors_by_unit = board_owner_colors(result["owner"][:, 0], edges)
            axis = figure.add_subplot(maps[row, column])
            draw_flat_board(axis, [colors_by_unit[int(u)] for u in result["owner"][:, 0]], result["owner"][:, 0])
            report("board", name, result, unit_names, labels, numbers_out)
        axis.text(0.5, -0.04, REPRESENTATION_LABELS[name], transform=axis.transAxes, ha="center", va="top",
                  fontsize=6, fontweight="bold", color=REPRESENTATION_COLORS[name])
        axis.text(0.0, 0.98, f"{PANEL_LETTERS[row * 5 + column]}.", transform=axis.transAxes, fontsize=8,
                  fontweight="bold", ha="left", va="bottom", color="#111111")
    return results


def report(concept_name, name, result, unit_names, labels, numbers_out) -> None:
    sizes = sorted((len(v) for v in result["owned_values"].values()), reverse=True)
    print(f"{concept_name:8s} {name:10s} owners {len(result['owned_values']):2d}, values owned {sizes}, "
          f"agreement {result['agreement']:.2f}")
    numbers_out.setdefault(concept_name, {})[name] = {
        "owners": {unit_names[unit]: [labels[v] for v in values] for unit, values in result["owned_values"].items()},
        "agreement": result["agreement"]}


PANEL_LETTERS = "ABCDEFGHIJKLMNOPQR"


def main() -> None:
    style.apply_style()
    featurizers = load_featurizers()
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 6.1))
    maps = figure.add_gridspec(3, 5, left=0.05, right=0.995, top=0.99, bottom=0.30, wspace=0.06, hspace=0.06)
    summaries = figure.add_gridspec(1, 3, left=0.08, right=0.995, top=0.205, bottom=0.04, wspace=0.42)
    numbers_out = {}
    all_results = {}
    for row, (concept_name, concept) in enumerate(CONCEPTS.items()):
        all_results[concept_name] = calendar_row(figure, maps, row, concept_name, concept, featurizers, numbers_out)
    all_results["board"] = board_row(figure, maps, 2, numbers_out)

    for index, (concept_name, count, word) in enumerate((("months", 12, "months"), ("numbers", 13, "numbers"),
                                                         ("board", 64, "squares"))):
        summary_axis = figure.add_subplot(summaries[0, index])
        draw_values_owned_panel(summary_axis, all_results[concept_name], count, word)
        style.panel_label(summary_axis, PANEL_LETTERS[15 + index], x_offset=-0.30, y_offset=1.04)

    figure.legend(handles=[
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.2, color=OWNER_PALETTE[index], label=label)
        for index, label in ((0, ""), (1, ""), (2, "point colour = the unit that fires most on it"))] + [
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.2, color=WHOLE_MANIFOLD_COLOR,
                   label=f"unit owning ≥ {int(WHOLE_MANIFOLD_FRACTION * 100)}% of the values")],
        loc="center", bbox_to_anchor=(0.53, 0.245), ncol=4, columnspacing=0.2, handletextpad=0.1)

    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    OUTPUT_NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_NUMBERS.write_text(json.dumps({"settings": {"pool": POOL, "whole_manifold_fraction": WHOLE_MANIFOLD_FRACTION,
                                                       "board": {k: str(v) for k, v in BOARD.items()}},
                                          "concepts": numbers_out}, indent=1))
    print("saved", OUTPUT_FIGURE.with_suffix(".pdf"), "and", OUTPUT_NUMBERS)


if __name__ == "__main__":
    main()
