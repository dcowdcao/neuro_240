"""EXPLORATORY (not pre-registered): GPT-2 small layer-7 concept geometry before and after LoRA / full fine-tuning.

Styled like the interim-report figures (scripts/interim_report_figures/interim_figure_style.py, which follows the
Othello_Rules reference PDF). Raw activations at blocks.6.hook_resid_post (site index 7), seed 0, read from the
cached activation files; no new runs.

Figures (each saved as .pdf and 300-dpi .png in figures/exploratory/):
  gpt2_calendar_swap_pca_before_after_L7_seed0
      A: April<->August, LoRA-4/16/64, full FT and the real-calendar control, at each run's analysis step (best
         step). Top row: in the base model's top-2 PCA plane (the plane the swap score S is measured in), base model
         hollow, fine-tuned filled, arrows for the swapped pair. Bottom row: the fine-tuned model's own top-2 PCA
         (Procrustes-aligned to the base plane).
      B: July<->August (LoRA-16) and Tuesday<->Friday (LoRA-16), the same two views.
      Inputs: results/gate_geometry_cache/seeds__<condition>__<arm>__seed0/geometry_step<NNNNN>.npz
  gpt2_mod13_number_arc_pca_L7_seed0
      A: numbers 0-12 (task-context prompts) at steps 0, 300, 3000, own top-2 PCA (Procrustes-aligned to step 0).
      B: angle the arc 0 -> 12 sweeps in the top-2 PCA plane (360 = closed loop), all 46 checkpoints.
      C: full-space distance between 0 and 12 divided by the mean distance between neighbours n, n+1 (1 = closed).
      Inputs: data/modular_arithmetic_runs/main__<arm>__<method>__seed<k>/geometry_step<NNNNN>.npz
  gpt2_boards_square_map_pca_L7_step3000_seed0
      The 64 square representations (walk context) of pre-registration 10's GPT-2 models at step 3000, top-2 PCA,
      LoRA-16 and full FT; own-board RSA from results/board_lora_decision/decision.json.
      Inputs: data/board_lora_runs/lean__<board>__<method>__seed0/geometry_step03000.npz

Run from the repo root: .venv/bin/python scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "interim_report_figures"))
import interim_figure_style as style  # noqa: E402
from interim_figure_style import plt  # noqa: E402
from src.data.board_topologies import list_seam_crossing_edges, list_undirected_edges  # noqa: E402

OUTPUT_DIRECTORY = REPOSITORY_ROOT / "figures" / "exploratory"
SITE_INDEX = 7  # blocks.6.hook_resid_post
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FIRST_OF_PAIR_COLOR = style.ORANGE    # April / July / Tuesday, as April in the interim calendar figure
SECOND_OF_PAIR_COLOR = style.PURPLE   # August / August / Friday
CONTROL_COLOR = style.GRAY


def save_figure(figure, name: str) -> Path:
    """Same output settings as interim_figure_style.save_figure, into figures/exploratory/."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIRECTORY / f"{name}.pdf"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUTPUT_DIRECTORY / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return pdf_path


def value_centroids(npz_path: Path, key: str) -> np.ndarray:
    activations = np.load(npz_path)[key][SITE_INDEX].astype(np.float64)
    if activations.ndim == 3:  # (values, templates, width) -> mean over templates
        activations = activations.mean(axis=1)
    return activations - activations.mean(axis=0)


def top2_basis(points: np.ndarray) -> np.ndarray:
    return np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][:2]


def own_pca_aligned_to(points: np.ndarray, reference_2d: np.ndarray) -> np.ndarray:
    projected = (points - points.mean(axis=0)) @ top2_basis(points).T
    rotation, _ = orthogonal_procrustes(projected, reference_2d - reference_2d.mean(axis=0))
    return projected @ rotation


def cyclic_rsa(centroids: np.ndarray) -> float:
    n = len(centroids)
    distances = np.linalg.norm(centroids[:, None] - centroids[None], axis=-1)
    i, j = np.triu_indices(n, 1)
    return float(spearmanr(distances[i, j], np.minimum(j - i, n - (j - i)))[0])


def tidy_map_axis(axis, margin: float = 0.14) -> None:
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(margin)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


def note_below(axis, text: str, y: float = -0.03) -> None:
    axis.text(0.5, y, text, transform=axis.transAxes, ha="center", va="top", fontsize=4.8, color="#555555")


def corner_note(axis, text: str) -> None:
    axis.text(0.03, 0.03, text, transform=axis.transAxes, ha="left", va="bottom", fontsize=4.8, color="#555555")


# ===================================================================================================== 1. calendar
APRIL_AUGUST_RUNS = [  # (method key for colours/labels, cache directory, analysis step of seed 0)
    ("lora4", "seeds__T-lora4__april_august__seed0", 300),
    ("lora16", "seeds__T-lora16__april_august__seed0", 200),
    ("lora64", "seeds__T-lora64__april_august__seed0", 500),
    ("full", "seeds__T-full__april_august__seed0", 700),
    ("control", "seeds__NC-true-full__months__seed0", 700),
]
OTHER_PAIR_RUNS = [  # (title, cache directory, analysis step, concept, pair indices)
    ("July↔August, LoRA-16", "seeds__T-lora16__july_august__seed0", 200, "months", (6, 7)),
    ("Tuesday↔Friday, LoRA-16", "seeds__T-lora16__tuesday_friday__seed0", 500, "days", (1, 4)),
]


def draw_calendar_ring(axis, positions, names, pair, base_positions=None) -> None:
    """Gray ring in REAL calendar order through the fine-tuned positions; the swapped pair in orange / purple.
    With base_positions: base model as hollow light-gray rings on a dotted ring, arrows base -> fine-tuned for the pair."""
    pair_colors = {pair[0]: FIRST_OF_PAIR_COLOR, pair[1]: SECOND_OF_PAIR_COLOR}
    closed = lambda p: np.vstack([p, p[:1]])  # noqa: E731
    if base_positions is not None:
        axis.plot(*closed(base_positions).T, color=style.LIGHT_GRAY, linewidth=0.6, linestyle=":", zorder=1)
        for index in range(len(names)):
            axis.scatter(*base_positions[index], s=9, facecolors="white", edgecolors=pair_colors.get(index, style.LIGHT_GRAY),
                         linewidths=0.7, zorder=2)
    axis.plot(*closed(positions).T, color=style.GRAY, linewidth=0.6, zorder=2)
    for index in range(len(names)):
        color = pair_colors.get(index)
        axis.scatter(*positions[index], s=12 if color else 7, color=color or "#444444", linewidths=0, zorder=4)
        if color is not None and base_positions is not None:
            axis.annotate("", xy=positions[index], xytext=base_positions[index], zorder=5,
                          arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.8, shrinkA=2.0, shrinkB=1.8,
                                          mutation_scale=5))
    center = positions.mean(axis=0)
    data_range = np.ptp(positions, axis=0).max()
    pair_is_crowded = np.linalg.norm(positions[pair[0]] - positions[pair[1]]) < 0.15 * data_range
    left_member = pair[0] if positions[pair[0], 0] <= positions[pair[1], 0] else pair[1]
    for index, name in enumerate(names):
        outward = positions[index] - center
        outward = outward / (np.linalg.norm(outward) + 1e-9)
        color = pair_colors.get(index)
        offset, horizontal_alignment = tuple(5.5 * outward), "center"
        if color is not None and pair_is_crowded:  # put the two swapped labels on opposite sides
            offset, horizontal_alignment = ((-4.5, 0.0), "right") if index == left_member else ((4.5, 0.0), "left")
        axis.annotate(name, positions[index], xytext=offset, textcoords="offset points", ha=horizontal_alignment,
                      va="center", fontsize=4.3 if color is None else 4.8, color=color or style.GRAY,
                      fontweight="bold" if color else "normal", zorder=6)
    tidy_map_axis(axis, margin=0.20)


def calendar_views(cache_directory: str, step: int, concept: str):
    key = "month_activations" if concept == "months" else "day_activations"
    run_directory = REPOSITORY_ROOT / "results" / "gate_geometry_cache" / cache_directory
    base = value_centroids(run_directory / "geometry_step00000.npz", key)
    tuned = value_centroids(run_directory / f"geometry_step{step:05d}.npz", key)
    basis = top2_basis(base)
    base_2d = base @ basis.T
    return base, tuned, base_2d, tuned @ basis.T, own_pca_aligned_to(tuned, base_2d)


def make_calendar_figure() -> Path:
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 4.75))
    grid_a = figure.add_gridspec(2, 5, left=0.085, right=0.995, top=0.915, bottom=0.445, wspace=0.08, hspace=0.06)
    grid_b = figure.add_gridspec(1, 4, left=0.085, right=0.995, top=0.265, bottom=0.045, wspace=0.08)
    row_labels = ("in the base model's\nPCA plane (where S\nis measured)", "fine-tuned model's\nown top-2 PCA")
    for column, (method, cache_directory, step) in enumerate(APRIL_AUGUST_RUNS):
        base, tuned, base_2d, tuned_in_base_plane, tuned_own = calendar_views(cache_directory, step, "months")
        top_axis, bottom_axis = figure.add_subplot(grid_a[0, column]), figure.add_subplot(grid_a[1, column])
        draw_calendar_ring(top_axis, tuned_in_base_plane, MONTHS, (3, 7), base_positions=base_2d)
        draw_calendar_ring(bottom_axis, tuned_own, MONTHS, (3, 7))
        title = style.METHOD_LABELS[method] if method != "control" else "real-calendar control"
        top_axis.set_title(title, color=style.METHOD_COLORS[method] if method != "control" else "#444444",
                           fontweight="bold", pad=9)
        top_axis.text(0.5, 1.01, f"full FT, step {step}" if method == "control" else f"step {step}",
                      transform=top_axis.transAxes, ha="center", va="bottom", fontsize=4.8, color="#555555")
        note_below(bottom_axis, f"cyclic RSA {cyclic_rsa(tuned):.2f} (base model {cyclic_rsa(base):.2f})")
        if column == 0:
            style.panel_label(top_axis, "A", x_offset=-0.36, y_offset=1.09)
            top_axis.text(0.0, 1.21, "April↔August swap (seed 0, layer 7, raw activations, analysis step)",
                          transform=top_axis.transAxes, ha="left", va="bottom", fontsize=5.5, color="#555555")
            for axis, label in zip((top_axis, bottom_axis), row_labels):
                axis.set_ylabel(label, fontsize=5.2, labelpad=9)

    for pair_index, (title, cache_directory, step, concept, pair) in enumerate(OTHER_PAIR_RUNS):
        names = MONTHS if concept == "months" else DAYS
        base, tuned, base_2d, tuned_in_base_plane, tuned_own = calendar_views(cache_directory, step, concept)
        base_plane_axis = figure.add_subplot(grid_b[0, 2 * pair_index])
        own_axis = figure.add_subplot(grid_b[0, 2 * pair_index + 1])
        draw_calendar_ring(base_plane_axis, tuned_in_base_plane, names, pair, base_positions=base_2d)
        draw_calendar_ring(own_axis, tuned_own, names, pair)
        base_plane_axis.set_title(f"{title}, step {step}\nin the base model's PCA plane", pad=3, color="#222222", fontsize=6)
        own_axis.set_title(f"{title}, step {step}\nfine-tuned model's own top-2 PCA", pad=3, color="#222222", fontsize=6)
        note_below(own_axis, f"cyclic RSA {cyclic_rsa(tuned):.2f} (base model {cyclic_rsa(base):.2f})")
        if pair_index == 0:
            style.panel_label(base_plane_axis, "B", x_offset=-0.17, y_offset=1.13)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle=":", color=style.LIGHT_GRAY, markersize=3.0, markerfacecolor="white",
                   markeredgecolor=style.LIGHT_GRAY, markeredgewidth=0.7, label="base model"),
        plt.Line2D([], [], marker="o", linestyle="-", color=style.GRAY, markersize=2.6, markerfacecolor="#444444",
                   markeredgewidth=0, label="fine-tuned (ring joins the REAL calendar order)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=FIRST_OF_PAIR_COLOR, label="April / July / Tuesday"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=SECOND_OF_PAIR_COLOR, label="August / Friday"),
    ]
    figure.legend(handles=legend_handles, loc="center", bbox_to_anchor=(0.53, 0.37), ncol=4, columnspacing=1.6,
                  handletextpad=0.4)
    return save_figure(figure, "gpt2_calendar_swap_pca_before_after_L7_seed0")


# ===================================================================================================== 2. mod 13
MOD13_PICTURE_RUNS = [("lora16", "main__mod13__lora16__seed0", "mod 13\nLoRA-16"),
                      ("lora64", "main__mod13__lora64__seed0", "mod 13\nLoRA-64"),
                      ("full", "main__mod13__full__seed0", "mod 13\nfull FT"),
                      ("control", "main__plain_addition__full__seed0", "plain addition (control)\nfull FT"),
                      ("control", "main__scrambled_table__full__seed0", "scrambled table (control)\nfull FT")]
MOD13_PICTURE_STEPS = (0, 300, 3000)
MOD13_ARM_STYLE = {"mod13": (style.GREEN, "-", "mod 13 (12 runs: LoRA-4/16/64, full FT)"),
                   "plain_addition": (style.ORANGE, "--", "plain addition (4 runs)"),
                   "scrambled_table": (style.GRAY, ":", "scrambled table (4 runs)")}
NUMBER_KEY = "number_activations_task_context"


# Full-space wrap ratio |c12 - c0| / mean |c(n+6) - c(n)|: an evenly spaced ring gives chord(1)/chord(6), a straight
# evenly spaced line 12/6 = 2, and points all equally far apart 1. (|c12 - c0| / mean neighbour step cannot tell a ring
# from equally spaced points: both give about 1.)
IDEAL_RING_WRAP_RATIO = float(np.sin(np.pi / 13) / np.sin(6 * np.pi / 13))


def number_arc_measures(centroids: np.ndarray) -> tuple[float, float]:
    """(angle in degrees swept 0 -> 12 around the centre of the top-2 PCA plane, full-space wrap ratio)."""
    projected = centroids @ top2_basis(centroids).T
    angles = np.unwrap(np.arctan2(*(projected - projected.mean(axis=0)).T[::-1]))
    six_apart = np.mean([np.linalg.norm(centroids[n + 6] - centroids[n]) for n in range(7)])
    return float(abs(angles[-1] - angles[0]) * 180 / np.pi), float(np.linalg.norm(centroids[12] - centroids[0]) / six_apart)


def load_arc_measures_over_training():
    """measures[arm] = (steps, arc_angle (runs x steps), closure_ratio (runs x steps)) over all checkpoints."""
    measures = {}
    for arm in MOD13_ARM_STYLE:
        angle_rows, ratio_rows, shared_steps = [], [], None
        for run_directory in sorted(glob.glob(str(REPOSITORY_ROOT / "data" / "modular_arithmetic_runs" / f"main__{arm}__*"))):
            paths = sorted(Path(run_directory).glob("geometry_step*.npz"))
            steps = [int(path.stem.split("step")[1]) for path in paths]
            assert shared_steps is None or steps == shared_steps, run_directory
            shared_steps = steps
            values = [number_arc_measures(value_centroids(path, NUMBER_KEY)) for path in paths]
            angle_rows.append([v[0] for v in values])
            ratio_rows.append([v[1] for v in values])
        measures[arm] = (np.array(shared_steps), np.array(angle_rows), np.array(ratio_rows))
    return measures


def format_step_axis(axis) -> None:
    """As in the interim mod-13 figure: symlog x axis, linear to step 10."""
    axis.set_xscale("symlog", linthresh=10, linscale=0.35)
    axis.set_xlim(0, 3000)
    axis.set_xticks([0, 10, 100, 1000, 3000])
    axis.set_xticklabels(["0", "10", "100", "1,000", "3,000"])
    axis.minorticks_off()
    axis.set_xlabel("training step")


def draw_number_arc(axis, positions) -> None:
    numbers = np.arange(13)
    axis.plot(positions[[12, 0], 0], positions[[12, 0], 1], color=style.VERMILLION, linewidth=0.7, linestyle=":", zorder=1)
    axis.plot(positions[:, 0], positions[:, 1], color=style.GRAY, linewidth=0.6, zorder=2)
    axis.scatter(positions[:, 0], positions[:, 1], c=numbers, cmap="viridis", s=11, edgecolors="white", linewidths=0.3, zorder=3)
    center = positions.mean(axis=0)
    for number in (0, 6, 12):
        outward = positions[number] - center
        outward = outward / (np.linalg.norm(outward) + 1e-9)
        axis.annotate(str(number), positions[number], xytext=tuple(6.0 * outward), textcoords="offset points",
                      ha="center", va="center", fontsize=5, color="#222222", zorder=4)
    tidy_map_axis(axis, margin=0.16)


def make_mod13_figure() -> Path:
    measures = load_arc_measures_over_training()
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 6.0))
    grid_a = figure.add_gridspec(3, 5, left=0.075, right=0.93, top=0.935, bottom=0.40, wspace=0.08, hspace=0.12)
    grid_bc = figure.add_gridspec(1, 2, left=0.10, right=0.995, top=0.285, bottom=0.095, wspace=0.32)

    scatter_for_colorbar = None
    for column, (method, run_name, title) in enumerate(MOD13_PICTURE_RUNS):
        run_directory = REPOSITORY_ROOT / "data" / "modular_arithmetic_runs" / run_name
        reference = None
        for row, step in enumerate(MOD13_PICTURE_STEPS):
            axis = figure.add_subplot(grid_a[row, column])
            centroids = value_centroids(run_directory / f"geometry_step{step:05d}.npz", NUMBER_KEY)
            positions = centroids @ top2_basis(centroids).T if reference is None else own_pca_aligned_to(centroids, reference)
            reference = positions if reference is None else reference
            draw_number_arc(axis, positions)
            arc_angle, closure_ratio = number_arc_measures(centroids)
            corner_note(axis, f"arc {arc_angle:.0f}°")
            if row == 0:
                axis.set_title(title, pad=3, fontweight="bold", fontsize=6,
                               color=style.METHOD_COLORS[method] if method != "control" else "#444444")
            if column == 0:
                axis.set_ylabel(f"step {step:,}", fontsize=6)
                if row == 0:
                    style.panel_label(axis, "A", x_offset=-0.30, y_offset=1.17)
            scatter_for_colorbar = axis.collections[-1]
    colorbar_axis = figure.add_axes([0.945, 0.56, 0.008, 0.25])
    colorbar = figure.colorbar(scatter_for_colorbar, cax=colorbar_axis, ticks=[0, 12])
    colorbar.set_label("number", labelpad=-2)
    colorbar.outline.set_visible(False)
    figure.text(0.075, 0.355, "A: numbers 0–12 at layer 7 (task-context prompts, seed 0), own top-2 PCA per step aligned "
                "to step 0; gray line joins n to n+1, red dotted line is the 12 → 0 wrap a ring would close.\n"
                "B, C: all 46 checkpoints of all 20 runs; lines are medians, bands the range over runs.",
                ha="left", va="center", fontsize=5.3, color="#555555", linespacing=1.5)

    angle_axis = figure.add_subplot(grid_bc[0, 0])
    ratio_axis = figure.add_subplot(grid_bc[0, 1])
    for arm, (color, linestyle, label) in MOD13_ARM_STYLE.items():
        steps, angles, ratios = measures[arm]
        for axis, values in ((angle_axis, angles), (ratio_axis, ratios)):
            axis.fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2, linewidth=0)
            axis.plot(steps, np.median(values, axis=0), color=color, linestyle=linestyle, label=label)
    for axis in (angle_axis, ratio_axis):
        format_step_axis(axis)
    angle_axis.axhline(360, color=style.GRAY, linestyle="--", linewidth=0.7, zorder=1)
    angle_axis.text(0.02, 360, "closed loop", transform=angle_axis.get_yaxis_transform(), fontsize=5, color=style.GRAY,
                    ha="left", va="top")
    angle_axis.set_ylim(150, 380)
    angle_axis.set_ylabel("angle swept 0 → 12\nin top-2 PCA (°)")
    for reference, text in ((2.0, "evenly spaced line"), (1.0, "all numbers equally far apart"),
                            (IDEAL_RING_WRAP_RATIO, "evenly spaced ring")):
        ratio_axis.axhline(reference, color=style.GRAY, linestyle="--", linewidth=0.7, zorder=1)
        ratio_axis.text(0.02, reference, text, transform=ratio_axis.get_yaxis_transform(), fontsize=5,
                        color=style.GRAY, ha="left", va="bottom")
    ratio_axis.set_ylim(0, 2.3)
    ratio_axis.set_ylabel("full space: |12 − 0| ÷ mean\ndistance of numbers 6 apart")
    style.panel_label(angle_axis, "B", x_offset=-0.22, y_offset=1.06)
    style.panel_label(ratio_axis, "C", x_offset=-0.22, y_offset=1.06)
    figure.legend(*angle_axis.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.54, 0.010), ncol=3,
                  columnspacing=1.6)

    for arm, (steps, angles, ratios) in measures.items():
        for target in (0, 300, 3000):
            index = list(steps).index(target)
            print(f"{arm:16s} step {target:5d}: arc {angles[:, index].mean():6.1f} [{angles[:, index].min():.0f}, "
                  f"{angles[:, index].max():.0f}]  wrap ratio {ratios[:, index].mean():.2f} "
                  f"[{ratios[:, index].min():.2f}, {ratios[:, index].max():.2f}]")
    return save_figure(figure, "gpt2_mod13_number_arc_pca_L7_seed0")


# ===================================================================================================== 3. boards
BOARD_ORDER = ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]  # as in the interim board figure


def make_boards_figure() -> Path:
    decision = json.loads((REPOSITORY_ROOT / "results" / "board_lora_decision" / "decision.json").read_text())
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 3.15))
    grid = figure.add_gridspec(2, 5, left=0.065, right=0.93, top=0.90, bottom=0.15, wspace=0.12, hspace=0.30)
    scatter = None
    for row, method in enumerate(("lora16", "full")):
        for column, board in enumerate(BOARD_ORDER):
            axis = figure.add_subplot(grid[row, column])
            activations = np.load(REPOSITORY_ROOT / "data" / "board_lora_runs" / f"lean__{board}__{method}__seed0" /
                                  "geometry_step03000.npz")["square_walk_context"][SITE_INDEX].astype(np.float64)
            positions = (activations - activations.mean(axis=0)) @ top2_basis(activations).T
            seam_edges = set(list_seam_crossing_edges(board, 8))
            for first_square, second_square in list_undirected_edges(board, 8):
                is_seam = (first_square, second_square) in seam_edges
                axis.plot(positions[[first_square, second_square], 0], positions[[first_square, second_square], 1],
                          color=style.VERMILLION if is_seam else "#B5B5B5", linewidth=0.45 if is_seam else 0.35,
                          alpha=0.85 if is_seam else 1.0, zorder=1)
            scatter = axis.scatter(positions[:, 0], positions[:, 1], c=np.arange(64) % 8, cmap="viridis", s=7,
                                   edgecolors="white", linewidths=0.25, zorder=2)
            tidy_map_axis(axis, margin=0.08)
            rho = decision["models"][f"lean__{board}__{method}__seed0"]["q1"]["final_primary_site_statistics"]["global"]["rho_by_candidate"]
            best_other = max((value, name) for name, value in rho.items() if name != board)
            note_below(axis, f"own-board ρ {rho[board]:.2f}\nbest other {best_other[0]:.2f} ({style.TOPOLOGY_LABELS[best_other[1]]})")
            if row == 1:
                axis.set_xlabel(style.TOPOLOGY_LABELS[board], labelpad=16, fontweight="bold",
                                color=style.TOPOLOGY_COLORS[board] if board != "flat_grid" else "#444444")
            if column == 0:
                axis.set_ylabel(f"GPT-2 {style.METHOD_LABELS[method]}", fontweight="bold", color=style.METHOD_COLORS[method])
                if row == 0:
                    style.panel_label(axis, "A", x_offset=-0.12, y_offset=1.03)
                    axis.text(0.5, 1.03, "GPT-2 small fine-tuned on board walks (pre-registration 10), seed 0: 64 square "
                              "representations at layer 7, step 3,000, top-2 PCA", transform=axis.transAxes, ha="left",
                              va="bottom", fontsize=5.5, color="#555555")
    colorbar_axis = figure.add_axes([0.945, 0.42, 0.008, 0.30])
    colorbar = figure.colorbar(scatter, cax=colorbar_axis, ticks=[0, 7])
    colorbar.ax.set_yticklabels(["1", "8"])
    colorbar.set_label("board column", labelpad=-2)
    colorbar.outline.set_visible(False)
    figure.legend(handles=[plt.Line2D([], [], color="#B5B5B5", linewidth=0.8, label="board edge"),
                           plt.Line2D([], [], color=style.VERMILLION, linewidth=0.8, label="seam edge (exists only because of the gluing)")],
                  loc="center", bbox_to_anchor=(0.5, -0.02), ncol=2, columnspacing=1.6)
    return save_figure(figure, "gpt2_boards_square_map_pca_L7_step3000_seed0")


def main() -> None:
    style.apply_style()
    for make in (make_calendar_figure, make_mod13_figure, make_boards_figure):
        print("saved", make())


if __name__ == "__main__":
    main()
