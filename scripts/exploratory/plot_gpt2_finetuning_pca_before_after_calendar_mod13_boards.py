"""PCA panels of GPT-2 small layer-7 concept geometry before and after LoRA / full fine-tuning.

Three sheets, all from cached raw activations at blocks.6.hook_resid_post (site index 7), seed 0:
  1. calendar swap: months / days centroids at step 0, then the analysis step (best step) shown both in the
     step-0 PCA plane (the plane the swap score S is measured in) and in its own top-2 PCA (Procrustes-aligned).
  2. mod 13: number centroids 0..12 at steps 0, 300, 3000 in their own top-2 PCA (Procrustes-aligned to step 0).
  3. boards on GPT-2 (pre-reg 10): the 64 square representations at step 3000, own top-2 PCA, coloured by column,
     with the own board's edges drawn (seam edges in red).
Run from the repo root: .venv/bin/python scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py
EXPLORATORY (not pre-registered). Output: figures/exploratory/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import orthogonal_procrustes

REPO = Path.cwd()
sys.path.insert(0, str(REPO))
from src.data.board_topologies import list_seam_crossing_edges, list_undirected_edges  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "figures/exploratory"
SITE = 7
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def centroids(path, key):
    x = np.load(path)[key][SITE].astype(np.float64)
    if x.ndim == 3:
        x = x.mean(1)
    return x - x.mean(0)


def pca_basis(x):
    return np.linalg.svd(x - x.mean(0), full_matrices=False)[2][:2]


def own_pca_aligned(x, ref2d):
    p = (x - x.mean(0)) @ pca_basis(x).T
    r, _ = orthogonal_procrustes(p, ref2d - ref2d.mean(0))
    return p @ r


def cyclic_rsa(x):
    from scipy.stats import spearmanr
    n = len(x)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    i, j = np.triu_indices(n, 1)
    c = np.minimum(np.abs(i - j), n - np.abs(i - j))
    return spearmanr(d[i, j], c)[0]


def draw_loop(ax, p, labels, highlight, closed=True):
    order = list(range(len(p))) + ([0] if closed else [])
    ax.plot(p[order, 0], p[order, 1], "-", color="0.6", lw=1, zorder=1)
    for k, (xx, yy) in enumerate(p):
        hot = k in highlight
        ax.scatter(xx, yy, s=60 if hot else 28, color="#d6452b" if hot else "#2a6fdb", zorder=3,
                   edgecolor="k" if hot else "none")
        ax.annotate(labels[k], (xx, yy), textcoords="offset points", xytext=(4, 4), fontsize=8,
                    fontweight="bold" if hot else "normal")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- 1. calendar
CAL = [  # (row label, cache dir, best step of seed 0, concept, highlighted pair)
    ("Apr<->Aug  LoRA-4", "seeds__T-lora4__april_august__seed0", 300, "months", (3, 7)),
    ("Apr<->Aug  LoRA-16", "seeds__T-lora16__april_august__seed0", 200, "months", (3, 7)),
    ("Apr<->Aug  LoRA-64", "seeds__T-lora64__april_august__seed0", 500, "months", (3, 7)),
    ("Apr<->Aug  full FT", "seeds__T-full__april_august__seed0", 700, "months", (3, 7)),
    ("real calendar (control)  full FT", "seeds__NC-true-full__months__seed0", 700, "months", (3, 7)),
    ("Jul<->Aug  LoRA-16", "seeds__T-lora16__july_august__seed0", 200, "months", (6, 7)),
    ("Tue<->Fri  LoRA-16", "seeds__T-lora16__tuesday_friday__seed0", 500, "days", (1, 4)),
]
fig, axes = plt.subplots(len(CAL), 3, figsize=(12, 3.6 * len(CAL)))
for row, (label, run, step, concept, pair) in zip(axes, CAL):
    key = "month_activations" if concept == "months" else "day_activations"
    names = MONTHS if concept == "months" else DAYS
    base_dir = REPO / "results/gate_geometry_cache" / run
    x0 = centroids(base_dir / "geometry_step00000.npz", key)
    x1 = centroids(base_dir / f"geometry_step{step:05d}.npz", key)
    b = pca_basis(x0)
    p0, p1_in_base = x0 @ b.T, x1 @ b.T
    p1_own = own_pca_aligned(x1, p0)
    for ax, p, title in ((row[0], p0, f"step 0 (base GPT-2)\ncyclic RSA {cyclic_rsa(x0):.2f}"),
                         (row[1], p1_in_base, f"step {step}, in the step-0 PCA plane\n(where S is measured)"),
                         (row[2], p1_own, f"step {step}, its own top-2 PCA\ncyclic RSA {cyclic_rsa(x1):.2f}")):
        draw_loop(ax, p, names, pair)
        ax.set_title(title, fontsize=9)
    row[0].set_ylabel(label, fontsize=10, fontweight="bold")
fig.suptitle("GPT-2 small, layer 7, raw activations: calendar centroids before and after fine-tuning (seed 0)\n"
             "red = the swapped pair; grey line joins the values in REAL calendar order", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "gpt2_calendar_swap_pca_before_after_L7_seed0.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 2. mod 13
MOD = [("mod 13  LoRA-16", "main__mod13__lora16__seed0"), ("mod 13  LoRA-64", "main__mod13__lora64__seed0"),
       ("mod 13  full FT", "main__mod13__full__seed0"), ("plain addition (control)  full FT", "main__plain_addition__full__seed0"),
       ("scrambled table (control)  full FT", "main__scrambled_table__full__seed0")]
STEPS = (0, 300, 3000)
fig, axes = plt.subplots(len(MOD), len(STEPS), figsize=(11, 3.4 * len(MOD)))
for row, (label, run) in zip(axes, MOD):
    d = REPO / "data/modular_arithmetic_runs" / run
    ref = None
    for ax, step in zip(row, STEPS):
        x = centroids(d / f"geometry_step{step:05d}.npz", "number_activations_task_context")
        p = (x @ pca_basis(x).T) if ref is None else own_pca_aligned(x, ref)
        ref = p if ref is None else ref
        ang = np.unwrap(np.arctan2(p[:, 1] - p[:, 1].mean(), p[:, 0] - p[:, 0].mean()))
        draw_loop(ax, p, [str(k) for k in range(13)], (0, 12), closed=False)
        ax.plot(p[[12, 0], 0], p[[12, 0], 1], ":", color="#d6452b", lw=1)
        ax.set_title(f"step {step}: arc covers {abs(ang[-1] - ang[0]) * 180 / np.pi:.0f} deg", fontsize=9)
    row[0].set_ylabel(label, fontsize=10, fontweight="bold")
fig.suptitle("GPT-2 small, layer 7, raw activations: numbers 0-12 (task-context prompts), own top-2 PCA per step\n"
             "red dotted = the 12 -> 0 wrap a ring would close; 360 deg = closed loop", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "gpt2_mod13_number_arc_pca_L7_seed0.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 3. boards on GPT-2
BOARDS = ["flat_grid", "cylinder", "torus", "mobius", "klein_bottle"]
fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
for r, method in enumerate(("lora16", "full")):
    for c, board in enumerate(BOARDS):
        ax = axes[r, c]
        x = np.load(REPO / f"data/board_lora_runs/lean__{board}__{method}__seed0/geometry_step03000.npz")[
            "square_walk_context"][SITE].astype(np.float64)
        p = (x - x.mean(0)) @ pca_basis(x).T
        seam = {(e[0], e[1]) if not hasattr(e, "node_a") else (e.node_a, e.node_b)
                for e in list_seam_crossing_edges(board, 8)}
        for e in list_undirected_edges(board, 8):
            a, b = (e[0], e[1]) if not hasattr(e, "node_a") else (e.node_a, e.node_b)
            is_seam = (a, b) in seam
            ax.plot(p[[a, b], 0], p[[a, b], 1], "-", color="#d6452b" if is_seam else "0.75",
                    lw=0.9 if is_seam else 0.6, alpha=0.7 if is_seam else 1, zorder=1)
        ax.scatter(p[:, 0], p[:, 1], c=np.arange(64) % 8, cmap="viridis", s=22, zorder=3)
        ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{board}  ({'LoRA-16' if method == 'lora16' else 'full FT'})", fontsize=10)
fig.suptitle("GPT-2 small fine-tuned on board walks (pre-reg 10), layer 7, 64 squares at step 3000, top-2 PCA (seed 0)\n"
             "colour = board column (0 dark -> 7 yellow); grey = the board's own edges; red = seam edges", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "gpt2_boards_square_map_pca_L7_step3000_seed0.png", dpi=110)
plt.close(fig)
print("wrote 3 figures to", OUT)
