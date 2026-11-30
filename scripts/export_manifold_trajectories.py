"""Export per-checkpoint PCA / MDS / UMAP coordinates and metrics of ONE run to JSON (for videos and the explorer).

Descriptive only (see src/analysis/manifold_trajectory_export.py). Prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/export_manifold_trajectories.py --gate-run seeds__T-lora64__april_august__seed1 \
      [--geometry-cache results/gate_geometry_cache] [--synced-runs data/gate_runs]
  .venv/bin/python scripts/export_manifold_trajectories.py --board-run-directory <.../board_walk_experiment_8x8/cylinder_seed0>
  .venv/bin/python scripts/export_manifold_trajectories.py --board-run-directory <.../board_map_forcing_8x8/torus_seed1> \
      --experiment board_map_forcing     (pre-registration 07; reads its own per-model summaries by default)
Output: results/manifold_trajectories/{gate,board,board_map_forcing}/<run>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.manifold_trajectory_export import export_board_run, export_gate_run  # noqa: E402

BOARD_SUMMARY_DEFAULTS = {
    "board": REPO_ROOT / "results/board_walk_experiment_8x8/preregistered_summary/per_model",
    "board_map_forcing": REPO_ROOT / "results/board_map_forcing_8x8/preregistered_summary/per_model",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gate-run")
    group.add_argument("--board-run-directory", type=Path)
    parser.add_argument("--geometry-cache", type=Path, default=REPO_ROOT / "results/gate_geometry_cache")
    parser.add_argument("--synced-runs", type=Path, default=REPO_ROOT / "data/gate_runs")
    parser.add_argument("--board-summary", type=Path, default=None,
                        help="per-model summaries (default: the experiment's preregistered_summary/per_model)")
    parser.add_argument("--experiment", choices=sorted(BOARD_SUMMARY_DEFAULTS), default="board",
                        help="board experiment = output folder (board: pre-registration 02; board_map_forcing: 07)")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/manifold_trajectories")
    args = parser.parse_args()

    if args.gate_run:
        payload = export_gate_run(args.geometry_cache / args.gate_run, args.synced_runs / args.gate_run)
        output = args.output_root / "gate" / f"{args.gate_run}.json"
    else:
        run = args.board_run_directory
        summary_directory = args.board_summary or BOARD_SUMMARY_DEFAULTS[args.experiment]
        payload = export_board_run(run, summary_directory / f"{run.name}.json", experiment=args.experiment)
        output = args.output_root / args.experiment / f"{run.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[export-manifold-trajectories] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
