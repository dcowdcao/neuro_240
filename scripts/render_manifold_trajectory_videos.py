"""Render MP4 videos (PCA | MDS | UMAP across checkpoints) from the JSON exports of export_manifold_trajectories.py.

Descriptive only. Prints only paths.

Usage:
  .venv/bin/python scripts/render_manifold_trajectory_videos.py [--only gate|board|board_map_forcing] [--run <run name>] [--skip-existing]
Output:
  results/manifold_videos/gate/<run>__<concept>.mp4    (centroids view, layer 7)
  results/manifold_videos/board/<run>.mp4              (embedding, after layer 1, after layer 2)
  results/manifold_videos/board_map_forcing/<run>.mp4  (pre-registration 07 models; same panes)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.manifold_trajectory_videos import render_board_video, render_gate_video  # noqa: E402

EXPERIMENTS = ("gate", "board", "board_map_forcing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", type=Path, default=REPO_ROOT / "results/manifold_trajectories")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/manifold_videos")
    parser.add_argument("--only", choices=list(EXPERIMENTS))
    parser.add_argument("--run", help="render only this run")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    for experiment in EXPERIMENTS:
        if args.only and experiment != args.only:
            continue
        for path in sorted((args.input_root / experiment).glob("*.json")):
            if args.run and path.stem != args.run:
                continue
            payload = json.loads(path.read_text())
            if experiment == "gate":
                for concept in payload["concepts"]:
                    output = args.output_root / "gate" / f"{path.stem}__{concept}.mp4"
                    if args.skip_existing and output.exists():
                        continue
                    render_gate_video(payload, concept, output)
                    print(f"[manifold-videos] wrote {output}", flush=True)
            else:  # board and board_map_forcing: same panes, titles say which
                output = args.output_root / experiment / f"{path.stem}.mp4"
                if args.skip_existing and output.exists():
                    continue
                render_board_video(payload, output)
                print(f"[manifold-videos] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
