"""Build the data files of the Manifold Trajectory Explorer page (results/manifold_explorer/) from the JSON exports.

Rounds coordinates to 3 decimals and writes data/index.json + data/{gate,board,board_map_forcing}/<run>.json. Descriptive only.

Usage: .venv/bin/python scripts/build_manifold_explorer_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "results/manifold_trajectories"
OUTPUT = REPO_ROOT / "results/manifold_explorer/data"
EXPERIMENTS = ("gate", "board", "board_map_forcing")  # board_map_forcing = pre-registration 07 models (third tab)


def _round(value, decimals=3):
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, list):
        return [_round(v, decimals) for v in value]
    if isinstance(value, dict):
        return {k: _round(v, decimals) for k, v in value.items()}
    return value


def main() -> None:
    index = {experiment: [] for experiment in EXPERIMENTS}
    for experiment in EXPERIMENTS:
        (OUTPUT / experiment).mkdir(parents=True, exist_ok=True)
        for path in sorted((SOURCE / experiment).glob("*.json")):
            payload = _round(json.loads(path.read_text()))
            (OUTPUT / experiment / path.name).write_text(json.dumps(payload, separators=(",", ":")))
            entry = {"run": payload["run"], "seed": payload["seed"], "steps": len(payload["steps"])}
            if experiment == "gate":
                entry.update(condition=payload["condition"], target=payload["target"],
                             concepts=list(payload["concepts"]), best_step=payload.get("best_step"))
            else:
                entry.update(topology=payload["topology"], formation_step=payload.get("formation_step"),
                             accuracy_step=payload.get("accuracy_step"))
            index[experiment].append(entry)
    (OUTPUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    total = sum(p.stat().st_size for p in OUTPUT.rglob("*.json"))
    print(f"[explorer-data] wrote {OUTPUT} ({len(index['gate'])} gate + {len(index['board'])} board + "
          f"{len(index['board_map_forcing'])} map-forcing board runs, "
          f"{total / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
