"""Build the data files of the Manifold Trajectory Explorer page (results/manifold_explorer/) from the JSON exports.

Rounds coordinates to 3 decimals and writes data/index.json + data/<experiment>/<run>.json for the six tabs:
gate (pre-registration 01), gate_dense_timing (09), board (02), board_map_forcing (07), modular_arithmetic (04),
board_lora_gpt2 (10).
Each published data file must stay under 15 MB; the script refuses (exit 1) if one does not. Descriptive only.

Usage: .venv/bin/python scripts/build_manifold_explorer_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "results/manifold_trajectories"
OUTPUT = REPO_ROOT / "results/manifold_explorer/data"
# tab order of the page; data in data/<experiment>/
EXPERIMENTS = ("gate", "gate_dense_timing", "board", "board_map_forcing", "modular_arithmetic", "board_lora_gpt2")
MAX_FILE_BYTES = 15_000_000


def _round(value, decimals=3):
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, list):
        return [_round(v, decimals) for v in value]
    if isinstance(value, dict):
        return {k: _round(v, decimals) for k, v in value.items()}
    return value


def index_entry(experiment: str, payload: dict) -> dict:
    entry = {"run": payload["run"], "seed": payload["seed"], "steps": len(payload["steps"])}
    if experiment in ("gate", "gate_dense_timing"):
        entry.update(condition=payload["condition"], target=payload["target"],
                     concepts=list(payload["concepts"]), best_step=payload.get("best_step"))
    elif experiment == "modular_arithmetic":
        summary = payload.get("summary") or {}
        entry.update(arm=payload["arm"], method=payload["method"], formation_step=summary.get("formation_step"),
                     accuracy_step=summary.get("accuracy_step"))
    else:  # board, board_map_forcing, board_lora_gpt2 (which also has a fine-tuning method)
        entry.update(topology=payload["topology"], formation_step=payload.get("formation_step"),
                     accuracy_step=payload.get("accuracy_step"))
        if "method" in payload:
            entry["method"] = payload["method"]
    return entry


def main() -> int:
    index = {experiment: [] for experiment in EXPERIMENTS}
    sizes = {experiment: 0 for experiment in EXPERIMENTS}
    too_large = []
    for experiment in EXPERIMENTS:
        (OUTPUT / experiment).mkdir(parents=True, exist_ok=True)
        for path in sorted((SOURCE / experiment).glob("*.json")):
            payload = _round(json.loads(path.read_text()))
            target = OUTPUT / experiment / path.name
            target.write_text(json.dumps(payload, separators=(",", ":")))
            size = target.stat().st_size
            sizes[experiment] += size
            if size > MAX_FILE_BYTES:
                too_large.append(f"{target} ({size / 1e6:.1f} MB)")
            index[experiment].append(index_entry(experiment, payload))
    (OUTPUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    total = sum(p.stat().st_size for p in OUTPUT.rglob("*.json"))
    largest = max(OUTPUT.rglob("*.json"), key=lambda p: p.stat().st_size)
    counts = ", ".join(f"{len(index[e])} {e} ({sizes[e] / 1e6:.1f} MB)" for e in EXPERIMENTS)
    print(f"[explorer-data] wrote {OUTPUT}: {counts}; total {total / 1e6:.1f} MB; largest file "
          f"{largest.relative_to(OUTPUT)} ({largest.stat().st_size / 1e6:.2f} MB)", flush=True)
    if too_large:
        print("[explorer-data] REFUSED: data files over 15 MB:\n  " + "\n  ".join(too_large), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
