"""Record which code produced a result (pre-registration 01, Amendment 1g)."""

from __future__ import annotations

import datetime
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str, strip: bool = True) -> str:
    output = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return output.strip() if strip else output


def collect_run_provenance() -> dict:
    """Git commit, dirty-tree flag, timestamp, and host info.

    `git_tree_dirty` = any tracked file modified or staged relative to HEAD (this is what can make the
    code differ from the recorded commit). Untracked files are listed separately for transparency.
    """
    # Do not strip porcelain output: its first column can be a meaningful leading space (" M path").
    status_lines = [line for line in _git("status", "--porcelain", strip=False).splitlines() if line.strip()]
    dirty_tracked_paths = [line[3:] for line in status_lines if not line.startswith("??")]
    untracked_paths = [line[3:] for line in status_lines if line.startswith("??")]
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_tree_dirty": bool(dirty_tracked_paths),
        "git_dirty_paths": dirty_tracked_paths,
        "git_untracked_paths": untracked_paths,
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def require_clean_tree_unless_smoke_test(provenance: dict, smoke_test: bool) -> None:
    """Non-smoke runs must come from a committed state so results map to exactly one commit."""
    if provenance["git_tree_dirty"] and not smoke_test:
        raise SystemExit(
            "Refusing to run: working tree is dirty (commit first so the result maps to a commit). "
            f"Dirty paths: {provenance['git_dirty_paths']}"
        )
