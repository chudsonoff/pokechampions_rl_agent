"""What produced a run: config, git state, package versions, Showdown commit."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from champions.eval.config import ExperimentConfig
from champions.eval.schedule import Matchup

PACKAGES = ("champions", "poke-env", "numpy", "pyarrow", "pyyaml")


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def run_metadata(
    cfg: ExperimentConfig, schedule: list[Matchup], repo_root: Path
) -> dict[str, Any]:
    """Everything needed to trace a result back to the code and config that made it.

    The Showdown commit is read from the clone at ``$SHOWDOWN_DIR`` (default
    ``../pokemon-showdown``, as in ``scripts/start_showdown.sh``). It is the clone's
    checked-out commit, which is the running server's only if the server was started
    from that clone and not updated since.
    """
    showdown_dir = Path(
        os.environ.get("SHOWDOWN_DIR", repo_root.parent / "pokemon-showdown")
    )
    status = _git(repo_root, "status", "--porcelain")
    return {
        "name": cfg.name,
        "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "seed": cfg.seed,
        "config": cfg.raw,
        "schedule": [vars(m) for m in schedule],
        "git": {
            "commit": _git(repo_root, "rev-parse", "HEAD"),
            "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status),
        },
        "showdown_commit": _git(showdown_dir, "rev-parse", "HEAD"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: _version(p) for p in PACKAGES},
    }
