"""Repo paths, the local Showdown server check, and running Node against the Showdown
clone (no server needed)."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
#: Where ``scripts/start_showdown.sh`` serves the local Showdown server.
SERVER_ADDRESS = ("localhost", 8000)


def repo_path(path: str | Path) -> Path:
    """``path`` as is if absolute, else relative to the repo root (config convention)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def require_server() -> None:
    """Exit with a hint unless a Showdown server is listening on ``SERVER_ADDRESS``."""
    try:
        socket.create_connection(SERVER_ADDRESS, timeout=3).close()
    except OSError:
        host, port = SERVER_ADDRESS
        raise SystemExit(f"no Showdown server on {host}:{port}; "
                         "run scripts/start_showdown.sh first") from None


def default_showdown_dir() -> Path:
    """``$SHOWDOWN_DIR``, else ``../pokemon-showdown`` as in ``scripts/start_showdown.sh``."""
    return Path(os.environ.get("SHOWDOWN_DIR", REPO_ROOT.parent / "pokemon-showdown"))


def has_built_clone(showdown_dir: Path) -> bool:
    """Whether the clone exists and has been built (``dist/`` is made on first launch)."""
    return (showdown_dir / "dist" / "sim" / "index.js").is_file()


def node(
    showdown_dir: Path, args: list[str], stdin: str = ""
) -> subprocess.CompletedProcess:
    """Run ``node <args>`` inside the clone, so ``require('./dist/sim')`` resolves."""
    return subprocess.run(
        ["node", *args],
        cwd=showdown_dir,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def run_script(showdown_dir: Path, script: str, stdin: str = "") -> str:
    """Stdout of a JS snippet run inside the clone; raises if it fails."""
    result = node(showdown_dir, ["-e", script], stdin)
    if result.returncode:
        raise RuntimeError(f"node script failed in {showdown_dir}:\n{result.stderr}")
    return result.stdout


def commit(showdown_dir: Path) -> str | None:
    """The clone's checked-out commit, or None if it is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(showdown_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()
