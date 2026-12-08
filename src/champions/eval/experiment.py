"""Helpers for scripts that generate and run several harness configs (self-play loops).

``run_config`` plays one generated config exactly like ``scripts/run_eval.py`` (results,
saved ``config.yaml``, provenance), and ``pooled_win_rate`` pools a pairing's games over
the identically configured bot copies that let one pairing run as concurrent matchups.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from champions.eval.config import parse_config
from champions.eval.runner import run_tournament
from champions.eval.stats import side_scores, wilson_interval
from champions.sim.showdown import REPO_ROOT


def run_config(name: str, raw: dict[str, Any], results: Path = REPO_ROOT / "results",
               allow_errors: bool = False) -> Path:
    """Run one generated config through the harness; returns its results directory."""
    source = yaml.safe_dump(raw, sort_keys=False)
    cfg = parse_config(raw, name, REPO_ROOT, source)
    out_dir = results / name
    summary = asyncio.run(run_tournament(cfg, out_dir, REPO_ROOT))
    print(f"  {name}: {summary['games']}/{summary['scheduled']} games ok", flush=True)
    if summary["errors"] and not allow_errors:
        raise SystemExit(f"{summary['errors']} games errored in {name}; see games.parquet")
    return out_dir


def pooled_win_rate(out_dir: Path, prefix: str, opponent_prefix: str) -> dict[str, Any]:
    """Win rate (ties count half, Wilson 95% CI) of every bot labelled ``prefix...``
    against every bot labelled ``opponent_prefix...``, over both sides."""
    sides = side_scores(pq.read_table(out_dir / "games.parquet").to_pandas())
    sides = sides[sides["bot"].str.startswith(prefix)
                  & sides["opp_bot"].str.startswith(opponent_prefix)]
    wins, n = float(sides["win"].sum()), len(sides)
    low, high = wilson_interval(wins, n)
    return {"wins": wins, "games": int(n), "rate": wins / n if n else None, "ci": [low, high]}
