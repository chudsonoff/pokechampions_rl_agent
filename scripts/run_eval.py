"""Run a tournament from an experiment config against the local Showdown server.

    python scripts/run_eval.py configs/experiments/smoke.yaml

Writes results/<config-name>/ (games.parquet, turns.parquet, summary.json, config.yaml,
run_meta.json) and prints the summary. Exits non-zero if any game was recorded as an
error. Start the server first with scripts/start_showdown.sh.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from champions.eval.config import load_config
from champions.eval.runner import run_tournament
from champions.sim.showdown import REPO_ROOT, require_server


def pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def print_summary(summary: dict) -> None:
    level = round(100 * summary["confidence"])
    print(f"\nPairings (win rate of the first bot, Wilson {level}% CI)")
    for p in summary["pairings"]:
        print(
            f"  {p['bot_a']} vs {p['bot_b']}: {p['wins_a']}-{p['wins_b']}-{p['ties']} "
            f"(W-L-T) of {p['games']}  {pct(p['win_rate_a'])} "
            f"[{pct(p['ci_low'])}, {pct(p['ci_high'])}]  errors={p['errors']}"
        )
        if len(p["by_teams"]) > 1:
            for t in p["by_teams"]:
                print(
                    f"      {t['team_a']} vs {t['team_b']}: {t['wins_a']}-{t['wins_b']}-"
                    f"{t['ties']} of {t['games']}  {pct(t['win_rate_a'])} "
                    f"[{pct(t['ci_low'])}, {pct(t['ci_high'])}]"
                )
    print(
        f"\nBots (Bradley-Terry Elo, {summary['bt_prior']} virtual wins each way per pairing)"
    )
    for b in summary["bots"]:
        elo = "   n/a" if b["bt_elo"] is None else f"{b['bt_elo']:+6.0f}"
        print(
            f"  {b['bot']:<24} {elo}  {pct(b['win_rate'])} "
            f"[{pct(b['ci_low'])}, {pct(b['ci_high'])}]  n={b['games']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="YAML in configs/experiments/")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing results directory"
    )
    args = parser.parse_args()
    # INFO for the harness only: poke-env logs every websocket message at INFO.
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("champions").setLevel(logging.INFO)

    cfg = load_config(args.config, root=REPO_ROOT)
    out_dir = REPO_ROOT / "results" / cfg.name
    if (out_dir / "games.parquet").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} already has results; pass --overwrite to replace them")
    require_server()

    summary = asyncio.run(run_tournament(cfg, out_dir, REPO_ROOT))
    print_summary(summary)
    print(f"\n{summary['games']}/{summary['scheduled']} games ok -> {out_dir}")
    if summary["errors"]:
        raise SystemExit(
            f"{summary['errors']} games recorded as errors (see games.parquet)"
        )


if __name__ == "__main__":
    main()
