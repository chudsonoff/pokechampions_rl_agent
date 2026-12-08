"""RandomBot vs RandomBot smoke test against the local Showdown server.

Proves the whole stack works end to end: server reachable, format accepted, team
accepted, battles run to completion. Not an experiment; results are not logged.

    python scripts/smoke_test.py
    python scripts/smoke_test.py --format gen9randombattle --team none
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from champions.bots import RandomBot
from champions.sim.showdown import REPO_ROOT

DEFAULT_FORMAT = "gen9championscustomgame"
DEFAULT_TEAM = REPO_ROOT / "teams" / "singles_3v3" / "balance_a.txt"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--format", default=DEFAULT_FORMAT, help="Showdown format ID")
    parser.add_argument(
        "--team",
        default=str(DEFAULT_TEAM),
        help="Showdown export file used by both bots; 'none' for random-team formats",
    )
    parser.add_argument("--n-battles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    team = None if args.team.lower() == "none" else Path(args.team).read_text("utf-8")
    # Seeds make the bots' choices reproducible; the server's battle RNG is not seeded.
    p1, p2 = (
        RandomBot(seed=args.seed + i, battle_format=args.format, team=team)
        for i in range(2)
    )
    print(f"format={args.format} team={args.team} n_battles={args.n_battles} seed={args.seed}")

    await p1.battle_against(p2, n_battles=args.n_battles)

    finished = sum(b.finished for b in p1.battles.values())
    turns = [b.turn for b in p1.battles.values()]
    print(f"finished {finished}/{args.n_battles} battles")
    print(f"{p1.username} wins: {p1.n_won_battles}, {p2.username} wins: {p2.n_won_battles}")
    print(f"turns per battle: min={min(turns)} max={max(turns)}")
    if finished != args.n_battles:
        raise SystemExit("smoke test FAILED: not every battle finished")
    print("smoke test OK")


if __name__ == "__main__":
    asyncio.run(main())
