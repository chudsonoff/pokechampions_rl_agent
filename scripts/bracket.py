"""Single-elimination bracket of best-of-N series, every game a mirror match on one team.

    python scripts/bracket.py configs/brackets/p4_bracket.yaml

The bracket spec (YAML) has ``name``, ``battle_format``, ``seed``, ``team`` (one team
file), ``games_per_series`` (odd), ``entrants`` (bot entries as in experiment configs:
a type name or ``{label, type, params}``; a power of 2 of them) and optionally
``concurrency``, ``game_timeout_s`` and ``seeding_games_per_pair``.

Without ``seeding_games_per_pair``, entrants are placed in the bracket by a shuffle
seeded with ``seed``. With it, a round robin of best-of-``seeding_games_per_pair``
series (all games played, ``<name>_seeding.yaml``) ranks the entrants first, by (1)
series won, then among entrants still level (2) series won against each other (head to
head), then (3) total games won, then (4) the seeded shuffle; seeds are placed in the
standard way (1 v 8, 4 v 5, 2 v 7, 3 v 6 for eight), so the top two seeds can only meet
in the final. Each round is one
ordinary experiment config, ``configs/experiments/<name>_r<k>.yaml``, written by this
script and played with ``scripts/run_eval.py``, so every series traces back to a config
and its ``results/<name>_r<k>/`` (games, turns with decision times, provenance). All
``games_per_series`` games of a series are played, even once it is decided, to collect
more games per agent; the series winner is the bot with more wins (ties count half),
which is the same bot that would have reached the majority first. A level series (only
possible with a tied game) goes to single-game deciders, ``<name>_r<k>_tb<j>.yaml``.

The bracket, with each series' score and results directory, is written to
``results/<name>/bracket.json``. Rounds whose results already exist are reused, so an
interrupted bracket resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from champions.sim.showdown import REPO_ROOT, repo_path

MAX_DECIDERS = 5


def entrant_label(entry: Any) -> str:
    return entry if isinstance(entry, str) else str(entry.get("label", entry["type"]))


def write_config(path: Path, spec: dict, entrants: list[Any], pairings: list[list[str]],
                 n_games: int, seed: int, comment: str) -> None:
    config = {
        "battle_format": spec["battle_format"],
        "seed": seed,
        "n_games": n_games,
        "mirror_matches": True,
        "concurrency": spec.get("concurrency", 4),
        "game_timeout_s": spec.get("game_timeout_s", 900),
        "bots": entrants,
        "pairings": pairings,
        "teams": [spec["team"]],
    }
    text = "".join(f"# {line}\n" for line in comment.splitlines())
    text += yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8")


def play(config: Path) -> Path:
    """Run ``config`` unless its results exist; return the results directory."""
    out = REPO_ROOT / "results" / config.stem
    if not (out / "games.parquet").exists():
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_eval.py"),
                        str(config)], check=True, cwd=REPO_ROOT)
    return out


def scores(results_dir: Path) -> dict[tuple[str, str], tuple[float, float, int]]:
    """(wins_a, wins_b, games) per (bot_a, bot_b); ties count half."""
    games = pd.read_parquet(results_dir / "games.parquet")
    errors = games[games["status"] != "ok"]
    if len(errors):
        raise SystemExit(f"{len(errors)} error games in {results_dir}; see games.parquet")
    out = {}
    for (a, b), g in games.groupby(["bot_a", "bot_b"]):
        wa = (g["winner"] == "a").sum() + 0.5 * (g["winner"] == "tie").sum()
        wb = (g["winner"] == "b").sum() + 0.5 * (g["winner"] == "tie").sum()
        out[(a, b)] = (float(wa), float(wb), len(g))
    return out


def seed_positions(n: int) -> list[int]:
    """Bracket slots of seeds 1..n, top to bottom (1 v n, ..., seeds 1 and 2 in
    opposite halves): [1, 8, 4, 5, 2, 7, 3, 6] for n = 8."""
    order = [1]
    while len(order) < n:
        size = 2 * len(order)
        order = [x for seed in order for x in (seed, size + 1 - seed)]
    return order


def standings(result: dict[tuple[str, str], tuple[float, float, int]], labels: list[str],
              tiebreak: list[str]) -> list[dict[str, Any]]:
    """Round-robin table sorted by series won, head-to-head series won among entrants on
    the same number of series won, games won, then the position in ``tiebreak``."""
    series = {x: 0.0 for x in labels}
    games = {x: 0.0 for x in labels}
    beat: dict[tuple[str, str], float] = {}
    for (a, b), (wa, wb, _) in result.items():
        games[a] += wa
        games[b] += wb
        sa = 1.0 if wa > wb else 0.5 if wa == wb else 0.0
        series[a] += sa
        series[b] += 1.0 - sa
        beat[(a, b)], beat[(b, a)] = sa, 1.0 - sa
    h2h = {x: sum(beat.get((x, y), 0.0) for y in labels
                  if y != x and series[y] == series[x]) for x in labels}
    table = [{"entrant": x, "series_won": series[x], "head_to_head": h2h[x],
              "games_won": games[x]} for x in labels]
    table.sort(key=lambda r: (-r["series_won"], -r["head_to_head"], -r["games_won"],
                              tiebreak.index(r["entrant"])))
    for i, r in enumerate(table, start=1):
        r["seed"] = i
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    spec_path = repo_path(args.spec)
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    name, n_games = spec["name"], int(spec["games_per_series"])
    entrants = {entrant_label(e): e for e in spec["entrants"]}
    n = len(entrants)
    if n < 2 or n & (n - 1):
        raise SystemExit(f"need a power of 2 of entrants, got {n}")
    if n_games % 2 == 0:
        raise SystemExit("games_per_series must be odd")

    order = list(entrants)
    random.Random(spec["seed"]).shuffle(order)
    bracket: dict[str, Any] = {"name": name, "spec": str(spec_path.relative_to(REPO_ROOT)),
                               "seed": spec["seed"], "team": spec["team"],
                               "games_per_series": n_games, "rounds": []}
    seeding_games = spec.get("seeding_games_per_pair")
    if seeding_games:
        config = REPO_ROOT / "configs" / "experiments" / f"{name}_seeding.yaml"
        if not config.exists():
            write_config(config, spec, list(entrants.values()),
                         [list(p) for p in combinations(entrants, 2)], int(seeding_games),
                         int(spec["seed"]),
                         f"Seeding round robin of the {name} bracket, generated by "
                         f"scripts/bracket.py from "
                         f"{spec_path.relative_to(REPO_ROOT).as_posix()}.\n"
                         f"Best of {seeding_games} per pair, all games played; mirror "
                         f"matches on one held-out team.")
        table = standings(scores(play(config)), list(entrants), order)
        for r in table:
            print(f"seed {r['seed']}: {r['entrant']:<20} series {r['series_won']:g}  "
                  f"h2h {r['head_to_head']:g}  games {r['games_won']:g}")
        by_seed = [r["entrant"] for r in table]
        order = [by_seed[s - 1] for s in seed_positions(n)]
        bracket["seeding"] = {"config": config.relative_to(REPO_ROOT).as_posix(),
                              "games_per_pair": int(seeding_games), "standings": table}
    bracket["draw"] = order
    alive, k = order, 1
    while len(alive) > 1:
        pairings = [[alive[i], alive[i + 1]] for i in range(0, len(alive), 2)]
        config = REPO_ROOT / "configs" / "experiments" / f"{name}_r{k}.yaml"
        if not config.exists():
            write_config(config, spec, [entrants[x] for x in alive], pairings, n_games,
                         int(spec["seed"]) + k,
                         f"Round {k} of the {name} bracket, generated by scripts/bracket.py "
                         f"from {spec_path.relative_to(REPO_ROOT).as_posix()}.\n"
                         f"Best of {n_games}, all games played; mirror matches on one "
                         f"held-out team.")
        results = play(config)
        result = scores(results)
        series, winners = [], []
        for a, b in pairings:
            wa, wb, played = result[(a, b)]
            deciders = []
            j = 0
            while wa == wb:
                j += 1
                if j > MAX_DECIDERS:
                    raise SystemExit(f"{a} vs {b} still level after {MAX_DECIDERS} deciders")
                tb = config.with_name(f"{name}_r{k}_tb{j}_{a}_vs_{b}.yaml")
                if not tb.exists():
                    write_config(tb, spec, [entrants[a], entrants[b]], [[a, b]], 1,
                                 int(spec["seed"]) + 1000 * k + j,
                                 f"Decider {j} for {a} vs {b}, round {k} of {name}.")
                da, db, _ = scores(play(tb))[(a, b)]
                deciders.append({"results_dir": str(tb.stem), "wins_a": da,
                                 "wins_b": db})
                wa, wb = wa + da, wb + db
            winner = a if wa > wb else b
            winners.append(winner)
            series.append({"bot_a": a, "bot_b": b, "wins_a": wa, "wins_b": wb,
                           "games": played + len(deciders), "winner": winner,
                           "results_dir": config.stem, "deciders": deciders})
            print(f"round {k}: {a} {wa:g}-{wb:g} {b} -> {winner}")
        bracket["rounds"].append({"round": k, "config": config.relative_to(REPO_ROOT)
                                  .as_posix(), "series": series})
        alive, k = winners, k + 1
    bracket["champion"] = alive[0]
    out = REPO_ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "bracket.json").write_text(json.dumps(bracket, indent=2), encoding="utf-8")
    print(f"champion: {alive[0]}  -> {out / 'bracket.json'}")


if __name__ == "__main__":
    main()
