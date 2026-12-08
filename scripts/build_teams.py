"""Build fixed 3v3 teams from the Smogon usage pull and validate them with Showdown.

    python scripts/build_teams.py                # 4 teams -> teams/singles_3v3/smogon_*.txt
    python scripts/build_teams.py --n-teams 6 --min-weight 30
    python scripts/build_teams.py --sample 25 --seed 0   # 25 random 6-Pokémon teams
                                                         # -> teams/singles_6v6/sampled/

Reads data/staging/smogon_{usage,set_usage}_<stem>.parquet (scripts/fetch_smogon.py),
picks teams and sets as described in champions/data/teams.py (``--sample``: the random
Markov-chain builder, sample_members / sample_team, with a manifest of seed and members), and checks every team
against the in-game singles rules with the Showdown clone ($SHOWDOWN_DIR, default
../pokemon-showdown). No network access. Names, Mega stones, and move categories come
from the clone's Champions data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from champions.data.priors import set_priors, write_priors
from champions.data.teams import (
    Dex,
    UsageIndex,
    build_team,
    export_team,
    pick_teams,
    sample_members,
    sample_team,
)
from champions.sim.showdown import REPO_ROOT, default_showdown_dir, node, repo_path

DEFAULT_STEM = "gen9championsbssregmc_1760_2026-09"
VALIDATION_FORMAT = "gen9championsbssregmc@@@!!Min Team Size = 3"
SIX_FORMAT = "gen9championsbssregmc"  # the in-game singles rules, bring 6 pick 3

# Runs inside the Showdown clone: resolves the IDs on stdin against the Champions mod.
DEX_SCRIPT = """
const {Dex} = require('./dist/sim');
const dex = Dex.mod('champions');
const ask = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = {species: {}, moves: {}, items: {}, abilities: {}};
const addSpecies = name => {
  const s = dex.species.get(name);
  if (!s.exists) throw new Error('unknown species ' + name);
  out.species[name] = {name: s.name, base: s.baseSpecies, abilities: Object.values(s.abilities),
    required_item: s.requiredItem ? dex.items.get(s.requiredItem).id : null};
  for (const a of Object.values(s.abilities)) out.abilities[dex.abilities.get(a).id] = a;
  return s;
};
for (const name of ask.species) {
  const s = addSpecies(name);
  if (s.baseSpecies !== s.name) addSpecies(s.baseSpecies);
  if (s.requiredItem) ask.items.push(s.requiredItem);
}
for (const id of ask.moves) {
  const m = dex.moves.get(id);
  if (m.exists) out.moves[id] = {name: m.name, status: m.category === 'Status'};
}
for (const raw of ask.items) {
  const i = dex.items.get(raw);
  if (i.exists) out.items[i.id] = {name: i.name, mega_stone: !!i.megaStone,
    no_status: !!i.isChoice || i.id === 'assaultvest'};
}
for (const id of ask.abilities) {
  const a = dex.abilities.get(id);
  if (a.exists) out.abilities[id] = a.name;
}
console.log(JSON.stringify(out));
"""


def load_dex(showdown_dir: Path, index: UsageIndex, pool: list[str]) -> Dex:
    ask: dict[str, list[str]] = {"species": pool, "moves": [], "items": [], "abilities": []}
    for category, key in (
        ("move", "moves"),
        ("held_item", "items"),
        ("ability", "abilities"),
    ):
        ask[key] = sorted({r["name"] for p in pool for r in index.options(p, category)})
    result = node(showdown_dir, ["-e", DEX_SCRIPT], json.dumps(ask))
    if result.returncode:
        raise SystemExit(
            f"could not read Champions data from {showdown_dir}:\n{result.stderr}"
        )
    return Dex(**json.loads(result.stdout))


def validate(showdown_dir: Path, team_text: str, fmt: str = VALIDATION_FORMAT) -> str | None:
    """Showdown's complaint about the team, or None if it is legal."""
    packed = node(showdown_dir, ["pokemon-showdown", "pack-team"], team_text)
    if packed.returncode:
        return packed.stderr.strip()
    result = node(
        showdown_dir,
        ["pokemon-showdown", "validate-team", fmt],
        packed.stdout,
    )
    return (result.stderr or result.stdout).strip() if result.returncode else None


def sample_pool(args: argparse.Namespace, index: UsageIndex, dex: Dex,
                showdown_dir: Path) -> int:
    """Write ``args.sample`` random teams and a manifest; returns the number invalid."""
    out_dir = repo_path(args.out_dir or "teams/singles_6v6/sampled")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = {"stem": args.stem, "seed": args.seed, "team_size": args.team_size,
                "min_weight": args.min_weight, "top_n_moves": args.top_n_moves, "teams": {}}
    fmt = SIX_FORMAT if args.team_size == 6 else VALIDATION_FORMAT
    failures = 0
    for i in range(args.sample):
        members = sample_members(index, dex, rng, args.team_size, args.min_weight)
        sets = sample_team(members, index, dex, rng, args.top_n_moves)
        text = export_team(sets)
        path = out_dir / f"sampled_{i:02d}.txt"
        path.write_text(text, "utf-8", newline="\n")
        manifest["teams"][path.stem] = {s.usage_name: list(s.moves) for s in sets}
        problem = validate(showdown_dir, text, fmt)
        failures += problem is not None
        print(f"{path.relative_to(REPO_ROOT)}: {', '.join(members)}"
              + (f"\n    INVALID: {problem}" if problem else ""))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    # The agent's set prior for the same pool (champions.data.priors)
    pool = [r["pokemon"] for r in index.usage if r["weighted_count"] >= args.min_weight]
    write_priors(set_priors(index, dex, pool, args.top_n_moves), out_dir / "priors.json",
                 {k: v for k, v in manifest.items() if k != "teams"})
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stem", default=DEFAULT_STEM, help="which Smogon pull to use")
    parser.add_argument("--n-teams", type=int, default=4)
    parser.add_argument(
        "--min-weight",
        type=float,
        default=None,
        help="minimum Smogon weighted count for a Pokémon to be considered "
        "(default 50, or 30 with --sample)",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--sample", type=int, default=0,
                        help="sample this many random teams instead of the fixed ones")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for --sample")
    parser.add_argument("--team-size", type=int, default=6, help="team size for --sample")
    parser.add_argument("--top-n-moves", type=int, default=10,
                        help="moves are sampled from each Pokémon's top N (--sample)")
    args = parser.parse_args()
    if args.min_weight is None:
        args.min_weight = 30.0 if args.sample else 50.0

    staging = REPO_ROOT / "data" / "staging"
    usage = pq.read_table(staging / f"smogon_usage_{args.stem}.parquet").to_pylist()
    sets = pq.read_table(staging / f"smogon_set_usage_{args.stem}.parquet").to_pylist()
    index = UsageIndex(usage, sets)
    pool = [r["pokemon"] for r in index.usage if r["weighted_count"] >= args.min_weight]

    showdown_dir = default_showdown_dir()
    dex = load_dex(showdown_dir, index, pool)

    if args.sample:
        failures = sample_pool(args, index, dex, showdown_dir)
        if failures:
            raise SystemExit(f"{failures} teams failed validation")
        return

    out_dir = repo_path(args.out_dir or "teams/singles_3v3")
    failures = 0
    for members in pick_teams(index, dex, args.n_teams, min_weight=args.min_weight):
        text = export_team(build_team(members, index, dex))
        path = out_dir / f"smogon_{dex.species[members[0]]['base'].lower()}.txt"
        path.write_text(text, "utf-8", newline="\n")
        problem = validate(showdown_dir, text)
        failures += problem is not None
        print(f"{path.relative_to(REPO_ROOT)}: {', '.join(members)}")
        print(
            f"    {'INVALID: ' + problem if problem else 'valid for ' + VALIDATION_FORMAT}"
        )
    if failures:
        raise SystemExit(f"{failures} teams failed validation")


if __name__ == "__main__":
    main()
