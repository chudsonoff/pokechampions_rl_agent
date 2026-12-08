"""Per-Pokémon set priors from Smogon usage: what an unseen opponent set probably is.

One record per usage entry in the team sampler's pool (``data.teams.sample_members``):
the most-used ability, item, and nature+SP spread (what ``build_set`` gives it), and
the candidate moves with their usage percentages (``move_options``: the top N, minus
status moves under Choice items / Assault Vest). These are exactly the ingredients the
sampler draws teams from, so for the sampled pool the prior is correctly specified,
apart from the item clause: a teammate can take the most-used item, and the sampled set
then holds its next item (and maybe a different candidate move list).

The records are written next to the sampled teams (``scripts/build_teams.py
--sample``) so the agent needs neither the Showdown clone nor the staged parquet at
play time. ``sim.beliefs`` turns them into posteriors over movesets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from champions.data.teams import Dex, UsageIndex, build_set, move_options, to_id

_SP_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")  #: order of PokemonSet.skill_points


def set_priors(
    index: UsageIndex, dex: Dex, pool: list[str], top_n_moves: int = 10
) -> list[dict[str, Any]]:
    """One JSON-serialisable record per usage entry in ``pool``."""
    records = []
    for entry in pool:
        modal = build_set(entry, index, dex)
        records.append({
            "entry": entry,  # Smogon name, e.g. "Salamence-Mega"
            "species": modal.species,  # as written in a team file, e.g. "Salamence"
            "weight": index.weight[entry],
            "item": modal.item,
            "ability": modal.ability,
            "nature": modal.nature,
            "sp": dict(zip(_SP_KEYS, modal.skill_points, strict=True)),
            "moves": [[m, pct] for m, pct in
                      move_options(entry, index, dex, to_id(modal.item), top_n_moves)],
        })
        # status (non-damaging) candidates: sampled sets always include an attack
        records[-1]["status_moves"] = [m for m, _ in records[-1]["moves"]
                                       if dex.moves[m]["status"]]
    return records


def write_priors(records: list[dict[str, Any]], path: Path, meta: dict[str, Any]) -> None:
    path.write_text(json.dumps({**meta, "entries": records}, indent=1) + "\n", "utf-8")


def read_priors(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text("utf-8"))

