"""Usage percentages from Smogon's monthly "chaos" JSON.

Source: https://www.smogon.com/stats/ (credit Smogon wherever this data is used). These
are Pokémon Showdown ladder games, not the in-game ladder, so they complement the ranks
in ``battle_data``. Which files to download is declared in a request plan under
``configs/data/`` so the exact requests can be reviewed before anything is sent.

Reading the numbers:

- Every count in the file is **weighted** by how likely each player is to be above the
  rating cutoff, so at 1760 a Pokémon's weighted count is far below its raw count and
  rare Pokémon rest on very little data. ``weighted_count`` is kept so that can be judged.
- ``usage_pct`` is the share of teams with the Pokémon; it sums to about 600% over all
  Pokémon because teams have six.
- Mega Evolutions are separate entries (``Salamence-Mega``), apart from the base form.
- Move, item, and ability names are Showdown IDs (``stealthrock``); a missing move slot
  or item is ``nothing``.
- Spreads are joint (nature + Skill Points together), unlike ``battle_data``, which
  only has the two marginals.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import yaml

from champions.data.cache import CachedFetcher

SP_STATS = ("sp_hp", "sp_atk", "sp_def", "sp_spa", "sp_spd", "sp_spe")

#: Chaos JSON section -> category name (shared with ``battle_data`` where they match).
CATEGORIES = {
    "Moves": "move",
    "Items": "held_item",
    "Abilities": "ability",
    "Spreads": "spread",
    "Teammates": "teammate",
}

_KEYS = [("month", pa.string()), ("format", pa.string()), ("cutoff", pa.int32())]

#: One row per Pokémon.
USAGE_SCHEMA = pa.schema(
    [
        *_KEYS,
        ("n_battles", pa.int64()),
        ("usage_rank", pa.int32()),
        ("pokemon", pa.string()),
        ("usage_pct", pa.float64()),  # % of teams
        ("raw_count", pa.int64()),  # unweighted appearances
        ("weighted_count", pa.float64()),  # denominator of every pct in SET_USAGE
    ]
)

#: One row per (Pokémon, category, option), ranked within the category.
SET_USAGE_SCHEMA = pa.schema(
    [
        *_KEYS,
        ("usage_rank", pa.int32()),
        ("pokemon", pa.string()),
        ("category", pa.string()),
        ("rank", pa.int32()),
        ("name", pa.string()),  # for spreads, the raw key "Nature:hp/atk/def/spa/spd/spe"
        ("weight", pa.float64()),
        ("pct", pa.float64()),  # weight / the Pokémon's weighted_count
        ("nature", pa.string()),  # spread rows only
        *((stat, pa.int32()) for stat in SP_STATS),
    ]
)

_PLAN_KEYS = {"source", "month", "headers", "min_seconds_between_requests", "files"}


def load_plan(path: Path) -> dict[str, Any]:
    """Read a request plan (see ``configs/data/smogon_2026-09.yaml``)."""
    plan = yaml.safe_load(path.read_text("utf-8"))
    missing = _PLAN_KEYS - set(plan)
    if missing:
        raise ValueError(f"request plan {path} is missing {sorted(missing)}")
    return plan


def fetch_plan(
    plan: dict[str, Any], raw_dir: Path, refresh: bool = False
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Download (or read from cache) every file in the plan, with the plan's headers.

    Yields ``(file_entry, payload)``. Monthly files never change, so they are cached
    under ``data/raw/smogon/<month>/`` indefinitely.
    """
    fetcher = CachedFetcher(
        raw_dir,
        plan["source"],
        dict(plan["headers"]),
        float(plan["min_seconds_between_requests"]),
        refresh,
    )
    for entry in plan["files"]:
        name = entry["url"].rsplit("/", 1)[1]
        yield entry, fetcher.get_json(entry["url"], f"{plan['month']}/chaos/{name}")


def parse_chaos(
    chaos: dict[str, Any], month: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(usage_rows, set_usage_rows)`` from one chaos JSON."""
    info = chaos["info"]
    keys = {"month": month, "format": info["metagame"], "cutoff": info["cutoff"]}
    ranked = sorted(chaos["data"].items(), key=lambda item: -item[1]["usage"])

    usage, sets = [], []
    for usage_rank, (pokemon, entry) in enumerate(ranked, start=1):
        # Every set has exactly one ability, so the ability weights sum to the
        # Pokémon's total weight.
        total = sum(entry["Abilities"].values())
        usage.append(
            {
                **keys,
                "n_battles": info["number of battles"],
                "usage_rank": usage_rank,
                "pokemon": pokemon,
                "usage_pct": 100 * entry["usage"],
                "raw_count": entry["Raw count"],
                "weighted_count": total,
            }
        )
        for section, category in CATEGORIES.items():
            options = sorted(
                ((name, w) for name, w in entry.get(section, {}).items() if w > 0),
                key=lambda item: -item[1],
            )
            for rank, (name, weight) in enumerate(options, start=1):
                row = {
                    **keys,
                    "usage_rank": usage_rank,
                    "pokemon": pokemon,
                    "category": category,
                    "rank": rank,
                    "name": name or "nothing",
                    "weight": weight,
                    "pct": 100 * weight / total if total else None,
                    "nature": None,
                    **dict.fromkeys(SP_STATS),
                }
                if category == "spread":
                    nature, points = name.split(":")
                    row["nature"] = nature
                    row.update(zip(SP_STATS, map(int, points.split("/")), strict=True))
                sets.append(row)
    return usage, sets
