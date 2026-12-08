"""Champions species data (base stats, types, abilities), exported from the Showdown clone.

poke-env only has Scarlet/Violet data, so base stats are read from the clone's
``Dex.mod('champions')`` instead: the mod inherits gen 9 species and layers its own
changes on top, and this export picks up the result exactly as the server sees it.
``scripts/export_pokedex.py`` writes ``data/staging/champions_pokedex.parquet`` with the
Showdown commit in the file metadata. All species are kept; ``in_game`` marks the ones
the mod does not flag as non-standard (i.e. available in Champions).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from champions.calc.stats import STATS
from champions.data.teams import to_id
from champions.sim import showdown

DEFAULT_PATH = showdown.REPO_ROOT / "data" / "staging" / "champions_pokedex.parquet"

POKEDEX_SCHEMA = pa.schema(
    [
        ("id", pa.string()),  # Showdown ID, e.g. "salamencemega"
        ("name", pa.string()),  # e.g. "Salamence-Mega"
        ("base_species", pa.string()),  # e.g. "Salamence"
        ("forme", pa.string()),  # e.g. "Mega"; "" for the base forme
        ("types", pa.list_(pa.string())),
        *((stat, pa.int16()) for stat in STATS),
        ("abilities", pa.list_(pa.string())),
        ("required_item", pa.string()),  # Mega stone etc., null if none
        ("battle_only", pa.list_(pa.string())),  # formes it reverts to out of battle
        ("weight_kg", pa.float64()),
        ("in_game", pa.bool_()),
        ("is_nonstandard", pa.string()),  # Showdown's reason it is unavailable, if any
        ("tier", pa.string()),
    ]
)

# Runs inside the Showdown clone and prints one JSON object per species.
EXPORT_SCRIPT = """
const {Dex} = require('./dist/sim');
const dex = Dex.mod('champions');
const rows = dex.species.all().filter(s => s.exists).map(s => ({
  id: s.id, name: s.name, base_species: s.baseSpecies, forme: s.forme || '',
  types: s.types, ...s.baseStats, abilities: Object.values(s.abilities),
  required_item: s.requiredItem || null,
  battle_only: s.battleOnly ? [].concat(s.battleOnly) : [],
  weight_kg: s.weightkg, in_game: !s.isNonstandard,
  is_nonstandard: s.isNonstandard || null, tier: s.tier || null,
}));
console.log(JSON.stringify(rows));
"""


@dataclass(frozen=True)
class Species:
    id: str
    name: str
    base_species: str
    forme: str
    types: tuple[str, ...]
    base_stats: dict[str, int]  #: keyed by ``calc.stats.STATS``
    abilities: tuple[str, ...]
    required_item: str | None
    weight_kg: float
    in_game: bool
    #: names of the formes this one reverts to out of battle (Mimikyu-Busted: Mimikyu)
    battle_only: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Species:
        return cls(
            id=row["id"],
            name=row["name"],
            base_species=row["base_species"],
            forme=row["forme"],
            types=tuple(row["types"]),
            base_stats={stat: row[stat] for stat in STATS},
            abilities=tuple(row["abilities"]),
            required_item=row["required_item"],
            weight_kg=row["weight_kg"],
            in_game=row["in_game"],
            battle_only=tuple(row.get("battle_only") or ()),
        )


class Pokedex:
    """Species looked up by any spelling of the name (``"Salamence-Mega"``,
    ``"salamencemega"``), via Showdown IDs."""

    def __init__(self, species: list[Species], showdown_commit: str | None = None) -> None:
        self._by_id = {s.id: s for s in species}
        self.showdown_commit = showdown_commit

    def __getitem__(self, name: str) -> Species:
        try:
            return self._by_id[to_id(name)]
        except KeyError:
            raise KeyError(f"no species {name!r} in the Champions pokedex") from None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and to_id(name) in self._by_id

    def __iter__(self) -> Iterator[Species]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)


def export_rows(showdown_dir: Path) -> list[dict[str, Any]]:
    """Every species in the clone's Champions mod, as rows of ``POKEDEX_SCHEMA``."""
    return json.loads(showdown.run_script(showdown_dir, EXPORT_SCRIPT))


def write_pokedex(
    rows: list[dict[str, Any]], path: Path, showdown_commit: str | None
) -> pa.Table:
    table = pa.Table.from_pylist(rows, schema=POKEDEX_SCHEMA)
    table = table.replace_schema_metadata({"showdown_commit": showdown_commit or ""})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table


def load_pokedex(path: Path = DEFAULT_PATH) -> Pokedex:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/export_pokedex.py first")
    table = pq.read_table(path)
    commit = (table.schema.metadata or {}).get(b"showdown_commit", b"").decode() or None
    return Pokedex([Species.from_row(row) for row in table.to_pylist()], commit)
