"""In-game ladder usage from the Pokémon Champions Battle Data API.

Source: https://championsbattledata.com (fan-run; API guide at ``/api_guide``). Credit
it wherever this data is used, and keep the request rate low: every response is cached
under ``data/raw/championsbattledata/<pull date>/`` and never fetched twice in a day.

What the source provides, per format (``Singles`` / ``Doubles``):

- A **usage rank** for every Pokémon (``column_position`` in the API). Ranks only: there
  is no usage percentage, so relative popularity between Pokémon is ordinal.
- Per Pokémon, the **top 10** entries in each category: ``move``, ``held_item``,
  ``ability``, ``stat_alignment`` (nature), ``stat_points`` (Skill Point spread), and
  ``teammate``. All but ``teammate`` carry a percentage; teammates are ranked only.
  Because lists are cut at 10, percentages within a category need not cover all usage.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from champions.data.cache import CachedFetcher

BASE_URL = "https://championsbattledata.com"
SOURCE = "championsbattledata"
USER_AGENT = "pokemon-champions-rl-research/0.1 (academic project; cached, rate-limited)"
FORMATS = ("Singles", "Doubles")

#: One row per Pokémon per format.
USAGE_RANK_SCHEMA = pa.schema(
    [
        ("pull_date", pa.string()),  # UTC date the data was fetched
        ("data_version", pa.string()),  # the source's own version stamp
        ("format", pa.string()),
        ("usage_rank", pa.int32()),
        ("pokemon", pa.string()),  # Showdown species name, e.g. "Rotom-Wash"
        ("showdown_id", pa.string()),
        ("type_1", pa.string()),
        ("type_2", pa.string()),
    ]
)

#: One row per (Pokémon, category, rank): the top-10 lists described above.
SET_USAGE_SCHEMA = pa.schema(
    [
        ("pull_date", pa.string()),
        ("format", pa.string()),
        ("season", pa.string()),
        ("usage_rank", pa.int32()),  # the Pokémon's own usage rank
        ("pokemon", pa.string()),
        ("showdown_id", pa.string()),
        ("category", pa.string()),
        ("rank", pa.int32()),  # rank within the category
        ("name", pa.string()),  # move/item/ability/nature/teammate; null for stat_points
        ("pct", pa.float64()),  # null for teammates
        ("nature_up", pa.string()),  # stat_alignment rows only
        ("nature_down", pa.string()),
        ("sp_hp", pa.int32()),  # stat_points rows only (Skill Points, 66 total)
        ("sp_atk", pa.int32()),
        ("sp_def", pa.int32()),
        ("sp_spa", pa.int32()),
        ("sp_spd", pa.int32()),
        ("sp_spe", pa.int32()),
    ]
)

_SP_COLUMNS = {
    "sp_hp": "hp_points",
    "sp_atk": "attack_points",
    "sp_def": "defense_points",
    "sp_spa": "sp_atk_points",
    "sp_spd": "sp_def_points",
    "sp_spe": "speed_points",
}


class CachedClient:
    """The API through the shared on-disk cache, one cache folder per pull date."""

    def __init__(
        self,
        raw_dir: Path,
        pull_date: str | None = None,
        min_interval_s: float = 1.5,
        refresh: bool = False,
    ) -> None:
        self.pull_date = pull_date or datetime.now(UTC).strftime("%Y-%m-%d")
        self.cache_dir = raw_dir / SOURCE / self.pull_date
        self._fetcher = CachedFetcher(
            raw_dir, SOURCE, {"User-Agent": USER_AGENT}, min_interval_s, refresh
        )

    @property
    def requests_made(self) -> int:
        return self._fetcher.requests_made

    def get_json(self, route: str) -> Any:
        """``route`` is the path after the host, e.g. ``api/battle/Singles/garchomp``."""
        return self._fetcher.get_json(
            f"{BASE_URL}/{route}", f"{self.pull_date}/{route}.json"
        )


def usage_ranking(index: dict[str, Any], fmt: str, pull_date: str) -> list[dict[str, Any]]:
    """Every Pokémon with current data in ``fmt``, ordered by usage rank.

    Read from the API index alone (no per-Pokémon requests). The rank is the
    ``column_position`` the source attaches to each Pokémon's rows.
    """
    rows = []
    for entry in index["pokemon"]:
        summary = entry.get("summary") or {}
        current = (summary.get("battleSummary") or {}).get("Current", {}).get(fmt) or {}
        top = next(iter((current.get("top") or {}).values()), None)
        if not top:
            continue  # no ladder data for this Pokémon in this format
        types = [*(summary.get("types") or []), None, None]
        rows.append(
            {
                "pull_date": pull_date,
                "data_version": index.get("dataVersion"),
                "format": fmt,
                "usage_rank": top["column_position"],
                "pokemon": entry["showdownName"],
                "showdown_id": entry["showdownId"],
                "type_1": types[0],
                "type_2": types[1],
            }
        )
    return sorted(rows, key=lambda r: r["usage_rank"])


def set_usage_rows(payload: dict[str, Any], pull_date: str) -> list[dict[str, Any]]:
    """Tidy rows from one ``/api/battle/<format>/<id>`` response."""
    rows = []
    for raw in payload["rows"]:
        row = {
            "pull_date": pull_date,
            "format": payload["format"],
            "season": payload.get("season"),
            "usage_rank": raw["column_position"],
            "pokemon": raw["pokemon"],
            "showdown_id": payload["showdownId"],
            "category": raw["category"],
            "rank": raw["rank"],
            "name": raw["name"] or None,
            "pct": raw.get("percentage_value"),
            "nature_up": raw.get("stat_up") or None,
            "nature_down": raw.get("stat_down") or None,
        }
        for column, source in _SP_COLUMNS.items():
            value = raw.get(source)
            row[column] = None if value in ("", None) else int(value)
        rows.append(row)
    return rows


def pull(
    client: CachedClient, fmt: str = "Singles", top: int = 30
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch the usage ranking and the set usage of the ``top`` most-used Pokémon.

    Returns ``(usage_rank_rows, set_usage_rows)``. Costs one request for the index plus
    one per Pokémon, minus whatever is already cached for ``client.pull_date``.
    """
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")
    ranking = usage_ranking(client.get_json("api/index"), fmt, client.pull_date)
    sets: list[dict[str, Any]] = []
    for entry in ranking[:top]:
        payload = client.get_json(f"api/battle/{fmt}/{entry['showdown_id']}")
        sets.extend(set_usage_rows(payload, client.pull_date))
    return ranking, sets


def write_table(rows: list[dict[str, Any]], schema: pa.Schema, path: Path) -> pa.Table:
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table
