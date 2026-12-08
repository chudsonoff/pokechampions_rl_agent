"""Pull in-game ladder usage from championsbattledata.com into data/staging/.

    python scripts/fetch_usage.py                     # Singles, top 30 Pokémon
    python scripts/fetch_usage.py --top 60 --csv      # more Pokémon, plus CSV copies

Writes (suffix is the format, lowercased):
    data/staging/cbd_usage_rank_singles.parquet    every Pokémon's usage rank
    data/staging/cbd_set_usage_singles.parquet     top-10 moves, items, abilities,
                                                   natures, SP spreads, teammates
Raw responses are cached in data/raw/championsbattledata/<date>/ and logged in
data/raw/manifest.jsonl; rerunning on the same day makes no new requests unless
--refresh is given. Costs 1 request + 1 per Pokémon, at most one every 1.5 s.

Data credit: Pokémon Champions Battle Data (https://championsbattledata.com), fan-run.
"""

from __future__ import annotations

import argparse

import pyarrow.csv as pacsv

from champions.data.battle_data import (
    FORMATS,
    SET_USAGE_SCHEMA,
    USAGE_RANK_SCHEMA,
    CachedClient,
    pull,
    write_table,
)
from champions.sim.showdown import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--format", default="Singles", choices=FORMATS)
    parser.add_argument("--top", type=int, default=30, help="Pokémon to pull set usage for")
    parser.add_argument("--refresh", action="store_true", help="ignore today's cache")
    parser.add_argument("--csv", action="store_true", help="also write CSV copies")
    args = parser.parse_args()

    client = CachedClient(DATA_DIR / "raw", refresh=args.refresh)
    ranking, sets = pull(client, args.format, args.top)

    suffix = args.format.lower()
    outputs = (
        ("cbd_usage_rank", ranking, USAGE_RANK_SCHEMA),
        ("cbd_set_usage", sets, SET_USAGE_SCHEMA),
    )
    for stem, rows, schema in outputs:
        path = DATA_DIR / "staging" / f"{stem}_{suffix}.parquet"
        table = write_table(rows, schema, path)
        if args.csv:
            pacsv.write_csv(table, path.with_suffix(".csv"))
        print(f"{table.num_rows:>6} rows -> {path.relative_to(REPO_ROOT)}")
    print(
        f"{client.requests_made} requests made; the rest came from "
        f"{client.cache_dir.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
