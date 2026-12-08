"""Pull Smogon usage stats named in a request plan into data/staging/.

    python scripts/fetch_smogon.py configs/data/smogon_2026-09.yaml --csv

Requests exactly the URLs listed in the plan, with exactly the plan's headers, so the
plan file is what to review before running this. Files already in data/raw/smogon/ are
not requested again unless --refresh is given. For each file, writes
    data/staging/smogon_usage_<format>_<cutoff>_<month>.parquet       usage % per Pokémon
    data/staging/smogon_set_usage_<format>_<cutoff>_<month>.parquet   moves, items,
                                                 abilities, spreads, teammates

Data credit: Smogon University usage statistics (https://www.smogon.com/stats/).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.csv as pacsv

from champions.data.battle_data import write_table
from champions.data.smogon import (
    SET_USAGE_SCHEMA,
    USAGE_SCHEMA,
    fetch_plan,
    load_plan,
    parse_chaos,
)
from champions.sim.showdown import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path, help="request plan YAML in configs/data/")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache")
    parser.add_argument("--csv", action="store_true", help="also write CSV copies")
    args = parser.parse_args()

    plan = load_plan(args.plan)
    for entry, chaos in fetch_plan(plan, DATA_DIR / "raw", args.refresh):
        usage, sets = parse_chaos(chaos, plan["month"])
        suffix = f"{entry['format']}_{entry['cutoff']}_{plan['month']}"
        outputs = (
            ("smogon_usage", usage, USAGE_SCHEMA),
            ("smogon_set_usage", sets, SET_USAGE_SCHEMA),
        )
        for stem, rows, schema in outputs:
            path = DATA_DIR / "staging" / f"{stem}_{suffix}.parquet"
            table = write_table(rows, schema, path)
            if args.csv:
                pacsv.write_csv(table, path.with_suffix(".csv"))
            print(f"{table.num_rows:>6} rows -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
