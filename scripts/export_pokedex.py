"""Export Champions species data (base stats etc.) from the Showdown clone to parquet.

    python scripts/export_pokedex.py             # -> data/staging/champions_pokedex.parquet

Reads the clone at $SHOWDOWN_DIR (default ../pokemon-showdown) through
Dex.mod('champions'); see champions/data/pokedex.py. No network access. Rerun after
updating the clone; the Showdown commit is stored in the file's metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from champions.data.pokedex import DEFAULT_PATH, export_rows, write_pokedex
from champions.sim import showdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()

    showdown_dir = showdown.default_showdown_dir()
    if not showdown.has_built_clone(showdown_dir):
        raise SystemExit(
            f"no built Showdown clone at {showdown_dir}; set SHOWDOWN_DIR, or run "
            "scripts/start_showdown.sh once to build it"
        )
    commit = showdown.commit(showdown_dir)
    table = write_pokedex(export_rows(showdown_dir), args.out, commit)
    in_game = sum(table.column("in_game").to_pylist())
    print(
        f"{args.out}: {table.num_rows} species ({in_game} in game), "
        f"Showdown commit {commit}"
    )


if __name__ == "__main__":
    main()
