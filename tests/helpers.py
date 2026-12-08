"""Builders shared by the tests: snapshot states, priors files, synthetic value data.

Imported as ``from helpers import ...`` (pytest puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from champions.sim import showdown

REPO_ROOT = showdown.REPO_ROOT
#: The 3v3 Garchomp / Kingambit / Rotom-Wash team most tests play with.
BALANCE = REPO_ROOT / "teams" / "singles_3v3" / "balance_a.txt"

SHOWDOWN_DIR = showdown.default_showdown_dir()
needs_clone = pytest.mark.skipif(
    not showdown.has_built_clone(SHOWDOWN_DIR),
    reason=f"needs a built Showdown clone at {SHOWDOWN_DIR}",
)


def mon(species: str, hp: float = 1.0, *, active: bool = False, fainted: bool = False,
        status: str | None = None, boosts: dict[str, int] | None = None,
        item: str | None = None, revealed: bool = True, moves=()) -> dict[str, Any]:
    """One Pokémon of a ``sim.features.snapshot``."""
    return {"species": species, "hp": hp, "fainted": fainted, "active": active,
            "status": status, "boosts": dict(boosts or {}), "item": item,
            "revealed": revealed, "moves": list(moves)}


def state(own: list[dict], opp: list[dict], **extra: Any) -> dict[str, Any]:
    """A snapshot with an empty field; ``extra`` overrides (e.g. ``picked_size=3``)."""
    return {"own": own, "opp": opp, "weather": None, "terrain": None,
            "trick_room": False, "own_tailwind": False, "opp_tailwind": False, **extra}


def write_priors(path: Path, entries: list[dict[str, Any]]) -> Path:
    """A ``priors.json`` (``data.priors`` format) with the given entries."""
    path.write_text(json.dumps({"entries": entries}), "utf-8")
    return path


#: A single usage entry: Levitate Rotom-Wash.
ROTOM_WASH = {"entry": "Rotom-Wash", "species": "Rotom-Wash", "weight": 50.0,
              "item": "Leftovers", "ability": "Levitate", "nature": "Bold",
              "sp": {"hp": 32, "def": 32},
              "moves": [["hydropump", 80], ["voltswitch", 70], ["willowisp", 60],
                        ["thunderbolt", 40]]}

#: Feature names of ``synthetic``.
NAMES = ["lead", "noise"]


def synthetic(n_games: int = 300, seed: int = 0) -> pd.DataFrame:
    """Logged-decision rows of two-feature games: one side drifts ahead in ``lead`` and
    wins with probability sigmoid(final lead); ``noise`` is junk."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        lead, steps = 0.0, rng.integers(3, 9)
        trail = []
        for t in range(steps):
            lead += rng.normal(0, 1)
            trail.append((t, lead))
        won_a = int(rng.random() < 1 / (1 + np.exp(-lead)))
        for side, sign, won in (("a", 1, won_a), ("b", -1, 1 - won_a)):
            for t, value in trail:
                rows.append({"game_id": f"g{g}", "side": side, "decision_index": t,
                             "lead": sign * value, "noise": rng.normal(), "won": won})
    return pd.DataFrame(rows)
