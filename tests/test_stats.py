"""Stat formula and pokedex tests.

The oracle tests at the bottom compare ``calc_stats`` with the stats Showdown's own sim
computes, for every in-game species; they need the built Showdown clone (not the server)
and are skipped without it.
"""

import json
import random
from pathlib import Path

import pytest

from champions.calc.stats import (
    MAX_SP_PER_STAT,
    MAX_SP_TOTAL,
    NATURES,
    STATS,
    calc_stat,
    calc_stats,
    nature_effect,
)
from champions.data.pokedex import (
    POKEDEX_SCHEMA,
    export_rows,
    load_pokedex,
    write_pokedex,
)
from champions.sim import showdown
from helpers import SHOWDOWN_DIR, needs_clone

TEAMS_DIR = Path(__file__).resolve().parents[1] / "teams"

SALAMENCE = {"hp": 95, "atk": 135, "def": 80, "spa": 110, "spd": 80, "spe": 100}
SALAMENCE_MEGA = {"hp": 95, "atk": 145, "def": 130, "spa": 120, "spd": 90, "spe": 120}


# ---------------------------------------------------------------- formula


def test_hand_computed_stats():
    # Values checked against Showdown for teams/singles_3v3/smogon_salamence.txt.
    stats = calc_stats(SALAMENCE, {"hp": 1, "atk": 32, "spd": 1, "spe": 32}, "Adamant")
    assert stats == {"hp": 171, "atk": 205, "def": 100, "spa": 117, "spd": 101, "spe": 152}
    mega = calc_stats(SALAMENCE_MEGA, {"hp": 1, "def": 32, "spe": 32}, "Timid")
    assert mega == {"hp": 171, "atk": 148, "def": 182, "spa": 140, "spd": 110, "spe": 189}


def test_nature_truncates_after_multiplying():
    # 60 + 0 + 20 = 80; x1.1 = 88; x0.9 = 72. 61 + 20 = 81; x1.1 = 89.1 -> 89.
    assert calc_stat("spe", 60, 0, "Jolly") == 88
    assert calc_stat("spe", 60, 0, "Brave") == 72
    assert calc_stat("spe", 61, 0, "Timid") == 89
    assert calc_stat("spe", 61, 0, "Quiet") == 72  # 72.9 -> 72
    assert calc_stat("hp", 60, 32, "Bold") == 167  # natures never touch HP


def test_nature_names_are_case_insensitive():
    assert nature_effect("adamant") == nature_effect(" Adamant ") == ("atk", "spa")
    assert nature_effect("Serious") == (None, None)


def test_nature_table_covers_every_raise_lower_pair_once():
    assert len(NATURES) == 25
    effects = [e for e in NATURES.values() if e != (None, None)]
    assert len(effects) == len(set(effects)) == 20
    assert all(up != down and {up, down} <= set(STATS[1:]) for up, down in effects)


@pytest.mark.parametrize(
    "call",
    [
        lambda: calc_stat("spe", 100, MAX_SP_PER_STAT + 1),
        lambda: calc_stat("spe", 100, -1),
        lambda: calc_stat("speed", 100, 0),
        lambda: calc_stat("spe", 100, 0, "Brash"),
        lambda: calc_stats(SALAMENCE, {"atk": 32, "spe": 32, "hp": MAX_SP_TOTAL - 63}),
        lambda: calc_stats(SALAMENCE, {"sp_spe": 32}),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


def test_missing_skill_points_default_to_zero():
    assert calc_stats(SALAMENCE, {}) == calc_stats(SALAMENCE, dict.fromkeys(STATS, 0))


# ---------------------------------------------------------------- pokedex file


def _row(**overrides):
    row = {
        "id": "salamencemega", "name": "Salamence-Mega", "base_species": "Salamence",
        "forme": "Mega", "types": ["Dragon", "Flying"], **SALAMENCE_MEGA,
        "abilities": ["Aerilate"], "required_item": "Salamencite", "battle_only": [],
        "weight_kg": 112.6, "in_game": True, "is_nonstandard": None, "tier": "Uber",
    }  # fmt: skip
    return {**row, **overrides}


def test_pokedex_round_trip(tmp_path):
    rows = [_row(), _row(id="mew", name="Mew", base_species="Mew", forme="",
                         in_game=False, is_nonstandard="Unobtainable")]  # fmt: skip
    path = tmp_path / "pokedex.parquet"
    write_pokedex(rows, path, "abc123")
    dex = load_pokedex(path)
    assert len(dex) == 2 and dex.showdown_commit == "abc123"
    mega = dex["Salamence-Mega"]
    assert mega is dex["salamencemega"] and "SALAMENCE MEGA" in dex
    assert mega.base_stats == SALAMENCE_MEGA
    assert mega.types == ("Dragon", "Flying") and mega.weight_kg == 112.6
    assert not dex["Mew"].in_game
    with pytest.raises(KeyError):
        dex["Missingno"]


def test_load_pokedex_explains_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_pokedex"):
        load_pokedex(tmp_path / "nope.parquet")


# ---------------------------------------------------------------- Showdown oracle


# Builds battles (24 Pokémon per side at most in Custom Game) from the sets on stdin and
# prints the stats the sim computed for each, with the base stats it used.
ORACLE_SCRIPT = """
const {Battle, Dex} = require('./dist/sim');
const sets = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = [];
for (let i = 0; i < sets.length; i += 24) {
  const team = sets.slice(i, i + 24).map(s => ({moves: ['splash'], level: 50, ...s}));
  const battle = new Battle({formatid: 'gen9championscustomgame'});
  battle.setPlayer('p1', {team});
  battle.setPlayer('p2', {team});
  for (const p of battle.p1.pokemon) {
    out.push({species: p.species.name, base: p.species.baseStats,
      stats: {hp: p.maxhp, ...p.storedStats}});
  }
}
const natures = {};
for (const n of Dex.mod('champions').natures.all()) natures[n.name] = [n.plus || null, n.minus || null];
console.log(JSON.stringify({out, natures}));
"""


def _random_skill_points(rng: random.Random) -> dict[str, int]:
    points = dict.fromkeys(STATS, 0)
    budget = rng.choice([0, rng.randint(1, MAX_SP_TOTAL), MAX_SP_TOTAL])
    while budget:
        stat = rng.choice([s for s in STATS if points[s] < MAX_SP_PER_STAT])
        add = min(budget, MAX_SP_PER_STAT - points[stat], rng.randint(1, MAX_SP_PER_STAT))
        points[stat] += add
        budget -= add
    return points


def _run_oracle(sets: list[dict]) -> dict:
    return json.loads(showdown.run_script(SHOWDOWN_DIR, ORACLE_SCRIPT, json.dumps(sets)))


@needs_clone
def test_export_reads_champions_species():
    rows = export_rows(SHOWDOWN_DIR)
    assert set(rows[0]) == set(POKEDEX_SCHEMA.names)
    by_name = {r["name"]: r for r in rows}
    assert by_name["Garchomp"]["in_game"] and by_name["Salamence-Mega"]["in_game"]
    assert {k: by_name["Salamence-Mega"][k] for k in STATS} == SALAMENCE_MEGA
    assert 300 < sum(r["in_game"] for r in rows) < len(rows)


@needs_clone
def test_formula_matches_showdown_for_every_in_game_species():
    rng = random.Random(20261017)
    species = sorted(r["name"] for r in export_rows(SHOWDOWN_DIR) if r["in_game"])
    sets = [
        {"species": name, "nature": rng.choice(list(NATURES)),
         "evs": _random_skill_points(rng)}
        for name in species
    ]  # fmt: skip
    result = _run_oracle(sets)
    assert {k: tuple(v) for k, v in result["natures"].items()} == NATURES
    mismatches = [
        (s["species"], s["nature"], s["evs"], got["stats"])
        for s, got in zip(sets, result["out"], strict=True)
        if calc_stats(got["base"], s["evs"], s["nature"]) != got["stats"]
    ]
    assert not mismatches, mismatches[:5]


@pytest.mark.slow  # about 50 Node runs (~40 s)
@needs_clone
def test_formula_matches_showdown_for_team_files():
    script = (
        "const {Teams} = require('./dist/sim');"
        "const t = require('fs').readFileSync(0, 'utf8');"
        "console.log(JSON.stringify(Teams.import(t)));"
    )
    checked = 0
    for path in sorted(TEAMS_DIR.rglob("*.txt")):
        sets = json.loads(
            showdown.run_script(SHOWDOWN_DIR, script, path.read_text("utf-8"))
        )
        for s, got in zip(sets, _run_oracle(sets)["out"], strict=True):
            evs = {stat: s["evs"].get(stat, 0) for stat in STATS}
            assert calc_stats(got["base"], evs, s["nature"]) == got["stats"], path.name
            checked += 1
    assert checked
