"""Offline tests for the usage-based team builder (fake usage rows and dex)."""

import numpy as np
import pytest

from champions.data.smogon import SP_STATS
from champions.data.teams import (
    Dex,
    UsageIndex,
    build_set,
    build_team,
    export_team,
    move_options,
    pick_teams,
    sample_members,
    sample_moves,
    sample_team,
)


def species(name, base=None, required_item=None, abilities=("Pressure",)):
    return {
        "name": name,
        "base": base or name,
        "required_item": required_item,
        "abilities": list(abilities),
    }


DEX = Dex(
    species={
        "Dragon-Mega": species("Dragon-Mega", "Dragon", "dragonite", ["Aerilate"]),
        "Dragon": species("Dragon", abilities=["Intimidate", "Moxie"]),
        "Seal": species("Seal"),
        "Ghost": species("Ghost"),
        "Shark": species("Shark"),
        "Bug-Mega": species("Bug-Mega", "Bug", "bugite"),
        "Bug": species("Bug"),
    },
    moves={
        "quake": {"name": "Quake", "status": False},
        "slash": {"name": "Slash", "status": False},
        "bite": {"name": "Bite", "status": False},
        "surf": {"name": "Surf", "status": False},
        "tackle": {"name": "Tackle", "status": False},
        "rocks": {"name": "Rocks", "status": True},
    },
    items={
        "scarf": {"name": "Scarf", "no_status": True, "mega_stone": False},
        "berry": {"name": "Berry", "no_status": False, "mega_stone": False},
        "orb": {"name": "Orb", "no_status": False, "mega_stone": False},
        "dragonite": {"name": "Dragonite", "no_status": False, "mega_stone": True},
        "bugite": {"name": "Bugite", "no_status": False, "mega_stone": True},
    },
    abilities={
        "pressure": "Pressure",
        "aerilate": "Aerilate",
        "intimidate": "Intimidate",
        "moxie": "Moxie",
    },
)


def options(pokemon, category, names):
    return [
        {
            "pokemon": pokemon,
            "category": category,
            "rank": rank,
            "name": name,
            "pct": 100.0 / rank,
            "nature": None,
            **dict.fromkeys(SP_STATS),
        }
        for rank, name in enumerate(names, start=1)
    ]


def entry(pokemon, items, moves, teammates, abilities=("pressure",)):
    spread = options(pokemon, "spread", ["Jolly:2/32/0/0/0/32"])[0]
    spread.update(nature="Jolly", **dict(zip(SP_STATS, (2, 32, 0, 0, 0, 32), strict=True)))
    return [
        *options(pokemon, "held_item", items),
        *options(pokemon, "move", moves),
        *options(pokemon, "ability", abilities),
        *options(pokemon, "teammate", teammates),
        spread,
    ]


# "nothing" is how parse_chaos records an empty move slot.
ALL_MOVES = ["quake", "rocks", "nothing", "slash", "bite", "surf", "tackle"]
SET_ROWS = [
    *entry("Dragon-Mega", ["dragonite"], ALL_MOVES, ["Seal", "Ghost"], ["aerilate"]),
    *entry("Dragon", ["berry"], ALL_MOVES, [], ["moxie", "intimidate"]),
    *entry("Seal", ["scarf", "berry"], ALL_MOVES, ["Dragon-Mega", "Ghost"]),
    *entry("Ghost", ["scarf", "nothing", "berry", "orb"], ALL_MOVES, ["Seal"]),
    *entry("Shark", ["dragonite", "orb"], ALL_MOVES, ["Bug-Mega", "Dragon"]),
    *entry("Bug-Mega", ["bugite"], ALL_MOVES, ["Shark"]),
    *entry("Bug", ["berry"], ALL_MOVES, []),
]
WEIGHTS = {"Dragon-Mega": 300, "Seal": 200, "Ghost": 150, "Shark": 120, "Bug-Mega": 90,
           "Dragon": 60, "Bug": 5}  # fmt: skip
USAGE_ROWS = [
    {"pokemon": name, "usage_rank": rank, "weighted_count": weight}
    for rank, (name, weight) in enumerate(WEIGHTS.items(), start=1)
]
INDEX = UsageIndex(USAGE_ROWS, SET_ROWS)


def test_set_uses_top_options_and_skips_empty_slots():
    ghost = build_set("Ghost", INDEX, DEX, taken_items=frozenset({"scarf"}))
    assert ghost.item == "Berry"  # scarf is taken and "nothing" is not an item
    assert ghost.moves == ("Quake", "Rocks", "Slash", "Bite")
    assert (ghost.nature, ghost.skill_points) == ("Jolly", (2, 32, 0, 0, 0, 32))
    assert ghost.ability == "Pressure"


def test_choice_item_drops_status_moves():
    seal = build_set("Seal", INDEX, DEX)
    assert seal.item == "Scarf"
    assert seal.moves == ("Quake", "Slash", "Bite", "Surf")


def test_mega_entry_becomes_base_species_with_stone_and_base_ability():
    dragon = build_set("Dragon-Mega", INDEX, DEX)
    assert (dragon.species, dragon.usage_name, dragon.item) == (
        "Dragon",
        "Dragon-Mega",
        "Dragonite",
    )
    assert dragon.ability == "Moxie"  # most-used ability of the base form, not Aerilate


def test_non_mega_entry_never_takes_a_mega_stone():
    assert build_set("Shark", INDEX, DEX).item == "Orb"


def test_pick_teams_follows_teammates_without_sharing_or_doubling_megas():
    teams = pick_teams(INDEX, DEX, n_teams=2, min_weight=50)
    assert teams[0] == ["Dragon-Mega", "Seal", "Ghost"]
    # Shark's top partner is Bug-Mega. Dragon then completes the team: it is not a
    # Mega, and team 1 used the separate Dragon-Mega entry.
    assert teams[1] == ["Shark", "Bug-Mega", "Dragon"]
    flat = [name for team in teams for name in team]
    assert len(set(flat)) == len(flat)
    for team in teams:
        assert sum(bool(DEX.species[m]["required_item"]) for m in team) <= 1
        assert len({DEX.species[m]["base"] for m in team}) == len(team)


def test_pick_teams_respects_the_weight_floor():
    with pytest.raises(ValueError, match="min_weight"):
        pick_teams(INDEX, DEX, n_teams=2, min_weight=100)  # only four Pokémon qualify


def test_team_has_no_duplicate_items_and_exports_in_showdown_format():
    sets = build_team(["Dragon-Mega", "Seal", "Ghost"], INDEX, DEX)
    assert [s.item for s in sets] == ["Dragonite", "Scarf", "Berry"]
    text = export_team(sets)
    assert text.split("\n\n")[1] == (
        "Seal @ Scarf\n"
        "Ability: Pressure\n"
        "Level: 50\n"
        "EVs: 2 HP / 32 Atk / 32 Spe\n"
        "Jolly Nature\n"
        "- Quake\n- Slash\n- Bite\n- Surf"
    )
    assert text.endswith("\n") and text.count("\n\n") == 2


def test_sample_moves_draws_distinct_moves_weighted_by_pct():
    rng = np.random.default_rng(0)
    options = [("a", 90.0), ("b", 80.0), ("c", 10.0), ("d", 10.0), ("e", 1.0)]
    draws = [sample_moves(options, rng) for _ in range(2000)]
    assert all(len(set(d)) == 4 for d in draws)
    counts = {m: sum(m in d for d in draws) for m, _ in options}
    assert counts["a"] > counts["c"] > counts["e"]
    assert sample_moves(options[:2], rng) in (["a", "b"], ["b", "a"])  # fewer than 4


def test_move_options_are_the_top_n_without_empty_slots_or_banned_status():
    assert [m for m, _ in move_options("Ghost", INDEX, DEX, top_n=3)] == [
        "quake", "rocks", "slash"]  # fmt: skip
    assert "rocks" not in [m for m, _ in move_options("Seal", INDEX, DEX, "scarf")]


def test_sample_members_follows_previous_teammate_and_is_reproducible():
    teams = [sample_members(INDEX, DEX, np.random.default_rng(s), 4, 50) for s in range(50)]
    assert teams[0] == sample_members(INDEX, DEX, np.random.default_rng(0), 4, 50)
    pool = [p for p, w in WEIGHTS.items() if w >= 50]

    def fits(name, team):
        mega = DEX.species[name]["required_item"]
        return DEX.species[name]["base"] not in {DEX.species[m]["base"] for m in team} and not (
            mega and any(DEX.species[m]["required_item"] for m in team))

    for team in teams:
        assert "Bug" not in team  # below the weight floor
        assert len({DEX.species[m]["base"] for m in team}) == 4
        assert sum(bool(DEX.species[m]["required_item"]) for m in team) <= 1
        for i in range(1, len(team)):
            listed = [m for m in INDEX.teammate_pct(team[i - 1]) if m in pool
                      and fits(m, team[:i])]
            # the previous member's teammates are used whenever any of them fits
            assert team[i] in listed if listed else fits(team[i], team[:i])


def test_sample_team_keeps_modal_set_and_samples_legal_moves():
    sets = sample_team(["Seal", "Ghost", "Shark"], INDEX, DEX, np.random.default_rng(1))
    assert [s.item for s in sets] == ["Scarf", "Berry", "Orb"]
    assert "Rocks" not in sets[0].moves  # Choice Scarf
    for s in sets:
        assert len(set(s.moves)) == 4


def test_non_mega_forme_keeps_its_own_name():
    dex = Dex({**DEX.species, "Fox-Alola": species("Fox-Alola", "Fox")}, DEX.moves,
              DEX.items, DEX.abilities)
    rows = entry("Fox-Alola", ["berry"], ALL_MOVES, [])
    index = UsageIndex([{"pokemon": "Fox-Alola", "usage_rank": 1, "weighted_count": 99}], rows)
    assert build_set("Fox-Alola", index, dex).species == "Fox-Alola"


def test_sample_moves_always_includes_an_attack_when_one_exists():
    rng = np.random.default_rng(0)
    options = [("protect", 90.0), ("yawn", 80.0), ("roar", 70.0), ("rocks", 60.0),
               ("quake", 5.0)]
    status = frozenset({"protect", "yawn", "roar", "rocks"})
    draws = [sample_moves(options, rng, status=status) for _ in range(300)]
    assert all("quake" in d for d in draws)
    assert len(sample_moves(options[:4], rng, status=status)) == 4  # no attack exists
