"""Builds fixed teams from Smogon usage rows (``champions.data.smogon``).

Deterministic and deliberately simple, so every team traces back to the usage data:

- **Who:** each team starts from the most-used Pokémon not already on a team, then adds
  the Pokémon most often seen alongside the current members (sum of teammate
  percentages). Teams never share a Pokémon, have one Mega at most, and no duplicate
  species or items. Only Pokémon with enough weighted data are considered.
- **Set:** most-used ability, item, and joint nature+SP spread, plus the four most-used
  moves.

APPROXIMATION: the usage data has no joint move/item statistics, so a set is assembled
from marginals and is not guaranteed to be one that anyone actually runs. The one
correction applied: status moves are skipped for Choice items and Assault Vest, which
cannot use them.

``sample_members`` / ``sample_team`` are the random counterpart, used to build a pool of
6-Pokémon teams for bring-3-of-6 battles: members follow a Markov chain over teammate
percentages and each set's 4 moves are drawn from its move distribution.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from champions.data.smogon import SP_STATS

_SP_LABELS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")


@dataclass(frozen=True)
class Dex:
    """Name and legality facts the builder needs, keyed by Showdown ID.

    Filled from the Showdown clone's Champions data (``scripts/build_teams.py``), so
    names and Mega stones are Champions-accurate rather than poke-env's gen 9 values.
    """

    #: Smogon species name -> {"name", "base", "required_item" (ID or None), "abilities"}
    species: Mapping[str, Mapping[str, Any]]
    #: move ID -> {"name", "status" (bool)}
    moves: Mapping[str, Mapping[str, Any]]
    #: item ID -> {"name", "no_status" (bool: Choice item or Assault Vest), "mega_stone"}
    items: Mapping[str, Mapping[str, Any]]
    #: ability ID -> display name
    abilities: Mapping[str, str]


@dataclass(frozen=True)
class PokemonSet:
    species: str  #: base species name as written in the team file
    usage_name: str  #: the Smogon entry it came from, e.g. "Salamence-Mega"
    item: str
    ability: str
    nature: str
    skill_points: tuple[int, ...]  #: HP/Atk/Def/SpA/SpD/Spe
    moves: tuple[str, ...]

    def export(self) -> str:
        """Showdown export text. Skill Points go on the ``EVs:`` line."""
        points = " / ".join(
            f"{n} {label}"
            for n, label in zip(self.skill_points, _SP_LABELS, strict=True)
            if n
        )
        lines = [
            f"{self.species} @ {self.item}",
            f"Ability: {self.ability}",
            "Level: 50",
            f"EVs: {points}",
            f"{self.nature} Nature",
            *(f"- {move}" for move in self.moves),
        ]
        return "\n".join(lines)


def to_id(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


class UsageIndex:
    """Smogon usage and set-usage rows, indexed for the builder."""

    def __init__(
        self, usage_rows: Sequence[Mapping[str, Any]], set_rows: Sequence[Mapping[str, Any]]
    ) -> None:
        self.usage = sorted(usage_rows, key=lambda r: r["usage_rank"])
        self.weight = {r["pokemon"]: r["weighted_count"] for r in self.usage}
        self._options: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for row in sorted(set_rows, key=lambda r: r["rank"]):
            self._options[row["pokemon"], row["category"]].append(row)

    def options(self, pokemon: str, category: str) -> list[Mapping[str, Any]]:
        """Options for one category, most used first."""
        return self._options.get((pokemon, category), [])

    def teammate_pct(self, pokemon: str) -> dict[str, float]:
        return {r["name"]: r["pct"] for r in self.options(pokemon, "teammate")}


def build_set(
    pokemon: str, index: UsageIndex, dex: Dex, taken_items: frozenset[str] = frozenset()
) -> PokemonSet:
    """The most-used set for one Smogon entry; ``taken_items`` are item IDs to avoid."""
    species = dex.species[pokemon]
    if species["required_item"]:
        # A Mega entry: the team file lists the base species holding the stone, with a
        # base-form ability (the entry itself only records the Mega's ability).
        item_id = species["required_item"]
        base_abilities = {to_id(a) for a in dex.species[species["base"]]["abilities"]}
        used = [r["name"] for r in index.options(species["base"], "ability")]
        ability_id = next(
            (a for a in used if a in base_abilities),
            to_id(dex.species[species["base"]]["abilities"][0]),
        )
    else:
        item_id = next(
            r["name"]
            for r in index.options(pokemon, "held_item")
            if r["name"] != "nothing"
            and r["name"] not in taken_items
            and not dex.items[r["name"]]["mega_stone"]
        )
        ability_id = index.options(pokemon, "ability")[0]["name"]

    moves = [dex.moves[m]["name"] for m, _ in move_options(pokemon, index, dex, item_id, 4)]
    spread = index.options(pokemon, "spread")[0]
    return PokemonSet(
        # Megas are written as their base form; other formes (Ninetales-Alola,
        # Rotom-Wash) keep their own name.
        species=species["base"] if species["required_item"] else species["name"],
        usage_name=pokemon,
        item=dex.items[item_id]["name"],
        ability=dex.abilities[ability_id],
        nature=spread["nature"],
        skill_points=tuple(spread[stat] for stat in SP_STATS),
        moves=tuple(moves),
    )


def pick_teams(
    index: UsageIndex,
    dex: Dex,
    n_teams: int,
    team_size: int = 3,
    min_weight: float = 50.0,
) -> list[list[str]]:
    """Choose who is on each team (Smogon entry names), most-used seed first."""
    pool = [r["pokemon"] for r in index.usage if r["weighted_count"] >= min_weight]
    used: set[str] = set()

    def is_mega(name: str) -> bool:
        return bool(dex.species[name]["required_item"])

    def fits(name: str, team: list[str]) -> bool:
        bases = {dex.species[member]["base"] for member in team}
        return (
            name not in used
            and dex.species[name]["base"] not in bases
            and not (is_mega(name) and any(is_mega(member) for member in team))
        )

    teams = []
    for seed in pool:
        if len(teams) == n_teams:
            break
        if seed in used:
            continue
        team = [seed]
        while len(team) < team_size:
            candidates = [name for name in pool if fits(name, team)]
            if not candidates:
                break
            # max() keeps the first of tied candidates, i.e. the more-used one.
            team.append(
                max(
                    candidates,
                    key=lambda c: sum(index.teammate_pct(m).get(c, 0.0) for m in team),
                )
            )
        if len(team) == team_size:
            teams.append(team)
            used.update(team)
    if len(teams) < n_teams:
        raise ValueError(
            f"only {len(teams)} teams of {team_size} fit in a pool of {len(pool)} Pokémon "
            f"with weighted_count >= {min_weight}; lower min_weight or n_teams"
        )
    return teams


def move_options(
    pokemon: str, index: UsageIndex, dex: Dex, item: str | None = None, top_n: int = 10
) -> list[tuple[str, float]]:
    """``(move ID, pct)`` of a Pokémon's ``top_n`` most-used moves, most used first.

    The candidate moves for both the team sampler and the opponent-moveset prior, so the
    two agree. Status moves are dropped for Choice items and Assault Vest (``item`` is
    an item ID), and so is the empty slot ``nothing``.
    """
    no_status = item is not None and dex.items[item]["no_status"]
    return [
        (r["name"], r["pct"])
        for r in index.options(pokemon, "move")
        if r["name"] != "nothing" and not (no_status and dex.moves[r["name"]]["status"])
    ][:top_n]


def sample_moves(
    options: Sequence[tuple[str, float]], rng: np.random.Generator, k: int = 4,
    status: frozenset[str] = frozenset(),
) -> list[str]:
    """``k`` distinct moves drawn one at a time with probability proportional to pct
    among those not yet drawn (sequential sampling without replacement).

    ``status`` lists the status (non-damaging) moves among the options: a draw made only
    of status moves is rejected and redrawn, so every set can attack (unless the
    options have no damaging move at all). This conditions the model on "at least one
    damaging move"; ``sim.beliefs.moveset_posterior`` applies the same condition.

    APPROXIMATION: the usage data has only per-move inclusion rates, not joint movesets,
    so this is a model of P(moveset | Pokémon), not an estimate of it.
    """
    names = [name for name, _ in options]
    can_attack = any(n not in status for n in names)
    while True:
        weights = np.array([pct for _, pct in options], dtype=float)
        chosen = []
        for _ in range(min(k, len(names))):
            p = weights / weights.sum()
            i = int(rng.choice(len(names), p=p))
            chosen.append(names[i])
            weights[i] = 0.0
        if not can_attack or any(m not in status for m in chosen):
            return chosen


def sample_members(
    index: UsageIndex,
    dex: Dex,
    rng: np.random.Generator,
    team_size: int = 6,
    min_weight: float = 30.0,
) -> list[str]:
    """One team (Smogon entry names) grown as a Markov chain over teammates.

    The first member is drawn with probability proportional to its weighted usage
    count; each later member is drawn from the **previous** member's teammate
    distribution, restricted to the pool and to members that fit (no duplicate base
    species, at most one Mega) and renormalised. If no listed teammate fits, the next
    member is drawn by usage instead.
    """
    pool = [r["pokemon"] for r in index.usage if r["weighted_count"] >= min_weight]
    if len(pool) < team_size:
        raise ValueError(f"pool of {len(pool)} is smaller than team_size={team_size}")

    def fits(name: str, team: list[str]) -> bool:
        bases = {dex.species[m]["base"] for m in team}
        mega = bool(dex.species[name]["required_item"])
        return dex.species[name]["base"] not in bases and not (
            mega and any(dex.species[m]["required_item"] for m in team)
        )

    def draw(weights: Mapping[str, float]) -> str:
        names = list(weights)
        w = np.array([weights[n] for n in names], dtype=float)
        return names[int(rng.choice(len(names), p=w / w.sum()))]

    team = [draw({p: index.weight[p] for p in pool})]
    while len(team) < team_size:
        mates = index.teammate_pct(team[-1])
        weights = {p: mates[p] for p in pool if p in mates and mates[p] > 0 and fits(p, team)}
        if not weights:
            weights = {p: index.weight[p] for p in pool if fits(p, team)}
        team.append(draw(weights))
    return team


def sample_team(
    members: Sequence[str],
    index: UsageIndex,
    dex: Dex,
    rng: np.random.Generator,
    top_n_moves: int = 10,
) -> list[PokemonSet]:
    """Sets for ``members``: most-used ability, item (no item twice), and spread, as in
    ``build_team``, with 4 moves sampled from the top ``top_n_moves`` (``sample_moves``;
    at least one of them a damaging move)."""
    sets = build_team(members, index, dex)
    sampled = []
    for member, base in zip(members, sets, strict=True):
        options = move_options(member, index, dex, to_id(base.item), top_n_moves)
        status = frozenset(m for m, _ in options if dex.moves[m]["status"])
        moves = tuple(dex.moves[m]["name"] for m in sample_moves(options, rng, status=status))
        sampled.append(replace(base, moves=moves))
    return sampled


def build_team(members: Sequence[str], index: UsageIndex, dex: Dex) -> list[PokemonSet]:
    """Sets for one team, with no item used twice."""
    # Mega stones are fixed, so reserve them before the other members choose.
    taken = {dex.species[m]["required_item"] for m in members} - {None}
    sets = []
    for member in members:
        pokemon_set = build_set(member, index, dex, frozenset(taken))
        taken.add(to_id(pokemon_set.item))
        sets.append(pokemon_set)
    return sets


def export_team(sets: Sequence[PokemonSet]) -> str:
    return "\n\n".join(s.export() for s in sets) + "\n"
