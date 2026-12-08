"""Minimal damage calculator: the exact distribution of one move's damage.

Follows Showdown's ``getDamage`` / ``modifyDamage`` order for the parts it models:

    base = floor(floor(floor(2L/5 + 2) * BP * A / D) / 50) + 2
    crit x1.5 (floor) -> random roll 85..100% (16 rolls) -> STAB x1.5 (pokeRound)
    -> type effectiveness (x2 per weakness, floor /2 per resistance) -> burn x0.5 on
    physical moves -> at least 1

with a critical hit chance of 1/24 and the move's accuracy. A and D are the Champions
stats (``calc.stats``) after stat stages (``speed.boosted_stat``).

APPROXIMATIONS (Part 3 search agent, ``balance_a`` mirror):

- Move base power, type, category, accuracy, and priority come from poke-env's gen 9
  data, not the Champions mod (some Champions moves have changed stats).
- Abilities and items are ignored except Levitate's Ground immunity, so e.g. Black
  Glasses (x1.2 Dark), Supreme Overlord, Rough Skin, Sitrus Berry, and Life Orb are not
  modelled. Weather, terrain, screens, and spread moves are not modelled either.
- A critical hit keeps the attacker's negative Attack stages and the defender's positive
  Defense stages (Showdown ignores both on a crit).
- Multi-hit moves are scaled by poke-env's ``expected_hits`` instead of rolled per hit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from poke_env.battle import Move, MoveCategory, PokemonType
from poke_env.data import GenData

from champions.calc.speed import boosted_stat

LEVEL = 50
CRIT_CHANCE = 1 / 24
ROLLS = tuple(range(85, 101))  # 16 equally likely rolls
_TYPE_CHART = GenData.from_gen(9).type_chart


@dataclass(frozen=True)
class Combatant:
    """What the calculator needs to know about one active Pokémon."""

    stats: dict[str, int]  #: Champions stats, keyed like ``calc.stats.STATS``
    types: tuple[str, ...]  #: lower-case type names
    boosts: dict[str, int]
    ability: str | None = None
    status: str | None = None  #: Showdown status ID, e.g. "brn", "par"


def _poke_round(value: float) -> int:
    """Showdown's ``modify`` rounding: round half down."""
    return math.ceil(value - 0.5)


def is_damaging(move: Move) -> bool:
    """Whether a move deals damage by the base formula (not a status move, base power >
    0; fixed-damage and variable-power moves have base power 0 in the data)."""
    return move.category != MoveCategory.STATUS and move.base_power > 0


def type_multiplier(move: Move, defender: Combatant) -> float:
    if move.type == PokemonType.GROUND and (defender.ability or "").lower() == "levitate":
        return 0.0
    types = [PokemonType.from_name(t) for t in defender.types]
    return move.type.damage_multiplier(
        types[0], types[1] if len(types) > 1 else None, type_chart=_TYPE_CHART
    )


def damage_rolls(move: Move, attacker: Combatant, defender: Combatant,
                 crit: bool = False) -> list[int]:
    """The 16 equally likely damage values of a hit (0 for status moves and immunities)."""
    if not is_damaging(move):
        return [0] * len(ROLLS)
    effectiveness = type_multiplier(move, defender)
    if effectiveness == 0:
        return [0] * len(ROLLS)
    physical = move.category == MoveCategory.PHYSICAL
    a_stat, d_stat = ("atk", "def") if physical else ("spa", "spd")
    atk = boosted_stat(attacker.stats[a_stat], attacker.boosts.get(a_stat, 0))
    dfn = boosted_stat(defender.stats[d_stat], defender.boosts.get(d_stat, 0))
    base = math.floor(math.floor(math.floor(2 * LEVEL / 5 + 2) * move.base_power * atk / dfn) / 50) + 2
    if crit:
        base = math.floor(base * 1.5)
    stab = move.type.name.lower() in attacker.types
    rolls = []
    for roll in ROLLS:
        damage = math.floor(base * roll / 100)
        if stab:
            damage = _poke_round(damage * 1.5)
        multiplier = effectiveness
        while multiplier >= 2:
            damage *= 2
            multiplier /= 2
        while multiplier <= 0.5:
            damage = math.floor(damage / 2)
            multiplier *= 2
        if physical and attacker.status == "brn":
            damage = math.floor(damage / 2)
        damage = max(1, damage)
        rolls.append(round(damage * move.expected_hits))
    return rolls


def damage_distribution(move: Move, attacker: Combatant,
                        defender: Combatant) -> dict[float, float]:
    """{damage as a fraction of the defender's max HP: probability}, including misses."""
    accuracy = 1.0 if move.accuracy is True else float(move.accuracy)
    max_hp = defender.stats["hp"]
    dist: dict[float, float] = {}

    def add(fraction: float, p: float) -> None:
        if p > 0:
            dist[fraction] = dist.get(fraction, 0.0) + p

    add(0.0, 1 - accuracy)
    per_roll = accuracy / len(ROLLS)
    for crit, p_crit in ((False, 1 - CRIT_CHANCE), (True, CRIT_CHANCE)):
        for damage in damage_rolls(move, attacker, defender, crit):
            add(damage / max_hp, per_roll * p_crit)
    return dist
