"""Effective Speed and turn order, mirroring the Showdown clone's Champions mod.

Everything here is computed from the battle state **at decision time**, before either
side has chosen an action: the bots and agents only ever see that state.

**Effective Speed** (``sim/pokemon.ts::getStat``): the Speed stat (``calc.stats``), times
the stat-stage multiplier (truncated), times the chained modifiers below in Showdown's
4096-based fixed point (rounded to nearest, ties down), then halved and truncated for
paralysis. Only effects that are legal in Champions at Showdown commit 942cda71d are
modelled, and none of them differ from gen 9 there:

- items: Choice Scarf x1.5, Iron Ball x0.5 (both ignored with Klutz)
- abilities: Swift Swim (rain), Chlorophyll (sun), Sand Rush (sand), Slush Rush
  (snow) x2; Surge Surfer (Electric Terrain) x2; Unburden x2 after losing its item;
  Quick Feet x1.5 with any status, which also cancels the paralysis drop
- Tailwind x2; paralysis x0.5

**Turn order** (``sim/battle.ts::comparePriority``): switches before moves; then
priority, high first; then fractional priority (Quick Claw, Quick Draw, Stall); then
Speed, high first, reversed under Trick Room (the Champions mod negates Speed rather
than using mainline's 10000 - Speed); exact ties are a coin flip.

APPROXIMATION: since gen 8, Showdown recomputes Speeds after switches and Mega Evolution,
before moves resolve. A prediction from the decision-time state therefore misses Speed
changes that happen earlier in the same turn: a Pokémon Mega Evolving this turn moves at
its Mega Speed, and a Pokémon switching in brings its own Speed and switch-in effects
(e.g. weather from Drizzle).

Callers pass items, abilities, weather, and terrain as they currently *function*: e.g.
weather is None while Cloud Nine is active, and an ability suppressed by Gastro Acid is
None. Names may be display names or Showdown IDs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from champions.data.teams import to_id

BOOST_MULTIPLIERS = (1, 1.5, 2, 2.5, 3, 3.5, 4)

#: Switches resolve before any move (action order 103 vs 200 in Showdown), so give a
#: switch this priority; between two switches, Speed decides as for moves.
SWITCH_PRIORITY = 100

_WEATHER_ABILITIES = {
    "swiftswim": {"raindance", "primordialsea"},
    "chlorophyll": {"sunnyday", "desolateland"},
    "sandrush": {"sandstorm"},
    "slushrush": {"hail", "snowscape"},
}
_TERRAIN_ABILITIES = {"surgesurfer": "electricterrain"}


def _id(name: str | None) -> str:
    return to_id(name) if name else ""


@dataclass(frozen=True)
class SpeedState:
    """Everything about one active Pokémon that moves its effective Speed."""

    spe: int  #: Speed stat, from ``calc.stats``
    boost: int = 0  #: Speed stage, -6 to +6
    item: str | None = None
    ability: str | None = None
    status: str | None = (
        None  #: Showdown status ID: "par", "brn", "psn", "tox", "slp", "frz"
    )
    tailwind: bool = False  #: Tailwind active on this Pokémon's side
    unburden: bool = False  #: has lost its item since switching in (Unburden active)


@dataclass(frozen=True)
class Field:
    weather: str | None = None  #: Showdown ID, e.g. "raindance", "sunnyday", "snowscape"
    terrain: str | None = None  #: e.g. "electricterrain", "grassyterrain"
    trick_room: bool = False


NO_FIELD_EFFECTS = Field()


def boosted_stat(stat: int, boost: int) -> int:
    """A stat after stat stages (clamped to +-6), as Showdown truncates it."""
    boost = max(-6, min(6, boost))
    if boost >= 0:
        return math.floor(stat * BOOST_MULTIPLIERS[boost])
    return math.floor(stat / BOOST_MULTIPLIERS[-boost])


def _chain(modifier: int, factor: float) -> int:
    """Chain a factor onto a 4096-based modifier (``Battle.chainModify``)."""
    return (modifier * math.trunc(factor * 4096) + 2048) >> 12


def _apply(value: int, modifier: int) -> int:
    """Apply a 4096-based modifier to a value (``Battle.modify``)."""
    return (value * modifier + 2047) // 4096


def speed_factors(state: SpeedState, field: Field = NO_FIELD_EFFECTS) -> list[float]:
    """The chained Speed multipliers that apply, excluding stat stages and paralysis."""
    item, ability = _id(state.item), _id(state.ability)
    if ability == "klutz":
        item = ""
    factors = []
    if state.tailwind:
        factors.append(2)
    if item == "choicescarf":
        factors.append(1.5)
    elif item == "ironball":
        factors.append(0.5)
    if _id(field.weather) in _WEATHER_ABILITIES.get(ability, ()):
        factors.append(2)
    if ability in _TERRAIN_ABILITIES and _id(field.terrain) == _TERRAIN_ABILITIES[ability]:
        factors.append(2)
    if ability == "unburden" and state.unburden and not item:
        factors.append(2)
    if ability == "quickfeet" and state.status:
        factors.append(1.5)
    return factors


def effective_speed(state: SpeedState, field: Field = NO_FIELD_EFFECTS) -> int:
    """Speed as Showdown uses it for turn order (before Trick Room)."""
    speed = boosted_stat(state.spe, state.boost)
    modifier = 4096
    for factor in speed_factors(state, field):
        modifier = _chain(modifier, factor)
    speed = _apply(speed, modifier)
    if _id(state.status) == "par" and _id(state.ability) != "quickfeet":
        # Paralysis runs last (priority -101), after the other modifiers are applied.
        speed = speed * 50 // 100
    # Showdown caps Speed at 10000 in formats without a custom trunc (BSS, not Custom
    # Game); unreachable with Champions stats, so not modelled.
    return speed


def move_priority(
    base_priority: int,
    *,
    move: str | None = None,
    move_type: str | None = None,
    category: str | None = None,
    ability: str | None = None,
    at_full_hp: bool = True,
    grounded: bool = True,
    terrain: str | None = None,
) -> int:
    """A move's priority bracket after Prankster, Gale Wings, and Grassy Glide.

    ``base_priority`` is the move's own priority from Champions data, not poke-env's.
    """
    priority = base_priority
    ability = _id(ability)
    if _id(move) == "grassyglide" and _id(terrain) == "grassyterrain" and grounded:
        priority += 1
    if ability == "prankster" and _id(category) == "status":
        priority += 1
    if ability == "galewings" and _id(move_type) == "flying" and at_full_hp:
        priority += 1
    return priority


def fractional_priority(
    *, item: str | None = None, ability: str | None = None, category: str | None = None
) -> dict[float, float]:
    """Distribution of fractional priority within a bracket: {value: probability}.

    Quick Claw activates 20% of the time and Quick Draw 30% (damaging moves only); either
    moves the user to the front of its bracket (+0.1). Stall always puts it at the back
    (-0.1). APPROXIMATION: Showdown runs these handlers in sequence and the last to fire
    wins; a Stall user holding Quick Claw (legal on Sableye) is modelled as Quick Claw
    winning when it activates, which has not been checked against the sim.
    """
    item, ability = _id(item), _id(ability)
    if ability == "klutz":
        item = ""
    base = -0.1 if ability == "stall" else 0.0
    activate = 0.0
    if item == "quickclaw":
        activate = 0.2
    if ability == "quickdraw" and _id(category) != "status":
        activate = 1 - (1 - activate) * (1 - 0.3)
    if not activate:
        return {base: 1.0}
    return {0.1: activate, base: 1 - activate}


NO_FRACTIONAL = {0.0: 1.0}


def p_first(
    speed: int,
    other_speed: int,
    *,
    priority: int = 0,
    other_priority: int = 0,
    fractional: Mapping[float, float] = NO_FRACTIONAL,
    other_fractional: Mapping[float, float] = NO_FRACTIONAL,
    trick_room: bool = False,
) -> float:
    """Probability the first action resolves before the other one.

    Speeds are effective Speeds (``effective_speed``); priorities come from
    ``move_priority`` (or ``SWITCH_PRIORITY``); fractional priorities from
    ``fractional_priority``. Exact Speed ties are 50/50.
    """
    if trick_room:
        speed, other_speed = -speed, -other_speed
    by_speed = 1.0 if speed > other_speed else 0.0 if speed < other_speed else 0.5
    total = 0.0
    for frac, p in fractional.items():
        for other_frac, other_p in other_fractional.items():
            mine, theirs = (priority, frac), (other_priority, other_frac)
            first = 1.0 if mine > theirs else 0.0 if mine < theirs else by_speed
            total += p * other_p * first
    return total


def outspeeds(
    state: SpeedState, other: SpeedState, field: Field = NO_FIELD_EFFECTS
) -> float:
    """P(``state`` moves before ``other``) when both use same-priority moves."""
    return p_first(
        effective_speed(state, field),
        effective_speed(other, field),
        trick_room=field.trick_room,
    )
