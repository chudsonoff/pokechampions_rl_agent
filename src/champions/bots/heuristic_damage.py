"""Cheap move-ranking heuristic for the heuristic bots.

NOT a damage calculation. The exact calc (16 damage rolls, crits, KO probabilities)
lives in ``champions.calc``; use that for anything that needs real damage numbers.
"""

from __future__ import annotations

from collections.abc import Iterable

from poke_env.battle import Move, MoveCategory, Pokemon

from champions.calc.damage import is_damaging

STAB = 1.5


def heuristic_damage(move: Move, attacker: Pokemon, defender: Pokemon) -> float:
    """Relative damage score of ``move`` from ``attacker`` into ``defender``.

    Unitless: only meaningful for comparing moves against the same target. It is
    power x expected hits x accuracy x STAB x type effectiveness x (attack / defense),
    using *base* stats for the attack/defense ratio since the opponent's spread is
    hidden.

    APPROXIMATION: ignores abilities (including immunities like Levitate), items,
    weather/terrain, stat boosts, burn, screens, and crits. Fixed-damage and
    variable-power moves (base power 0 in the data, e.g. Seismic Toss) score 0. Base
    power, accuracy, and the type chart come from poke-env's gen 9 data, which may not
    match Champions' changed move stats.
    """
    if not is_damaging(move):
        return 0.0

    if move.category == MoveCategory.PHYSICAL:
        atk, dfn = attacker.base_stats["atk"], defender.base_stats["def"]
    else:
        atk, dfn = attacker.base_stats["spa"], defender.base_stats["spd"]

    stab = STAB if move.type in attacker.types else 1.0
    return (
        move.base_power
        * move.expected_hits
        * move.accuracy
        * stab
        * defender.damage_multiplier(move)
        * atk
        / dfn
    )


def best_damage_move(moves: Iterable[Move], attacker: Pokemon,
                     defender: Pokemon) -> Move | None:
    """The move with the highest ``heuristic_damage`` (the first listed on ties), or None
    if no move scores above 0."""
    best = max(moves, key=lambda m: heuristic_damage(m, attacker, defender), default=None)
    if best is None or heuristic_damage(best, attacker, defender) <= 0:
        return None
    return best
