"""Speed-aware heuristic bot: attack when faster, otherwise switch to a faster Pokémon or
take the action that minimizes the damage it expects to receive.

A behaviour policy for the offline dataset with more varied play than max_damage
(voluntary switches, Protect), using the same base-stat heuristics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from poke_env.battle import (
    AbstractBattle,
    Field,
    Move,
    Pokemon,
    PokemonType,
    SideCondition,
    Status,
)
from poke_env.player import BattleOrder

from champions.bots.base import BaseBot
from champions.bots.heuristic_damage import STAB, best_damage_move, heuristic_damage
from champions.calc.damage import is_damaging
from champions.calc.speed import boosted_stat

#: Base power of the stand-in STAB attack assumed for each of the opponent's types while
#: fewer than 4 of its moves have been revealed.
STAND_IN_POWER = 80.0


@dataclass(frozen=True)
class StandInAttack:
    """A hypothetical STAB attack of ``type`` with the attacker's better attacking stat."""

    type: PokemonType
    power: float = STAND_IN_POWER


Attack = Move | StandInAttack


def attack_damage(attack: Attack, attacker: Pokemon, defender: Pokemon) -> float:
    """``heuristic_damage`` score of ``attack``; a stand-in is scored the same way, as a
    STAB, 100%-accurate, single-hit move that uses whichever of Atk/Def or SpA/SpD
    gives the higher ratio."""
    if isinstance(attack, Move):
        return heuristic_damage(attack, attacker, defender)
    a, d = attacker.base_stats, defender.base_stats
    ratio = max(a["atk"] / d["def"], a["spa"] / d["spd"])
    return attack.power * STAB * defender.damage_multiplier(attack.type) * ratio


def opponent_attacks(opponent: Pokemon, stand_in_power: float = STAND_IN_POWER) -> list[Attack]:
    """The attacks the opponent's active is assumed to have: its revealed damaging moves,
    plus one stand-in STAB attack per type while its moveset is not fully revealed."""
    revealed = list(opponent.moves.values())
    attacks: list[Attack] = [m for m in revealed if is_damaging(m)]
    if len(revealed) < 4:
        attacks += [StandInAttack(t, stand_in_power) for t in opponent.types]
    return attacks


def estimated_speed(mon: Pokemon, *, active: bool, tailwind: bool) -> float:
    """Base Speed with Speed stages (active Pokémon only: a switch-in has none),
    paralysis (x0.5), and Tailwind (x2).

    APPROXIMATION: base stats on both sides (the opponent's spread is hidden), so own SP
    and natures are ignored as well; no items (Choice Scarf), abilities (Swift Swim, ...),
    or the Speed of a Mega Evolution happening this turn. Base stats are poke-env's gen 9
    data, which lacks Champions' new megas. Deliberately cruder than the exact model in
    ``calc.speed`` (used by the search agents): this is a behaviour policy's heuristic.
    """
    speed = float(mon.base_stats["spe"])
    if active:
        speed = boosted_stat(int(speed), mon.boosts.get("spe", 0))
    if mon.status == Status.PAR:
        speed *= 0.5
    if tailwind:
        speed *= 2
    return speed


class SpeedSwitchBot(BaseBot):
    """Attacks when faster; switches to a faster Pokémon when slower; otherwise minimizes
    the damage it expects to take.

    Each turn, comparing estimated Speeds (``estimated_speed``; Trick Room reverses them,
    ties count as slower) against the opponent's active:

    1. **Own active faster:** the max_damage move (highest ``heuristic_damage``).
    2. **Slower, but a bench Pokémon is faster:** switch to the faster bench Pokémon that
       takes the least damage from the opponent's strongest attack (``opponent_attacks``,
       scored into each candidate).
    3. **No faster Pokémon:** among all legal moves and switches, the action with the
       least expected damage taken, averaging uniformly over the opponent's attacks.
       Attacking leaves the active to take the hit; a switch-in takes it instead; a
       Protect-like move blocks it with Showdown's success chance ``(1/3)^k`` after
       ``k`` consecutive successes. Ties go to moves over switches, then to the
       higher-damage move, then to the first listed.

    Rule 1 falls through to rule 3 when no move does damage. Forced switches (after a
    faint) use rules 2-3 with switches only. Mega Evolves whenever it attacks and can.

    APPROXIMATION: the opponent is assumed to attack the Pokémon that will be in front of
    it; its switches, status moves, and abilities/items are ignored. The opponent's
    attacks are its revealed damaging moves plus a stand-in STAB attack per type
    (``STAND_IN_POWER``) until all four moves are revealed. Damage is the base-stat
    ``heuristic_damage`` score (attack/defense ratio, not a fraction of HP), so it does
    not account for how much HP the Pokémon taking the hit has left.

    :param mega: Mega Evolve when attacking and able.
    :param stand_in_power: Base power of the stand-in STAB attacks.
    """

    name = "speed_switch"

    def __init__(
        self,
        *,
        mega: bool = True,
        stand_in_power: float = STAND_IN_POWER,
        seed: int | None = None,
        **player_kwargs: Any,
    ) -> None:
        super().__init__(seed=seed, **player_kwargs)
        self.mega = mega
        self.stand_in_power = stand_in_power

    def select_order(self, battle: AbstractBattle) -> BattleOrder:
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        if opp is None:
            return self.random_order(battle)
        moves = list(battle.available_moves) if me is not None else []
        switches = list(battle.available_switches)

        trick_room = Field.TRICK_ROOM in battle.fields
        their_speed = estimated_speed(
            opp, active=True, tailwind=SideCondition.TAILWIND in battle.opponent_side_conditions
        )
        own_tailwind = SideCondition.TAILWIND in battle.side_conditions

        def faster(mon: Pokemon, active: bool) -> bool:
            speed = estimated_speed(mon, active=active, tailwind=own_tailwind)
            return speed < their_speed if trick_room else speed > their_speed

        # 1. Faster: attack with the max-damage move.
        if me is not None and moves and faster(me, active=True):
            best = best_damage_move(moves, me, opp)
            if best is not None:
                return self.create_order(best, mega=self.mega and battle.can_mega_evolve)

        attacks = opponent_attacks(opp, self.stand_in_power)

        def taken(mon: Pokemon) -> list[float]:
            return [attack_damage(a, opp, mon) for a in attacks]

        # 2. Slower: switch to the faster bench Pokémon that takes the least from the
        # opponent's strongest attack (the first listed on ties).
        fast_switches = [s for s in switches if faster(s, active=False)]
        if fast_switches:
            return self.create_order(
                min(fast_switches, key=lambda s: max(taken(s), default=0.0))
            )

        # 3. No faster Pokémon: least expected damage taken.
        if not moves and not switches:
            return self.random_order(battle)
        options = self._expected_damage_options(me, opp, moves, switches, taken)
        choice = min(options, key=lambda o: o[0])[1]
        if isinstance(choice, Move):
            return self.create_order(choice, mega=self.mega and battle.can_mega_evolve)
        return choice

    def _expected_damage_options(
        self,
        me: Pokemon | None,
        opp: Pokemon,
        moves: Sequence[Move],
        switches: Sequence[Pokemon],
        taken: Any,
    ) -> list[tuple[tuple[float, int, float, int], Any]]:
        """``(sort key, move or switch order)`` per legal action; the key is (expected
        damage taken, 0 for moves / 1 for switches, -damage dealt, listing order)."""

        def mean(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        options: list[tuple[tuple[float, int, float, int], Any]] = []
        if moves and me is not None:
            stay = mean(taken(me))
            for i, m in enumerate(moves):
                expected = stay
                if m.is_protect_move and m.id != "endure":
                    expected *= 1 - (1 / 3) ** me.protect_counter
                options.append(((expected, 0, -heuristic_damage(m, me, opp), i), m))
        for i, s in enumerate(switches):
            options.append(((mean(taken(s)), 1, 0.0, i), self.create_order(s)))
        return options
