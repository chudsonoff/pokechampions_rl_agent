from __future__ import annotations

from typing import Any

from poke_env.battle import AbstractBattle
from poke_env.player import BattleOrder

from champions.bots.base import BaseBot
from champions.bots.heuristic_damage import best_damage_move


class MaxDamageBot(BaseBot):
    """Greedy attacker: uses the move with the highest heuristic damage score this turn.

    Never switches voluntarily. Falls back to a random legal order when it has no
    damaging option (forced switch, only status moves, or everything is immune).

    :param mega: If True, mega evolve on the first turn it is possible. If False, never
        mega evolve.
    """

    name = "max_damage"

    def __init__(
        self, *, mega: bool = True, seed: int | None = None, **player_kwargs: Any
    ) -> None:
        super().__init__(seed=seed, **player_kwargs)
        self.mega = mega

    def select_order(self, battle: AbstractBattle) -> BattleOrder:
        attacker = battle.active_pokemon
        defender = battle.opponent_active_pokemon
        if not battle.available_moves or attacker is None or defender is None:
            return self.random_order(battle)

        best = best_damage_move(battle.available_moves, attacker, defender)
        if best is None:
            return self.random_order(battle)
        # The score uses the pre-mega typing and stats, so the move choice on the mega
        # turn itself can be slightly off.
        return self.create_order(best, mega=self.mega and battle.can_mega_evolve)
