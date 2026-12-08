from __future__ import annotations

from poke_env.battle import AbstractBattle
from poke_env.player import BattleOrder

from champions.bots.base import BaseBot


class RandomBot(BaseBot):
    """Picks uniformly at random among all legal orders."""

    name = "random"

    def select_order(self, battle: AbstractBattle) -> BattleOrder:
        return self.random_order(battle)
