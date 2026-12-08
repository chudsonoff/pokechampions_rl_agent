from typing import Any

from champions.bots.base import BaseBot
from champions.bots.max_damage import MaxDamageBot
from champions.bots.random_bot import RandomBot
from champions.bots.speed_switch import SpeedSwitchBot

_HEURISTIC_BOTS: tuple[type[BaseBot], ...] = (RandomBot, MaxDamageBot, SpeedSwitchBot)


def __getattr__(name: str) -> Any:
    """``BOT_TYPES`` (bot classes by the ``type`` used in experiment configs) is built on
    first use, because the learned agents in ``champions.agents`` subclass ``BaseBot``
    and importing them here eagerly would be circular. Register new bots here."""
    if name == "BOT_TYPES":
        from champions.agents.belief_search import BeliefSearchBot
        from champions.agents.search import SearchBot

        bot_types = {cls.name: cls for cls in (*_HEURISTIC_BOTS, SearchBot, BeliefSearchBot)}
        globals()["BOT_TYPES"] = bot_types
        return bot_types
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BOT_TYPES", "BaseBot", "MaxDamageBot", "RandomBot", "SpeedSwitchBot"]
