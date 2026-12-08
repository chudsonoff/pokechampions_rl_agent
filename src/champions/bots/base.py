"""Common base class for everything that chooses moves (heuristic bots and RL agents)."""

from __future__ import annotations

import random
import time
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from poke_env.battle import AbstractBattle
from poke_env.player import BattleOrder, ForfeitBattleOrder, Player

#: ``turn_hook(bot, battle, order, elapsed_seconds)``, called after every decision.
TurnHook = Callable[["BaseBot", AbstractBattle, BattleOrder, float], None]
#: ``error_hook(bot, battle, exception)``, called when a decision raises.
ErrorHook = Callable[["BaseBot", AbstractBattle, BaseException], None]


class BaseBot(Player):
    """A poke-env ``Player`` with a per-instance seeded RNG and decision hooks.

    Subclasses implement ``select_order(battle)``; ``choose_move`` (what poke-env calls)
    wraps it with the hooks below and should not be overridden. Any randomness in move
    selection must come from ``self.rng`` rather than the global ``random`` module, so
    that a bot's choices are reproducible from its seed. (Battle outcomes also depend on
    the Showdown server's own RNG, which is seeded separately.)

    Hooks, both unset by default and attached by the tournament harness:

    - ``turn_hook`` is called after every decision (turn-level logging).
    - ``error_hook`` is called if a decision raises. The bot then forfeits so the battle
      ends instead of hanging, and the harness records the game as an error. Without an
      ``error_hook`` the exception propagates as usual.

    ``epsilon`` makes the bot play a uniformly random legal order (``random_order``) with
    that probability instead of calling ``select_order``, so logged games cover actions the
    bot would not normally take (the offline dataset's behaviour policy). Whether the last
    decision was random is kept in ``last_random_action`` for the turn hook to log.

    All other keyword arguments (``battle_format``, ``team``, ``server_configuration``,
    ...) are passed through to ``Player``.
    """

    #: Short identifier used in experiment configs and result tables.
    name: ClassVar[str] = "base"

    def __init__(
        self, *, seed: int | None = None, epsilon: float = 0.0, **player_kwargs: Any
    ) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        super().__init__(**player_kwargs)
        self.seed = seed
        self.epsilon = epsilon
        self.last_random_action = False
        self.rng = random.Random(seed)
        self.turn_hook: TurnHook | None = None
        self.error_hook: ErrorHook | None = None

    @abstractmethod
    def select_order(self, battle: AbstractBattle) -> BattleOrder:
        """Pick this turn's order. The only method a bot or agent has to implement."""

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        start = time.perf_counter()
        try:
            self.last_random_action = self.epsilon > 0 and self.rng.random() < self.epsilon
            if self.last_random_action:
                order = self.random_order(battle)
            else:
                order = self.select_order(battle)
            if self.turn_hook is not None:
                self.turn_hook(self, battle, order, time.perf_counter() - start)
        except Exception as exc:
            if self.error_hook is None:
                raise
            self.error_hook(self, battle, exc)
            return ForfeitBattleOrder()
        return order

    def teampreview(self, battle: AbstractBattle) -> str:
        """Random lead order, drawn from ``self.rng`` (poke-env's default uses the
        global ``random`` module, which would make leads irreproducible).

        In bring-N-of-M formats (``gen9championsbssregmc``: 3 of 6) Showdown takes the
        first ``battle.max_team_size`` of the order, so this is also a uniformly random
        choice of which Pokémon to bring. Only those are marked
        ``selected_in_teampreview``; ``sim.features.snapshot`` leaves the rest out.
        """
        # poke-env 0.16 reads "maxTeamSize" from the preview request, but Showdown sends
        # "maxChosenTeamSize", so poke-env's max_team_size is always the full team.
        chosen = (getattr(battle, "_last_request", None) or {}).get("maxChosenTeamSize")
        if chosen:
            battle._max_team_size = int(chosen)
        members = list(range(1, len(battle.team) + 1))
        self.rng.shuffle(members)
        brought = set(members[: battle.max_team_size or len(members)])
        for i, mon in enumerate(battle.team.values(), start=1):
            mon._selected_in_teampreview = i in brought
        return "/team " + "".join(str(i) for i in members)

    def random_order(self, battle: AbstractBattle) -> BattleOrder:
        """Uniformly random legal order (moves, mega/tera variants, and switches)."""
        orders = battle.valid_orders
        if not orders:
            return self.choose_default_move()
        return self.rng.choice(orders)
