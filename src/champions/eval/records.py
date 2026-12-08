"""Row schemas and Parquet writers for game-level and turn-level logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from poke_env.battle import AbstractBattle, Move, Pokemon
from poke_env.player import BattleOrder

from champions.bots.base import BaseBot
from champions.sim.features import state_json

#: One row per scheduled game, including games that errored (``status == "error"``).
GAME_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("game_id", pa.string()),  # "<matchup_id>-<game_index>"
        ("matchup_id", pa.int32()),
        ("game_index", pa.int32()),
        ("bot_a", pa.string()),
        ("bot_b", pa.string()),
        ("team_a", pa.string()),
        ("team_b", pa.string()),
        ("seed_a", pa.int64()),
        ("seed_b", pa.int64()),
        ("battle_tag", pa.string()),  # null if the battle never started
        ("status", pa.string()),  # "ok" | "error"
        ("winner", pa.string()),  # "a" | "b" | "tie"; null for errors
        ("turns", pa.int32()),
        ("remaining_a", pa.int32()),  # unfainted Pokémon at the end
        ("remaining_b", pa.int32()),
        ("error", pa.string()),
    ]
)

#: One row per decision a bot made (a turn can have two: a move, then a forced switch).
TURN_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("game_id", pa.string()),
        ("battle_tag", pa.string()),
        ("side", pa.string()),  # "a" | "b"
        ("bot", pa.string()),
        ("turn", pa.int32()),
        ("decision_index", pa.int32()),  # nth decision by this bot in this battle
        ("active", pa.string()),
        ("active_hp", pa.float32()),  # fraction of max HP
        ("opp_active", pa.string()),
        ("opp_active_hp", pa.float32()),
        ("n_moves", pa.int32()),
        ("n_switches", pa.int32()),
        ("force_switch", pa.bool_()),
        ("order", pa.string()),  # message sent to Showdown, e.g. "/choose move earthquake"
        ("order_kind", pa.string()),  # "move" | "switch" | "other"
        ("mega", pa.bool_()),
        ("decision_ms", pa.float32()),
        ("random_action", pa.bool_()),  # chosen uniformly at random (bot epsilon)
        ("state", pa.string()),  # JSON snapshot from sim.features.snapshot, for re-featurizing
    ]
)


class ParquetSink:
    """Appends batches of rows (dicts) to one Parquet file; a row group per batch."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.schema = schema
        self._writer = pq.ParquetWriter(path, schema)

    def write(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            self._writer.write_table(pa.Table.from_pylist(rows, schema=self.schema))

    def close(self) -> None:
        self._writer.close()


class TurnRecorder:
    """``BaseBot.turn_hook`` that collects one row per decision for one side."""

    def __init__(self, side: str, bot_label: str) -> None:
        self.side = side
        self.bot_label = bot_label
        self.rows: list[dict[str, Any]] = []
        self._decisions: dict[str, int] = {}

    def __call__(
        self, bot: BaseBot, battle: AbstractBattle, order: BattleOrder, elapsed_s: float
    ) -> None:
        index = self._decisions.get(battle.battle_tag, 0)
        self._decisions[battle.battle_tag] = index + 1
        active, opp = battle.active_pokemon, battle.opponent_active_pokemon
        target = getattr(order, "order", None)
        kind = (
            "move"
            if isinstance(target, Move)
            else "switch"
            if isinstance(target, Pokemon)
            else "other"
        )
        self.rows.append(
            {
                "battle_tag": battle.battle_tag,
                "side": self.side,
                "bot": self.bot_label,
                "turn": battle.turn,
                "decision_index": index,
                "active": active.species if active else None,
                "active_hp": active.current_hp_fraction if active else None,
                "opp_active": opp.species if opp else None,
                "opp_active_hp": opp.current_hp_fraction if opp else None,
                "n_moves": len(battle.available_moves),
                "n_switches": len(battle.available_switches),
                "force_switch": bool(battle.force_switch),
                "order": order.message,
                "order_kind": kind,
                "mega": bool(getattr(order, "mega", False)),
                "decision_ms": elapsed_s * 1000,
                "random_action": bool(getattr(bot, "last_random_action", False)),
                "state": state_json(battle),
            }
        )
