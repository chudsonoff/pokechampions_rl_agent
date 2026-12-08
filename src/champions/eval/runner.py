"""Plays a tournament schedule on the local Showdown server and logs every game.

Each matchup gets two fresh bots that play their games one after another (so a bot's
RNG stream is consumed in a fixed order); matchups run concurrently. Every scheduled
game produces exactly one row in ``games.parquet``: games that crash, hang, or never
start are recorded with ``status == "error"`` rather than dropped.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from poke_env.battle import AbstractBattle
from poke_env.ps_client import AccountConfiguration

from champions.bots import BOT_TYPES, BaseBot
from champions.eval.config import BotSpec, ExperimentConfig
from champions.eval.provenance import run_metadata
from champions.eval.records import GAME_SCHEMA, TURN_SCHEMA, ParquetSink, TurnRecorder
from champions.eval.schedule import Matchup, build_schedule
from champions.eval.stats import summarize

logger = logging.getLogger(__name__)


def make_bot(
    spec: BotSpec, seed: int, battle_format: str, team: str,
    replay_dir: Path | None = None,
) -> BaseBot:
    """``replay_dir``: if given, poke-env writes an HTML replay of each battle there,
    named ``<username> - <battle_tag>.html`` (``battle_tag`` joins games.parquet)."""
    return BOT_TYPES[spec.type](
        seed=seed,
        battle_format=battle_format,
        team=team,
        save_replays=str(replay_dir) if replay_dir is not None else False,
        # Random suffix so concurrent matchups (and concurrent runs) never share a name.
        account_configuration=AccountConfiguration.generate(spec.label, rand=True),
        **spec.params,
    )


def _remaining(battle: AbstractBattle) -> int:
    return sum(not mon.fainted for mon in battle.team.values())


def collect_game_rows(
    run: str,
    matchup: Matchup,
    battles_a: Mapping[str, AbstractBattle],
    battles_b: Mapping[str, AbstractBattle],
    bot_errors: Mapping[str, str],
    failure: str | None = None,
) -> list[dict[str, Any]]:
    """One row per scheduled game of ``matchup``, in play order.

    ``battles_a`` / ``battles_b`` are each bot's view of the battles (by battle tag),
    ``bot_errors`` maps battle tags to exceptions raised while choosing a move, and
    ``failure`` describes what stopped the matchup early (timeout, crash), if anything.
    """
    tags = list(battles_a)
    rows = []
    for i in range(matchup.n_games):
        row: dict[str, Any] = {
            "run": run,
            "game_id": f"{matchup.matchup_id}-{i}",
            "matchup_id": matchup.matchup_id,
            "game_index": i,
            "bot_a": matchup.bot_a,
            "bot_b": matchup.bot_b,
            "team_a": matchup.team_a,
            "team_b": matchup.team_b,
            "seed_a": matchup.seed_a,
            "seed_b": matchup.seed_b,
            "battle_tag": None,
            "status": "error",
            "winner": None,
            "turns": None,
            "remaining_a": None,
            "remaining_b": None,
            "error": None,
        }
        rows.append(row)
        if i >= len(tags):
            row["error"] = failure or "battle never started"
            continue

        tag = tags[i]
        a, b = battles_a[tag], battles_b.get(tag)
        row.update(battle_tag=tag, turns=a.turn, remaining_a=_remaining(a))
        if b is not None:
            row["remaining_b"] = _remaining(b)
        if tag in bot_errors:
            row["error"] = bot_errors[tag]
        elif b is None or not (a.finished and b.finished):
            row["error"] = failure or "battle did not finish"
        elif (a.won, b.won) not in ((True, False), (False, True), (None, None)):
            row["error"] = f"players disagree on the result: a.won={a.won} b.won={b.won}"
        else:
            row["status"] = "ok"
            row["winner"] = "tie" if a.won is None else "a" if a.won else "b"
    return rows


async def play_matchup(
    cfg: ExperimentConfig, matchup: Matchup, teams: Mapping[str, str],
    replay_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Play one matchup; returns ``(game_rows, turn_rows)``. Never raises on bot or
    server failures: those end up as error rows."""
    bot_errors: dict[str, str] = {}
    recorders: list[TurnRecorder] = []
    bots: list[BaseBot] = []
    failure = None
    timeout = cfg.game_timeout_s * matchup.n_games
    try:
        for side, label, seed, team in (
            ("a", matchup.bot_a, matchup.seed_a, matchup.team_a),
            ("b", matchup.bot_b, matchup.seed_b, matchup.team_b),
        ):
            # One replay per game: side a's view (the log shows both sides' actions).
            bot = make_bot(cfg.bot(label), seed, cfg.battle_format, teams[team],
                           replay_dir if side == "a" else None)
            bots.append(bot)

            def on_error(
                _bot: BaseBot,
                battle: AbstractBattle,
                exc: BaseException,
                label: str = label,
            ) -> None:
                logger.error("%s raised in %s", label, battle.battle_tag, exc_info=exc)
                bot_errors.setdefault(
                    battle.battle_tag, f"{label}: {type(exc).__name__}: {exc}"
                )

            bot.error_hook = on_error
            if cfg.log_turns:
                recorders.append(TurnRecorder(side, label))
                bot.turn_hook = recorders[-1]
        await asyncio.wait_for(
            bots[0].battle_against(bots[1], n_battles=matchup.n_games), timeout
        )
    except TimeoutError:
        failure = f"matchup timed out after {timeout:g}s"
    except Exception as exc:
        logger.exception("matchup %d failed", matchup.matchup_id)
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        for bot in bots:
            try:
                await asyncio.wait_for(bot.ps_client.stop_listening(), 10)
            except Exception:  # noqa: BLE001 - cleanup must not lose the results
                logger.warning("could not disconnect %s", bot.username)

    battles_a = bots[0].battles if bots else {}
    battles_b = bots[1].battles if len(bots) > 1 else {}
    game_rows = collect_game_rows(
        cfg.name, matchup, battles_a, battles_b, bot_errors, failure
    )
    game_ids = {r["battle_tag"]: r["game_id"] for r in game_rows if r["battle_tag"]}
    turn_rows = [
        {**row, "run": cfg.name, "game_id": game_ids.get(row["battle_tag"])}
        for recorder in recorders
        for row in recorder.rows
    ]
    return game_rows, turn_rows


async def run_tournament(
    cfg: ExperimentConfig, out_dir: Path, repo_root: Path
) -> dict[str, Any]:
    """Play ``cfg``'s whole schedule and write the run to ``out_dir``:

    - ``config.yaml``: the experiment config, verbatim
    - ``run_meta.json``: schedule with seeds, git commit, package versions
    - ``games.parquet``: one row per scheduled game (``records.GAME_SCHEMA``)
    - ``turns.parquet``: one row per bot decision (``records.TURN_SCHEMA``)
    - ``summary.json``: win rates, Wilson CIs, Bradley-Terry ratings

    Returns the summary. Rows are flushed after every matchup, so an interrupted run
    keeps the matchups that completed.
    """
    schedule = build_schedule(
        cfg.pairings, list(cfg.teams), cfg.n_games, cfg.seed, cfg.mirror_matches
    )
    teams = {name: path.read_text("utf-8") for name, path in cfg.teams.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(cfg.source, "utf-8")
    meta = run_metadata(cfg, schedule, repo_root)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")

    games = ParquetSink(out_dir / "games.parquet", GAME_SCHEMA)
    turns = ParquetSink(out_dir / "turns.parquet", TURN_SCHEMA) if cfg.log_turns else None
    slots = asyncio.Semaphore(cfg.concurrency)
    all_rows: list[dict[str, Any]] = []

    async def play(matchup: Matchup) -> None:
        async with slots:
            game_rows, turn_rows = await play_matchup(
                cfg, matchup, teams, out_dir / "replays" if cfg.save_replays else None)
        games.write(game_rows)
        if turns is not None:
            turns.write(turn_rows)
        all_rows.extend(game_rows)
        errors = sum(r["status"] != "ok" for r in game_rows)
        logger.info(
            "matchup %d/%d: %s (%s) vs %s (%s): %d games, %d errors",
            matchup.matchup_id + 1,
            len(schedule),
            matchup.bot_a,
            matchup.team_a,
            matchup.bot_b,
            matchup.team_b,
            len(game_rows),
            errors,
        )

    try:
        await asyncio.gather(*(play(m) for m in schedule))
    finally:
        games.close()
        if turns is not None:
            turns.close()

    summary = summarize(all_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    return summary
