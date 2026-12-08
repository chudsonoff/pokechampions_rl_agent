"""Experiment configs: one YAML in ``configs/experiments/`` per tournament run.

    battle_format: gen9championscustomgame
    seed: 0
    n_games: 100            # per bot pairing, split evenly over the team assignments
    bots:
      - random              # shorthand for {type: random}
      - {label: max_damage_nomega, type: max_damage, params: {mega: false}}
    teams:
      - teams/singles_3v3/balance_a.txt
    # Optional:
    pairings: [[random, max_damage_nomega]]   # default: round robin over ``bots``
    mirror_matches: true    # also play both bots on the same team (default true)
    concurrency: 4          # matchups played at once (default 4)
    game_timeout_s: 120     # per game; unfinished games are recorded as errors
    log_turns: true         # write turns.parquet (default true)
    save_replays: false     # write a Showdown HTML replay per game to
                            # results/<name>/replays/ (side a's view; default false)

The experiment name is the file stem; results go to ``results/<name>/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

from champions.bots import BOT_TYPES

_REQUIRED = {"battle_format", "seed", "n_games", "bots", "teams"}
_OPTIONAL = {"pairings", "mirror_matches", "concurrency", "game_timeout_s", "log_turns",
             "save_replays"}


class ConfigError(ValueError):
    """The experiment config is missing something or is inconsistent."""


@dataclass(frozen=True)
class BotSpec:
    label: str  #: name in result tables; unique within a config
    type: str  #: key into ``champions.bots.BOT_TYPES``
    params: dict[str, Any] = field(default_factory=dict)  #: constructor kwargs


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    battle_format: str
    seed: int
    n_games: int
    bots: tuple[BotSpec, ...]
    teams: dict[str, Path]  #: team label (file stem) -> Showdown export file
    pairings: tuple[tuple[str, str], ...]  #: bot labels
    mirror_matches: bool = True
    concurrency: int = 4
    game_timeout_s: float = 120.0
    log_turns: bool = True
    save_replays: bool = False
    raw: dict[str, Any] = field(default_factory=dict, compare=False)  #: YAML as loaded
    source: str = field(default="", compare=False)  #: YAML text, saved with each run

    def bot(self, label: str) -> BotSpec:
        return next(b for b in self.bots if b.label == label)


def _bot_spec(entry: Any) -> BotSpec:
    if isinstance(entry, str):
        entry = {"type": entry}
    if not isinstance(entry, dict) or "type" not in entry:
        raise ConfigError(
            f"bot entry must be a type name or a mapping with 'type': {entry!r}"
        )
    unknown = set(entry) - {"label", "type", "params"}
    if unknown:
        raise ConfigError(f"unknown keys in bot entry {entry!r}: {sorted(unknown)}")
    if entry["type"] not in BOT_TYPES:
        raise ConfigError(f"unknown bot type {entry['type']!r}; known: {sorted(BOT_TYPES)}")
    return BotSpec(
        label=str(entry.get("label", entry["type"])),
        type=entry["type"],
        params=dict(entry.get("params") or {}),
    )


def parse_config(
    raw: dict[str, Any], name: str, root: Path, source: str = ""
) -> ExperimentConfig:
    """Validate a loaded YAML mapping. Relative team paths are resolved against ``root``."""
    if not isinstance(raw, dict):
        raise ConfigError("config must be a YAML mapping")
    missing, unknown = _REQUIRED - set(raw), set(raw) - _REQUIRED - _OPTIONAL
    if missing:
        raise ConfigError(f"missing config keys: {sorted(missing)}")
    if unknown:
        raise ConfigError(f"unknown config keys: {sorted(unknown)}")

    bots = tuple(_bot_spec(entry) for entry in raw["bots"])
    labels = [b.label for b in bots]
    if len(set(labels)) != len(labels):
        raise ConfigError(f"bot labels must be unique (set 'label'): {labels}")

    teams: dict[str, Path] = {}
    for entry in raw["teams"]:
        path = Path(entry) if Path(entry).is_absolute() else root / entry
        if path.stem in teams:
            raise ConfigError(f"duplicate team name {path.stem!r}")
        if not path.is_file():
            raise ConfigError(f"team file not found: {path}")
        teams[path.stem] = path
    if not teams:
        raise ConfigError("at least one team is required")

    if "pairings" in raw:
        pairings = tuple((str(a), str(b)) for a, b in raw["pairings"])
        for label in {label for pair in pairings for label in pair}:
            if label not in labels:
                raise ConfigError(f"pairing refers to unknown bot {label!r}")
    else:
        pairings = tuple(combinations(labels, 2))
    if not pairings:
        raise ConfigError("no pairings: list at least two bots or give 'pairings'")

    cfg = ExperimentConfig(
        name=name,
        battle_format=str(raw["battle_format"]),
        seed=int(raw["seed"]),
        n_games=int(raw["n_games"]),
        bots=bots,
        teams=teams,
        pairings=pairings,
        mirror_matches=bool(raw.get("mirror_matches", True)),
        concurrency=int(raw.get("concurrency", 4)),
        game_timeout_s=float(raw.get("game_timeout_s", 120.0)),
        log_turns=bool(raw.get("log_turns", True)),
        save_replays=bool(raw.get("save_replays", False)),
        raw=raw,
        source=source,
    )
    if cfg.n_games < 1 or cfg.concurrency < 1 or cfg.game_timeout_s <= 0:
        raise ConfigError("n_games, concurrency and game_timeout_s must be positive")
    return cfg


def load_config(path: str | Path, root: str | Path | None = None) -> ExperimentConfig:
    """Load ``path``. ``root`` (default: current directory) anchors relative team paths."""
    path = Path(path)
    source = path.read_text("utf-8")
    root = Path(root) if root else Path.cwd()
    return parse_config(yaml.safe_load(source), name=path.stem, root=root, source=source)
