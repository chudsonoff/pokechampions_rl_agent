"""Every checked-in experiment config and bracket spec still loads and builds its bots.

Bots whose ``model_path`` points into ``results/`` (gitignored) are skipped when that
file is missing, e.g. on a fresh clone; locally this checks that refactors keep the
saved models loadable. No Showdown server is needed (bots do not connect).
"""

import importlib.util
from pathlib import Path

import pytest
import yaml

from champions.bots import BOT_TYPES
from champions.eval.config import ExperimentConfig, load_config
from champions.eval.schedule import build_schedule
from champions.sim.showdown import repo_path
from helpers import REPO_ROOT

EXPERIMENTS = sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml"))
BRACKETS = sorted((REPO_ROOT / "configs" / "brackets").glob("*.yaml"))


def build_bots(cfg: ExperimentConfig) -> list[str]:
    """Construct every bot of a config offline; returns the labels skipped because
    their model file is missing."""
    team = next(iter(cfg.teams.values())).read_text("utf-8")
    skipped = []
    for spec in cfg.bots:
        model = spec.params.get("model_path")
        if model is not None and not repo_path(model).is_file():
            skipped.append(spec.label)
            continue
        bot = BOT_TYPES[spec.type](seed=0, battle_format=cfg.battle_format, team=team,
                                   start_listening=False, **spec.params)
        if model is not None:
            assert bot.model.names  # a WinModel, unpickled
    return skipped


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_experiment_config_loads_schedules_and_builds_its_bots(path):
    cfg = load_config(path, root=REPO_ROOT)
    assert cfg.name == path.stem
    assert all(team.is_file() for team in cfg.teams.values())
    # scheduled exactly as eval.runner.run_tournament does
    schedule = build_schedule(cfg.pairings, list(cfg.teams), cfg.n_games, cfg.seed,
                              cfg.mirror_matches)
    assert sum(m.n_games for m in schedule) == cfg.n_games * len(cfg.pairings)
    skipped = build_bots(cfg)
    if skipped:
        pytest.skip(f"model files not found for {skipped} (results/ is not in git)")


def test_smoke_config_is_random_vs_max_damage_for_100_games():
    """The harness smoke check (README, step 0) runs this config."""
    cfg = load_config(REPO_ROOT / "configs/experiments/smoke.yaml", root=REPO_ROOT)
    schedule = build_schedule(cfg.pairings, list(cfg.teams), cfg.n_games, cfg.seed)
    assert sum(m.n_games for m in schedule) == 100
    assert {(m.bot_a, m.bot_b) for m in schedule} == {("random", "max_damage")}


@pytest.fixture(scope="module")
def bracket():
    spec = importlib.util.spec_from_file_location(
        "bracket", REPO_ROOT / "scripts" / "bracket.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", BRACKETS, ids=lambda p: p.stem)
def test_bracket_spec_writes_a_valid_round_config(path, bracket, tmp_path):
    spec = yaml.safe_load(path.read_text("utf-8"))
    labels = [bracket.entrant_label(e) for e in spec["entrants"]]
    assert len(set(labels)) == len(labels) and len(labels) & (len(labels) - 1) == 0
    assert int(spec["games_per_series"]) % 2 == 1
    config = tmp_path / f"{spec['name']}_r1.yaml"
    pairings = [labels[i:i + 2] for i in range(0, len(labels), 2)]
    bracket.write_config(config, spec, spec["entrants"], pairings,
                         int(spec["games_per_series"]), int(spec["seed"]), "test")
    cfg = load_config(config, root=REPO_ROOT)
    skipped = build_bots(cfg)
    if skipped:
        pytest.skip(f"model files not found for {skipped} (results/ is not in git)")


def test_every_config_bot_type_is_registered():
    types = set()
    for path in EXPERIMENTS + BRACKETS:
        raw = yaml.safe_load(Path(path).read_text("utf-8"))
        for bot in raw.get("bots", raw.get("entrants", [])):
            types.add(bot if isinstance(bot, str) else bot["type"])
    assert types <= set(BOT_TYPES)
