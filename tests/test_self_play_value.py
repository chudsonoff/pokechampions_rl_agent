"""Offline tests for scripts/self_play_value.py helpers (no Showdown server needed)."""

import importlib.util

import pytest

from champions.eval.config import parse_config
from helpers import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "self_play_value.py"


@pytest.fixture(scope="module")
def sp():
    spec = importlib.util.spec_from_file_location("self_play_value", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_play_teams_are_seeded_training_teams(sp):
    teams = sp.play_teams(1, 8, seed=0)
    assert teams == sp.play_teams(1, 8, seed=0) != sp.play_teams(2, 8, seed=0)
    assert len(set(teams)) == 8 and set(teams) <= set(sp.TRAIN_TEAMS)
    assert not set(teams) & set(sp.HELD_OUT_TEAMS)


def test_games_per_pairing_covers_every_ordered_pair(sp):
    assert sp.games_per_pairing(sp.HELD_OUT_TEAMS, 1) == 20
    assert sp.games_per_pairing(sp.play_teams(1, 8, 0), 2) == 112


def test_eval_config_is_valid_and_pairs_candidates_with_everyone(sp):
    model = sp.REPO_ROOT / "results" / "x" / "m.joblib"
    raw = sp.eval_config(7, 2, 1, {"lr0": model, "nn0": model}, {})
    cfg = parse_config(raw, "t", sp.REPO_ROOT, "")
    pairs = {tuple(p) for p in cfg.pairings}
    assert ("lr01", "nn01") in pairs and ("nn02", "lr02") not in pairs
    assert {("lr01", "random1"), ("nn02", "maxeps2")} <= pairs
    assert len(pairs) == 2 * (3 + 1 + 3)  # per copy: lr0 x 4, nn0 x 3
    assert cfg.bot("lr01").params == {"model_path": "results/x/m.joblib",
                                      "priors_path": sp.PRIORS}
    raw = sp.eval_config(7, 1, 1, {"r1_": model}, {"lr0": model, "nn0": model,
                                                   "champ": model})
    assert len(raw["pairings"]) == 6 and all(p[0] == "r1_1" for p in raw["pairings"])


def test_promote_needs_at_least_half_the_head_to_head(sp):
    assert sp.promote("lr0", "nn0", {"rate": 0.5}) == "nn0"
    assert sp.promote("lr0", "nn0", {"rate": 0.49}) == "lr0"
    assert sp.promote("lr0", "nn0", {"rate": None}) == "lr0"
