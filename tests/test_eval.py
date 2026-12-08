"""Offline tests for the tournament harness: no Showdown server needed."""

import json
import math
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from poke_env.battle import Move, Pokemon
from poke_env.player import ForfeitBattleOrder, SingleBattleOrder

from champions.bots import RandomBot
from champions.eval.config import ConfigError, parse_config
from champions.eval.experiment import pooled_win_rate
from champions.eval.records import GAME_SCHEMA, TURN_SCHEMA, ParquetSink, TurnRecorder
from champions.eval.runner import collect_game_rows
from champions.eval.schedule import Matchup, build_schedule, team_assignments
from champions.eval.stats import bradley_terry, side_scores, summarize, wilson_interval
from helpers import REPO_ROOT

# --- stats ---------------------------------------------------------------------------


def test_wilson_interval_matches_reference_values():
    # Hand-checked against the closed form: 5/10 at 95% is the textbook (0.2366, 0.7634).
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    low, high = wilson_interval(86, 100)
    assert low == pytest.approx(0.7786, abs=1e-3)
    assert high == pytest.approx(0.9148, abs=1e-3)


def test_wilson_interval_edge_cases():
    low, high = wilson_interval(0, 20)
    assert low == 0.0 and 0 < high < 0.2  # does not collapse to a point at 0 wins
    low, high = wilson_interval(20, 20)
    assert 0.8 < low < 1 and high == 1.0
    assert all(math.isnan(x) for x in wilson_interval(0, 0))
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_wilson_interval_widens_with_confidence_and_narrows_with_n():
    def width(*args, **kwargs):
        low, high = wilson_interval(*args, **kwargs)
        return high - low

    assert width(30, 50, confidence=0.99) > width(30, 50, confidence=0.95)
    assert width(300, 500) < width(30, 50)


def test_bradley_terry_two_bots_is_the_log_odds():
    theta = bradley_terry({("a", "b"): 75, ("b", "a"): 25})
    assert theta["a"] - theta["b"] == pytest.approx(math.log(3))
    assert theta["a"] + theta["b"] == pytest.approx(0)


def test_bradley_terry_recovers_known_strengths():
    # Expected win counts under strengths 4 : 2 : 1 with 600 games per pair, so the
    # MLE is exactly the generating model.
    strength = {"a": 4.0, "b": 2.0, "c": 1.0}
    wins = {
        (i, j): 600 * strength[i] / (strength[i] + strength[j])
        for i in strength
        for j in strength
        if i != j
    }
    theta = bradley_terry(wins)
    assert theta["a"] - theta["b"] == pytest.approx(math.log(2), abs=1e-6)
    assert theta["b"] - theta["c"] == pytest.approx(math.log(2), abs=1e-6)
    assert sum(theta.values()) == pytest.approx(0, abs=1e-9)


def test_bradley_terry_needs_a_prior_for_a_sweep():
    sweep = {("a", "b"): 10, ("b", "a"): 0}
    with pytest.raises(ValueError, match="prior"):
        bradley_terry(sweep)
    theta = bradley_terry(sweep, prior=0.5)
    assert theta["a"] - theta["b"] == pytest.approx(math.log(10.5 / 0.5))


def test_bradley_terry_rejects_disconnected_bots():
    with pytest.raises(ValueError, match="connected"):
        bradley_terry({("a", "b"): 3, ("b", "a"): 2, ("c", "d"): 3, ("d", "c"): 2})


def game(bot_a, bot_b, winner, status="ok", team_a="x", team_b="x", turns=10):
    return {
        "bot_a": bot_a,
        "bot_b": bot_b,
        "team_a": team_a,
        "team_b": team_b,
        "status": status,
        "winner": winner,
        "turns": turns,
    }


def test_summarize_counts_errors_but_does_not_score_them():
    rows = (
        [game("r", "m", "b")] * 6
        + [game("r", "m", "a")] * 2
        + [game("r", "m", "tie")] * 2
        + [game("r", "m", None, status="error", turns=None)] * 3
    )
    summary = summarize(rows)
    assert (summary["scheduled"], summary["games"], summary["errors"]) == (13, 10, 3)
    (pairing,) = summary["pairings"]
    assert (pairing["wins_a"], pairing["wins_b"], pairing["ties"]) == (2, 6, 2)
    assert pairing["errors"] == 3
    assert pairing["win_rate_a"] == pytest.approx(0.3)  # ties count half; errors excluded
    assert (pairing["ci_low"], pairing["ci_high"]) == pytest.approx(wilson_interval(3, 10))
    assert pairing["mean_turns"] == 10

    bots = {b["bot"]: b for b in summary["bots"]}
    assert bots["m"]["win_rate"] == pytest.approx(0.7)
    assert (bots["m"]["wins"], bots["m"]["losses"], bots["m"]["errors"]) == (6, 2, 3)
    assert bots["m"]["bt_elo"] > 0 > bots["r"]["bt_elo"]
    assert summary["bots"][0]["bot"] == "m"  # strongest first


def test_summarize_breaks_pairings_down_by_team_assignment():
    rows = [game("r", "m", "a", team_a="x", team_b="y")] * 4
    rows += [game("r", "m", "b", team_a="y", team_b="x")] * 4
    (pairing,) = summarize(rows)["pairings"]
    by_teams = {(t["team_a"], t["team_b"]): t["win_rate_a"] for t in pairing["by_teams"]}
    assert by_teams == {("x", "y"): 1.0, ("y", "x"): 0.0}
    assert pairing["win_rate_a"] == 0.5


def test_summarize_all_errors_has_no_rates_or_ratings():
    summary = summarize([game("r", "m", None, status="error", turns=None)] * 3)
    assert summary["pairings"][0]["win_rate_a"] is None
    assert all(b["bt_elo"] is None and b["win_rate"] is None for b in summary["bots"])



def games_table(rows):
    """games.parquet-like rows of (bot_a, bot_b, winner[, status])."""
    return pd.DataFrame([{"game_id": f"0-{i}", "bot_a": r[0], "bot_b": r[1],
                          "winner": r[2], "status": r[3] if len(r) > 3 else "ok",
                          "team_a": "t1", "team_b": "t2", "turns": 10}
                         for i, r in enumerate(rows)])


def test_side_scores_has_a_row_per_side_and_skips_errors():
    games = games_table([("x", "y", "a"), ("x", "y", "tie"), ("x", "y", None, "error")])
    sides = side_scores(games)
    assert len(sides) == 4
    assert sides[sides["bot"] == "x"]["win"].tolist() == [1.0, 0.5]
    assert sides[sides["bot"] == "y"]["win"].tolist() == [0.0, 0.5]
    assert set(sides["opp_team"]) == {"t1", "t2"}


def test_pooled_win_rate_pools_every_copy_and_both_sides(tmp_path):
    rows = [
        # copy 1: new on side a, wins twice
        ("new1", "maxdmg1", "a"), ("new1", "maxdmg1", "a"),
        # copy 2: new on side b, wins once, loses once, ties once
        ("maxdmg2", "new2", "b"), ("maxdmg2", "new2", "a"), ("maxdmg2", "new2", "tie"),
        # a different pairing that must be ignored
        ("new1", "round0_1", "b"),
    ]
    pq.write_table(pa.Table.from_pandas(games_table(rows)), tmp_path / "games.parquet")
    result = pooled_win_rate(tmp_path, "new", "maxdmg")
    assert (result["games"], result["wins"]) == (5, 3.5)  # 2 + 1 + half a tie
    assert result["rate"] == pytest.approx(0.7)
    assert result["ci"][0] < 0.7 < result["ci"][1]
    assert pooled_win_rate(tmp_path, "new", "round0_")["games"] == 1

# --- scheduling ----------------------------------------------------------------------


def test_team_assignments_play_both_sides():
    assert team_assignments(["x", "y"], mirror_matches=False) == [("x", "y"), ("y", "x")]
    assert set(team_assignments(["x", "y"])) == {
        ("x", "x"),
        ("x", "y"),
        ("y", "x"),
        ("y", "y"),
    }
    assert team_assignments(["x"]) == [("x", "x")]
    with pytest.raises(ValueError):
        team_assignments(["x"], mirror_matches=False)


def test_schedule_gives_every_pairing_both_team_assignments():
    pairings = [("r", "m"), ("r", "l"), ("m", "l")]
    schedule = build_schedule(
        pairings, ["x", "y"], n_games=20, seed=0, mirror_matches=False
    )
    assert [m.matchup_id for m in schedule] == list(range(6))
    for a, b in pairings:
        mine = [m for m in schedule if (m.bot_a, m.bot_b) == (a, b)]
        assert {(m.team_a, m.team_b) for m in mine} == {("x", "y"), ("y", "x")}
        assert [m.n_games for m in mine] == [10, 10]


def test_schedule_requires_an_even_split():
    with pytest.raises(ValueError, match="multiple of 4"):
        build_schedule([("r", "m")], ["x", "y"], n_games=10, seed=0)
    with pytest.raises(ValueError):
        build_schedule([("r", "m")], ["x", "y"], n_games=2, seed=0)


def test_schedule_seeds_are_deterministic_and_distinct():
    args = ([("r", "m"), ("r", "l")], ["x", "y"], 8)
    first, again = build_schedule(*args, seed=7), build_schedule(*args, seed=7)
    assert first == again
    seeds = [s for m in first for s in (m.seed_a, m.seed_b)]
    assert len(set(seeds)) == len(seeds)
    assert first != build_schedule(*args, seed=8)


# --- config --------------------------------------------------------------------------


def raw_config(**overrides):
    raw = {
        "battle_format": "gen9championscustomgame",
        "seed": 0,
        "n_games": 10,
        "bots": [
            "random",
            {"label": "md_nomega", "type": "max_damage", "params": {"mega": False}},
        ],
        "teams": ["teams/singles_3v3/balance_a.txt"],
    }
    return {**raw, **overrides}


def test_parse_config_defaults_to_round_robin():
    cfg = parse_config(raw_config(), name="t", root=REPO_ROOT)
    assert cfg.pairings == (("random", "md_nomega"),)
    assert list(cfg.teams) == ["balance_a"]
    assert cfg.bot("md_nomega").params == {"mega": False}
    assert cfg.mirror_matches and cfg.log_turns
    assert not cfg.save_replays
    assert parse_config(raw_config(save_replays=True), name="t", root=REPO_ROOT).save_replays


@pytest.mark.parametrize(
    "overrides",
    [
        {"bots": ["random", "nope"]},
        {"bots": ["random", "random"]},
        {"bots": ["random"]},
        {"teams": ["teams/missing.txt"]},
        {"pairings": [["random", "ghost"]]},
        {"n_gmaes": 5},
        {"n_games": 0},
    ],
    ids=[
        "unknown_type",
        "duplicate_label",
        "one_bot",
        "missing_team",
        "unknown_pairing",
        "typo_key",
        "no_games",
    ],
)
def test_parse_config_rejects_bad_configs(overrides):
    with pytest.raises(ConfigError):
        parse_config(raw_config(**overrides), name="t", root=REPO_ROOT)


# --- game and turn records -----------------------------------------------------------


def side(won, finished=True, turn=7, fainted=(True, False, False)):
    team = {str(i): SimpleNamespace(fainted=f) for i, f in enumerate(fainted)}
    return SimpleNamespace(won=won, finished=finished, turn=turn, team=team)


def test_errors_are_recorded_as_games_not_dropped(tmp_path):
    matchup = Matchup(3, "r", "m", "x", "y", n_games=6, seed_a=1, seed_b=2)
    battles_a = {
        "t0": side(True),
        "t1": side(False),
        "t2": side(None),  # tie
        "t3": side(False),  # r raised and forfeited
        "t4": side(None, finished=False),  # hung
    }
    battles_b = {
        "t0": side(False),
        "t1": side(True),
        "t2": side(None),
        "t3": side(True),
        "t4": side(None, finished=False),
    }
    rows = collect_game_rows(
        "run",
        matchup,
        battles_a,
        battles_b,
        {"t3": "r: KeyError: 'x'"},
        failure="timed out",
    )
    assert len(rows) == matchup.n_games
    assert [r["game_id"] for r in rows] == [f"3-{i}" for i in range(6)]
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "error", "error", "error"]
    assert [r["winner"] for r in rows] == ["a", "b", "tie", None, None, None]
    assert [r["error"] for r in rows[3:]] == ["r: KeyError: 'x'", "timed out", "timed out"]
    assert rows[5]["battle_tag"] is None  # never started
    assert rows[0]["turns"] == 7 and rows[0]["remaining_a"] == 2

    sink = ParquetSink(tmp_path / "games.parquet", GAME_SCHEMA)
    sink.write(rows)
    sink.close()
    assert pq.read_table(tmp_path / "games.parquet").to_pylist() == rows


def fake_battle(orders, turn=1):
    return SimpleNamespace(
        battle_tag="battle-1",
        turn=turn,
        active_pokemon=Pokemon(gen=9, species="pikachu"),
        opponent_active_pokemon=Pokemon(gen=9, species="gyarados"),
        available_moves=[o.order for o in orders if isinstance(o.order, Move)],
        available_switches=[o.order for o in orders if isinstance(o.order, Pokemon)],
        force_switch=False,
        valid_orders=orders,
        team={"p1: Pikachu": Pokemon(gen=9, species="pikachu")},
        opponent_team={"p2: Gyarados": Pokemon(gen=9, species="gyarados")},
        teampreview_opponent_team={Pokemon(gen=9, species="snorlax")},
        weather={},
        fields={},
        side_conditions={},
        opponent_side_conditions={},
    )


def test_choose_move_hook_logs_one_turn_row_per_decision(tmp_path):
    orders = [
        SingleBattleOrder(Move("thunderbolt", gen=9)),
        SingleBattleOrder(Move("surf", gen=9)),
        SingleBattleOrder(Pokemon(gen=9, species="snorlax")),
    ]
    bot = RandomBot(seed=0, start_listening=False)
    bot.turn_hook = recorder = TurnRecorder("a", "random")
    chosen = [bot.choose_move(fake_battle(orders, turn=t)) for t in (1, 2, 2)]

    assert [r["order"] for r in recorder.rows] == [o.message for o in chosen]
    assert [(r["turn"], r["decision_index"]) for r in recorder.rows] == [
        (1, 0),
        (2, 1),
        (2, 2),
    ]
    row = recorder.rows[0]
    assert (row["side"], row["bot"]) == ("a", "random")
    assert (row["active"], row["opp_active"]) == ("pikachu", "gyarados")
    assert (row["n_moves"], row["n_switches"]) == (2, 1)
    assert row["order_kind"] in ("move", "switch") and row["decision_ms"] >= 0
    assert row["random_action"] is False
    state = json.loads(row["state"])
    assert [m["species"] for m in state["own"]] == ["pikachu"]
    # the opponent's unrevealed team-preview member is logged at full HP
    assert [(m["species"], m["revealed"]) for m in state["opp"]] == [
        ("gyarados", True),
        ("snorlax", False),
    ]

    sink = ParquetSink(tmp_path / "turns.parquet", TURN_SCHEMA)
    sink.write([{**r, "run": "t", "game_id": "0-0"} for r in recorder.rows])
    sink.close()
    assert pq.read_table(tmp_path / "turns.parquet").num_rows == 3


def test_choose_move_error_hook_forfeits_instead_of_raising():
    class Broken(RandomBot):
        def select_order(self, battle):
            raise KeyError("boom")

    bot = Broken(seed=0, start_listening=False)
    battle = fake_battle([])
    with pytest.raises(KeyError):
        bot.choose_move(battle)

    seen = []
    bot.error_hook = lambda _bot, b, exc: seen.append((b.battle_tag, type(exc)))
    assert isinstance(bot.choose_move(battle), ForfeitBattleOrder)
    assert seen == [("battle-1", KeyError)]
