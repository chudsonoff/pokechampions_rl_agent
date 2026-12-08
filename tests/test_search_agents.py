"""Search agents: equilibrium solvers and turn simulation (``agents.search_core``), the
known-sets ``SearchBot`` and the belief-based ``BeliefSearchBot``. Offline."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from poke_env.battle import Move

from champions.agents.belief_search import BeliefSearchBot, hp_outcomes, representatives
from champions.agents.search import SearchBot
from champions.agents.search_core import (
    bayes_maximin,
    maximin_strategy,
    post_switch,
    spread_ties,
)
from champions.agents.win_model import WinModel, fit
from champions.sim.features import GENERIC_FEATURES, feature_names
from helpers import BALANCE, ROTOM_WASH, mon, state, write_priors

# ------------------------------------------------------------------------ solvers


def test_maximin_solves_matching_pennies_and_dominance():
    pennies = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert maximin_strategy(pennies) == pytest.approx([0.5, 0.5])
    assert maximin_strategy(np.array([[0.2, 0.3], [0.6, 0.7]])) == pytest.approx([0, 1])
    # one column: the best rows, ties shared
    assert maximin_strategy(np.array([[0.4], [0.9], [0.9]])) == pytest.approx([0, .5, .5])


def test_bayes_maximin_uses_what_each_type_can_play():
    # columns: 0 = "hits row 0 hard", 1 = "hits row 1 hard"
    m = np.array([[0.1, 0.9], [0.9, 0.1]])
    only_col0, only_col1 = np.array([True, False]), np.array([False, True])
    # a type that can only play column 0 is beaten by row 1, and vice versa
    assert bayes_maximin([m], [only_col0], np.array([1.0])) == pytest.approx([0, 1])
    # mostly column-0 types: lean on row 1 (expected 0.8*0.9 + 0.2*0.1 = 0.74 vs 0.26)
    x = bayes_maximin([m, m], [only_col0, only_col1], np.array([0.8, 0.2]))
    assert x == pytest.approx([0, 1])
    # types that can play anything: back to the 50/50 maximin
    both = np.array([True, True])
    assert bayes_maximin([m, m], [both, both], np.array([0.5, 0.5])) == pytest.approx(
        [0.5, 0.5])


def test_tie_break_picks_the_best_of_equally_safe_rows():
    # the column player's best response (column 0) makes rows 0 and 1 equally bad, but
    # row 1 is much better against column 1
    m = np.array([[0.2, 0.3], [0.2, 0.9], [0.1, 1.0]])
    both = np.array([True, True])
    plain = bayes_maximin([m], [both], np.array([1.0]))
    assert plain @ m[:, 0] == pytest.approx(0.2)
    tied = bayes_maximin([m], [both], np.array([1.0]), tie_break=m.mean(axis=1),
                         tolerance=0.0)
    assert tied == pytest.approx([0, 1, 0])  # row 2 is better on average but not safe


def test_identical_actions_share_probability():
    m = np.array([[0.4, 0.6], [0.4, 0.6], [0.4, 0.6], [0.3, 0.9]])  # 3 identical rows
    x = spread_ties(np.array([1.0, 0, 0, 0]), [m, m])
    assert x == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])
    assert spread_ties(np.array([0, 0, 0, 1.0]), [m]) == pytest.approx([0, 0, 0, 1])


# ------------------------------------------------------------------ turn pieces


def test_hp_outcomes_keep_the_exact_knockout_probability():
    fractions = np.linspace(0.3, 0.7, 16)
    probs = np.full(16, 0.9 / 16)
    fractions, probs = np.append(fractions, 0.0), np.append(probs, 0.1)  # a miss
    values, weights = hp_outcomes(0.5, fractions, probs, buckets=4)
    assert weights.sum() == pytest.approx(1.0)
    assert len(values) <= 5 and values.min() == 0.0
    ko = sum(p for f, p in zip(fractions, probs, strict=True) if f >= 0.5)
    assert weights[values == 0].sum() == pytest.approx(ko)
    # the survivors' mean HP is preserved
    survive = fractions < 0.5
    assert np.average(values[values > 0], weights=weights[values > 0]) == pytest.approx(
        np.average(0.5 - fractions[survive], weights=probs[survive]))


def belief_state():
    """Our Garchomp in against a 60% HP Rotom-Wash that has shown Hydro Pump."""
    return state([mon("garchomp", active=True), mon("kingambit"), mon("rotomwash")],
                 [mon("rotomwash", 0.6, active=True, moves=["hydropump"])],
                 picked_size=1)


def test_post_switch_switches_megas_and_records_revealed_moves():
    s = belief_state()
    switched = post_switch(s, ("switch", "kingambit"), None)
    assert [m["active"] for m in switched["own"]] == [False, True, False]
    assert s["own"][0]["active"]  # the input is not modified
    quake = ("move", Move("earthquake", gen=9))
    after = post_switch(s, quake, ("move", Move("voltswitch", gen=9)),
                        megas={"garchomp": "garchompmega"})
    assert after["own"][0]["species"] == "garchompmega"
    assert after["opp"][0]["moves"] == ["hydropump", "voltswitch"]
    # Revival Blessing: a fainted target comes back on the bench at half HP
    s["own"][2].update(hp=0.0, fainted=True)
    revived = post_switch(s, ("switch", "rotomwash"), None)
    assert (revived["own"][2]["fainted"], revived["own"][2]["hp"]) == (False, 0.5)
    assert [m["active"] for m in revived["own"]] == [True, False, False]


def test_representatives_keep_knockout_probability_and_mean_hp():
    me_hp = np.array([0.8, 0.6, 0.0, 0.7])
    them_hp = np.array([0.0, 0.0, 0.5, 0.3])
    w = np.array([0.2, 0.2, 0.1, 0.5])
    reps = representatives(belief_state(), me_hp, them_hp, w)
    assert sum(p for _, p in reps) == pytest.approx(1.0)
    by_pattern = {(r["own"][0]["fainted"], r["opp"][0]["fainted"]): (r, p) for r, p in reps}
    ko_them, p = by_pattern[(False, True)]
    assert p == pytest.approx(0.4) and ko_them["own"][0]["hp"] == pytest.approx(0.7)
    assert by_pattern[(True, False)][1] == pytest.approx(0.1)
    assert by_pattern[(False, False)][0]["opp"][0]["hp"] == pytest.approx(0.3)


# ------------------------------------------------------------------- SearchBot


@pytest.fixture(scope="module")
def search_bot(balance_team, tmp_path_factory):
    # A win model fitted on synthetic data: winning depends on HP difference only.
    names = feature_names(balance_team, balance_team)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((2000, len(names))), columns=names)
    X["hp_diff"] = rng.uniform(-3, 3, 2000)
    X["won"] = (rng.random(2000) < 1 / (1 + np.exp(-2 * X["hp_diff"]))).astype(int)
    path = tmp_path_factory.mktemp("model") / "win_model.joblib"
    WinModel(fit(X, names), names, balance_team, balance_team).save(path)
    return SearchBot(model_path=str(path), seed=0, start_listening=False)


def test_payoffs_prefer_the_super_effective_finishing_move(search_bot):
    # own Garchomp (Scarf, faster) vs a weakened opposing Kingambit
    s = state([mon("garchomp", active=True), mon("rotomwash"), mon("kingambit")],
              [mon("kingambit", 0.5, active=True), mon("rotomwash"), mon("garchomp")])
    own = [("move", Move("earthquake", gen=9)), ("move", Move("dragonclaw", gen=9)),
           ("switch", "rotomwash")]
    opp = search_bot._opp_actions(s)
    payoff = search_bot.payoff_matrix(s, own, opp)
    assert payoff.shape == (3, len(opp))
    assert np.all((payoff >= 0) & (payoff <= 1))
    # If Kingambit stays in and uses a normal-priority move, Earthquake (72-85% from 50%
    # HP) KOs it first: the best reply. Sucker Punch (+1) hits first and fails against a
    # switch, and switching Rotom-Wash in makes Earthquake worthless (Levitate), so
    # Earthquake does not dominate those columns.
    stays = [j for j, a in enumerate(opp) if a[0] == "move" and a[1].priority == 0]
    assert opp[stays[0]][1].id != "suckerpunch"
    to_rotom = opp.index(("switch", "rotomwash"))
    assert np.all(payoff[0, stays] >= payoff[1, stays])
    assert np.all(payoff[0, stays] >= payoff[2, stays])
    assert payoff[1, to_rotom] > payoff[0, to_rotom]


# ------------------------------------------------------------- BeliefSearchBot


class HPModel:
    """V = sigmoid(3 * hp_diff): enough to make the search prefer dealing damage."""

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-3 * X[:, 0]))
        return np.column_stack([1 - p, p])


@pytest.fixture
def bot(tmp_path):
    priors = write_priors(tmp_path / "priors.json", [ROTOM_WASH])
    model = tmp_path / "model.joblib"
    WinModel(HPModel(), list(GENERIC_FEATURES), None, None, "generic", str(priors)).save(
        model)
    return BeliefSearchBot(model_path=str(model), team=BALANCE.read_text("utf-8"),
                           start_listening=False, seed=0)


def opp_hp(rows):
    return rows[..., GENERIC_FEATURES.index("opp_active_hp")]


def test_cell_weights_sum_to_one_and_rows_match_direct_features(bot):
    s = belief_state()
    claw, pump = ("move", Move("dragonclaw", gen=9)), ("move", Move("hydropump", gen=9))
    rows, weights = bot._cell(s, claw, pump, bot._opp_set(s["opp"][0]), mega=False)
    assert weights.sum() == pytest.approx(1.0)
    # every row is the featurization of some successor state
    own_hp = rows[:, GENERIC_FEATURES.index("own_active_hp")]
    assert own_hp.max() <= 1.0 and opp_hp(rows).max() <= 0.6  # nobody heals
    i = int(np.argmax(weights))
    succ = post_switch(s, claw, pump)
    me_hp = rows[i, 0] - (2.0 - opp_hp(rows[i]))  # hp_diff = me + 2 - them
    succ["own"][0].update(hp=me_hp, fainted=me_hp <= 0)
    succ["opp"][0].update(hp=opp_hp(rows[i]), fainted=opp_hp(rows[i]) <= 0)
    assert rows[i] == pytest.approx(bot._features(succ))


def test_ground_moves_do_nothing_into_levitate(bot):
    s = belief_state()
    entry = bot._opp_set(s["opp"][0])
    quake, _ = bot._cell(s, ("move", Move("earthquake", gen=9)), None, entry, mega=False)
    claw, _ = bot._cell(s, ("move", Move("dragonclaw", gen=9)), None, entry, mega=False)
    assert opp_hp(quake) == pytest.approx(0.6)  # Rotom-Wash is untouched
    assert opp_hp(claw).min() < 0.6


def test_no_protect_right_after_a_successful_protect(bot):
    def battle(moves, counter, switches=()):
        return SimpleNamespace(available_moves=[Move(m, gen=9) for m in moves],
                               available_switches=list(switches),
                               active_pokemon=SimpleNamespace(protect_counter=counter))

    def ids(b):
        return [a[1].id for a, _ in bot.legal_actions(b) if a[0] == "move"]

    moves = ("protect", "earthquake", "kingsshield")
    assert ids(battle(moves, 0)) == list(moves)
    assert ids(battle(moves, 1)) == ["earthquake"]
    assert ids(battle(["protect"], 1)) == ["protect"]  # nothing else to do


def test_depth_two_search_returns_a_strategy_over_kept_actions(tmp_path):
    priors = write_priors(tmp_path / "priors.json", [ROTOM_WASH])
    model = tmp_path / "model.joblib"
    WinModel(HPModel(), list(GENERIC_FEATURES), None, None, "generic", str(priors)).save(
        model)
    bot = BeliefSearchBot(model_path=str(model), team=BALANCE.read_text("utf-8"),
                          depth=2, start_listening=False, seed=0)
    s = belief_state()
    s["opp"].append(mon("garchomp", revealed=False))
    s["picked_size"] = 2
    actions = [("move", Move(m, gen=9)) for m in ("dragonclaw", "earthquake")]
    actions += [("switch", "kingambit")]
    result = bot.search(s, actions, False, False)
    assert result.strategy.sum() == pytest.approx(1.0)
    rows, _cols, payoffs2 = result.depth2
    assert set(np.flatnonzero(result.strategy)) <= set(rows)
    assert all(0 <= v <= 1 for m in payoffs2 for v in m.ravel())
    # Earthquake does nothing to Levitate Rotom-Wash; it is never better than Dragon Claw
    assert result.strategy[1] <= result.strategy[0] + 1e-9


def test_leaf_values_end_of_game_exactly(bot):
    s = belief_state()
    s["opp"][0].update(hp=0.0, fainted=True)  # their last Pokémon is down
    bot._leaf_cache = {}
    assert bot._leaf(s) == 1.0
    s = belief_state()
    for m in s["own"]:
        m.update(hp=0.0, fainted=True)
    assert bot._leaf(s) == 0.0
