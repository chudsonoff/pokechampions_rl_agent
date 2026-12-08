"""Value functions: batch TD(λ) (``agents.td_lambda``), the neural network
(``agents.value_net``; skipped without PyTorch) and the shared fitting and dataset code
(``agents.win_model``)."""

import importlib.util
import json
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from sklearn.preprocessing import StandardScaler

from champions.agents.td_lambda import (
    _sigmoid,
    fit_td_lambda,
    lambda_returns,
    log_loss,
    make_episodes,
    td_lambda_episode_update,
)
from champions.agents.value_net import NetModel, fit_net_mc, fit_net_td
from champions.agents.win_model import (
    WinModel,
    fit,
    fit_value,
    load_generic_dataset,
    model_stem,
    split_games,
)
from champions.sim.beliefs import SetPriors
from champions.sim.features import GENERIC_FEATURES
from helpers import (
    BALANCE,
    NAMES,
    REPO_ROOT,
    ROTOM_WASH,
    mon,
    state,
    synthetic,
    write_priors,
)

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                                 reason="needs PyTorch (pip install -e \".[nn]\")")

# ------------------------------------------------------------------------- TD(λ)


def test_episodes_group_by_game_and_side_in_order():
    df = synthetic(5).sample(frac=1, random_state=0)  # shuffled rows
    eps = make_episodes(df, NAMES, StandardScaler().fit(df[NAMES].to_numpy()))
    assert len(eps.length) == 10  # 5 games x 2 sides
    assert eps.length.sum() == len(df)
    for e in range(10):
        assert sorted(eps.step[eps.episode == e]) == list(range(eps.length[e]))


def test_lambda_returns_at_the_extremes():
    df = synthetic(3)
    eps = make_episodes(df, NAMES, StandardScaler().fit(df[NAMES].to_numpy()))
    v = np.random.default_rng(1).random(len(df))
    monte_carlo = lambda_returns(v, eps, 1.0)
    assert monte_carlo == pytest.approx(eps.outcome[eps.episode])
    td0 = lambda_returns(v, eps, 0.0)
    for i in np.flatnonzero(~eps.last):
        nxt = np.flatnonzero((eps.episode == eps.episode[i]) & (eps.step == eps.step[i] + 1))[0]
        assert td0[i] == pytest.approx(v[nxt])
    assert td0[eps.last] == pytest.approx(eps.outcome[eps.episode[eps.last]])


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9, 1.0])
def test_backward_view_traces_equal_forward_view_lambda_returns(lam):
    df = synthetic(4, seed=3)
    eps = make_episodes(df, NAMES, StandardScaler().fit(df[NAMES].to_numpy()))
    w = np.array([0.7, -0.3, 0.1])
    v = _sigmoid(eps.X @ w)
    forward = eps.X.T @ (lambda_returns(v, eps, lam) - v)
    backward = sum(
        td_lambda_episode_update(
            w, eps.X[eps.episode == e][np.argsort(eps.step[eps.episode == e])],
            eps.outcome[e], lam)
        for e in range(len(eps.length))
    )
    assert backward == pytest.approx(forward)


def test_lambda_one_converges_to_logistic_regression():
    df = synthetic(400)
    td = fit_td_lambda(df, NAMES, lam=1.0, alpha=2.0, iterations=500)
    mc = fit(df, NAMES, C=1e6)  # (almost) unregularized maximum likelihood
    X = df[NAMES].to_numpy(dtype=float)
    assert td.pipeline.predict_proba(X)[:, 1] == pytest.approx(
        mc.predict_proba(X)[:, 1], abs=1e-3)


def test_td_learns_the_informative_feature_and_tracks_test_loss():
    df = synthetic(400)
    test = synthetic(100, seed=9)
    result = fit_td_lambda(df, NAMES, lam=0.0, alpha=2.0, iterations=200, test=test)
    coef = result.pipeline[-1].coef_[0]
    assert coef[0] > 0.5 and abs(coef[1]) < 0.2
    assert len(result.history) == 200
    assert result.history[-1] < result.history[0] < np.log(2) + 1e-9


# ------------------------------------------------------------------- network


@needs_torch
def test_mc_net_matches_logistic_regression_on_a_linear_problem():
    df, test = synthetic(1500), synthetic(400, seed=9)
    train, val = split_games(df, 0.2, 0)
    net = fit_net_mc(train, NAMES, val, seed=0).model
    p_net = net.predict_proba(test[NAMES].to_numpy(dtype=float))
    assert p_net.shape == (len(test), 2) and np.allclose(p_net.sum(axis=1), 1)
    p_lr = fit(train, NAMES).predict_proba(test[NAMES].to_numpy(dtype=float))[:, 1]
    y = test["won"].to_numpy()
    assert log_loss(p_net[:, 1], y) < log_loss(p_lr, y) + 0.01


@needs_torch
def test_net_learns_an_interaction_logistic_regression_cannot():
    rng = np.random.default_rng(0)
    n = 4000
    a, b = rng.normal(size=n), rng.normal(size=n)
    won = (rng.random(n) < 1 / (1 + np.exp(-4 * a * b))).astype(int)  # XOR-like
    df = pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "side": "a",
                       "decision_index": 0, "a": a, "b": b, "won": won})
    train, val = split_games(df, 0.25, 0)
    net = fit_net_mc(train, ["a", "b"], val, seed=0).model
    p_net = net.predict_proba(val[["a", "b"]].to_numpy())[:, 1]
    p_lr = fit(train, ["a", "b"]).predict_proba(val[["a", "b"]].to_numpy())[:, 1]
    y = val["won"].to_numpy()
    assert log_loss(p_lr, y) > 0.68  # no better than a coin
    assert log_loss(p_net, y) < 0.55


@needs_torch
def test_td_with_lambda_one_is_monte_carlo_with_the_same_epochs():
    # rows in make_episodes' order, so both fits see the same minibatches
    df = synthetic(200).sort_values(["game_id", "side", "decision_index"])
    td = fit_net_td(df, NAMES, lam=1.0, iterations=4, epochs_per_iteration=2, seed=3)
    mc = fit_net_mc(df, NAMES, val=None, max_epochs=8, seed=3)
    X = df[NAMES].to_numpy(dtype=float)
    assert td.model.predict_proba(X) == pytest.approx(mc.model.predict_proba(X), abs=1e-6)


@needs_torch
def test_td_zero_improves_test_loss_and_warm_starts():
    df, test = synthetic(300), synthetic(100, seed=9)
    first = fit_net_td(df, NAMES, lam=0.0, iterations=15, test=test, seed=0)
    assert first.history[-1] < np.log(2)
    X = test[NAMES].to_numpy(dtype=float)
    before = first.model.predict_proba(X)
    more = fit_net_td(df, NAMES, lam=0.0, iterations=1, init=first.model, seed=0)
    assert more.model is first.model  # trained in place from the previous weights
    assert not np.allclose(before, more.model.predict_proba(X))


@needs_torch
def test_early_stopping_restores_the_best_iteration():
    df, val = synthetic(200), synthetic(60, seed=5)
    result = fit_net_td(df, NAMES, lam=0.5, iterations=40, test=val, patience=2, seed=0)
    best = result.epochs // 2  # 2 epochs per iteration
    assert len(result.history) < 40  # stopped early
    assert result.history[best - 1] == pytest.approx(min(result.history))
    p = result.model.predict_proba(val[NAMES].to_numpy(dtype=float))[:, 1]
    assert log_loss(p, val["won"].to_numpy()) == pytest.approx(result.history[best - 1])


@needs_torch
def test_pickle_round_trip_keeps_predictions():
    df = synthetic(100)
    model = fit_net_mc(df, NAMES, val=None, max_epochs=3).model
    X = df[NAMES].to_numpy(dtype=float)
    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, NetModel)
    assert restored.predict_proba(X) == pytest.approx(model.predict_proba(X))


# ---------------------------------------------------------------- shared fitting


def test_split_games_never_splits_a_game():
    df = pd.DataFrame({"game_id": [g for g in "abcdefghij" for _ in range(3)]})
    train, test = split_games(df, 0.3, seed=0)
    assert set(train.game_id).isdisjoint(test.game_id)
    assert test.game_id.nunique() == 3 and len(train) + len(test) == len(df)


def test_model_stem_names_every_combination():
    assert model_stem("roster", "logistic", "mc", 0.8) == "win_model"
    assert model_stem("wide", "logistic", "td", 0.8) == "win_model_wide_td0.8"
    assert model_stem("generic", "net", "mc", 0.5) == "win_model_generic_net"
    assert model_stem("wide", "net", "td", 0.0) == "win_model_wide_net_td0"


def test_fit_value_rejects_unknown_choices():
    df = synthetic(10)
    with pytest.raises(ValueError, match="method"):
        fit_value(df, NAMES, method="q")
    with pytest.raises(ValueError, match="model"):
        fit_value(df, NAMES, model="forest")


def test_win_model_round_trips_through_joblib(tmp_path):
    df = synthetic(50)
    model = WinModel(fit(df, NAMES), NAMES, None, None, "generic", "priors.json")
    model.save(tmp_path / "m.joblib")
    loaded = WinModel.load(tmp_path / "m.joblib")
    X = df[NAMES].to_numpy(dtype=float)
    assert (loaded.names, loaded.features) == (NAMES, "generic")
    assert loaded.pipeline.predict_proba(X) == pytest.approx(model.pipeline.predict_proba(X))


def test_dataset_labels_decided_games_from_each_sides_view(tmp_path):
    """A fake run: one decided game, one tie and one error; only the decided game's
    decisions are kept, labelled with whether the deciding side won."""
    team = BALANCE.relative_to(REPO_ROOT).as_posix()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"teams": [team]}), "utf-8")
    pq.write_table(pa.table({
        "game_id": ["0-0", "0-1", "0-2"], "status": ["ok", "ok", "error"],
        "winner": ["b", "tie", None], "team_a": ["balance_a"] * 3,
        "team_b": ["balance_a"] * 3}), tmp_path / "games.parquet")
    s = json.dumps(state([mon("garchomp", 0.5, active=True)],
                         [mon("rotomwash", active=True)], picked_size=1))
    turns = [(g, side, t) for g in ("0-0", "0-1", "0-2") for side in "ab" for t in range(2)]
    pq.write_table(pa.table({
        "game_id": [g for g, _, _ in turns], "side": [x for _, x, _ in turns],
        "bot": ["bot"] * len(turns), "turn": [t + 1 for *_, t in turns],
        "decision_index": [t for *_, t in turns], "random_action": [False] * len(turns),
        "state": [s] * len(turns)}), tmp_path / "turns.parquet")
    priors = SetPriors.load(write_priors(tmp_path / "priors.json", [ROTOM_WASH]))

    df = load_generic_dataset(tmp_path, priors, "generic")
    assert list(df.columns) == ["game_id", "side", "bot", "turn", "decision_index",
                                "random_action", *GENERIC_FEATURES, "own_team", "won"]
    assert set(df["game_id"]) == {"0-0"}
    assert df.groupby("side")["won"].unique().to_dict() == {"a": [0], "b": [1]}
    assert (df["own_active_hp"] == 0.5).all()
