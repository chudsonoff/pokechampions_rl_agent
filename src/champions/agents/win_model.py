"""Win-probability model P(win | state): logistic regression on ``sim.features``.

Training data is every logged decision of a tournament (``turns.parquet``), labelled with
whether the deciding side went on to win the game (``games.parquet``); ties are dropped.
That is a Monte Carlo target for the state value, fitted with a linear function
approximator (on the logit scale).

Turns from one game are strongly correlated, so train/test splits are made **by game**,
never by row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from champions.agents.td_lambda import fit_td_lambda
from champions.sim.beliefs import SetPriors
from champions.sim.features import (
    GENERIC_FEATURES,
    WIDE_FEATURES,
    GenericFeaturizer,
    KnownTeam,
    WideFeaturizer,
    feature_names,
    featurize,
    load_team,
)
from champions.sim.showdown import repo_path

_ID_COLUMNS = ["game_id", "side", "bot", "turn", "decision_index", "random_action"]


def _decided_turns(results_dir: Path, game_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Logged decisions of a run's decided games (``ok``, not tied), with each game's
    ``winner`` and ``game_columns`` joined on."""
    games = pq.read_table(results_dir / "games.parquet").to_pandas()
    turns = pq.read_table(results_dir / "turns.parquet").to_pandas()
    games = games[(games["status"] == "ok") & (games["winner"] != "tie")]
    return turns.merge(games[["game_id", "winner", *game_columns]], on="game_id",
                       how="inner")


def _with_labels(turns: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """ID columns + features + ``won`` (whether the deciding side won)."""
    out = pd.concat([turns[_ID_COLUMNS].reset_index(drop=True), features], axis=1)
    out["won"] = (turns["winner"].to_numpy() == turns["side"].to_numpy()).astype(int)
    return out


def load_dataset(results_dir: Path, own_team: KnownTeam, opp_team: KnownTeam) -> pd.DataFrame:
    """One row per logged decision: features, ``won`` label, and game/turn/bot columns."""
    turns = _decided_turns(results_dir)
    features = pd.DataFrame(
        [featurize(s, own_team, opp_team) for s in turns["state"]],
        columns=feature_names(own_team, opp_team),
    )
    return _with_labels(turns, features)


#: Team-independent feature sets: name -> (featurizer class, feature names)
FEATURE_SETS: dict[str, tuple[type, list[str]]] = {
    "generic": (GenericFeaturizer, list(GENERIC_FEATURES)),
    "wide": (WideFeaturizer, list(WIDE_FEATURES)),
}


def make_featurizer(features: str, priors: SetPriors) -> GenericFeaturizer:
    """A featurizer for a team-independent feature set (``FEATURE_SETS``)."""
    return FEATURE_SETS[features][0](priors)


def load_generic_dataset(results_dir: Path, priors: SetPriors,
                         features: str = "generic") -> pd.DataFrame:
    """Like ``load_dataset``, with a team-independent feature set (``FEATURE_SETS``:
    ``generic`` or ``wide``), so games on any teams share one feature space. Each
    decision is featurized with its own side's team (``team_a`` / ``team_b`` in
    ``games.parquet``, files from the run's ``config.yaml``) and a belief about the
    opponent's sets from ``priors``."""
    config = yaml.safe_load((results_dir / "config.yaml").read_text("utf-8"))
    teams = {Path(p).stem: load_team(repo_path(p)) for p in config["teams"]}
    turns = _decided_turns(results_dir, ("team_a", "team_b"))
    own = np.where(turns["side"] == "a", turns["team_a"], turns["team_b"])
    featurizer = make_featurizer(features, priors)
    table = pd.DataFrame(
        [featurizer(s, teams[t]) for s, t in zip(turns["state"], own, strict=True)],
        columns=FEATURE_SETS[features][1],
    )
    out = _with_labels(turns, table)
    out.insert(len(out.columns) - 1, "own_team", own)
    return out


def split_games(
    df: pd.DataFrame, test_frac: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = np.array(sorted(df["game_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(games)
    test = set(games[: round(test_frac * len(games))])
    mask = df["game_id"].isin(test)
    return df[~mask], df[mask]


def fit(train: pd.DataFrame, names: list[str], C: float = 1.0) -> Pipeline:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    model.fit(train[names].to_numpy(dtype=float), train["won"].to_numpy())
    return model


def metrics(model: Any, test: pd.DataFrame, names: list[str]) -> dict[str, float]:
    p = model.predict_proba(test[names].to_numpy(dtype=float))[:, 1]
    y = test["won"].to_numpy()
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "auc": float(roc_auc_score(y, p)),
        "n_rows": len(test),
        "n_games": int(test["game_id"].nunique()),
    }


def coefficients(model: Any, names: list[str]) -> dict[str, float] | None:
    """Coefficients on the standardized features (comparable across features), for
    logistic-regression pipelines; None for other models."""
    if not isinstance(model, Pipeline):
        return None
    lr = model[-1]
    return {"intercept": float(lr.intercept_[0]),
            **{n: float(c) for n, c in zip(names, lr.coef_[0])}}


@dataclass
class WinModel:
    """A fitted model plus what its features were defined for.

    ``features == "roster"``: ``featurize`` with per-species alive flags for one fixed
    team pairing (``own_team`` / ``opp_team``). ``"generic"`` / ``"wide"``: a
    team-independent feature set (``FEATURE_SETS``) for any teams, with opponent beliefs
    from ``priors_path``. ``pipeline`` is anything with ``predict_proba``: a logistic
    regression ``Pipeline`` or an ``agents.value_net.NetModel``.
    """

    pipeline: Any
    names: list[str]
    own_team: KnownTeam | None
    opp_team: KnownTeam | None
    features: str = "roster"
    priors_path: str | None = None

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> WinModel:
        return joblib.load(path)


def model_stem(features: str, model: str, method: str, lam: float) -> str:
    """File stem for a fitted model: ``win_model[_<features>][_net][_td<lam>]`` (the
    roster logistic Monte Carlo model keeps the original name ``win_model``)."""
    stem = "win_model" if features == "roster" else f"win_model_{features}"
    stem += "_net" if model == "net" else ""
    return stem if method == "mc" else f"{stem}_td{lam:g}"


def fit_value(train: pd.DataFrame, names: list[str], model: str = "logistic",
              method: str = "mc", lam: float = 0.8, seed: int = 0, alpha: float = 2.0,
              iterations: int = 300, net_iterations: int = 60,
              init: Any = None) -> tuple[Any, dict[str, Any]]:
    """Fit a value function V(s) = P(win | s); returns (predictor, settings).

    ``model``: ``"logistic"`` (``fit`` / ``td_lambda.fit_td_lambda``) or ``"net"``
    (``value_net``). ``method``: ``"mc"`` (final outcomes) or ``"td"`` (batch TD(``lam``)).
    Networks early-stop on the log loss of 15% of the training games (both targets);
    ``init`` warm-starts a network from an existing ``NetModel`` (online self-play
    rounds).
    """
    if method not in ("mc", "td"):
        raise ValueError(f"unknown method {method!r}; expected 'mc' or 'td'")
    if model == "logistic":
        if method == "mc":
            return fit(train, names), {}
        return (fit_td_lambda(train, names, lam, alpha, iterations).pipeline,
                {"lam": lam, "alpha": alpha, "iterations": iterations})
    if model == "net":
        from champions.agents.value_net import fit_net_mc, fit_net_td

        fit_part, val = split_games(train, 0.15, seed)
        if method == "mc":
            result = fit_net_mc(fit_part, names, val, seed=seed, init=init)
            return result.model, {"epochs": result.epochs}
        result = fit_net_td(fit_part, names, lam, iterations=net_iterations, seed=seed,
                            init=init, test=val, patience=5)
        return result.model, {"lam": lam, "iterations": net_iterations,
                              "epochs": result.epochs}
    raise ValueError(f"unknown model {model!r}; expected 'logistic' or 'net'")


def train_from_results(
    results_dir: Path, team_path: Path | None, test_frac: float = 0.2, seed: int = 0,
    method: str = "mc", lam: float = 0.8, alpha: float = 2.0, iterations: int = 300,
    features: str = "roster", priors_path: Path | None = None, model: str = "logistic",
    net_iterations: int = 60, init: Any = None,
) -> tuple[WinModel, dict[str, Any]]:
    """Fit on a tournament's results; returns the model and a report (metrics, coefs).

    ``features`` is ``"roster"`` (one fixed team, ``team_path``) or a team-independent
    set, ``"generic"`` / ``"wide"`` (opponent beliefs from ``priors_path``). ``model``
    and ``method`` are as in ``fit_value``.
    """
    if features == "roster":
        team = load_team(team_path)
        names = feature_names(team, team)
        df = load_dataset(results_dir, team, team)
    elif features in FEATURE_SETS:
        team = None
        names = FEATURE_SETS[features][1]
        df = load_generic_dataset(results_dir, SetPriors.load(priors_path), features)
    else:
        raise ValueError(f"unknown features {features!r}; expected 'roster', "
                         f"{', '.join(map(repr, FEATURE_SETS))}")
    train, test = split_games(df, test_frac, seed)
    predictor, settings = fit_value(train, names, model, method, lam, seed, alpha,
                                    iterations, net_iterations, init)
    generic = features != "roster"
    report = {
        "results_dir": str(results_dir),
        "features": features,
        "model": model,
        "team": None if generic else str(team_path),
        "priors": str(priors_path) if generic else None,
        "method": method,
        **settings,
        "seed": seed,
        "test_frac": test_frac,
        "train": {"n_rows": len(train), "n_games": int(train["game_id"].nunique())},
        "test": metrics(predictor, test, names),
        "coefficients": coefficients(predictor, names),
        "test_games": sorted(test["game_id"].unique().tolist()),
    }
    win_model = WinModel(predictor, names, team, team, features,
                         str(priors_path) if generic else None)
    return win_model, report
