"""Offline TD(λ) for the win-probability model, on the same features as ``win_model``.

The value of a state is V(s) = sigmoid(w · x(s)) = P(win | s), from the deciding side's
point of view. An episode is one side's decisions in one logged game, in order; every
reward is 0 except the last, which is 1 for a win and 0 for a loss (γ = 1, ties dropped).

Instead of fitting to the final outcome (Monte Carlo, ``win_model.fit``), TD(λ)
bootstraps from the model's own prediction at the side's next decision. The λ-return is

    G_t = (1 - λ) V(s_{t+1}) + λ G_{t+1},    G_{T-1} = outcome

so λ = 0 is TD(0) (target = next prediction) and λ = 1 is the Monte Carlo target.

Training is **batch, offline TD(λ)**: the data are fixed, so each iteration computes all
λ-returns with the current weights, then takes one gradient step on the cross-entropy
between V and those (fixed) targets:

    w <- w + α · mean_t[(G_t - V(s_t)) · x_t]

This is a semi-gradient method (the targets depend on w but are not differentiated), and
the forward-view update over an episode equals the backward view with accumulating
eligibility traces, Σ_t δ_t e_t with e_t = λ e_{t-1} + x_t (``td_lambda_episode_update``,
tested against each other). Using the log-loss gradient (G - V) x rather than the
squared-error one (G - V) V (1 - V) x makes λ = 1 the same objective as logistic
regression (here without its L2 penalty).

The fitted weights are packed into the same ``StandardScaler`` + ``LogisticRegression``
pipeline as the Monte Carlo model, so a TD model is a drop-in ``WinModel`` for the
search agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy of predictions ``p`` against 0/1 outcomes ``y``."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class Episodes:
    """Logged decisions as padded (episode, step) arrays."""

    X: np.ndarray  #: (n_rows, d + 1) standardized features with a bias column
    episode: np.ndarray  #: (n_rows,) episode index of each row
    step: np.ndarray  #: (n_rows,) position of the row in its episode
    length: np.ndarray  #: (n_episodes,) decisions per episode
    outcome: np.ndarray  #: (n_episodes,) 1 if that side won, else 0

    @property
    def last(self) -> np.ndarray:
        """Row mask: the final decision of each episode."""
        return self.step == self.length[self.episode] - 1


def make_episodes(df: pd.DataFrame, names: list[str], scaler: StandardScaler) -> Episodes:
    """Group decisions into episodes: one per (game, side), ordered by decision index."""
    df = df.sort_values(["game_id", "side", "decision_index"])
    keys = df["game_id"].astype(str) + "/" + df["side"].astype(str)
    episode = pd.factorize(keys, sort=False)[0]
    step = df.groupby(keys, sort=False).cumcount().to_numpy()
    length = np.bincount(episode)
    outcome = df.groupby(episode)["won"].first().to_numpy()
    X = scaler.transform(df[names].to_numpy(dtype=float))
    X = np.hstack([X, np.ones((len(X), 1))])
    return Episodes(X, episode, step, length, outcome)


def lambda_returns(values: np.ndarray, eps: Episodes, lam: float) -> np.ndarray:
    """λ-return target for every row, given the current value of every row."""
    n_ep, t_max = len(eps.length), int(eps.length.max())
    V = np.zeros((n_ep, t_max))
    V[eps.episode, eps.step] = values
    G = np.zeros((n_ep, t_max))
    for t in range(t_max - 1, -1, -1):
        is_last = eps.length - 1 == t
        if t + 1 < t_max:
            bootstrap = (1 - lam) * V[:, t + 1] + lam * G[:, t + 1]
        else:
            bootstrap = np.zeros(n_ep)
        G[:, t] = np.where(is_last, eps.outcome, bootstrap)
    return G[eps.episode, eps.step]


def td_lambda_episode_update(w: np.ndarray, X: np.ndarray, outcome: float,
                             lam: float) -> np.ndarray:
    """Backward view for one episode with fixed weights: Σ_t δ_t e_t, e_t = λ e_{t-1} + x_t.

    Kept for the textbook form and for testing; training uses the equivalent forward
    view (``lambda_returns``), vectorized over all episodes.
    """
    v = _sigmoid(X @ w)
    trace = np.zeros_like(w)
    update = np.zeros_like(w)
    for t in range(len(X)):
        target = outcome if t == len(X) - 1 else v[t + 1]
        delta = target - v[t]
        trace = lam * trace + X[t]
        update += delta * trace
    return update


@dataclass
class TDResult:
    pipeline: Pipeline
    #: test log loss after each iteration (when test episodes were given)
    history: list[float] = field(default_factory=list)


def to_pipeline(scaler: StandardScaler, w: np.ndarray) -> Pipeline:
    """Pack TD weights into a fitted scaler + logistic regression pipeline."""
    lr = LogisticRegression()
    lr.coef_ = w[None, :-1].copy()
    lr.intercept_ = np.array([w[-1]])
    lr.classes_ = np.array([0, 1])
    lr.n_features_in_ = len(w) - 1
    return make_pipeline(scaler, lr)


def fit_td_lambda(train: pd.DataFrame, names: list[str], lam: float, alpha: float = 1.0,
                  iterations: int = 400, test: pd.DataFrame | None = None) -> TDResult:
    """Batch offline TD(λ) from zero weights (P(win) = 0.5 everywhere).

    If ``test`` is given, records the test log loss against the true outcomes after
    every iteration (a learning curve over iterations).
    """
    scaler = StandardScaler().fit(train[names].to_numpy(dtype=float))
    eps = make_episodes(train, names, scaler)
    if test is not None:
        X_test = np.hstack([scaler.transform(test[names].to_numpy(dtype=float)),
                            np.ones((len(test), 1))])
        y_test = test["won"].to_numpy()
    w = np.zeros(eps.X.shape[1])
    history = []
    for _ in range(iterations):
        v = _sigmoid(eps.X @ w)
        G = lambda_returns(v, eps, lam)
        w = w + alpha * eps.X.T @ (G - v) / len(v)
        if test is not None:
            history.append(log_loss(_sigmoid(X_test @ w), y_test))
    return TDResult(to_pipeline(scaler, w), history)
