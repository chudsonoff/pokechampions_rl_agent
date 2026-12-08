"""Neural-network value function P(win | state): an MLP trained by Monte Carlo or TD(λ).

Same targets as the linear models (``win_model`` for Monte Carlo, ``td_lambda`` for
TD(λ)), with a nonlinear function approximator:

    V(s) = sigmoid(MLP(standardize(x(s))))      hidden layers (64, 64), ReLU

Both fits minimise the cross-entropy between V and a target in [0, 1] with Adam:

- **Monte Carlo:** the target is the final outcome; training stops early when the log
  loss on a validation split (whole games) stops improving.
- **Batch offline TD(λ):** ``iterations`` times, compute every λ-return with the
  current network (``td_lambda.lambda_returns``), then train ``epochs_per_iteration``
  epochs toward those fixed targets (semi-gradient: the targets are not
  differentiated). λ = 1 makes every target the outcome, i.e. Monte Carlo with
  ``iterations * epochs_per_iteration`` epochs and no early stopping.

``NetModel`` has the ``predict_proba`` of a fitted sklearn classifier, so it can stand
in for the logistic-regression pipeline in ``WinModel`` and the search agent. Requires
PyTorch (``pip install -e ".[nn]"``); everything else in the package works without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from champions.agents.td_lambda import lambda_returns, log_loss, make_episodes


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the neural value function needs PyTorch: "
                          'pip install -e ".[nn]"') from exc
    return torch


class NetModel:
    """Standardization + MLP + sigmoid, with sklearn's ``predict_proba`` interface.

    Pickles as plain arrays (``__getstate__``), so ``joblib`` can save it inside a
    ``WinModel`` and loading needs PyTorch only to predict.
    """

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 64),
                 seed: int = 0) -> None:
        self.n_features = n_features
        self.hidden = tuple(hidden)
        self.seed = seed
        self.scaler: StandardScaler | None = None
        self._net: Any = None
        self._weights: list[np.ndarray] | None = None
        self._optimizer: Any = None

    # ------------------------------------------------------------------ network
    def _build(self) -> Any:
        torch = _torch()
        torch.manual_seed(self.seed)
        layers: list[Any] = []
        width = self.n_features
        for h in self.hidden:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
            width = h
        layers.append(torch.nn.Linear(width, 1))
        return torch.nn.Sequential(*layers)

    @property
    def net(self) -> Any:
        if self._net is None:
            self._net = self._build()
            if self._weights is not None:
                torch = _torch()
                state = self._net.state_dict()
                for key, value in zip(state, self._weights, strict=True):
                    state[key] = torch.from_numpy(value.copy())
                self._net.load_state_dict(state)
        return self._net

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self._net is not None:
            state["_weights"] = [v.detach().cpu().numpy().copy()
                                 for v in self._net.state_dict().values()]
        state["_net"] = None
        state["_optimizer"] = None
        return state

    # --------------------------------------------------------------- prediction
    def _standardize(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("NetModel is not fitted")
        return self.scaler.transform(np.asarray(X, dtype=float))

    def predict_standardized(self, Z: np.ndarray) -> np.ndarray:
        """P(win) for already-standardized rows."""
        torch = _torch()
        net = self.net
        net.eval()
        with torch.no_grad():
            logits = net(torch.as_tensor(Z, dtype=torch.float32)).squeeze(-1)
        return torch.sigmoid(logits).numpy().astype(float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_standardized(self._standardize(X))
        return np.column_stack([1 - p, p])

    # ----------------------------------------------------------------- training
    def train_epochs(self, Z: np.ndarray, targets: np.ndarray, epochs: int,
                     lr: float = 1e-3, batch_size: int = 256, weight_decay: float = 1e-4,
                     rng: np.random.Generator | None = None) -> None:
        """``epochs`` passes of Adam on cross-entropy toward ``targets`` (in [0, 1])."""
        torch = _torch()
        net = self.net
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(net.parameters(), lr=lr,
                                               weight_decay=weight_decay)
        rng = rng or np.random.default_rng(self.seed)
        Zt = torch.as_tensor(Z, dtype=torch.float32)
        yt = torch.as_tensor(targets, dtype=torch.float32)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(epochs):
            order = torch.as_tensor(rng.permutation(len(Z)))
            for start in range(0, len(Z), batch_size):
                idx = order[start:start + batch_size]
                self._optimizer.zero_grad()
                loss = loss_fn(net(Zt[idx]).squeeze(-1), yt[idx])
                loss.backward()
                self._optimizer.step()

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._optimizer = None


class _EarlyStopping:
    """Keeps the weights of the round with the lowest validation loss; ``step`` returns
    True once ``patience`` rounds have passed without an improvement."""

    def __init__(self, model: NetModel, patience: int, best_round: int = 0) -> None:
        self.model, self.patience = model, patience
        self.best, self.best_round, self.weights = np.inf, best_round, None

    def step(self, round_: int, loss: float) -> bool:
        if loss < self.best - 1e-5:
            self.best, self.best_round = loss, round_
            self.weights = self.model.__getstate__()["_weights"]
            return False
        return round_ - self.best_round >= self.patience

    def restore(self) -> None:
        if self.weights is not None:
            self.model._weights, self.model._net = self.weights, None


@dataclass
class NetResult:
    model: NetModel
    #: validation (MC) or test (TD) log loss after each epoch / iteration
    history: list[float] = field(default_factory=list)
    epochs: int = 0


def fit_net_mc(train: pd.DataFrame, names: list[str], val: pd.DataFrame | None = None,
               hidden: tuple[int, ...] = (64, 64), max_epochs: int = 60,
               patience: int = 5, seed: int = 0, lr: float = 1e-3,
               init: NetModel | None = None) -> NetResult:
    """Monte Carlo: fit V to the final outcomes, early-stopped on ``val`` (whole games).

    ``init`` warm-starts from an existing model's weights and standardization.
    """
    model, Z = _prepare(train, names, hidden, seed, init)
    y = train["won"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    history: list[float] = []
    if val is None:
        model.train_epochs(Z, y, max_epochs, lr=lr, rng=rng)
        return NetResult(model, history, max_epochs)
    Zv, yv = model._standardize(val[names].to_numpy(dtype=float)), val["won"].to_numpy()
    stop = _EarlyStopping(model, patience)
    for epoch in range(1, max_epochs + 1):
        model.train_epochs(Z, y, 1, lr=lr, rng=rng)
        history.append(log_loss(model.predict_standardized(Zv), yv))
        if stop.step(epoch, history[-1]):
            break
    stop.restore()
    return NetResult(model, history, stop.best_round)


def fit_net_td(train: pd.DataFrame, names: list[str], lam: float,
               hidden: tuple[int, ...] = (64, 64), iterations: int = 30,
               epochs_per_iteration: int = 2, seed: int = 0, lr: float = 1e-3,
               test: pd.DataFrame | None = None, init: NetModel | None = None,
               patience: int | None = None) -> NetResult:
    """Batch offline TD(λ) (module docstring); ``init`` warm-starts (online self-play
    rounds).

    ``test`` records the log loss against the true outcomes after every iteration. With
    ``patience``, ``test`` is a validation split instead: training stops once that loss
    has not improved for ``patience`` iterations and the best iteration's weights are
    kept (the outcomes are only used to choose when to stop, not as targets).
    """
    model, _ = _prepare(train, names, hidden, seed, init)
    assert model.scaler is not None
    eps = make_episodes(train, names, model.scaler)
    Z = eps.X[:, :-1]  # make_episodes appends a bias column the network does not need
    rng = np.random.default_rng(seed)
    if test is not None:
        Zt, yt = model._standardize(test[names].to_numpy(dtype=float)), test["won"].to_numpy()
    history: list[float] = []
    stop = _EarlyStopping(model, patience or 0, best_round=iterations)
    for iteration in range(1, iterations + 1):
        G = lambda_returns(model.predict_standardized(Z), eps, lam)
        model.train_epochs(Z, G, epochs_per_iteration, lr=lr, rng=rng)
        if test is None:
            continue
        history.append(log_loss(model.predict_standardized(Zt), yt))
        if patience is not None and stop.step(iteration, history[-1]):
            break
    if patience is not None:
        stop.restore()
    return NetResult(model, history, stop.best_round * epochs_per_iteration)


def _prepare(train: pd.DataFrame, names: list[str], hidden: tuple[int, ...], seed: int,
             init: NetModel | None) -> tuple[NetModel, np.ndarray]:
    X = train[names].to_numpy(dtype=float)
    if init is not None:
        if init.n_features != len(names):
            raise ValueError(f"init model has {init.n_features} features, not {len(names)}")
        model = init
        model._optimizer = None
    else:
        model = NetModel(len(names), hidden, seed)
        model.scaler = StandardScaler().fit(X)
    return model, model._standardize(X)
