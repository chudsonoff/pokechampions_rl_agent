"""Value-function experiment grid: feature set x approximator x target x data size.

    python scripts/value_grid.py results/p3_roundrobin_sampled_small
    python scripts/value_grid.py results/<run> --fractions 0.25 1 --lams 0 0.8

For every combination of

- features: ``generic`` (7, ``GENERIC_FEATURES``) and ``wide`` (107, ``WIDE_FEATURES``)
- model: ``logistic`` and ``net`` (``agents.value_net``)
- target: Monte Carlo and batch TD(λ) for each ``--lams``
- fraction of the training games: ``--fractions`` (learning curves)

fits V(s) = P(win | s) on one split of the run's games (test games are never trained
on; smaller fractions are nested subsets of the larger ones) and scores it on the same
test games against the true outcomes. Writes ``<out>/grid.csv`` and ``grid.json`` (one
row per fit: metrics, fit time, sizes) and saves the full-data models as ``WinModel``s
(``<out>/<stem>.joblib``, named like ``train_win_model.py``) for the search agent.
Featurized datasets are cached in ``<out>/features_<set>.parquet`` (``--refresh`` to
rebuild).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from champions.agents.win_model import (
    FEATURE_SETS,
    WinModel,
    fit_value,
    load_generic_dataset,
    metrics,
    model_stem,
    split_games,
)
from champions.sim.beliefs import SetPriors
from champions.sim.showdown import repo_path


def subsample(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """The first ``fraction`` of the training games in one fixed shuffled order, so
    smaller fractions are subsets of larger ones."""
    games = np.array(sorted(train["game_id"].unique()))
    np.random.default_rng(seed).shuffle(games)
    keep = set(games[: max(1, round(fraction * len(games)))])
    return train[train["game_id"].isin(keep)]


def load_features(results_dir: Path, features: str, priors: SetPriors, out: Path,
                  refresh: bool) -> pd.DataFrame:
    cache = out / f"features_{features}.parquet"
    if cache.is_file() and not refresh:
        return pd.read_parquet(cache)
    start = time.perf_counter()
    df = load_generic_dataset(results_dir, priors, features)
    df.to_parquet(cache)
    print(f"featurized {features}: {len(df)} rows in {time.perf_counter() - start:.0f}s",
          flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--priors", type=Path,
                        default=Path("teams/singles_6v6/sampled_v2/priors.json"))
    parser.add_argument("--features", nargs="+", default=list(FEATURE_SETS),
                        choices=list(FEATURE_SETS))
    parser.add_argument("--models", nargs="+", default=["logistic", "net"],
                        choices=["logistic", "net"])
    parser.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.5, 0.8],
                        help="TD(lambda) values (Monte Carlo is always included)")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default <results_dir>/value_grid)")
    parser.add_argument("--refresh", action="store_true", help="re-featurize the dataset")
    args = parser.parse_args()

    results_dir, priors_path = repo_path(args.results_dir), repo_path(args.priors)
    out = args.out or results_dir / "value_grid"
    out.mkdir(parents=True, exist_ok=True)
    priors = SetPriors.load(priors_path)
    targets = [("mc", 1.0)] + [("td", lam) for lam in args.lams]

    rows = []
    for features in args.features:
        df = load_features(results_dir, features, priors, out, args.refresh)
        names = FEATURE_SETS[features][1]
        train, test = split_games(df, args.test_frac, args.seed)
        for fraction in sorted(args.fractions):
            part = subsample(train, fraction, args.seed)
            for model in args.models:
                for method, lam in targets:
                    start = time.perf_counter()
                    predictor, settings = fit_value(part, names, model, method, lam,
                                                    args.seed)
                    seconds = time.perf_counter() - start
                    row = {"features": features, "model": model, "method": method,
                           "lam": lam if method == "td" else None, "fraction": fraction,
                           "train_games": int(part["game_id"].nunique()),
                           "train_rows": len(part), "fit_seconds": round(seconds, 1),
                           **metrics(predictor, test, names), **settings}
                    rows.append(row)
                    label = "MC" if method == "mc" else f"TD({lam:g})"
                    print(f"{features:7s} {model:8s} {label:7s} {fraction:>5.0%} "
                          f"({row['train_games']:4d} games): log loss {row['log_loss']:.4f} "
                          f"AUC {row['auc']:.3f}  [{seconds:.0f}s]", flush=True)
                    if fraction == 1.0:
                        stem = model_stem(features, model, method, lam)
                        WinModel(predictor, names, None, None, features,
                                 str(priors_path)).save(out / f"{stem}.joblib")

    table = pd.DataFrame(rows)
    table.to_csv(out / "grid.csv", index=False)
    meta = {"results_dir": str(results_dir), "priors": str(priors_path),
            "test_frac": args.test_frac, "seed": args.seed,
            "test_games": int(split_games(df, args.test_frac, args.seed)[1]["game_id"]
                              .nunique())}
    (out / "grid.json").write_text(json.dumps({**meta, "rows": rows}, indent=2,
                                              default=float), "utf-8")
    print(f"wrote {out / 'grid.csv'}")
    full = table[table["fraction"] == 1.0].copy()
    full["target"] = np.where(full["method"] == "mc", "MC",
                              "TD(" + full["lam"].astype(str) + ")")
    print(full.pivot_table(index=["features", "model"], columns="target",
                           values="log_loss").round(4).to_string())


if __name__ == "__main__":
    main()
