"""Fit the win-probability model on a tournament's logged games.

Usage: python scripts/train_win_model.py results/p3_roundrobin_balance_a \
           --team teams/singles_3v3/balance_a.txt [--test-frac 0.2] [--seed 0]
       python scripts/train_win_model.py results/p3_roundrobin_balance_a --method td --lam 0.8
       python scripts/train_win_model.py results/p3_roundrobin_sampled --features generic

``--features generic`` uses the team-independent features (``sim.features.GENERIC_FEATURES``)
with opponent beliefs from ``--priors``, for tournaments over many teams; the files are
then named ``win_model_generic*`` (``--features wide``: ``win_model_wide*``; ``--model
net`` adds ``_net``).

Writes ``win_model.joblib`` and ``win_model.json`` (test metrics on held-out games,
standardized coefficients, the test game IDs) into the results directory; with
``--method td`` the files are ``win_model_td<lam>.joblib`` / ``.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from champions.agents.win_model import model_stem, train_from_results
from champions.sim.showdown import repo_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--team", type=Path, default=Path("teams/singles_3v3/balance_a.txt"))
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=["mc", "td"], default="mc",
                        help="mc: logistic regression on outcomes; td: batch TD(lambda)")
    parser.add_argument("--lam", type=float, default=0.8, help="TD lambda (--method td)")
    parser.add_argument("--alpha", type=float, default=2.0, help="TD step size")
    parser.add_argument("--iterations", type=int, default=300, help="TD iterations")
    parser.add_argument("--features", choices=["roster", "generic", "wide"],
                        default="roster")
    parser.add_argument("--model", choices=["logistic", "net"], default="logistic",
                        help="logistic regression or the neural network (agents.value_net)")
    parser.add_argument("--net-iterations", type=int, default=30,
                        help="TD iterations for --model net")
    parser.add_argument("--priors", type=Path,
                        default=Path("teams/singles_6v6/sampled_v2/priors.json"),
                        help="set priors for --features generic / wide")
    args = parser.parse_args()

    results_dir, team, priors = map(repo_path, (args.results_dir, args.team, args.priors))
    model, report = train_from_results(results_dir, team, args.test_frac, args.seed,
                                       args.method, args.lam, args.alpha, args.iterations,
                                       args.features, priors, args.model,
                                       args.net_iterations)
    stem = model_stem(args.features, args.model, args.method, args.lam)
    model.save(results_dir / f"{stem}.joblib")
    (results_dir / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {stem}.joblib")

    t = report["test"]
    print(f"train: {report['train']['n_rows']} decisions from {report['train']['n_games']} games")
    print(f"test:  {t['n_rows']} decisions from {t['n_games']} games: log loss {t['log_loss']:.3f}, "
          f"Brier {t['brier']:.3f}, accuracy {t['accuracy']:.3f}, AUC {t['auc']:.3f}")
    if report["coefficients"]:
        print("standardized coefficients:")
        for name, coef in report["coefficients"].items():
            print(f"  {name:24s} {coef:+.3f}")


if __name__ == "__main__":
    main()
