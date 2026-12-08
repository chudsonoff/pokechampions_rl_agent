"""Self-play rounds for the belief-search agent with learned value functions.

    python scripts/self_play_value.py \\
        --lr-model results/p3_roundrobin_sampled_small/value_grid/win_model_wide_td0.5.joblib \\
        --nn-model results/p3_roundrobin_sampled_small/value_grid_net/win_model_wide_net_td0.5.joblib \\
        [--rounds 2] [--retrain-model net --retrain-features wide --method td --lam 0.5]

Round 0 evaluates the two starting agents, ``belief_search`` with the logistic-regression
(``--lr-model``) and neural-network (``--nn-model``) value functions fitted on the
heuristic-bot games. Each is played against random, max_damage and max_damage ε=0.3, and
against each other; the head-to-head winner is the first **champion**.

Each round k = 1..R then

1. **plays**: the current champion against itself on a seeded subset of the training
   teams (``--play-teams`` of ``sampled_00``..``19``, every ordered pair, both sides
   with ``--epsilon`` random actions for coverage);
2. **evaluates the policy**: fits a value function on *only this round's* games
   (``--retrain-*``; a network warm-starts from the champion's weights when the
   champion's model is a network on the same features);
3. **tests** the round k agent on the held-out teams (``sampled_20``..``24``) against
   the three heuristic bots, the two round 0 agents, and the champion;
4. **promotes** it to champion if it wins at least half its games against the champion.

Every step is an ordinary harness run saved under ``results/<name>_round<k>_*``; each
pairing is split across ``--copies`` identical bot copies so it runs as concurrent
matchups. Writes ``results/<name>/self_play.json`` (models, metrics, every win rate with
Wilson 95% CIs, champions). Start the Showdown server first.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from champions.agents.win_model import WinModel, model_stem, train_from_results
from champions.eval.experiment import pooled_win_rate, run_config
from champions.eval.schedule import team_assignments
from champions.sim.showdown import REPO_ROOT, repo_path, require_server

RESULTS = REPO_ROOT / "results"
FORMAT = "gen9championsbssregmc"
# v2: every set has a damaging move (data.teams.sample_moves); v1 (``sampled``) did not
TEAM_DIR = "teams/singles_6v6/sampled_v2"
PRIORS = f"{TEAM_DIR}/priors.json"
TRAIN_TEAMS = [f"{TEAM_DIR}/sampled_{i:02d}.txt" for i in range(20)]
HELD_OUT_TEAMS = [f"{TEAM_DIR}/sampled_{i:02d}.txt" for i in range(20, 25)]
HEURISTIC = {"random": {"type": "random"}, "maxdmg": {"type": "max_damage"},
             "maxeps": {"type": "max_damage", "params": {"epsilon": 0.3}}}


def rel(path: Path) -> str:
    return repo_path(path).relative_to(REPO_ROOT).as_posix()


def agent(label: str, model: Path, epsilon: float = 0.0) -> dict[str, Any]:
    params: dict[str, Any] = {"model_path": rel(model), "priors_path": PRIORS}
    if epsilon:
        params["epsilon"] = epsilon
    return {"label": label, "type": "belief_search", "params": params}


def heuristic(prefix: str, copy: int) -> dict[str, Any]:
    return {"label": f"{prefix}{copy}", **HEURISTIC[prefix]}


def play_teams(k: int, n: int, seed: int) -> list[str]:
    """A seeded subset of ``n`` training teams for round ``k``'s self-play."""
    rng = np.random.default_rng([seed, k])
    return sorted(rng.choice(TRAIN_TEAMS, size=n, replace=False).tolist())


def games_per_pairing(teams: list[str], per_assignment: int) -> int:
    """``n_games`` that gives every ordered team pair ``per_assignment`` games."""
    return len(team_assignments(teams, mirror_matches=False)) * per_assignment


def eval_config(seed: int, copies: int, per_assignment: int,
                candidates: dict[str, Path], opponents: dict[str, Path]) -> dict[str, Any]:
    """Every candidate agent against the heuristic bots, every opponent agent, and each
    other, on the held-out teams. Labels are ``<prefix><copy>``."""
    bots, pairings = [], []
    for c in range(1, copies + 1):
        for prefix in HEURISTIC:
            bots.append(heuristic(prefix, c))
        for prefix, model in {**candidates, **opponents}.items():
            bots.append(agent(f"{prefix}{c}", model))
        names = list(candidates)
        for i, prefix in enumerate(names):
            for opp in [*HEURISTIC, *opponents, *names[i + 1:]]:
                pairings.append([f"{prefix}{c}", f"{opp}{c}"])
    return {"battle_format": FORMAT, "seed": seed,
            "n_games": games_per_pairing(HELD_OUT_TEAMS, per_assignment),
            "mirror_matches": False, "concurrency": 2 * copies, "game_timeout_s": 300,
            "bots": bots, "pairings": pairings, "teams": HELD_OUT_TEAMS}


def promote(champion: str, challenger: str, head_to_head: dict[str, Any]) -> str:
    """The challenger becomes champion if it won at least half the head-to-head games."""
    rate = head_to_head["rate"]
    return challenger if rate is not None and rate >= 0.5 else champion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="p3_value_selfplay")
    parser.add_argument("--lr-model", type=Path, required=True)
    parser.add_argument("--nn-model", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--play-teams", type=int, default=8,
                        help="training teams per self-play round (every ordered pair)")
    parser.add_argument("--play-per-pair", type=int, default=2,
                        help="self-play games per ordered team pair and bot copy")
    parser.add_argument("--eval-per-pair", type=int, default=1,
                        help="evaluation games per ordered held-out team pair and copy")
    parser.add_argument("--copies", type=int, default=3,
                        help="parallel bot copies per pairing (concurrent matchups)")
    parser.add_argument("--epsilon", type=float, default=0.1,
                        help="random-action probability for both self-play sides")
    parser.add_argument("--retrain-model", choices=["logistic", "net"], default="net")
    parser.add_argument("--retrain-features", choices=["generic", "wide"], default="wide")
    parser.add_argument("--method", choices=["mc", "td"], default="td")
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--priors", type=Path, default=Path(PRIORS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    require_server()

    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    models = {"lr0": REPO_ROOT / args.lr_model, "nn0": REPO_ROOT / args.nn_model}
    for prefix, path in models.items():  # copy so later runs cannot change them
        shutil.copy(path, out / f"{prefix}.joblib")
        models[prefix] = out / f"{prefix}.joblib"
    report: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()},
                              "rounds": []}

    def save() -> None:
        (out / "self_play.json").write_text(json.dumps(report, indent=2), "utf-8")

    def show(label: str, rates: dict[str, dict[str, Any]]) -> None:
        for opp, r in rates.items():
            print(f"  {label} vs {opp}: {r['wins']:g}/{r['games']} = {r['rate']:.1%} "
                  f"[{r['ci'][0]:.1%}, {r['ci'][1]:.1%}]", flush=True)

    print("round 0: evaluating the starting agents", flush=True)
    ev = run_config(f"{args.name}_round0_eval", eval_config(
        args.seed, args.copies, args.eval_per_pair, models, {}), allow_errors=True)
    round0 = {}
    for prefix in models:
        others = [*HEURISTIC, *(p for p in models if p != prefix)]
        round0[prefix] = {opp: pooled_win_rate(ev, prefix, opp) for opp in others}
        show(prefix, round0[prefix])
    champion = promote("lr0", "nn0", round0["nn0"]["lr0"])
    champion_model = models[champion]
    report["rounds"].append({"round": 0, "models": {p: rel(m) for p, m in models.items()},
                             "eval": round0, "champion": champion})
    save()
    print(f"round 0 champion: {champion}", flush=True)

    for k in range(1, args.rounds + 1):
        teams = play_teams(k, args.play_teams, args.seed)
        print(f"round {k}: {champion} plays itself on {len(teams)} teams", flush=True)
        copies = range(1, args.copies + 1)
        play = run_config(f"{args.name}_round{k}_play", {
            "battle_format": FORMAT, "seed": args.seed + 100 * k,
            "n_games": games_per_pairing(teams, args.play_per_pair),
            "mirror_matches": False, "concurrency": args.copies, "game_timeout_s": 300,
            "bots": [agent(f"self_{side}{c}", champion_model, args.epsilon)
                     for c in copies for side in "ab"],
            "pairings": [[f"self_a{c}", f"self_b{c}"] for c in copies],
            "teams": teams,
        }, allow_errors=True)

        init = None
        previous = WinModel.load(champion_model)
        if (args.retrain_model == "net" and previous.features == args.retrain_features
                and type(previous.pipeline).__name__ == "NetModel"):
            init = previous.pipeline  # a fresh copy loaded from disk, trained in place
        model, fit_report = train_from_results(
            play, None, seed=args.seed, method=args.method, lam=args.lam,
            features=args.retrain_features, priors_path=REPO_ROOT / args.priors,
            model=args.retrain_model, init=init)
        stem = model_stem(args.retrain_features, args.retrain_model, args.method, args.lam)
        new_model = play / f"{stem}.joblib"
        model.save(new_model)
        (new_model.with_suffix(".json")).write_text(json.dumps(fit_report, indent=2), "utf-8")
        t = fit_report["test"]
        print(f"  value model on {t['n_games']} held-out self-play games: log loss "
              f"{t['log_loss']:.3f}, AUC {t['auc']:.3f}"
              f"{' (warm start)' if init is not None else ''}", flush=True)

        print(f"round {k}: evaluating the round {k} agent", flush=True)
        prefix = f"r{k}_"
        opponents = dict(models)
        if champion not in models:
            opponents["champ"] = champion_model
        ev = run_config(f"{args.name}_round{k}_eval", eval_config(
            args.seed + 100 * k + 1, args.copies, args.eval_per_pair,
            {prefix: new_model}, opponents), allow_errors=True)
        rates = {opp: pooled_win_rate(ev, prefix, opp) for opp in [*HEURISTIC, *opponents]}
        show(f"round {k}", rates)
        vs_champion = rates["champ" if "champ" in opponents else champion]
        new_champion = promote(champion, f"round{k}", vs_champion)
        report["rounds"].append({
            "round": k, "play_teams": teams, "model": rel(new_model),
            "warm_start": init is not None, "fit": {"test": t, "train": fit_report["train"]},
            "eval": rates, "vs_champion": vs_champion, "previous_champion": champion,
            "champion": new_champion})
        if new_champion != champion:
            champion, champion_model = new_champion, new_model
        print(f"round {k} champion: {champion}", flush=True)
        save()
    print(f"wrote {out / 'self_play.json'}")


if __name__ == "__main__":
    main()
