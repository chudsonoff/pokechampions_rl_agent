"""Win rates with Wilson intervals, Bradley-Terry ratings, and the run summary.

Everything here works on the game-level rows written by the runner (plain dicts, or
the ``games.parquet`` table for ``side_scores``), so it can be re-run long after the
battles were played.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

ELO_PER_LOG_STRENGTH = 400 / math.log(10)


def wilson_interval(wins: float, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a win rate of ``wins / n``.

    ``wins`` may be fractional (a tie counts as half a win); the interval is then an
    approximation. Returns ``(nan, nan)`` when ``n == 0``.
    """
    if n == 0:
        return (math.nan, math.nan)
    if not 0 <= wins <= n:
        raise ValueError(f"wins={wins} outside [0, {n}]")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Exact at the boundaries, where the closed form leaves float residue.
    return (0.0 if wins == 0 else centre - half, 1.0 if wins == n else centre + half)


def side_scores(games: pd.DataFrame) -> pd.DataFrame:
    """One row per side of every ``ok`` game (all side-a rows, then side b): ``game_id``,
    ``bot``, ``team``, ``opp_bot``, ``opp_team``, ``turns``, and ``win`` (1, 0.5 for a
    tie, or 0)."""
    games = games[games["status"] == "ok"]
    return pd.concat([pd.DataFrame({
        "game_id": games["game_id"],
        "bot": games[f"bot_{side}"],
        "team": games[f"team_{side}"],
        "opp_bot": games[f"bot_{other}"],
        "opp_team": games[f"team_{other}"],
        "turns": games["turns"],
        "win": np.where(games["winner"] == side, 1.0,
                        np.where(games["winner"] == "tie", 0.5, 0.0)),
    }) for side, other in (("a", "b"), ("b", "a"))], ignore_index=True)


def bradley_terry(
    wins: Mapping[tuple[str, str], float],
    prior: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, float]:
    """Maximum-likelihood Bradley-Terry log-strengths, centred on a mean of zero.

    ``wins[(i, j)]`` is the number of games ``i`` won against ``j`` (ties: half to
    each). Under the model, ``P(i beats j) = 1 / (1 + exp(theta_j - theta_i))``.

    ``prior`` adds that many virtual wins in each direction to every pair that played,
    which keeps the fit finite when a bot won or lost all of its games. With
    ``prior=0`` such a bot has no finite MLE and a ``ValueError`` is raised.

    Fitted with Hunter's (2004) MM algorithm. The comparison graph must be connected.
    """
    labels = sorted({label for pair in wins for label in pair})
    index = {label: i for i, label in enumerate(labels)}
    w = np.zeros((len(labels), len(labels)))
    for (a, b), count in wins.items():
        if a == b:
            raise ValueError(f"self-play result for {a!r}")
        w[index[a], index[b]] += count
    games = w + w.T
    w = w + prior * (games > 0)
    games = w + w.T
    total_wins = w.sum(axis=1)
    if len(labels) < 2 or not _connected(games > 0):
        raise ValueError("Bradley-Terry needs a connected set of at least two bots")
    if (total_wins == 0).any() or (w.sum(axis=0) == 0).any():
        raise ValueError(
            "a bot won or lost every game, so its strength is unbounded; pass prior > 0"
        )

    strength = np.ones(len(labels))
    for _ in range(max_iter):
        denom = (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        new = total_wins / denom
        new /= np.exp(np.log(new).mean())
        converged = np.abs(np.log(new) - np.log(strength)).max() < tol
        strength = new
        if converged:
            break
    else:
        raise RuntimeError(f"Bradley-Terry fit did not converge in {max_iter} iterations")
    return {label: float(np.log(strength[i])) for label, i in index.items()}


def _connected(adjacency: np.ndarray) -> bool:
    seen, frontier = {0}, [0]
    while frontier:
        for j in np.flatnonzero(adjacency[frontier.pop()]):
            if int(j) not in seen:
                seen.add(int(j))
                frontier.append(int(j))
    return len(seen) == len(adjacency)


def _record(rows: Sequence[Mapping[str, Any]], confidence: float) -> dict[str, Any]:
    """Tally of games from side a's point of view. Error games are counted, not scored."""
    ok = [r for r in rows if r["status"] == "ok"]
    wins_a = sum(r["winner"] == "a" for r in ok)
    wins_b = sum(r["winner"] == "b" for r in ok)
    ties = len(ok) - wins_a - wins_b
    score = wins_a + 0.5 * ties
    low, high = wilson_interval(score, len(ok), confidence)
    return {
        "scheduled": len(rows),
        "games": len(ok),
        "errors": len(rows) - len(ok),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a": score / len(ok) if ok else None,
        "ci_low": None if math.isnan(low) else low,
        "ci_high": None if math.isnan(high) else high,
        "mean_turns": sum(r["turns"] for r in ok) / len(ok) if ok else None,
    }


def summarize(
    rows: Iterable[Mapping[str, Any]], confidence: float = 0.95, bt_prior: float = 0.5
) -> dict[str, Any]:
    """Summary of a run's game rows: per pairing, per team assignment, and per bot.

    Win rates count a tie as half a win and exclude error games, which are reported
    separately. Bradley-Terry ratings use ``bt_prior`` virtual wins each way per pairing
    (see ``bradley_terry``) and are ``None`` if the fit is impossible.
    """
    rows = list(rows)
    by_pairing: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        by_pairing.setdefault((r["bot_a"], r["bot_b"]), []).append(r)

    pairings, bt_wins = [], {}
    bots: dict[str, dict[str, float]] = {}
    for (a, b), group in by_pairing.items():
        by_teams: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for r in group:
            by_teams.setdefault((r["team_a"], r["team_b"]), []).append(r)
        record = _record(group, confidence)
        pairings.append(
            {
                "bot_a": a,
                "bot_b": b,
                **record,
                "by_teams": [
                    {"team_a": ta, "team_b": tb, **_record(g, confidence)}
                    for (ta, tb), g in by_teams.items()
                ],
            }
        )
        if record["games"]:
            bt_wins[(a, b)] = record["wins_a"] + 0.5 * record["ties"]
            bt_wins[(b, a)] = record["wins_b"] + 0.5 * record["ties"]
        for bot, won, lost in ((a, "wins_a", "wins_b"), (b, "wins_b", "wins_a")):
            tally = bots.setdefault(
                bot, dict.fromkeys(("games", "wins", "losses", "ties", "errors"), 0)
            )
            tally["games"] += record["games"]
            tally["wins"] += record[won]
            tally["losses"] += record[lost]
            tally["ties"] += record["ties"]
            tally["errors"] += record["errors"]

    try:
        ratings: dict[str, float] = bradley_terry(bt_wins, prior=bt_prior)
    except ValueError:
        ratings = {}

    bot_rows = []
    for bot, tally in bots.items():
        score = tally["wins"] + 0.5 * tally["ties"]
        low, high = wilson_interval(score, tally["games"], confidence)
        theta = ratings.get(bot)
        bot_rows.append(
            {
                "bot": bot,
                **tally,
                "win_rate": score / tally["games"] if tally["games"] else None,
                "ci_low": None if math.isnan(low) else low,
                "ci_high": None if math.isnan(high) else high,
                "bt_log_strength": theta,
                "bt_elo": None if theta is None else theta * ELO_PER_LOG_STRENGTH,
            }
        )
    bot_rows.sort(key=lambda r: -(r["bt_log_strength"] or 0.0))

    return {
        "scheduled": len(rows),
        "games": sum(r["status"] == "ok" for r in rows),
        "errors": sum(r["status"] != "ok" for r in rows),
        "confidence": confidence,
        "bt_prior": bt_prior,
        "pairings": pairings,
        "bots": bot_rows,
    }
