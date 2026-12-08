"""Turns bot pairings and teams into the list of matchups a tournament plays."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Matchup:
    """``n_games`` battles between two bots with a fixed team on each side."""

    matchup_id: int
    bot_a: str
    bot_b: str
    team_a: str
    team_b: str
    n_games: int
    seed_a: int
    seed_b: int


def team_assignments(
    teams: Sequence[str], mirror_matches: bool = True
) -> list[tuple[str, str]]:
    """Ordered ``(team_a, team_b)`` pairs played by every bot pairing.

    Every pair of distinct teams appears in both orders, so each bot plays both sides of
    every team matchup and team strength cancels out of the bot comparison. Mirror
    matches (both bots on the same team) are added when ``mirror_matches`` is set.
    """
    pairs = [(x, y) for x in teams for y in teams if x != y or mirror_matches]
    if not pairs:
        raise ValueError("no team assignments: a single team needs mirror_matches=True")
    return pairs


def build_schedule(
    pairings: Sequence[tuple[str, str]],
    teams: Sequence[str],
    n_games: int,
    seed: int,
    mirror_matches: bool = True,
) -> list[Matchup]:
    """One matchup per (pairing, team assignment), ``n_games`` per pairing in total.

    ``n_games`` must split evenly over the team assignments so every assignment gets
    the same number of games. Each matchup gets its own pair of bot seeds, derived
    deterministically from ``seed``.
    """
    assignments = team_assignments(teams, mirror_matches)
    per_assignment, remainder = divmod(n_games, len(assignments))
    if remainder or per_assignment == 0:
        raise ValueError(
            f"n_games={n_games} does not split evenly over {len(assignments)} team "
            f"assignments; use a multiple of {len(assignments)}"
        )
    slots = [(a, b, ta, tb) for a, b in pairings for ta, tb in assignments]
    seeds = np.random.SeedSequence(seed).generate_state(2 * len(slots))
    return [
        Matchup(i, a, b, ta, tb, per_assignment, int(seeds[2 * i]), int(seeds[2 * i + 1]))
        for i, (a, b, ta, tb) in enumerate(slots)
    ]
