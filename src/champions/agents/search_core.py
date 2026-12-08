"""Shared pieces of the search agents (``agents.search``, ``agents.belief_search``).

- **Equilibrium solvers:** ``maximin_strategy`` (one known opponent) and
  ``bayes_maximin`` (an opponent with private types), small linear programs solved with
  scipy's HiGHS; ``spread_ties`` and ``average_payoffs`` post-process / tie-break them.
- **One simulated turn:** ``post_switch`` (switches resolve first), ``combatant``,
  ``p_me_first`` (turn order from ``calc.speed``), ``damage_dist`` (``calc.damage``
  with Sucker Punch's failure rule).
- ``SearchAgent``: the ``BaseBot`` both agents subclass. It loads the value model and
  turns the strategy a subclass computes for a snapshot into an order.

Actions are ``("move", Move)``, ``("switch", species ID)``, or None (does nothing).
"""

from __future__ import annotations

import copy
from abc import abstractmethod
from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle, Move
from poke_env.player import BattleOrder
from scipy.optimize import linprog

from champions.agents.win_model import WinModel
from champions.bots.base import BaseBot
from champions.calc.damage import Combatant, damage_distribution, is_damaging
from champions.calc.speed import move_priority, p_first
from champions.sim.features import KnownSet, active, active_speed, snapshot
from champions.sim.showdown import repo_path

Action = tuple[str, Any] | None


# ------------------------------------------------------------------------ solvers
def maximin_strategy(payoff: np.ndarray) -> np.ndarray:
    """Row player's maximin mixed strategy for a payoff matrix (rows: own actions).

    With a single column, the best rows share the probability equally."""
    n, m = payoff.shape
    if m == 1:
        x = np.zeros(n)
        best = np.flatnonzero(payoff[:, 0] >= payoff[:, 0].max() - 1e-12)
        x[best] = 1 / len(best)
        return x
    return bayes_maximin([payoff], [np.ones(m, dtype=bool)], np.ones(1))


def bayes_maximin(payoffs: list[np.ndarray], available: list[np.ndarray],
                  probs: np.ndarray, tie_break: np.ndarray | None = None,
                  tolerance: float = 1e-3) -> np.ndarray:
    """Row player's optimal mixed strategy against a column player with private types.

    ``payoffs[t]`` is the (rows x columns) payoff matrix if the column player is type
    t, ``available[t]`` a boolean mask of the columns type t can play, ``probs`` the
    types' probabilities. Solves

        maximise  Σ_t p(t) v_t   s.t.  Σ_a x_a M_t[a, b] >= v_t  for every b t can play,
                                       x a probability distribution

    (with one type, the maximin strategy of a zero-sum game).

    The maximin strategy is often far from unique: when the opponent's best response
    makes several rows equally bad (e.g. it knocks the active out first whatever it
    does), the LP returns an arbitrary vertex. With ``tie_break`` (a value per row), a
    second LP picks, among strategies within ``tolerance`` of the maximin value, the one
    maximising ``tie_break`` (lexicographic maximin).
    """
    n, n_types = payoffs[0].shape[0], len(payoffs)
    if n == 1:
        return np.ones(1)
    c = np.concatenate([np.zeros(n), -np.asarray(probs, dtype=float)])
    rows = []
    for t, (m, mask) in enumerate(zip(payoffs, available, strict=True)):
        for j in np.flatnonzero(mask):
            row = np.zeros(n + n_types)
            row[:n] = -m[:, j]
            row[n + t] = 1.0
            rows.append(row)
    a_eq = np.concatenate([np.ones(n), np.zeros(n_types)])[None, :]
    bounds = [(0, None)] * n + [(None, None)] * n_types
    result = linprog(c, A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=a_eq,
                     b_eq=[1.0], bounds=bounds, method="highs")
    if not result.success:  # pragma: no cover - fall back to the best worst case
        x = np.zeros(n)
        x[int(np.argmax(worst_case(payoffs, available, probs)))] = 1.0
        return x
    if tie_break is not None:
        floor = np.concatenate([np.zeros(n), -np.asarray(probs, dtype=float)])[None, :]
        second = linprog(np.concatenate([-np.asarray(tie_break, dtype=float),
                                         np.zeros(n_types)]),
                         A_ub=np.vstack([np.array(rows), floor]),
                         b_ub=np.concatenate([np.zeros(len(rows)),
                                              [-(-result.fun - tolerance)]]),
                         A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
        if second.success:
            result = second
    x = np.clip(result.x[:n], 0, None)
    return x / x.sum()


def worst_case(payoffs: list[np.ndarray], available: list[np.ndarray],
               probs: np.ndarray) -> np.ndarray:
    """Each row's expected payoff if every type answers it with its worst column."""
    return sum(p * np.where(mask, m, np.inf).min(axis=1)
               for p, m, mask in zip(probs, payoffs, available, strict=True))


def average_payoffs(payoffs: list[np.ndarray], available: list[np.ndarray],
                    probs: np.ndarray) -> np.ndarray:
    """Each row's expected payoff if every type plays its available columns uniformly."""
    return sum(p * m[:, mask].mean(axis=1)
               for p, m, mask in zip(probs, payoffs, available, strict=True))


def spread_ties(strategy: np.ndarray, payoffs: list[np.ndarray],
                atol: float = 1e-9) -> np.ndarray:
    """Share each action's probability equally with the actions whose payoffs are
    identical to it against every opponent type and column.

    The search cannot tell such actions apart (e.g. status moves, which it simulates as
    doing nothing), and an LP solution puts all the probability on whichever is listed
    first; spreading it makes the choice among them uniform instead.
    """
    rows = np.concatenate(payoffs, axis=1)
    out = np.zeros_like(strategy, dtype=float)
    done = np.zeros(len(strategy), dtype=bool)
    for i in range(len(strategy)):
        if done[i]:
            continue
        same = np.flatnonzero(np.all(np.abs(rows - rows[i]) <= atol, axis=1) & ~done)
        out[same] = strategy[same].sum() / len(same)
        done[same] = True
    return out


# ------------------------------------------------------------------ one turn
def move_of(action: Action) -> Move | None:
    """The move of a move action, else None."""
    return action[1] if action is not None and action[0] == "move" else None


def post_switch(state: dict[str, Any], own: Action, opp: Action,
                megas: dict[str, str] | None = None) -> dict[str, Any]:
    """A copy of ``state`` after both sides' switches (which resolve before moves).

    ``megas`` (base species -> Mega forme) Mega Evolves our active if ``own`` is a move.
    An opponent move is recorded as revealed. Switching to a fainted Pokémon is Revival
    Blessing: it comes back at half HP on the bench and the active does not change.
    """
    s = copy.deepcopy(state)
    for side, action in (("own", own), ("opp", opp)):
        if action is None or action[0] != "switch":
            continue
        target = next((m for m in s[side] if m["species"] == action[1]), None)
        if target is not None and target["fainted"]:
            target.update(fainted=False, hp=0.5)
            continue
        for mon in s[side]:
            mon["active"] = mon is target
    if megas and move_of(own) is not None:
        me = active(s["own"], alive=False)
        me["species"] = megas.get(me["species"], me["species"])
    if move_of(opp) is not None:
        them = active(s["opp"], alive=False)
        them["moves"] = sorted({*them.get("moves", ()), opp[1].id})
    return s


def combatant(mon: dict[str, Any], known: KnownSet) -> Combatant:
    """The damage calculator's view of a snapshot Pokémon with a known set."""
    return Combatant(known.stats, known.types, mon["boosts"], known.ability, mon["status"])


def p_me_first(s: dict[str, Any], me: dict[str, Any], mine: KnownSet, them: dict[str, Any],
               theirs: KnownSet, own_move: Move | None, opp_move: Move | None) -> float:
    """Probability that our move resolves first (1 / 0 if only one side uses a move)."""
    if own_move is None or opp_move is None:
        return 1.0 if own_move is not None else 0.0
    return p_first(active_speed(me, mine, s, s["own_tailwind"]),
                   active_speed(them, theirs, s, s["opp_tailwind"]),
                   priority=move_priority(own_move.priority),
                   other_priority=move_priority(opp_move.priority),
                   trick_room=s["trick_room"])


def damage_dist(move: Move, attacker: Combatant, defender: Combatant, user_first: bool,
                other_action: Action) -> tuple[np.ndarray, np.ndarray]:
    """(damage fractions, probabilities) of a move; Sucker Punch fails unless it goes
    first against a damaging move."""
    other_move = move_of(other_action)
    if move.id == "suckerpunch" and not (
            user_first and other_move is not None and is_damaging(other_move)):
        return np.zeros(1), np.ones(1)
    dist = damage_distribution(move, attacker, defender)
    return np.fromiter(dist.keys(), float), np.fromiter(dist.values(), float)


def expected_payoffs(p_win: np.ndarray, weights: list[np.ndarray],
                     cells: list[np.ndarray], size: int) -> np.ndarray:
    """Sum of P(win) x outcome probability per payoff cell (flat index ``cells``)."""
    return np.bincount(np.concatenate(cells), weights=p_win * np.concatenate(weights),
                       minlength=size)


# ------------------------------------------------------------------ the agent
class SearchAgent(BaseBot):
    """A bot that scores each turn with a value model and plays a mixed strategy.

    Subclasses implement ``decide(battle, state, actions)``, returning a probability per
    own action and whether to Mega Evolve with a move. ``last_search`` holds whatever
    the subclass records about its last decision (for inspection and tests).

    :param model_path: a ``WinModel`` (``agents.win_model``); relative paths are
        resolved from the repo root.
    """

    #: drop Protect-like moves right after a successful one (``legal_actions``)
    avoid_repeat_protect = False

    def __init__(self, *, model_path: str, seed: int | None = None,
                 **player_kwargs: Any) -> None:
        super().__init__(seed=seed, **player_kwargs)
        self.model = WinModel.load(repo_path(model_path))
        self.last_search: Any = None

    def legal_actions(self, battle: AbstractBattle) -> list[tuple[Action, Any]]:
        """(action, poke-env move or Pokémon) for every legal move and switch. With
        ``avoid_repeat_protect``, Protect-like moves right after a successful one are left
        out (a repeat succeeds only 1/3 of the time and the search does not model that)."""
        moves = list(battle.available_moves)
        me = battle.active_pokemon
        if self.avoid_repeat_protect and me is not None and getattr(
                me, "protect_counter", 0) > 0:
            others = [m for m in moves if not m.is_protect_counter]
            if others or battle.available_switches:
                moves = others
        actions: list[tuple[Action, Any]] = [(("move", m), m) for m in moves]
        actions += [(("switch", p.species), p) for p in battle.available_switches]
        return actions

    @abstractmethod
    def decide(self, battle: AbstractBattle, state: dict[str, Any],
               actions: list[Action]) -> tuple[np.ndarray, bool]:
        """(probability of each action, Mega Evolve when using a move?)."""

    def select_order(self, battle: AbstractBattle) -> BattleOrder:
        own = self.legal_actions(battle)
        if not own or battle.active_pokemon is None:
            return self.random_order(battle)
        state = snapshot(battle)
        if not any(m["active"] for m in state["own"]):
            return self.random_order(battle)
        strategy, mega = self.decide(battle, state, [a for a, _ in own])
        choice = self.rng.choices(range(len(own)), weights=strategy.tolist())[0]
        action, target = own[choice]
        if mega and move_of(action) is not None:
            return self.create_order(target, mega=True)
        return self.create_order(target)
