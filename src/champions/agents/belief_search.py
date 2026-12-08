"""Depth-1 search under hidden opponent sets, scored by a team-independent value model.

The bring-3-of-6 counterpart of ``agents.search.SearchBot`` (which needs both teams
known). Each turn:

1. **Opponent types.** The opponent's active Pokémon has a posterior over sets
   (``sim.beliefs.set_posterior``: usage entry x moveset, given revealed moves); its
   ``top_k`` most likely sets, renormalised, are the *types* θ the opponent might be.
2. **Columns.** The opponent's possible actions are the union of the types' moves plus
   switching to any of its *seen*, alive benched Pokémon. A type can use only its own
   moves (plus the switches).
3. **Cells.** For every (own action a, opponent action b) the turn is simulated as in
   ``SearchBot`` (switches first, then moves in ``calc.speed`` order, ``calc.damage``
   distributions, a knocked-out Pokémon does not move) with the attacking type's stats;
   moves only depend on the type through its usage entry, so cells are computed once
   per entry. Each successor state is scored by the value model, P(win | state), with
   the belief updated by b if b is a move.
4. **Decision.** The opponent knows its own set, so the agent solves the zero-sum game
   with private opponent types (a Bayesian game) as one linear program:

       maximise  Σ_θ p(θ) v_θ   s.t.  Σ_a x_a M_θ[a, b] >= v_θ  for every b θ can play,
                                      x a probability distribution

   and samples its action from x. With a single type this is ``maximin_strategy``.

Speed-ups, both approximations: a move's damage distribution is reduced to the exact
knock-out probability plus at most ``buckets`` survivor-HP buckets (probability-
weighted mean HP), and successor features use the featurizers' affine dependence on the
actives' HP (``WideFeaturizer`` docstring) instead of re-featurizing every outcome.

**Depth 2** (``depth=2``) looks one more turn ahead, pruned to stay affordable:

1. the depth-1 game is solved first; the ``depth2_rows`` own actions with the best
   worst-case value (plus any the depth-1 strategy plays) and the ``depth2_cols``
   opponent replies that threaten that strategy most (plus, for any type left with
   none, its most threatening reply) are kept;
2. each kept (own action, reply, entry) turn is simulated and its outcomes reduced to
   at most four representative states (``representatives``: who fainted, mean HP of
   the survivors; knock-out probabilities exact);
3. each state is valued by ``_leaf``: a side with nothing left is an exact loss or win;
   if our active fainted we take our best replacement, if theirs did they take the
   replacement worst for us among their seen Pokémon (the value model if only unseen
   ones are left); then the next turn's game value from a reduced depth-1 search
   (``leaf_top_k`` types, ``leaf_buckets`` HP buckets). States are cached per decision;
4. the root game is solved on those two-turn values; pruned actions get probability 0.

Forced switches at depth 2 are scored by the next turn's game value instead of the value
model alone.

Own team comes from the team the harness gives the bot; the agent always Mega Evolves
when it can (and simulates the turn with the Mega forme). KNOWN LIMITATIONS, besides
``SearchBot``'s (status/setup effects, Volt Switch, Choice lock): the opponent is never
modelled switching to a Pokémon it has not revealed yet, a switching-in opponent is
simulated with its most likely set, and the belief does not use observed damage or
turn order.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle, Move

from champions.agents.search_core import (
    Action,
    SearchAgent,
    average_payoffs,
    bayes_maximin,
    combatant,
    damage_dist,
    expected_payoffs,
    maximin_strategy,
    move_of,
    p_me_first,
    post_switch,
    spread_ties,
    worst_case,
)
from champions.agents.win_model import FEATURE_SETS, make_featurizer
from champions.sim.beliefs import SetPriors, set_posterior
from champions.sim.features import (
    KnownSet,
    _move,
    _set_key,
    active,
    seen_opponents,
    team_from_text,
    unseen_count,
)
from champions.sim.showdown import repo_path


def hp_outcomes(hp: float, fractions: np.ndarray, probs: np.ndarray,
                buckets: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(HP after the hit, probability): the exact knock-out probability, and the
    surviving outcomes merged into at most ``buckets`` equal-probability buckets."""
    after = np.maximum(0.0, hp - fractions)
    ko = after <= 0
    values, weights = [], []
    if probs[ko].sum() > 0:
        values.append(0.0)
        weights.append(float(probs[ko].sum()))
    alive_v, alive_p = after[~ko], probs[~ko]
    if alive_p.sum() > 0:
        order = np.argsort(alive_v)
        alive_v, alive_p = alive_v[order], alive_p[order]
        edges = np.linspace(0, alive_p.sum(), buckets + 1)[1:-1]
        groups = np.searchsorted(np.cumsum(alive_p), edges, side="left")
        for chunk_v, chunk_p in zip(np.split(alive_v, groups + 1),
                                    np.split(alive_p, groups + 1), strict=True):
            if chunk_p.sum() > 0:
                values.append(float(np.average(chunk_v, weights=chunk_p)))
                weights.append(float(chunk_p.sum()))
    return np.array(values), np.array(weights)


def faint_patterns(me_hp: np.ndarray, them_hp: np.ndarray):
    """(own active alive?, opponent active alive?, mask of outcomes) for each of the four
    patterns that occurs."""
    for me_alive in (True, False):
        for them_alive in (True, False):
            mask = ((me_hp > 0) == me_alive) & ((them_hp > 0) == them_alive)
            if mask.any():
                yield me_alive, them_alive, mask


@dataclass
class SearchResult:
    """One decision: actions, opponent columns and types, payoffs, chosen strategy."""

    own_actions: list[Action]
    columns: list[Action]
    hyps: list[Any]  #: the opponent types (``sim.beliefs.SetHypothesis``)
    type_probs: np.ndarray
    payoffs: list[np.ndarray]  #: per type, (own actions x columns) expected P(win)
    available: list[np.ndarray]  #: per type, the columns it can play
    strategy: np.ndarray
    #: depth 2 only: (own action indices kept, column indices kept, per-type payoffs)
    depth2: tuple[list[int], list[int], list[np.ndarray]] | None = None


class BeliefSearchBot(SearchAgent):
    """Depth-1 Bayesian search with a team-independent value model (module docstring).

    :param model_path: a ``WinModel`` with ``features`` ``"generic"`` or ``"wide"``
        (``scripts/train_win_model.py`` / ``scripts/value_grid.py``); relative paths are
        resolved from the repo root, as is the model's priors file.
    :param top_k: number of opponent set hypotheses (types) kept each turn.
    :param buckets: survivor-HP buckets per damage distribution.
    :param priors_path: set priors to use instead of the model's (e.g. a newer pool's
        ``priors.json``); relative paths are resolved from the repo root.
    :param tie_break: among (near-)maximin strategies, prefer the best one against an
        opponent playing uniformly (``bayes_maximin``); ``tie_tolerance`` is how much
        worst-case value it may give up for that. Off by default: it did not help in
        ``configs/experiments/p3_belief_vs_maxdmg.yaml``.

    :param depth: 1 (one turn, the default) or 2 (two turns; module docstring,
        "Depth 2"). ``depth2_rows`` / ``depth2_cols`` are how many own actions and
        opponent replies are searched two turns deep, ``leaf_top_k`` / ``leaf_buckets``
        the opponent types and HP buckets of the second turn's (reduced) search.

    Whatever the LP returns, actions with identical payoffs share their probability
    equally (``spread_ties``), and Protect-like moves are not offered right after a
    successful one.
    """

    name = "belief_search"
    avoid_repeat_protect = True

    def __init__(self, *, model_path: str, top_k: int = 10, buckets: int = 4,
                 tie_break: bool = False, tie_tolerance: float = 1e-3,
                 priors_path: str | None = None, depth: int = 1, depth2_rows: int = 3,
                 depth2_cols: int = 3, leaf_top_k: int = 3, leaf_buckets: int = 2,
                 seed: int | None = None, **player_kwargs: Any) -> None:
        team_text = player_kwargs.get("team")
        super().__init__(model_path=model_path, seed=seed, **player_kwargs)
        if self.model.features not in FEATURE_SETS:
            raise ValueError(f"belief_search needs a team-independent model, not "
                             f"{self.model.features!r} features")
        priors_path = priors_path or self.model.priors_path
        if priors_path is None:
            raise ValueError(f"{model_path} has no priors file")
        self.priors = SetPriors.load(repo_path(priors_path))
        self.featurizer = make_featurizer(self.model.features, self.priors)
        if not isinstance(team_text, str):
            raise TypeError("belief_search needs its team as Showdown export text")
        self.own_team = team_from_text(team_text)
        self.top_k, self.buckets = top_k, buckets
        self.tie_break, self.tie_tolerance = tie_break, tie_tolerance
        if depth not in (1, 2):
            raise ValueError(f"depth must be 1 or 2, got {depth}")
        self.depth, self.depth2_rows, self.depth2_cols = depth, depth2_rows, depth2_cols
        self.leaf_top_k, self.leaf_buckets = leaf_top_k, leaf_buckets
        self._leaf_cache: dict[str, float] = {}
        #: the last decision's details
        self.last_search: SearchResult | None = None

    # ------------------------------------------------------------------ features
    def _features(self, state: dict[str, Any]) -> np.ndarray:
        f = self.featurizer(state, self.own_team)
        return np.array([f[n] for n in self.model.names], dtype=float)

    def _successor_rows(self, s: dict[str, Any], me_hp: np.ndarray,
                        them_hp: np.ndarray) -> np.ndarray:
        """Feature rows for the post-switch state ``s`` with the actives' HP replaced by
        each (me_hp[i], them_hp[i]); uses the affine dependence on those HPs."""
        me, them = active(s["own"], alive=False), active(s["opp"], alive=False)
        rows = np.empty((len(me_hp), len(self.model.names)))
        for me_alive, them_alive, mask in faint_patterns(me_hp, them_hp):

            def at(a: float, b: float, me_alive: bool = me_alive,
                   them_alive: bool = them_alive) -> np.ndarray:
                me.update(hp=a if me_alive else 0.0, fainted=not me_alive)
                them.update(hp=b if them_alive else 0.0, fainted=not them_alive)
                return self._features(s)

            base = at(0.5, 0.5)
            d_me = (at(1.0, 0.5) - base) / 0.5 if me_alive else 0.0
            d_them = (at(0.5, 1.0) - base) / 0.5 if them_alive else 0.0
            rows[mask] = (base + np.outer(me_hp[mask] - 0.5, d_me)
                          + np.outer(them_hp[mask] - 0.5, d_them))
        return rows

    # ------------------------------------------------------------------ simulation
    def _post_switch(self, state: dict[str, Any], own: Action, opp: Action,
                     mega: bool) -> dict[str, Any]:
        return post_switch(state, own, opp, self.own_team.megas if mega else None)

    def _opp_set(self, mon: dict[str, Any]) -> KnownSet:
        """Most likely set of an opponent Pokémon (for one switching in)."""
        return set_posterior(mon["species"], frozenset(mon.get("moves", ())),
                             self.priors)[0].known

    def _outcomes(self, state: dict[str, Any], own: Action, opp: Action,
                  opp_entry: KnownSet, mega: bool, buckets: int,
                  ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        """One turn for an action pair and opponent entry: the post-switch state and
        arrays (own active HP after the turn, opponent active HP, probability)."""
        s = self._post_switch(state, own, opp, mega)
        me, them = active(s["own"], alive=False), active(s["opp"], alive=False)
        mine = self.own_team.get(me["species"])
        theirs = opp_entry if opp is None or opp[0] == "move" else self._opp_set(them)
        own_move, opp_move = move_of(own), move_of(opp)
        h_me, h_them = me["hp"], them["hp"]
        c_me, c_them = combatant(me, mine), combatant(them, theirs)
        p_first = p_me_first(s, me, mine, them, theirs, own_move, opp_move)

        probs, mine_hp, theirs_hp = [], [], []
        for me_first, p_order in ((True, p_first), (False, 1 - p_first)):
            if p_order <= 0:
                continue
            first, second = ((own_move, c_me, c_them, opp), (opp_move, c_them, c_me, own))
            if not me_first:
                first, second = second, first
            # the first mover hits; the second hits back only if it survived
            hp_first_target = h_them if me_first else h_me
            hp_second_target = h_me if me_first else h_them
            if first[0] is not None:
                d, p = damage_dist(first[0], first[1], first[2], True, first[3])
                v1, w1 = hp_outcomes(hp_first_target, d, p, buckets)
            else:
                v1, w1 = np.array([hp_first_target]), np.ones(1)
            for value, weight in zip(v1, w1, strict=True):
                if second[0] is not None and value > 0:
                    d, p = damage_dist(second[0], second[1], second[2], False, second[3])
                    v2, w2 = hp_outcomes(hp_second_target, d, p, buckets)
                else:
                    v2, w2 = np.array([hp_second_target]), np.ones(1)
                probs.append(p_order * weight * w2)
                if me_first:
                    theirs_hp.append(np.full(len(v2), value))
                    mine_hp.append(v2)
                else:
                    mine_hp.append(np.full(len(v2), value))
                    theirs_hp.append(v2)
        return s, np.concatenate(mine_hp), np.concatenate(theirs_hp), np.concatenate(probs)

    def _cell(self, state: dict[str, Any], own: Action, opp: Action, opp_entry: KnownSet,
              mega: bool, buckets: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(rows, weights) of successor feature rows for one action pair and entry."""
        s, me_hp, them_hp, weights = self._outcomes(state, own, opp, opp_entry, mega,
                                                    buckets or self.buckets)
        return self._successor_rows(s, me_hp, them_hp), weights

    # --------------------------------------------------------------------- decision
    def decide(self, battle: AbstractBattle, state: dict[str, Any],
               actions: list[Action]) -> tuple[np.ndarray, bool]:
        mega = bool(getattr(battle, "can_mega_evolve", False))
        self.last_search = self.search(state, actions, bool(battle.force_switch), mega)
        return self.last_search.strategy, mega

    def _value(self, state: dict[str, Any]) -> float:
        """The value model's P(win) for one state."""
        return float(self.model.pipeline.predict_proba(self._features(state)[None, :])[0, 1])

    def _turn(self, state: dict[str, Any], own_actions: list[Action], mega: bool,
              top_k: int, buckets: int) -> tuple[list[Action], list[Any], np.ndarray,
                                                 list[np.ndarray], list[np.ndarray],
                                                 list[int], list[KnownSet]]:
        """One turn's game: (columns, types, type probabilities, per-type payoffs, per-type
        available columns, each type's entry index, the entries). Needs both actives."""
        them = active(state["opp"])
        hyps = set_posterior(them["species"], frozenset(them.get("moves", ())),
                             self.priors)[:top_k]
        total = sum(h.probability for h in hyps)
        type_probs = np.array([h.probability / total for h in hyps])
        entries: dict[tuple, KnownSet] = {}
        type_entry = []
        for h in hyps:
            entries.setdefault(_set_key(h.known), h.known)
            type_entry.append(list(entries).index(_set_key(h.known)))
        move_ids = sorted({m for h in hyps for m in h.known.moves if _move(m) is not None})
        columns: list[Action] = [("move", Move(m, gen=9)) for m in move_ids]
        columns += [("switch", m["species"]) for m in seen_opponents(state)
                    if not m["fainted"] and not m["active"]]
        if not columns:
            columns = [None]

        cell_rows, cell_weights, cell_index = [], [], []
        n_rows, n_cols, n_entries = len(own_actions), len(columns), len(entries)
        entry_list = list(entries.values())
        for i, a in enumerate(own_actions):
            for j, b in enumerate(columns):
                depends = b is not None and b[0] == "move"
                for e in range(n_entries if depends else 1):
                    rows, weights = self._cell(state, a, b, entry_list[e], mega, buckets)
                    cell_rows.append(rows)
                    cell_weights.append(weights)
                    flat = (e * n_rows + i) * n_cols + j
                    cell_index.append(np.full(len(weights), flat))
        p_win = self.model.pipeline.predict_proba(np.vstack(cell_rows))[:, 1]
        by_entry = expected_payoffs(p_win, cell_weights, cell_index,
                                    n_entries * n_rows * n_cols).reshape(
            n_entries, n_rows, n_cols)
        for e in range(1, n_entries):  # switch columns were computed for entry 0 only
            for j, b in enumerate(columns):
                if b is None or b[0] != "move":
                    by_entry[e, :, j] = by_entry[0, :, j]
        payoffs, available = [], []
        for h, e in zip(hyps, type_entry, strict=True):
            payoffs.append(by_entry[e])
            available.append(np.array([b is None or b[0] == "switch" or b[1].id in
                                       h.known.moves for b in columns]))
        return columns, hyps, type_probs, payoffs, available, type_entry, entry_list

    def _solve(self, payoffs: list[np.ndarray], available: list[np.ndarray],
               type_probs: np.ndarray) -> np.ndarray:
        if self.tie_break:
            return bayes_maximin(payoffs, available, type_probs,
                                 average_payoffs(payoffs, available, type_probs),
                                 self.tie_tolerance)
        if len(payoffs) == 1:
            return maximin_strategy(payoffs[0][:, available[0]])
        return bayes_maximin(payoffs, available, type_probs)

    def search(self, state: dict[str, Any], own_actions: list[Action], force_switch: bool,
               mega: bool) -> SearchResult:
        """The decision for a snapshot and the legal own actions (no battle needed)."""
        self._leaf_cache: dict[str, float] = {}
        them = active(state["opp"])
        if force_switch or them is None:
            values = np.array([
                self._turn_value(after) if self.depth >= 2 and them is not None
                else self._value(after)
                for after in (self._post_switch(state, a, None, False) for a in own_actions)])
            best = np.flatnonzero(values >= values.max() - 1e-12)
            strategy = np.zeros(len(own_actions))
            strategy[best] = 1 / len(best)  # exact ties: choose uniformly
            return SearchResult(own_actions, [None], [], np.ones(1), [values[:, None]],
                                [np.ones(1, dtype=bool)], strategy)

        columns, hyps, type_probs, payoffs, available, type_entry, entries = self._turn(
            state, own_actions, mega, self.top_k, self.buckets)
        strategy = self._solve(payoffs, available, type_probs)
        if self.depth < 2:
            return SearchResult(own_actions, columns, hyps, type_probs, payoffs, available,
                                spread_ties(strategy, payoffs))

        rows, cols, payoffs2, available2 = self._depth2(
            state, own_actions, mega, columns, type_probs, payoffs, available, strategy,
            type_entry, entries)
        sub = spread_ties(self._solve(payoffs2, available2, type_probs), payoffs2)
        strategy = np.zeros(len(own_actions))
        strategy[rows] = sub
        return SearchResult(own_actions, columns, hyps, type_probs, payoffs, available,
                            strategy, (rows, cols, payoffs2))

    # ------------------------------------------------------------------ depth 2
    def _depth2(self, state: dict[str, Any], own_actions: list[Action], mega: bool,
                columns: list[Action], type_probs: np.ndarray, payoffs: list[np.ndarray],
                available: list[np.ndarray], strategy: np.ndarray, type_entry: list[int],
                entries: list[KnownSet]) -> tuple[list[int], list[int], list[np.ndarray],
                                                  list[np.ndarray]]:
        """Two-turn payoffs for the pruned game (module docstring, "Depth 2")."""
        worst = worst_case(payoffs, available, type_probs)
        rows = sorted({*np.argsort(-worst)[: self.depth2_rows].tolist(),
                       *np.flatnonzero(strategy > 1e-6).tolist()})
        x = strategy / strategy.sum()
        threat = sum(p * mask * (1 - x @ m)
                     for p, m, mask in zip(type_probs, payoffs, available, strict=True))
        cols = set(np.argsort(-threat)[: self.depth2_cols].tolist())
        for m, mask in zip(payoffs, available, strict=True):
            if not any(mask[j] for j in cols):  # every type keeps a reply it can play
                options = np.flatnonzero(mask)
                cols.add(int(options[np.argmin((x @ m)[options])]))
        cols = sorted(cols)

        values = np.zeros((len(entries), len(rows), len(cols)))
        for ri, i in enumerate(rows):
            for ci, j in enumerate(cols):
                b = columns[j]
                depends = b is not None and b[0] == "move"
                for e in range(len(entries) if depends else 1):
                    s, me_hp, them_hp, w = self._outcomes(state, own_actions[i], b,
                                                          entries[e], mega, self.buckets)
                    values[e, ri, ci] = sum(p * self._leaf(rep) for rep, p in
                                            representatives(s, me_hp, them_hp, w))
                if not depends:
                    values[1:, ri, ci] = values[0, ri, ci]
        payoffs2 = [values[e] for e in type_entry]
        available2 = [mask[cols] for mask in available]
        return rows, cols, payoffs2, available2

    def _leaf(self, s: dict[str, Any]) -> float:
        """Value of a state after the first turn: the end of the game, the replacement
        choice after a knockout, then the next turn's game value (``_turn_value``)."""
        key = json.dumps(s, sort_keys=True)
        if key in self._leaf_cache:
            return self._leaf_cache[key]
        own_alive = [m for m in s["own"] if not m["fainted"]]
        seen = seen_opponents(s)
        opp_alive = sum(not m["fainted"] for m in seen) + unseen_count(s)
        me, them = active(s["own"], alive=False), active(s["opp"], alive=False)
        me_down, them_down = me["fainted"], them is None or them["fainted"]
        if not own_alive:
            value = 0.0
        elif opp_alive == 0:
            value = 1.0
        elif me_down and them_down:
            value = self._value(s)
        elif me_down:  # we pick our best replacement
            value = max(self._turn_value(self._post_switch(s, ("switch", m["species"]),
                                                           None, False))
                        for m in own_alive)
        elif them_down:  # they pick the replacement worst for us (if we know it)
            bench = [m for m in seen if not m["fainted"] and not m["active"]]
            value = (min(self._turn_value(self._post_switch(s, None, ("switch", m["species"]),
                                                            False)) for m in bench)
                     if bench else self._value(s))
        else:
            value = self._turn_value(s)
        self._leaf_cache[key] = value
        return value

    def _turn_value(self, s: dict[str, Any]) -> float:
        """Game value of the next turn from ``s`` (a reduced depth-1 search)."""
        key = "turn:" + json.dumps(s, sort_keys=True)
        if key in self._leaf_cache:
            return self._leaf_cache[key]
        me = active(s["own"])
        known = self.own_team.get(me["species"])
        actions: list[Action] = [("move", Move(m, gen=9)) for m in known.moves
                                 if _move(m) is not None]
        actions += [("switch", m["species"]) for m in s["own"]
                    if not m["active"] and not m["fainted"]]
        mega_used = any(m["species"] in self.own_team.megas.values() for m in s["own"])
        mega = me["species"] in self.own_team.megas and not mega_used
        _, _, probs, payoffs, available, _, _ = self._turn(
            s, actions, mega, self.leaf_top_k, self.leaf_buckets)
        x = self._solve(payoffs, available, probs)
        value = float(sum(p * (x @ m[:, mask]).min()
                          for p, m, mask in zip(probs, payoffs, available, strict=True)))
        self._leaf_cache[key] = value
        return value


def representatives(s: dict[str, Any], me_hp: np.ndarray, them_hp: np.ndarray,
                    weights: np.ndarray) -> list[tuple[dict[str, Any], float]]:
    """At most four successor states for one turn's outcomes: one per (own active
    fainted?, opponent active fainted?) pattern, with the probability-weighted mean HP
    of the survivors. Knock-out probabilities are kept exactly."""
    out = []
    for me_alive, them_alive, mask in faint_patterns(me_hp, them_hp):
        p = float(weights[mask].sum())
        if p <= 0:
            continue
        rep = copy.deepcopy(s)
        me, them = active(rep["own"], alive=False), active(rep["opp"], alive=False)
        me.update(hp=float(np.average(me_hp[mask], weights=weights[mask]))
                  if me_alive else 0.0, fainted=not me_alive)
        them.update(hp=float(np.average(them_hp[mask], weights=weights[mask]))
                    if them_alive else 0.0, fainted=not them_alive)
        out.append((rep, p))
    return out
