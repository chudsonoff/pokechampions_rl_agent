"""Depth-1 search agent: win-model payoff matrix + equilibrium mixed strategy.

Each turn, for every pair (own action a, opponent action b):

1. switches resolve first (both sides' actives change);
2. if both sides use a move, turn order comes from ``calc.speed.p_first`` (priority,
   then effective Speed); the second mover does not act if it was knocked out;
3. each move's damage is the exact distribution from ``calc.damage`` (16 rolls, crits,
   accuracy);
4. every resulting state is scored with the win model, P(win | state), and the
   probability-weighted average is the payoff M[a, b].

Moves are simultaneous, so the agent plays the maximin (Nash, for this zero-sum
payoff) mixed strategy of M, solved as a small linear program, and samples its action
from it. On a forced switch the opponent does not act and the agent takes the best
switch.

Only the two actives' HP changes between the state and its successors, so the
successors' features are computed from the post-switch state's features rather than by
re-featurizing every outcome (``hp_diff``, the two actives' alive flags, and ``faster``,
which is 0 once either active has fainted).

The equilibrium solver and turn mechanics shared with ``BeliefSearchBot`` are in
``agents.search_core``.

KNOWN LIMITATIONS: status and setup moves (Will-O-Wisp, Swords Dance) deal no damage and
the win model's features cannot see boosts or burns, so the search never values them.
Volt Switch's switch-out, Sitrus Berry, Rough Skin, and the opponent's Choice Scarf lock
are not modelled. The opponent's set is the known team file (``balance_a`` mirror).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle, Move

from champions.agents.search_core import (
    Action,
    SearchAgent,
    combatant,
    damage_dist,
    expected_payoffs,
    maximin_strategy,
    move_of,
    p_me_first,
    post_switch,
)
from champions.sim.features import active, featurize


class SearchBot(SearchAgent):
    """Depth-1 lookahead with a win-probability model (see module docstring).

    :param model_path: a roster ``WinModel`` saved by ``scripts/train_win_model.py``;
        relative paths are resolved from the repo root. The model's teams double as the
        agent's knowledge of both sides' sets.
    """

    name = "search"

    def __init__(self, *, model_path: str, seed: int | None = None,
                 **player_kwargs: Any) -> None:
        super().__init__(model_path=model_path, seed=seed, **player_kwargs)
        self.own_team, self.opp_team = self.model.own_team, self.model.opp_team
        #: last decision's (own actions, opponent actions, payoff matrix, strategy)
        self.last_search: tuple[list, list, np.ndarray, np.ndarray] | None = None

    def _opp_actions(self, state: dict[str, Any]) -> list[Action]:
        them = active(state["opp"])
        if them is None:
            return [None]
        known = self.opp_team.sets[them["species"]]
        actions: list[Action] = [("move", Move(m, gen=9)) for m in known.moves]
        actions += [("switch", m["species"]) for m in state["opp"]
                    if not m["fainted"] and not m["active"]]
        return actions

    def _outcomes(self, state: dict[str, Any], own: Action,
                  opp: Action) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        """Post-switch state and arrays (probability, own active HP, opp active HP).

        Every pair of damage rolls is kept (the full outer product), unlike the bucketed
        outcomes of ``BeliefSearchBot._outcomes``."""
        s = post_switch(state, own, opp)
        me, them = active(s["own"], alive=False), active(s["opp"])
        h_me, h_them = me["hp"], them["hp"] if them else 0.0
        own_move, opp_move = move_of(own), move_of(opp)
        if them is None or (own_move is None and opp_move is None):
            return s, np.ones(1), np.array([h_me]), np.array([h_them])

        mine = self.own_team.sets[me["species"]]
        theirs = self.opp_team.sets[them["species"]]
        c_me, c_them = combatant(me, mine), combatant(them, theirs)
        p_first = p_me_first(s, me, mine, them, theirs, own_move, opp_move)

        probs, mine_hp, theirs_hp = [], [], []
        for me_first, p_order in ((True, p_first), (False, 1 - p_first)):
            if p_order <= 0:
                continue
            if own_move is not None:
                d_me, p_d_me = damage_dist(own_move, c_me, c_them, me_first, opp)
            else:
                d_me, p_d_me = np.zeros(1), np.ones(1)
            if opp_move is not None:
                d_them, p_d_them = damage_dist(opp_move, c_them, c_me, not me_first, own)
            else:
                d_them, p_d_them = np.zeros(1), np.ones(1)
            # grid over (own damage roll i, opponent damage roll j)
            them_after = np.maximum(0.0, h_them - d_me)[:, None] * np.ones((1, len(d_them)))
            me_after = np.maximum(0.0, h_me - d_them)[None, :] * np.ones((len(d_me), 1))
            if me_first:  # a knocked-out opponent does not get to move
                me_after = np.where(them_after > 0, me_after, h_me)
            else:
                them_after = np.where(me_after > 0, them_after, h_them)
            probs.append((p_order * np.outer(p_d_me, p_d_them)).ravel())
            mine_hp.append(me_after.ravel())
            theirs_hp.append(them_after.ravel())
        return s, np.concatenate(probs), np.concatenate(mine_hp), np.concatenate(theirs_hp)

    def payoff_matrix(self, state: dict[str, Any], own_actions: list[Action],
                      opp_actions: list[Action]) -> np.ndarray:
        """Expected P(win) for every (own action, opponent action) pair.

        Only the two actives' HP changes between the post-switch state and its
        successors, so their features are patched rather than recomputed."""
        names = self.model.names
        rows, weights, cells = [], [], []
        for i, own in enumerate(own_actions):
            for j, opp in enumerate(opp_actions):
                s, prob, me_hp, them_hp = self._outcomes(state, own, opp)
                base = featurize(s, self.own_team, self.opp_team)
                me, them = active(s["own"], alive=False), active(s["opp"])
                X = np.tile([base[n] for n in names], (len(prob), 1))
                h_me0 = 0.0 if me["fainted"] else me["hp"]
                h_them0 = them["hp"] if them else 0.0
                X[:, names.index("hp_diff")] += (me_hp - h_me0) - (them_hp - h_them0)
                X[:, names.index(f"own_alive_{me['species']}")] = me_hp > 0
                if them is not None:
                    X[:, names.index(f"opp_alive_{them['species']}")] = them_hp > 0
                X[:, names.index("faster")] *= (me_hp > 0) & (them_hp > 0)
                rows.append(X)
                weights.append(prob)
                cells.append(np.full(len(prob), i * len(opp_actions) + j))
        p_win = self.model.pipeline.predict_proba(np.vstack(rows))[:, 1]
        size = len(own_actions) * len(opp_actions)
        return expected_payoffs(p_win, weights, cells, size).reshape(
            len(own_actions), len(opp_actions))

    def decide(self, battle: AbstractBattle, state: dict[str, Any],
               actions: list[Action]) -> tuple[np.ndarray, bool]:
        opp_actions = [None] if battle.force_switch else self._opp_actions(state)
        payoff = self.payoff_matrix(state, actions, opp_actions)
        strategy = maximin_strategy(payoff)
        self.last_search = (actions, opp_actions, payoff, strategy)
        return strategy, False
