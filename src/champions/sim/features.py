"""Battle-state snapshots and the features fed to the win-probability model.

``snapshot(battle)`` turns a live poke-env battle into a plain, JSON-serialisable dict
(both teams' HP, fainted flags, status, boosts, items, and the field). The tournament
harness logs it for every decision (``turns.parquet``, column ``state``), so features can
be changed and recomputed later without replaying games. The search agent builds
predicted next states in the same format.

``featurize(state, own_team, opp_team)`` maps a snapshot to the win model's inputs, from
the deciding side's point of view:

- ``hp_diff``: sum of own HP fractions minus sum of opponent HP fractions (-N..N)
- ``faster``: 1 if own active's effective Speed is strictly higher than the opponent
  active's (``calc.speed.effective_speed``: boosts, Choice Scarf, paralysis, Tailwind,
  weather abilities), else 0, including when either active has fainted
- ``own_alive_<species>`` / ``opp_alive_<species>``: 1 if that team member is alive

APPROXIMATION: Speed needs both actives' Speed stats, so the opponent's set must be
known. The Part 3 tournament is a mirror of one fixed team (``balance_a``), so both sides
use the team file's sets. Against unknown teams the opponent set would have to come from
usage priors instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from champions.calc.speed import Field, SpeedState, effective_speed
from champions.calc.stats import calc_stats
from champions.data.pokedex import Pokedex, load_pokedex
from champions.data.teams import to_id

_SP_KEYS = {"hp": "hp", "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe"}


@dataclass(frozen=True)
class KnownSet:
    """One team member with everything needed to compute its stats and damage."""

    species: str  #: Showdown ID, matches poke-env's ``Pokemon.species``
    name: str
    types: tuple[str, ...]
    stats: dict[str, int]  #: Champions stats from ``calc.stats.calc_stats``
    item: str | None
    ability: str | None
    nature: str
    moves: tuple[str, ...]  #: Showdown move IDs


@dataclass(frozen=True)
class KnownTeam:
    sets: dict[str, KnownSet] = field(default_factory=dict)  #: keyed by species ID
    #: Mega formes of members holding their stone, keyed by the Mega's species ID
    formes: dict[str, KnownSet] = field(default_factory=dict)
    #: member species ID -> the species ID of its Mega forme (members holding a stone)
    megas: dict[str, str] = field(default_factory=dict)

    @property
    def species(self) -> list[str]:
        return sorted(self.sets)

    def get(self, species: str) -> KnownSet:
        """The set for a species ID as poke-env reports it, Mega formes included."""
        return self.sets[species] if species in self.sets else self.formes[species]


def parse_team(text: str) -> list[dict[str, Any]]:
    """Parse a Showdown export into dicts (species, item, ability, sp, nature, moves)."""
    members = []
    for block in text.strip().split("\n\n"):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        name, _, item = lines[0].partition(" @ ")
        member = {"name": name.strip(), "item": item.strip() or None, "ability": None,
                  "sp": {}, "nature": "Hardy", "moves": []}
        for line in lines[1:]:
            if line.startswith("Ability:"):
                member["ability"] = line.split(":", 1)[1].strip()
            elif line.startswith("EVs:"):
                for part in line.split(":", 1)[1].split("/"):
                    value, stat = part.split()
                    member["sp"][_SP_KEYS[stat.lower()]] = int(value)
            elif line.endswith("Nature"):
                member["nature"] = line.split()[0]
            elif line.startswith("- "):
                member["moves"].append(to_id(line[2:]))
        members.append(member)
    return members


def known_set(species: Any, member: dict[str, Any], ability: str | None = None) -> KnownSet:
    """A ``KnownSet`` for a pokedex ``Species`` and a parsed team member."""
    return KnownSet(
        species=species.id,
        name=species.name,
        types=tuple(t.lower() for t in species.types),
        stats=calc_stats(species.base_stats, member["sp"], member["nature"]),
        item=member["item"],
        ability=ability or member["ability"],
        nature=member["nature"],
        moves=tuple(member["moves"]),
    )


def mega_forme(species: Any, item: str | None, dex: Pokedex) -> Any | None:
    """The Mega forme ``species`` turns into while holding ``item``, if any."""
    if not item:
        return None
    for other in dex:
        if (other.required_item and to_id(other.required_item) == to_id(item)
                and other.base_species == species.base_species and other.id != species.id):
            return other
    return None


def battle_formes(species: Any, dex: Pokedex) -> list[Any]:
    """Non-Mega formes ``species`` can change into mid-battle (Mimikyu -> Mimikyu-Busted,
    Aegislash -> Aegislash-Blade), from the pokedex's ``battle_only`` field."""
    return [other for other in dex
            if species.name in other.battle_only and not other.required_item]


def load_team(path: str | Path, dex: Pokedex | None = None) -> KnownTeam:
    """A team file as ``KnownSet``s with Champions stats (Skill Points on the EVs line).

    Formes a member can turn into during battle get their own entries, keyed by the ID
    poke-env reports after the change: the Mega forme of a member holding its Mega Stone
    (``salamencemega``; the Mega's stats, types, and ability) and battle-only formes
    (``mimikyubusted``; that forme's stats and types, the member's ability).
    """
    return team_from_text(Path(path).read_text(encoding="utf-8"), dex)


def team_from_text(text: str, dex: Pokedex | None = None) -> KnownTeam:
    """``load_team`` for Showdown export text (what the harness passes to a bot)."""
    dex = dex or load_pokedex()
    sets, formes, megas = {}, {}, {}
    for member in parse_team(text):
        species = dex[member["name"]]
        sets[species.id] = known_set(species, member)
        mega = mega_forme(species, member["item"], dex)
        if mega is not None:
            formes[mega.id] = known_set(mega, member, mega.abilities[0])
            megas[species.id] = mega.id
        for forme in battle_formes(species, dex):
            formes[forme.id] = known_set(forme, member)
    return KnownTeam(sets, formes, megas)


def _mon_state(mon: Any, revealed: bool = True) -> dict[str, Any]:
    status = getattr(mon, "status", None)
    return {
        "species": mon.species,
        "hp": float(mon.current_hp_fraction) if revealed else 1.0,
        "fainted": bool(mon.fainted),
        "active": bool(getattr(mon, "active", False)),
        "status": status.name.lower() if status is not None else None,
        "boosts": {k: int(v) for k, v in getattr(mon, "boosts", {}).items()},
        "item": getattr(mon, "item", None) or None,
        "revealed": revealed,
        # own Pokémon: the full moveset; opponent's: only the moves seen so far
        "moves": sorted(getattr(mon, "moves", {}) or {}),
    }


def base_id(species: str) -> str:
    """Showdown ID of a species' base form (``salamencemega`` -> ``salamence``), so a
    Mega Evolved Pokémon matches its team-preview entry. Unknown IDs map to themselves."""
    dex = _pokedex()
    return to_id(dex[species].base_species) if species in dex else species


_DEX: Pokedex | None = None


def _pokedex() -> Pokedex:
    global _DEX
    if _DEX is None:
        _DEX = load_pokedex()
    return _DEX


def snapshot(battle: Any) -> dict[str, Any]:
    """The decision-time state of a battle as a JSON-serialisable dict.

    Opponent Pokémon seen only at team preview are included at full HP and alive, with
    ``revealed`` False. In bring-N-of-M formats ``picked_size`` is N: only the own
    Pokémon brought to the battle are included, and at most N of the opponent's listed
    Pokémon (revealed or not) are actually in the battle.
    """
    picked = getattr(battle, "max_team_size", None)
    mons = list(battle.team.values())
    if picked and picked < len(mons) and any(m.selected_in_teampreview for m in mons):
        mons = [m for m in mons if m.selected_in_teampreview]
    own = [_mon_state(mon) for mon in mons]
    opp = [_mon_state(mon) for mon in battle.opponent_team.values()]
    seen = {base_id(m["species"]) for m in opp}
    for mon in getattr(battle, "teampreview_opponent_team", ()) or ():
        if base_id(mon.species) not in seen:
            opp.append(_mon_state(mon, revealed=False))
            seen.add(base_id(mon.species))
    fields = [f.name.lower().replace("_", "") for f in getattr(battle, "fields", {})]
    weather = [w.name.lower() for w in getattr(battle, "weather", {})]
    return {
        "own": own,
        "opp": opp,
        "picked_size": picked if picked and picked < len(battle.team) else None,
        "weather": weather[0] if weather else None,
        "terrain": next((f for f in fields if f.endswith("terrain")), None),
        "trick_room": "trickroom" in fields,
        "own_tailwind": any(
            s.name == "TAILWIND" for s in getattr(battle, "side_conditions", {})
        ),
        "opp_tailwind": any(
            s.name == "TAILWIND" for s in getattr(battle, "opponent_side_conditions", {})
        ),
        # side conditions -> layers (Spikes, Toxic Spikes) or the turn they started
        "own_side": _side(getattr(battle, "side_conditions", {})),
        "opp_side": _side(getattr(battle, "opponent_side_conditions", {})),
    }


def _side(conditions: Any) -> dict[str, int]:
    return {c.name.lower(): int(v) for c, v in (conditions or {}).items()}


def state_json(battle: Any) -> str:
    return json.dumps(snapshot(battle), separators=(",", ":"))


def active(mons: list[dict[str, Any]], alive: bool = True) -> dict[str, Any] | None:
    """A side's active Pokémon in a snapshot (None if there is none, or if it fainted and
    ``alive``)."""
    for mon in mons:
        if mon["active"] and not (alive and mon["fainted"]):
            return mon
    return None


def seen_opponents(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The opponent's Pokémon seen in battle (in bring-N-of-M, the others in a snapshot
    are only known from team preview)."""
    return [m for m in state["opp"] if m.get("revealed", True)]


def unseen_count(state: dict[str, Any]) -> int:
    """How many brought opponent Pokémon have not been seen yet (``picked_size`` minus
    the seen ones; 0 when the whole team is brought)."""
    return max(0, (state.get("picked_size") or len(state["own"])) - len(seen_opponents(state)))


def active_speed(
    mon: dict[str, Any], known: KnownSet, state: dict[str, Any], tailwind: bool
) -> int:
    """Effective Speed of an active Pokémon in a snapshot, using its known set's stats."""
    speed_state = SpeedState(
        spe=known.stats["spe"],
        boost=mon["boosts"].get("spe", 0),
        item=mon["item"] if mon["item"] not in (None, "unknown_item") else known.item,
        ability=known.ability,
        status=mon["status"],
        tailwind=tailwind,
    )
    field_state = Field(weather=state["weather"], terrain=state["terrain"])
    return effective_speed(speed_state, field_state)


def feature_names(own_team: KnownTeam, opp_team: KnownTeam) -> list[str]:
    return (
        ["hp_diff", "faster"]
        + [f"own_alive_{s}" for s in own_team.species]
        + [f"opp_alive_{s}" for s in opp_team.species]
    )


def featurize(
    state: dict[str, Any] | str, own_team: KnownTeam, opp_team: KnownTeam
) -> dict[str, float]:
    """Win-model features of a snapshot (or its JSON), from the deciding side's view."""
    if isinstance(state, str):
        state = json.loads(state)
    own = {m["species"]: m for m in state["own"]}
    opp = {m["species"]: m for m in state["opp"]}

    def hp(mon: dict[str, Any] | None) -> float:
        return 0.0 if mon is None or mon["fainted"] else mon["hp"]

    features: dict[str, float] = {
        # members never seen (no team preview) count as alive at full HP
        "hp_diff": sum(hp(own.get(s, _FULL)) for s in own_team.species)
        - sum(hp(opp.get(s, _FULL)) for s in opp_team.species),
        "faster": 0.0,
    }
    mine, theirs = active(state["own"]), active(state["opp"])
    if mine is not None and theirs is not None:
        my_speed = active_speed(mine, own_team.sets[mine["species"]], state,
                                state["own_tailwind"])
        their_speed = active_speed(theirs, opp_team.sets[theirs["species"]], state,
                                   state["opp_tailwind"])
        if state["trick_room"]:
            my_speed, their_speed = -my_speed, -their_speed
        features["faster"] = float(my_speed > their_speed)
    for s in own_team.species:
        features[f"own_alive_{s}"] = float(not own.get(s, _FULL)["fainted"])
    for s in opp_team.species:
        features[f"opp_alive_{s}"] = float(not opp.get(s, _FULL)["fainted"])
    return features


_FULL = {"hp": 1.0, "fainted": False}


# --------------------------------------------------------------------------------------
# Team-independent features (bring-3-of-6 with hidden opponent sets)
# --------------------------------------------------------------------------------------

#: (entry set, P(entry), [(moveset, P(moveset | entry))]): one usage entry of a belief
_Group = tuple[KnownSet, float, list[tuple[tuple[str, ...], float]]]

#: Feature names of ``GenericFeaturizer``; the same for every pair of teams.
#: Team matchup scores (``GenericFeaturizer.strength``), part of both feature sets:
#: summed over every alive pair, then the same four for the two actives only.
STRENGTH_FEATURES = [
    "own_offense", "own_defense", "opp_offense", "opp_defense",
    "active_own_offense", "active_own_defense", "active_opp_offense", "active_opp_defense",
]

GENERIC_FEATURES = [
    "hp_diff", "alive_diff", "own_active_hp", "opp_active_hp", "faster",
    "own_best_dmg", "opp_best_dmg", *STRENGTH_FEATURES,
]


class GenericFeaturizer:
    """Win-model features that do not depend on which Pokémon are on either team.

    From the deciding side's point of view, with the opponent's unknown sets replaced by
    the posterior of ``sim.beliefs.set_posterior`` (usage priors + revealed moves):

    - ``hp_diff``: own HP fractions minus the opponent's, counting each of their
      brought-but-unseen Pokémon (``picked_size`` minus those seen) at full HP
    - ``alive_diff``: Pokémon left on each side, counted the same way
    - ``own_active_hp`` / ``opp_active_hp``: the actives' HP fractions (0 if fainted)
    - ``faster``: P(own active is strictly faster) over the opponent's possible sets
    - ``own_best_dmg``: expected damage (fraction of max HP, capped at 1) of the own
      active's best move against the opponent's active, averaged over its sets
    - ``opp_best_dmg``: the same for the opponent's best move against the own active,
      averaged over its posterior movesets
    - ``own_offense`` / ``own_defense`` / ``opp_offense`` / ``opp_defense``: whole-team
      type and speed matchup scores, and ``active_*`` the same for the two actives
      (``strength``)

    The last three are 0 unless both actives are on the field. Damage is
    ``calc.damage``'s expected value (rolls, crits, accuracy, boosts, burn), so it
    shares that calculator's approximations, and moves poke-env's gen 9 data does not
    know deal 0.
    """

    def __init__(self, priors: Any) -> None:
        self.priors = priors  #: sim.beliefs.SetPriors
        self._damage: dict[tuple, float] = {}
        self._posteriors: dict[tuple, list[_Group]] = {}
        self._pairs: dict[tuple, tuple[float, float, float]] = {}
        self._strengths: dict[tuple, tuple[float, float, float, float]] = {}
        self._effective: dict[tuple, bool] = {}

    def __call__(self, state: dict[str, Any] | str, own_team: KnownTeam) -> dict[str, float]:
        if isinstance(state, str):
            state = json.loads(state)
        mine, theirs = active(state["own"]), active(state["opp"])
        hp_diff, alive_diff = self.counts(state)
        features = {
            "hp_diff": hp_diff,
            "alive_diff": alive_diff,
            "own_active_hp": mine["hp"] if mine else 0.0,
            "opp_active_hp": theirs["hp"] if theirs else 0.0,
            "faster": 0.0,
            "own_best_dmg": 0.0,
            "opp_best_dmg": 0.0,
        }
        if mine is not None and theirs is not None:
            features.update(self.matchup(mine, theirs, state, own_team))
        features.update(self.strength(state, own_team))
        return features

    def strength(self, state: dict[str, Any], own_team: KnownTeam) -> dict[str, float]:
        """Team matchup scores, summed over every (own alive Pokémon, opponent Pokémon)
        pair. The opponent's Pokémon are its alive revealed ones (weight 1) and its
        unrevealed preview members, each weighted by the chance it was brought
        (brought-but-unseen / unrevealed). Opponent sets come from the belief, so its
        counts are expectations.

        - offense, for an attacker A against a defender D: +1 per damaging move of A
          that is super effective on D (``calc.damage.type_multiplier``, so Levitate
          counts as a Ground immunity), +1 if A is faster (effective Speed; Trick Room
          reverses it; ties are not faster), and +1 more if A is faster *and* has a
          super-effective move.
        - defense, for a defender D against an attacker A, by type only: for each type
          of D and each type of A, +1 if D's type resists (or is immune to) A's type and
          -1 if it is weak to it; plus +1 if D resists all of A's types overall.

        ``own_*`` scores our Pokémon as attackers/defenders against the opponent's;
        ``opp_*`` is the same from the opponent's side. They depend on which Pokémon are
        alive, not on HP.

        ``active_*`` are the same four scores for the two actives alone (0 unless both are
        on the field). Unlike the team sums they change when either side switches, so a
        depth-1 search can use them to tell a good switch-in from a bad one.
        """
        own = [m for m in state["own"] if not m["fainted"]]
        seen = seen_opponents(state)
        pool = [m for m in state["opp"] if not m.get("revealed", True)]
        n_unseen = unseen_count(state)
        opponents = [(m, 1.0, self._groups(m["species"], frozenset(m.get("moves", ()))))
                     for m in seen if not m["fainted"]]
        if pool and n_unseen:
            weight = min(1.0, n_unseen / len(pool))
            opponents += [(m, weight, self._groups(m["species"], frozenset()))
                          for m in pool]
        totals = dict.fromkeys(STRENGTH_FEATURES, 0.0)
        team_names, active_names = STRENGTH_FEATURES[:4], STRENGTH_FEATURES[4:]
        for mine in own:
            mine_groups = self._own_groups(own_team, mine)
            for theirs, weight, groups in opponents:
                scores = self._strength_pair(mine, mine_groups, theirs, groups, state)
                for name, value in zip(team_names, scores, strict=True):
                    totals[name] += weight * value
        mine, theirs = active(state["own"]), active(state["opp"])
        if mine is not None and theirs is not None:
            scores = self._strength_pair(
                mine, self._own_groups(own_team, mine), theirs,
                self._groups(theirs["species"], frozenset(theirs.get("moves", ()))), state)
            for name, value in zip(active_names, scores, strict=True):
                totals[name] = value
        return totals

    def _strength_pair(self, mine: dict[str, Any], mine_groups: tuple[tuple, list[_Group]],
                       theirs: dict[str, Any], their_groups: tuple[tuple, list[_Group]],
                       state: dict[str, Any]) -> tuple[float, float, float, float]:
        key = ("strength", mine_groups[0], _mon_key(mine), their_groups[0],
               _mon_key(theirs), state["trick_room"], state["own_tailwind"],
               state["opp_tailwind"], state["weather"], state["terrain"])
        if key in self._strengths:
            return self._strengths[key]
        own_off = own_def = opp_off = opp_def = 0.0
        for k, p, k_sets in mine_groups[1]:
            my_speed = active_speed(mine, k, state, state["own_tailwind"])
            for e, q, e_sets in their_groups[1]:
                their_speed = active_speed(theirs, e, state, state["opp_tailwind"])
                if state["trick_room"]:
                    i_faster, they_faster = my_speed < their_speed, their_speed < my_speed
                else:
                    i_faster, they_faster = my_speed > their_speed, their_speed > my_speed
                w = p * q
                own_off += w * self._offense(k_sets, e, i_faster)
                opp_off += w * self._offense(e_sets, k, they_faster)
                own_def += w * _type_defense(k.types, e.types)
                opp_def += w * _type_defense(e.types, k.types)
        result = (own_off, own_def, opp_off, opp_def)
        self._strengths[key] = result
        return result

    def _offense(self, movesets: list[tuple[tuple[str, ...], float]], defender: KnownSet,
                 faster: bool) -> float:
        """E over movesets of (#super-effective moves + faster + faster and has one)."""
        total = 0.0
        for moves, q in movesets:
            n = sum(self._super_effective(m, defender) for m in moves)
            total += q * (n + faster + (faster and n > 0))
        return total

    def _super_effective(self, move_id: str, defender: KnownSet) -> bool:
        key = (move_id, defender.types, defender.ability)
        if key not in self._effective:
            from champions.calc.damage import Combatant, is_damaging, type_multiplier

            move = _move(move_id)
            damaging = move is not None and is_damaging(move)
            self._effective[key] = bool(damaging and type_multiplier(
                move, Combatant(defender.stats, defender.types, {}, defender.ability)) > 1)
        return self._effective[key]

    def matchup(self, mine: dict[str, Any], theirs: dict[str, Any], state: dict[str, Any],
                own_team: KnownTeam) -> dict[str, float]:
        """``faster``, ``own_best_dmg``, ``opp_best_dmg`` for the two actives (cached)."""
        dealt, taken, faster = self._pair(
            mine, self._own_groups(own_team, mine), theirs,
            self._groups(theirs["species"], frozenset(theirs.get("moves", ()))), state,
            (state["own_tailwind"], state["opp_tailwind"]))
        return {"faster": faster, "own_best_dmg": dealt, "opp_best_dmg": taken}

    def counts(self, state: dict[str, Any]) -> tuple[float, float]:
        """(``hp_diff``, ``alive_diff``), counting unseen brought opponents at full HP."""
        own = state["own"]
        seen = seen_opponents(state)
        unseen = unseen_count(state)
        hp = sum(0.0 if m["fainted"] else m["hp"] for m in own) - sum(
            0.0 if m["fainted"] else m["hp"] for m in seen) - unseen
        alive = sum(not m["fainted"] for m in own) - sum(
            not m["fainted"] for m in seen) - unseen
        return hp, alive

    @staticmethod
    def _own_groups(own_team: KnownTeam, mon: dict[str, Any]) -> tuple[tuple, list[_Group]]:
        known = own_team.get(mon["species"])
        return ("own", _set_key(known), known.moves), [(known, 1.0, [(known.moves, 1.0)])]

    # ------------------------------------------------------------------ matchups
    # A belief is a list of groups (entry set, P(entry), [(moveset, P(moveset | entry))]):
    # stats, types and ability depend only on the entry, so damage *to* a Pokémon and
    # its Speed are computed once per entry, and only the max over each moveset loops.
    def _groups(self, species: str, revealed: frozenset[str]) -> tuple[tuple, list[_Group]]:
        from champions.sim.beliefs import set_posterior

        key = ("opp", species, revealed)
        if key not in self._posteriors:
            groups: dict[tuple, _Group] = {}
            for h in set_posterior(species, revealed, self.priors):
                k = _set_key(h.known)
                if k not in groups:
                    groups[k] = (h.known, 0.0, [])
                known, p, sets = groups[k]
                groups[k] = (known, p + h.probability, [*sets, (h.known.moves, h.probability)])
            self._posteriors[key] = [(known, p, [(ms, q / p) for ms, q in sets])
                                     for known, p, sets in groups.values()]
        return key, self._posteriors[key]

    def _unseen_groups(self, pool: list[dict[str, Any]]) -> tuple[tuple, list[_Group]]:
        """Mixture over the unrevealed preview members, each equally likely."""
        species = tuple(sorted(m["species"] for m in pool))
        key = ("unseen", species)
        if key not in self._posteriors:
            self._posteriors[key] = [
                (known, p / len(species), sets)
                for s in species for known, p, sets in self._groups(s, frozenset())[1]]
        return key, self._posteriors[key]

    def _pair(self, mon: dict[str, Any], hyps: tuple[tuple, list[_Group]],
              enemy: dict[str, Any], enemy_hyps: tuple[tuple, list[_Group]],
              state: dict[str, Any], tailwinds: tuple[bool, bool]) -> tuple[float, float, float]:
        """(expected best damage dealt, taken, P(faster)) of ``mon`` vs ``enemy``."""
        key = (hyps[0], _mon_key(mon), enemy_hyps[0], _mon_key(enemy), state["weather"],
               state["terrain"], state["trick_room"], tailwinds)
        if key in self._pairs:
            return self._pairs[key]
        dealt = taken = faster = 0.0
        for k, p, k_sets in hyps[1]:
            speed = active_speed(mon, k, state, tailwinds[0])
            for e, q, e_sets in enemy_hyps[1]:
                w = p * q
                dealt += w * self._best(k, mon, k_sets, e, enemy)
                taken += w * self._best(e, enemy, e_sets, k, mon)
                their = active_speed(enemy, e, state, tailwinds[1])
                faster += w * (speed < their if state["trick_room"] else speed > their)
        self._pairs[key] = (dealt, taken, faster)
        return dealt, taken, faster

    def _best(self, attacker: KnownSet, atk_mon: dict[str, Any],
              movesets: list[tuple[tuple[str, ...], float]], defender: KnownSet,
              def_mon: dict[str, Any]) -> float:
        """E over movesets of the best move's expected damage."""
        damage = {m: self._expected_damage(m, attacker, atk_mon, defender, def_mon)
                  for m in {m for moves, _ in movesets for m in moves}}
        return sum(q * max((damage[m] for m in moves), default=0.0) for moves, q in movesets)

    def _expected_damage(self, move_id: str, attacker: KnownSet, atk_mon: dict[str, Any],
                         defender: KnownSet, def_mon: dict[str, Any]) -> float:
        key = (move_id, _set_key(attacker), _mon_key(atk_mon), _set_key(defender),
               _mon_key(def_mon))
        if key not in self._damage:
            from champions.calc.damage import Combatant, damage_distribution

            move = _move(move_id)
            if move is None:
                self._damage[key] = 0.0
            else:
                dist = damage_distribution(
                    move,
                    Combatant(attacker.stats, attacker.types, atk_mon["boosts"],
                              attacker.ability, atk_mon["status"]),
                    Combatant(defender.stats, defender.types, def_mon["boosts"],
                              defender.ability, def_mon["status"]),
                )
                self._damage[key] = sum(min(f, 1.0) * p for f, p in dist.items())
        return self._damage[key]


_SET_KEYS: dict[int, tuple[KnownSet, tuple]] = {}


@lru_cache(maxsize=4096)
def _type_defense(defender: tuple[str, ...], attacker: tuple[str, ...]) -> float:
    """+1 per (defender type, attacker type) resisted, -1 per weakness, +1 if the
    defender resists every attacker type (types only; see ``strength``)."""
    from poke_env.battle import PokemonType

    from champions.calc.damage import _TYPE_CHART

    def eff(att: str, defending: tuple[str, ...]) -> float:
        types = [PokemonType.from_name(t) for t in defending]
        return PokemonType.from_name(att).damage_multiplier(
            types[0], types[1] if len(types) > 1 else None, type_chart=_TYPE_CHART)

    score = 0.0
    for d in defender:
        for a in attacker:
            m = eff(a, (d,))
            score += 1.0 if m < 1 else -1.0 if m > 1 else 0.0
    if attacker and all(eff(a, defender) < 1 for a in attacker):
        score += 1.0
    return score


def _set_key(known: KnownSet) -> tuple:
    """Hashable identity of a set's stats/types/ability (memoised by object; the set is
    kept alive in the memo so its id cannot be reused)."""
    hit = _SET_KEYS.get(id(known))
    if hit is None or hit[0] is not known:
        hit = (known, (known.species, known.nature, known.ability, known.types,
                       tuple(sorted(known.stats.items()))))
        _SET_KEYS[id(known)] = hit
    return hit[1]


def _mon_key(mon: dict[str, Any]) -> tuple:
    return (mon["species"], mon["status"], tuple(sorted(mon["boosts"].items())), mon["item"])


_MOVES: dict[str, Any] = {}


def _move(move_id: str) -> Any:
    """poke-env gen 9 ``Move``, or None if poke-env does not know it."""
    if move_id not in _MOVES:
        from poke_env.battle import Move

        try:
            move = Move(move_id, gen=9)
            move.base_power  # noqa: B018 - raises ValueError for unknown moves
            _MOVES[move_id] = move
        except (KeyError, ValueError):
            _MOVES[move_id] = None
    return _MOVES[move_id]


# --------------------------------------------------------------------------------------
# Wide team-independent features (per-slot), for the neural value function
# --------------------------------------------------------------------------------------

_SLOTS = ("active", "bench1", "bench2")
_STATUSES = ("brn", "par", "slp", "psn", "frz")
_SLOT_FIELDS = ("present", "hp", "alive", "seen", *_STATUSES, "dmg_dealt", "dmg_taken",
                "p_faster")
_BOOSTS = ("atk", "def", "spa", "spd", "spe")
_WEATHERS = {"sun": ("sunnyday", "desolateland"), "rain": ("raindance", "primordialsea"),
             "sand": ("sandstorm",), "snow": ("snowscape", "snow", "hail")}
#: side condition -> layers that count as "full" (1 for on/off conditions)
_SIDE = {"stealth_rock": 1, "spikes": 3, "toxic_spikes": 2, "sticky_web": 1,
         "reflect": 1, "light_screen": 1, "aurora_veil": 1}

#: Feature names of ``WideFeaturizer`` (115), the same for every pair of teams.
WIDE_FEATURES = (
    ["hp_diff", "alive_diff"]
    + [f"{side}_{slot}_{f}" for side in ("own", "opp") for slot in _SLOTS
       for f in _SLOT_FIELDS]
    + [f"{side}_boost_{b}" for side in ("own", "opp") for b in _BOOSTS]
    + ["trick_room", "own_tailwind", "opp_tailwind", *(f"weather_{w}" for w in _WEATHERS),
       "own_mega_used", "opp_mega_used"]
    + [f"{side}_{c}" for side in ("own", "opp") for c in _SIDE]
    + STRENGTH_FEATURES
)


class WideFeaturizer(GenericFeaturizer):
    """Per-slot features for the neural value function (``WIDE_FEATURES``).

    Each side has three slots: the active Pokémon (even if it has just fainted) and two
    bench slots, ordered alive-first then by HP so that the same situation always gives
    the same vector. The opponent's brought-but-unseen Pokémon (``picked_size`` minus
    those seen) fill bench slots with ``seen`` = 0, full HP, and matchups averaged over
    the unrevealed team-preview members (each equally likely to have been brought).

    Per slot: ``present``, ``hp``, ``alive``, ``seen``, a status one-hot (toxic counts
    as ``psn``), and against the **opposing active** (0 if either has fainted):
    ``dmg_dealt`` / ``dmg_taken`` (expected best damage as a fraction of max HP, capped
    at 1, as in ``GenericFeaturizer``, over the opponent-set posterior) and
    ``p_faster``. Plus both actives' stat stages (/6), Trick Room, Tailwinds, weather,
    whether each side has Mega Evolved, and each side's hazards and screens
    (``own_side`` / ``opp_side`` in the snapshot; absent in older logs, so 0), and the
    team matchup scores of ``GenericFeaturizer.strength``.

    Given which actives are alive, every feature is affine in the two actives' HP (only
    ``hp_diff`` and the active slots' ``hp`` move), which the search agent relies on to
    score successor states cheaply.
    """

    def __call__(self, state: dict[str, Any] | str, own_team: KnownTeam) -> dict[str, float]:
        if isinstance(state, str):
            state = json.loads(state)
        f: dict[str, float] = dict.fromkeys(WIDE_FEATURES, 0.0)
        f["hp_diff"], f["alive_diff"] = self.counts(state)

        own, opp = state["own"], state["opp"]
        seen = seen_opponents(state)
        unseen_pool = [m for m in opp if not m.get("revealed", True)]
        n_unseen = unseen_count(state)
        own_slots = _slots(own)
        opp_slots = _slots(seen)
        for i in [i for i in (1, 2) if opp_slots[i] is None][:n_unseen]:
            opp_slots[i] = {"species": None, "hp": 1.0, "fainted": False, "status": None,
                            "boosts": {}, "item": None, "unseen": True}

        own_active = own_slots[0] if own_slots[0] and not own_slots[0]["fainted"] else None
        opp_active = opp_slots[0] if opp_slots[0] and not opp_slots[0]["fainted"] else None

        def own_hyps(mon: dict[str, Any]) -> tuple[tuple, list[_Group]]:
            return self._own_groups(own_team, mon)

        def opp_hyps(mon: dict[str, Any]) -> tuple[tuple, list[_Group]]:
            if mon.get("unseen"):
                return self._unseen_groups(unseen_pool)
            return self._groups(mon["species"], frozenset(mon.get("moves", ())))

        sides = (
            ("own", own_slots, own_hyps, opp_active, opp_hyps,
             (state["own_tailwind"], state["opp_tailwind"])),
            ("opp", opp_slots, opp_hyps, own_active, own_hyps,
             (state["opp_tailwind"], state["own_tailwind"])),
        )
        for side, slots, hyps, enemy, enemy_hyps, tailwinds in sides:
            for slot, mon in zip(_SLOTS, slots, strict=True):
                if mon is None:
                    continue
                p = f"{side}_{slot}_"
                alive = not mon["fainted"]
                f[p + "present"] = 1.0
                f[p + "hp"] = mon["hp"] if alive else 0.0
                f[p + "alive"] = float(alive)
                f[p + "seen"] = 0.0 if mon.get("unseen") else 1.0
                status = "psn" if mon["status"] == "tox" else mon["status"]
                if status in _STATUSES:
                    f[p + status] = 1.0
                if alive and enemy is not None:
                    dealt, taken, faster = self._pair(mon, hyps(mon), enemy,
                                                      enemy_hyps(enemy), state, tailwinds)
                    f[p + "dmg_dealt"], f[p + "dmg_taken"] = dealt, taken
                    f[p + "p_faster"] = faster
        for side, active in (("own", own_slots[0]), ("opp", opp_slots[0])):
            if active is not None and not active["fainted"]:
                for b in _BOOSTS:
                    f[f"{side}_boost_{b}"] = active["boosts"].get(b, 0) / 6
        f["trick_room"] = float(state["trick_room"])
        f["own_tailwind"] = float(state["own_tailwind"])
        f["opp_tailwind"] = float(state["opp_tailwind"])
        for name, ids in _WEATHERS.items():
            f[f"weather_{name}"] = float(state["weather"] in ids)
        f["own_mega_used"] = float(any(_is_mega(m["species"]) for m in own))
        f["opp_mega_used"] = float(any(_is_mega(m["species"]) for m in seen))
        for side in ("own", "opp"):
            conditions = state.get(f"{side}_side") or {}
            for c, full in _SIDE.items():
                if c in conditions:
                    f[f"{side}_{c}"] = min(conditions[c], full) / full if full > 1 else 1.0
        f.update(self.strength(state, own_team))
        return f



def _slots(mons: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """[active, bench1, bench2]: bench alive-first, then by HP (descending)."""
    active = next((m for m in mons if m["active"]), None)
    bench = sorted((m for m in mons if m is not active),
                   key=lambda m: (m["fainted"], -m["hp"], m["species"]))
    slots: list[dict[str, Any] | None] = [active, *bench[:2]]
    return slots + [None] * (3 - len(slots))


def _is_mega(species: str) -> bool:
    dex = _pokedex()
    return species in dex and bool(dex[species].required_item)
