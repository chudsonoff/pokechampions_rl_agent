"""Beliefs about the opponent's hidden sets, from usage priors plus what has been revealed.

Bring-3-of-6 battles (``gen9championsbssregmc``) show both full teams at team preview,
so the opponent's **species** are known; hidden are which 3 were brought and each
Pokémon's set.

- **Which were brought:** bots pick their 3 uniformly at random (``BaseBot.teampreview``),
  so every not-yet-seen preview member is equally likely to be in the battle; the
  features only need how many unseen ones are (``picked_size`` minus those seen).
- **Which set (usage entry):** a species can match several usage entries (``Salamence``
  and ``Salamence-Mega`` both appear as Salamence until Mega Evolution), weighted by
  usage. A Mega forme matches only its Mega entry; a battle-only forme (Mimikyu-Busted)
  matches its base species' entries, with that forme's stats. Spread, ability and item are each
  entry's most-used ones (``data.priors``).
- **Which moves:** P(moveset | entry) is the sampler's model (``data.teams.sample_moves``):
  4 moves drawn one at a time, proportional to usage %, without replacement, from the
  entry's top-N candidates. A revealed move conditions the posterior on sets containing
  it (its probability becomes 1); a revealed move outside the candidates is kept as
  certain and the remaining slots are filled from the candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

from champions.data.pokedex import Pokedex, load_pokedex
from champions.data.priors import read_priors
from champions.sim.features import KnownSet, battle_formes, known_set, mega_forme

Moveset = tuple[str, ...]


def sequential_probability(chosen: tuple[str, ...], weights: dict[str, float]) -> float:
    """P(drawing exactly the set ``chosen``) when drawing ``len(chosen)`` moves one at a
    time, each with probability proportional to its weight among those not yet drawn."""
    total = sum(weights.values())
    p = 0.0
    for order in permutations(chosen):
        remaining, q = total, 1.0
        for move in order:
            q *= weights[move] / remaining
            remaining -= weights[move]
        p += q
    return p


@lru_cache(maxsize=65536)
def moveset_posterior(
    options: tuple[tuple[str, float], ...], revealed: frozenset[str], k: int = 4,
    status: frozenset[str] | None = None,
) -> tuple[tuple[Moveset, float], ...]:
    """``((moveset, probability), ...)`` given the revealed moves, most likely first.

    With ``status`` (the status moves among the options), sets made only of status moves
    are excluded, matching ``data.teams.sample_moves``'s "at least one attack" rule.
    """
    weights = {m: w for m, w in options if w > 0}
    outside = tuple(sorted(revealed - set(weights)))
    inside = revealed & set(weights)
    slots = min(k - len(outside), len(weights))
    if slots <= len(inside):
        return ((tuple(sorted(revealed)), 1.0),)
    free = sorted(set(weights) - inside)
    sets = []
    for extra in combinations(free, slots - len(inside)):
        chosen = tuple(sorted(inside | set(extra)))
        sets.append((tuple(sorted(chosen + outside)), sequential_probability(chosen, weights)))
    if status is not None:
        attacking = [(s, p) for s, p in sets if any(m not in status for m in s)]
        sets = attacking or sets
    total = sum(p for _, p in sets)
    return tuple(sorted(((s, p / total) for s, p in sets), key=lambda sp: -sp[1]))


@dataclass(frozen=True)
class EntryPrior:
    """One usage entry: its battle formes' sets (no moves) and candidate moves."""

    entry: str
    weight: float
    base: KnownSet  #: the forme seen before any Mega Evolution
    mega: KnownSet | None  #: the Mega forme, for a Mega entry
    moves: tuple[tuple[str, float], ...]
    #: battle-only formes of the base (Mimikyu-Busted), with the entry's spread
    formes: tuple[KnownSet, ...] = ()
    #: status moves among the candidates (None: priors written before this rule)
    status: frozenset[str] | None = None


class SetPriors:
    """Usage-entry priors (``data.priors`` records) indexed by battle species ID."""

    def __init__(self, entries: list[EntryPrior]) -> None:
        self.entries = entries
        self._by_species: dict[str, list[tuple[EntryPrior, KnownSet]]] = {}
        for e in entries:
            for known in (e.base, e.mega, *e.formes):
                if known is not None:
                    self._by_species.setdefault(known.species, []).append((e, known))

    @classmethod
    def load(cls, path: str | Path, dex: Pokedex | None = None) -> SetPriors:
        dex = dex or load_pokedex()
        entries = []
        for r in read_priors(path)["entries"]:
            member = {"item": r["item"], "ability": r["ability"], "sp": r["sp"],
                      "nature": r["nature"], "moves": []}
            species = dex[r["species"]]
            mega = mega_forme(species, r["item"], dex)
            entries.append(EntryPrior(
                entry=r["entry"],
                weight=r["weight"],
                base=known_set(species, member),
                mega=known_set(mega, member, mega.abilities[0]) if mega else None,
                moves=tuple((m, float(p)) for m, p in r["moves"]),
                formes=tuple(known_set(f, member) for f in battle_formes(species, dex)),
                status=frozenset(r["status_moves"]) if "status_moves" in r else None,
            ))
        return cls(entries)

    def candidates(self, species: str) -> list[tuple[EntryPrior, KnownSet, float]]:
        """``(entry, set of the given forme, P(entry | species))`` for a species ID."""
        matches = self._by_species.get(species, [])
        total = sum(e.weight for e, _ in matches)
        return [(e, s, e.weight / total) for e, s in matches]


@dataclass(frozen=True)
class SetHypothesis:
    """One possible opponent set: stats/types/ability of the current forme + moves."""

    known: KnownSet
    probability: float


def set_posterior(species: str, revealed: frozenset[str], priors: SetPriors,
                  dex: Pokedex | None = None) -> list[SetHypothesis]:
    """Posterior over full sets for one opponent Pokémon, most likely first.

    A species outside the priors (not in the sampled pool) gets a single hypothesis: no
    Skill Points, neutral nature, and only its revealed moves.
    """
    out = []
    for entry, known, p_entry in priors.candidates(species):
        for moves, p_moves in moveset_posterior(entry.moves, revealed, 4, entry.status):
            out.append(SetHypothesis(replace(known, moves=moves), p_entry * p_moves))
    if not out:
        dex = dex or load_pokedex()
        member = {"item": None, "ability": None, "sp": {}, "nature": "Hardy",
                  "moves": sorted(revealed)}
        out = [SetHypothesis(known_set(dex[species], member), 1.0)]
    return sorted(out, key=lambda h: -h.probability)


def revealed_moves(mon: dict[str, Any]) -> frozenset[str]:
    """Moves seen so far for a snapshot Pokémon (older snapshots have no ``moves``)."""
    return frozenset(mon.get("moves", ()))
