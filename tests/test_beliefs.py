"""Opponent-set beliefs (``sim.beliefs``): moveset posteriors from usage, conditioned on
revealed moves, and the per-species set hypotheses."""

from itertools import combinations

import numpy as np
import pytest

from champions.data.teams import sample_moves
from champions.sim.beliefs import (
    SetPriors,
    moveset_posterior,
    sequential_probability,
    set_posterior,
)
from helpers import write_priors

OPTIONS = (("a", 50.0), ("b", 30.0), ("c", 10.0), ("d", 5.0), ("e", 5.0), ("f", 1.0))


def test_sequential_probability_sums_to_one_and_matches_sampling():
    weights = dict(OPTIONS)
    total = sum(sequential_probability(c, weights) for c in combinations(weights, 4))
    assert total == pytest.approx(1.0)
    # two draws from {a: 3, b: 1}: P({a, b}) is 1 whatever the order
    assert sequential_probability(("a", "b"), {"a": 3, "b": 1}) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    draws = [frozenset(sample_moves(list(OPTIONS), rng)) for _ in range(20000)]
    target = frozenset("abcd")
    assert np.mean([d == target for d in draws]) == pytest.approx(
        sequential_probability(tuple(target), weights), abs=0.01)


def test_moveset_posterior_conditions_on_revealed_moves():
    prior = moveset_posterior(OPTIONS, frozenset())
    assert sum(p for _, p in prior) == pytest.approx(1.0)
    assert prior[0][0] in (("a", "b", "c", "d"), ("a", "b", "c", "e"))
    post = moveset_posterior(OPTIONS, frozenset({"f"}))
    assert all("f" in s for s, _ in post)
    assert sum(p for _, p in post) == pytest.approx(1.0)
    # revealing 'f' takes one of the four slots, so every other move is less likely
    p_c = lambda dist: sum(p for s, p in dist if "c" in s)
    assert p_c(post) < p_c(prior)


def test_moveset_posterior_handles_unknown_and_complete_reveals():
    post = moveset_posterior(OPTIONS, frozenset({"zzz"}))
    assert all("zzz" in s and len(s) == 4 for s, _ in post)
    four = frozenset({"a", "c", "f", "zzz"})
    assert moveset_posterior(OPTIONS, four) == ((tuple(sorted(four)), 1.0),)
    short = (("a", 1.0), ("b", 1.0))  # fewer candidates than slots
    assert moveset_posterior(short, frozenset()) == ((("a", "b"), 1.0),)


def test_species_matches_base_and_mega_entries_by_usage(priors):
    hyps = set_posterior("salamence", frozenset(), priors)
    assert sum(h.probability for h in hyps) == pytest.approx(1.0)
    p_mega_entry = sum(h.probability for h in hyps if h.known.item == "Salamencite")
    assert p_mega_entry == pytest.approx(0.75)
    # after Mega Evolution only the Mega entry fits, with the Mega's stats and ability
    mega = set_posterior("salamencemega", frozenset(), priors)
    assert {h.known.ability for h in mega} == {"Aerilate"}
    assert mega[0].known.stats["def"] > hyps[0].known.stats["def"]
    # a move outside an entry's candidates is kept as certain, not ruled out
    out = set_posterior("salamence", frozenset({"uturn"}), priors)
    assert all("uturn" in h.known.moves for h in out)


def test_unknown_species_gets_a_single_neutral_hypothesis(priors):
    (h,) = set_posterior("kingambit", frozenset({"suckerpunch"}), priors)
    assert h.probability == 1.0 and h.known.moves == ("suckerpunch",)


def test_battle_only_forme_matches_its_base_entries(tmp_path):
    path = write_priors(tmp_path / "priors.json", [
        {"entry": "Aegislash", "species": "Aegislash", "weight": 50.0, "item": "Leftovers",
         "ability": "Stance Change", "nature": "Quiet", "sp": {"hp": 32, "spa": 32},
         "moves": [["shadowball", 90], ["kingsshield", 80]]}])
    priors = SetPriors.load(path)
    (shield,) = set_posterior("aegislash", frozenset(), priors)
    (blade,) = set_posterior("aegislashblade", frozenset(), priors)
    assert blade.known.stats["spa"] > shield.known.stats["spa"]  # Blade's offensive stats
    assert blade.known.moves == shield.known.moves == ("kingsshield", "shadowball")


def test_posterior_excludes_all_status_sets_when_told_which_are_status():
    options = (("protect", 90.0), ("yawn", 80.0), ("roar", 70.0), ("rocks", 60.0),
               ("quake", 5.0))
    status = frozenset({"protect", "yawn", "roar", "rocks"})
    unconditioned = dict(moveset_posterior(options, frozenset()))
    assert unconditioned[("protect", "roar", "rocks", "yawn")] > 0.5
    conditioned = moveset_posterior(options, frozenset(), 4, status)
    assert all("quake" in s for s, _ in conditioned)
    assert sum(p for _, p in conditioned) == pytest.approx(1.0)
