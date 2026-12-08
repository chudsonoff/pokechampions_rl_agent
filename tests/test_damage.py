"""Damage calculator (``calc.damage``) on the balance_a team."""

import pytest
from poke_env.battle import Move

from champions.calc.damage import Combatant, damage_distribution, damage_rolls, is_damaging


def combatant(team, species, **boosts):
    known = team.sets[species]
    return Combatant(known.stats, known.types, boosts, known.ability)


def test_damage_rolls_match_the_formula_by_hand(balance_team):
    # Garchomp (182 Atk) Earthquake into Kingambit (140 Def): base = floor(floor(22*100*182
    # /140)/50) + 2 = 59; rolls 50..59, STAB x1.5, then x2 (Steel is weak to Ground).
    rolls = damage_rolls(Move("earthquake", gen=9), combatant(balance_team, "garchomp"),
                         combatant(balance_team, "kingambit"))
    assert len(rolls) == 16 and rolls[0] == 150 and rolls[-1] == 176


def test_levitate_is_immune_to_ground(balance_team):
    dist = damage_distribution(Move("earthquake", gen=9),
                               combatant(balance_team, "garchomp"),
                               combatant(balance_team, "rotomwash"))
    assert dist == {0.0: pytest.approx(1.0)}


def test_distribution_covers_misses_and_crits(balance_team):
    rotom, chomp = combatant(balance_team, "rotomwash"), combatant(balance_team, "garchomp")
    dist = damage_distribution(Move("hydropump", gen=9), rotom, chomp)
    assert sum(dist.values()) == pytest.approx(1.0)
    assert dist[0.0] == pytest.approx(0.2)  # 80% accurate
    assert max(dist) > max(r / 183 for r in damage_rolls(Move("hydropump", gen=9),
                                                         rotom, chomp))


def test_boosts_raise_damage(balance_team):
    chomp = combatant(balance_team, "garchomp")
    plain = damage_rolls(Move("ironhead", gen=9), combatant(balance_team, "kingambit"), chomp)
    boosted = damage_rolls(Move("ironhead", gen=9),
                           combatant(balance_team, "kingambit", atk=2), chomp)
    assert all(b > p for b, p in zip(boosted, plain, strict=True))


def test_status_and_fixed_damage_moves_are_not_damaging():
    assert is_damaging(Move("earthquake", gen=9))
    assert not is_damaging(Move("swordsdance", gen=9))
    assert not is_damaging(Move("seismictoss", gen=9))  # base power 0 in the data
