"""State features (``sim.features``): team files, battle snapshots, the roster features
of one fixed team pairing, and the team-independent ``GenericFeaturizer`` /
``WideFeaturizer`` that use opponent-set beliefs."""

import numpy as np
import pytest

from champions.sim.features import (
    GENERIC_FEATURES,
    WIDE_FEATURES,
    GenericFeaturizer,
    WideFeaturizer,
    feature_names,
    featurize,
    load_team,
    parse_team,
)
from helpers import BALANCE, mon, state

# --------------------------------------------------- team files, snapshots, roster


def test_parse_team_reads_skill_points_nature_and_moves():
    garchomp = parse_team(BALANCE.read_text(encoding="utf-8"))[0]
    assert garchomp["name"] == "Garchomp" and garchomp["item"] == "Choice Scarf"
    assert garchomp["sp"] == {"atk": 32, "spd": 2, "spe": 32}
    assert garchomp["nature"] == "Jolly"
    assert garchomp["moves"] == ["earthquake", "dragonclaw", "rockslide", "firefang"]


def test_load_team_uses_champions_stats(balance_team):
    assert balance_team.species == ["garchomp", "kingambit", "rotomwash"]
    # Garchomp base 102 Spe + 32 SP + 20 = 154, Jolly x1.1 -> 169
    assert balance_team.sets["garchomp"].stats["spe"] == 169
    assert balance_team.sets["rotomwash"].types == ("electric", "water")


def test_features_hp_diff_and_alive_flags(balance_team):
    s = state(
        own=[mon("garchomp", 0.5, active=True), mon("rotomwash", 0.0, fainted=True),
             mon("kingambit", 1.0)],
        opp=[mon("kingambit", 0.25, active=True), mon("garchomp", 1.0)],  # rotom unseen
    )
    f = featurize(s, balance_team, balance_team)
    assert list(f) == feature_names(balance_team, balance_team)
    assert f["hp_diff"] == pytest.approx(1.5 - 2.25)
    assert f["own_alive_rotomwash"] == 0 and f["own_alive_garchomp"] == 1
    assert f["opp_alive_rotomwash"] == 1  # never seen counts as alive


def test_faster_uses_scarf_boosts_paralysis_and_trick_room(balance_team):
    def faster(own_kw, opp_kw, **extra):
        s = state([mon("garchomp", active=True, **own_kw)],
                  [mon("garchomp", active=True, **opp_kw)], **extra)
        return featurize(s, balance_team, balance_team)["faster"]

    assert faster({}, {}) == 0  # identical Speed is not strictly faster
    assert faster({"boosts": {"spe": 1}}, {}) == 1
    assert faster({}, {"status": "par"}) == 1
    assert faster({"boosts": {"spe": 1}}, {}, trick_room=True) == 0
    # a fainted active is never faster
    s = state([mon("garchomp", fainted=True, active=True, boosts={"spe": 6})],
              [mon("kingambit", active=True)])
    assert featurize(s, balance_team, balance_team)["faster"] == 0


def test_snapshot_keeps_brought_pokemon_and_matches_megas_to_preview():
    from types import SimpleNamespace

    from poke_env.battle import Pokemon

    from champions.sim.features import snapshot

    def pk(species, selected=True, moves=()):
        p = Pokemon(gen=9, species=species)
        p._selected_in_teampreview = selected
        for m in moves:
            p._add_move(m)
        return p

    battle = SimpleNamespace(
        team={f"p1: {s}": pk(s, s in ("garchomp", "primarina", "volcarona"))
              for s in ("garchomp", "salamence", "primarina", "gholdengo", "volcarona",
                        "hippowdon")},
        opponent_team={"p2: Salamence": pk("salamencemega", moves=["earthquake"])},
        teampreview_opponent_team=[pk(s) for s in ("salamence", "corviknight", "garchomp")],
        max_team_size=3, fields={}, weather={}, side_conditions={},
        opponent_side_conditions={},
    )
    s = snapshot(battle)
    assert [m["species"] for m in s["own"]] == ["garchomp", "primarina", "volcarona"]
    assert s["picked_size"] == 3
    # the Mega Evolved Salamence is the preview's Salamence, not an extra Pokémon
    assert [(m["species"], m["revealed"]) for m in s["opp"]] == [
        ("salamencemega", True), ("corviknight", False), ("garchomp", False)]
    assert s["opp"][0]["moves"] == ["earthquake"]


def test_load_team_adds_mega_forme_with_mega_stats():
    sampled = BALANCE.parents[1] / "singles_6v6" / "sampled" / "sampled_00.txt"
    team = load_team(sampled)
    assert "salamencemega" not in team.species  # members only
    mega = team.get("salamencemega")
    assert mega.ability == "Aerilate" and mega.stats["def"] > team.get("salamence").stats["def"]


def test_load_team_adds_battle_only_formes(tmp_path):
    path = tmp_path / "mimikyu.txt"
    path.write_text("Mimikyu @ Life Orb\nAbility: Disguise\nLevel: 50\n"
                    "EVs: 32 Atk / 32 Spe\nJolly Nature\n- Play Rough\n", "utf-8")
    team = load_team(path)
    assert team.species == ["mimikyu"]
    busted = team.get("mimikyubusted")
    assert busted.moves == ("playrough",) and busted.ability == "Disguise"
    # same stats for Mimikyu; Aegislash-Blade would differ, so stats come from the forme
    assert busted.stats == team.get("mimikyu").stats


# ------------------------------------------------------ team-independent features


def bstate(own, opp, picked=3):
    """A bring-3-of-6 snapshot (``picked`` Pokémon brought per side)."""
    return state(own, opp, picked_size=picked)


def test_generic_features_count_unseen_brought_pokemon(priors, balance_team):
    s = bstate(
        own=[mon("garchomp", 0.5, active=True), mon("kingambit"),
             mon("rotomwash", 0.0, fainted=True)],
        opp=[mon("salamence", 0.4, active=True, moves=["earthquake"]),
             mon("garchomp", revealed=False), mon("hippowdon", revealed=False),
             mon("corviknight", revealed=False)],
    )
    f = GenericFeaturizer(priors)(s, balance_team)
    assert list(f) == GENERIC_FEATURES
    # own 1.5 HP; opponent 0.4 seen + 2 brought-but-unseen at full HP
    assert f["hp_diff"] == pytest.approx(1.5 - 2.4)
    assert f["alive_diff"] == 2 - 3
    assert (f["own_active_hp"], f["opp_active_hp"]) == (0.5, 0.4)
    assert 0 < f["own_best_dmg"] <= 1 and 0 < f["opp_best_dmg"] <= 1
    # Jolly Scarf Garchomp (169 Spe + Scarf) outspeeds every Salamence set
    assert f["faster"] == pytest.approx(1.0)


def test_generic_features_are_zero_without_both_actives(priors, balance_team):
    s = bstate(own=[mon("garchomp", 0.0, fainted=True, active=True)],
              opp=[mon("garchomp", active=True)], picked=1)
    f = GenericFeaturizer(priors)(s, balance_team)
    assert (f["faster"], f["own_best_dmg"], f["opp_best_dmg"]) == (0, 0, 0)
    assert f["alive_diff"] == -1


def test_revealed_moves_raise_opponent_damage_estimate(priors, balance_team):
    own = [mon("rotomwash", active=True)]
    quiet = bstate(own, [mon("garchomp", active=True, moves=["swordsdance"])], picked=1)
    loud = bstate(own, [mon("garchomp", active=True, moves=["dragonclaw"])], picked=1)
    featurize = GenericFeaturizer(priors)
    # Earthquake does nothing to Levitate Rotom-Wash; Dragon Claw does, and the
    # Swords Dance reveal takes a slot that Dragon Claw might otherwise have had
    assert featurize(loud, balance_team)["opp_best_dmg"] > featurize(quiet, balance_team)["opp_best_dmg"]


def wide_state():
    return bstate(
        own=[mon("garchomp", 0.5, active=True), mon("kingambit", 0.8),
             mon("rotomwash", 0.0, fainted=True)],
        opp=[mon("salamence", 0.4, active=True, moves=["earthquake"]),
             mon("garchomp", revealed=False), mon("hippowdon", revealed=False)],
    )


def test_wide_features_fill_slots_and_unseen_opponents(priors, balance_team):
    s = wide_state()
    s["own"][1]["status"] = "tox"
    s["opp"][0]["boosts"] = {"atk": 2}
    s["own_side"] = {"stealth_rock": 3, "spikes": 2}
    f = WideFeaturizer(priors)(s, balance_team)
    assert list(f) == WIDE_FEATURES and len(WIDE_FEATURES) == 115
    # own bench: alive Kingambit first, then fainted Rotom
    assert (f["own_bench1_hp"], f["own_bench1_psn"], f["own_bench2_alive"]) == (0.8, 1, 0)
    # two brought-but-unseen opponents fill the bench, unseen at full HP
    for slot in ("bench1", "bench2"):
        assert (f[f"opp_{slot}_seen"], f[f"opp_{slot}_hp"]) == (0, 1)
        assert 0 < f[f"opp_{slot}_dmg_dealt"] <= 1  # averaged over Garchomp and Hippowdon
    assert f["opp_bench1_dmg_dealt"] == f["opp_bench2_dmg_dealt"]
    assert f["own_active_dmg_dealt"] == f["opp_active_dmg_taken"] > 0
    assert f["opp_boost_atk"] == pytest.approx(2 / 6)
    assert (f["own_stealth_rock"], f["own_spikes"]) == (1, pytest.approx(2 / 3))
    assert f["hp_diff"] == pytest.approx(1.3 - 2.4)


def test_wide_features_record_megas_and_zero_matchups_after_a_faint(priors, balance_team):
    s = wide_state()
    s["opp"][0].update(species="salamencemega")
    s["own"][0].update(hp=0.0, fainted=True)
    f = WideFeaturizer(priors)(s, balance_team)
    assert f["opp_mega_used"] == 1 and f["own_mega_used"] == 0
    assert f["own_active_alive"] == 0 and f["own_active_dmg_dealt"] == 0
    assert all(f[f"opp_{slot}_dmg_dealt"] == 0 for slot in ("active", "bench1", "bench2"))
    assert f["own_bench1_dmg_dealt"] > 0  # the bench still threatens the opposing active


@pytest.mark.parametrize("cls", [GenericFeaturizer, WideFeaturizer])
def test_features_are_affine_in_the_actives_hp(priors, balance_team, cls):
    """Given which actives are alive, features move linearly with the actives' HP."""
    featurize = cls(priors)

    def vec(me, them):
        s = wide_state()
        s["own"][0]["hp"], s["opp"][0]["hp"] = me, them
        return np.array(list(featurize(s, balance_team).values()))

    base, d_me, d_them = vec(0.5, 0.5), vec(0.9, 0.5) - vec(0.5, 0.5), vec(0.5, 0.7) - vec(
        0.5, 0.5)
    rng = np.random.default_rng(0)
    for me, them in rng.uniform(0.05, 1.0, size=(5, 2)):
        expected = base + d_me * (me - 0.5) / 0.4 + d_them * (them - 0.5) / 0.2
        assert vec(me, them) == pytest.approx(expected)


def test_team_strength_counts_by_hand(priors, balance_team):
    # Jolly Choice Scarf Garchomp: Quake/Claw/Slide/Fang
    opp_moves = ["earthquake", "dragonclaw", "rockslide", "swordsdance"]
    s = bstate([mon("garchomp", active=True)],
              [mon("garchomp", active=True, moves=opp_moves)], picked=1)
    f = GenericFeaturizer(priors)(s, balance_team)
    # ours: Dragon Claw is super effective on Garchomp, Scarf makes us faster -> 1+1+1
    assert f["own_offense"] == pytest.approx(3.0)
    # theirs: Dragon Claw super effective, but slower -> 1
    assert f["opp_offense"] == pytest.approx(1.0)
    # Ground/Dragon vs Ground/Dragon: only Dragon-on-Dragon is a weakness -> -1 each way
    assert (f["own_defense"], f["opp_defense"]) == (pytest.approx(-1.0), pytest.approx(-1.0))
    # Trick Room flips who is faster
    tr = GenericFeaturizer(priors)({**s, "trick_room": True}, balance_team)
    assert (tr["own_offense"], tr["opp_offense"]) == (pytest.approx(1.0), pytest.approx(3.0))
    # one Pokémon each, both active: the active scores equal the team scores
    for k in ("offense", "defense"):
        assert f[f"active_own_{k}"] == f[f"own_{k}"]
        assert f[f"active_opp_{k}"] == f[f"opp_{k}"]


def test_active_strength_follows_the_switch(priors, balance_team):
    """Team sums ignore who is active; the active scores change with a switch."""
    featurize = GenericFeaturizer(priors)
    opp = [mon("garchomp", active=True, moves=["earthquake", "dragonclaw", "rockslide",
                                               "swordsdance"])]
    chomp_in = bstate([mon("garchomp", active=True), mon("rotomwash")], opp, picked=1)
    rotom_in = bstate([mon("garchomp"), mon("rotomwash", active=True)], opp, picked=1)
    a, b = featurize(chomp_in, balance_team), featurize(rotom_in, balance_team)
    for k in ("own_offense", "own_defense", "opp_offense", "opp_defense"):
        assert a[k] == pytest.approx(b[k])
    # Scarf Garchomp: Dragon Claw is super effective and it is faster -> 3; Rotom-Wash
    # has nothing super effective on Garchomp and is slower -> 0
    assert (a["active_own_offense"], b["active_own_offense"]) == (pytest.approx(3.0), 0.0)


def test_team_strength_weights_unseen_preview_members(priors, balance_team):
    featurize = GenericFeaturizer(priors)
    own = [mon("rotomwash", active=True)]
    seen = mon("garchomp", active=True, moves=["earthquake", "dragonclaw", "rockslide",
                                               "swordsdance"])
    alone = featurize(bstate(own, [seen], picked=1), balance_team)
    one_unseen = featurize(bstate(own, [seen, mon("salamence", revealed=False)], picked=2),
                           balance_team)
    assert one_unseen["opp_offense"] > alone["opp_offense"]
    pool = [seen, mon("salamence", revealed=False), mon("kingambit", revealed=False)]
    one_slot = featurize(bstate(own, pool, picked=2), balance_team)  # each brought w.p. 1/2
    two_slots = featurize(bstate(own, pool, picked=3), balance_team)  # both brought
    for key in ("own_offense", "own_defense", "opp_offense", "opp_defense"):
        assert two_slots[key] - alone[key] == pytest.approx(2 * (one_slot[key] - alone[key]))
    # fainted Pokémon drop out
    gone = featurize(bstate([mon("rotomwash", active=True, fainted=True)], [seen], picked=1),
                     balance_team)
    assert all(gone[k] == 0 for k in ("own_offense", "own_defense", "opp_offense",
                                      "opp_defense"))
