"""Offline bot tests: no Showdown server needed (bots are built with start_listening=False)."""

from types import SimpleNamespace

import pytest
from poke_env.battle import Field, Move, Pokemon, PokemonType, SideCondition, Status
from poke_env.player import Player, SingleBattleOrder

from champions.bots import BOT_TYPES, BaseBot, MaxDamageBot, RandomBot, SpeedSwitchBot
from champions.bots.heuristic_damage import heuristic_damage
from champions.bots.speed_switch import StandInAttack, estimated_speed, opponent_attacks


def mon(species: str) -> Pokemon:
    return Pokemon(gen=9, species=species)


def move(move_id: str) -> Move:
    return Move(move_id, gen=9)


def fake_battle(attacker, defender, moves, switches=(), can_mega=False):
    orders = [SingleBattleOrder(s) for s in switches] + [SingleBattleOrder(m) for m in moves]
    return SimpleNamespace(
        active_pokemon=attacker,
        opponent_active_pokemon=defender,
        available_moves=list(moves),
        available_switches=list(switches),
        can_mega_evolve=can_mega,
        valid_orders=orders,
    )


def make(bot_cls, **kwargs):
    return bot_cls(start_listening=False, **kwargs)


def test_bots_are_players():
    for cls in (RandomBot, MaxDamageBot):
        assert issubclass(cls, BaseBot) and issubclass(cls, Player)
    assert RandomBot.name == "random"
    assert MaxDamageBot.name == "max_damage"


def test_heuristic_damage_type_effectiveness_and_stab():
    pikachu, gyarados, garchomp = mon("pikachu"), mon("gyarados"), mon("garchomp")
    # 4x super effective + STAB beats a stronger neutral move
    assert heuristic_damage(move("thunderbolt"), pikachu, gyarados) > heuristic_damage(
        move("hyperbeam"), pikachu, gyarados
    )
    assert heuristic_damage(move("thunderbolt"), pikachu, garchomp) == 0  # immune
    assert heuristic_damage(move("thunderwave"), pikachu, gyarados) == 0  # status


def test_heuristic_damage_uses_matching_attack_stat():
    # Same power/type/accuracy; Garchomp's Atk (130) is higher than its SpA (80), and
    # Blissey's Def (10) is far lower than its SpD (135).
    garchomp, blissey = mon("garchomp"), mon("blissey")
    assert heuristic_damage(move("earthquake"), garchomp, blissey) > heuristic_damage(
        move("earthpower"), garchomp, blissey
    )


def test_max_damage_picks_best_move():
    moves = [move("thunderwave"), move("hyperbeam"), move("thunderbolt")]
    battle = fake_battle(mon("pikachu"), mon("gyarados"), moves, switches=[mon("snorlax")])
    order = make(MaxDamageBot, seed=0).choose_move(battle)
    assert order.order.id == "thunderbolt"
    assert not order.mega


@pytest.mark.parametrize("bot_cls", [MaxDamageBot, SpeedSwitchBot])
@pytest.mark.parametrize("mega", [True, False])
def test_attacking_bots_mega_evolve_unless_disabled(bot_cls, mega):
    # Charizard outspeeds Venusaur, so speed_switch attacks too
    battle = fake_battle(
        mon("charizard"), mon("venusaur"), [move("flamethrower")], can_mega=True
    )
    battle.fields, battle.side_conditions, battle.opponent_side_conditions = {}, {}, {}
    order = make(bot_cls, seed=0, mega=mega).choose_move(battle)
    assert order.order.id == "flamethrower" and order.mega == mega


@pytest.mark.parametrize(
    "moves",
    [[], [move("thunderwave")], [move("thunderbolt")]],
    ids=["forced_switch", "status_only", "all_immune"],
)
def test_max_damage_falls_back_to_legal_order(moves):
    battle = fake_battle(mon("pikachu"), mon("garchomp"), moves, switches=[mon("snorlax")])
    order = make(MaxDamageBot, seed=0).choose_move(battle)
    assert order in battle.valid_orders


def test_random_bot_is_seeded_and_legal():
    moves = [move(m) for m in ("thunderbolt", "hyperbeam", "thunderwave", "surf")]
    battle = fake_battle(mon("pikachu"), mon("gyarados"), moves, switches=[mon("snorlax")])

    def picks(seed):
        bot = make(RandomBot, seed=seed)
        return [bot.choose_move(battle) for _ in range(30)]

    a, b = picks(1), picks(1)
    assert all(x is y for x, y in zip(a, b))
    assert all(o in battle.valid_orders for o in a)
    assert len({id(o) for o in a}) > 1  # actually varies
    assert any(x is not y for x, y in zip(a, picks(2)))


def test_random_bot_with_no_orders_sends_default():
    battle = fake_battle(None, None, [])
    assert make(RandomBot, seed=0).choose_move(battle).message == "/choose default"


def test_epsilon_zero_never_randomizes_and_epsilon_one_always_does():
    attacker, defender = mon("garchomp"), mon("rotomwash")
    battle = fake_battle(attacker, defender, [move("earthquake"), move("dragonclaw")])
    greedy = make(MaxDamageBot, seed=0)
    for _ in range(20):
        greedy.choose_move(battle)
        assert greedy.last_random_action is False
    noisy = make(MaxDamageBot, seed=0, epsilon=1.0)
    for _ in range(20):
        noisy.choose_move(battle)
        assert noisy.last_random_action is True


def test_epsilon_randomizes_about_that_fraction_of_decisions():
    battle = fake_battle(mon("garchomp"), mon("rotomwash"), [move("earthquake")])
    bot = make(MaxDamageBot, seed=1, epsilon=0.3)
    flags = []
    for _ in range(2000):
        bot.choose_move(battle)
        flags.append(bot.last_random_action)
    assert abs(sum(flags) / len(flags) - 0.3) < 0.04


def test_epsilon_must_be_a_probability():
    with pytest.raises(ValueError):
        make(RandomBot, seed=0, epsilon=1.5)


class PreviewBattle(SimpleNamespace):
    @property
    def max_team_size(self):  # as in poke-env: set from the preview request
        return self._max_team_size


def preview_battle(n_team=6, chosen=3):
    team = {f"p1: {s}": mon(s) for s in
            ("garchomp", "salamence", "primarina", "gholdengo", "hippowdon", "volcarona")
            [:n_team]}  # fmt: skip
    # poke-env 0.16 sets _max_team_size to the full team (it misreads the request)
    return PreviewBattle(team=team, _max_team_size=n_team,
                         _last_request={"teamPreview": True, "maxChosenTeamSize": chosen})


def test_teampreview_brings_a_seeded_random_subset():
    picks = []
    for seed in range(40):
        battle = preview_battle()
        order = make(RandomBot, seed=seed).teampreview(battle)
        assert order.startswith("/team ") and sorted(order[6:]) == list("123456")
        selected = [i for i, m in enumerate(battle.team.values(), 1)
                    if m.selected_in_teampreview]
        # Showdown brings the first maxChosenTeamSize of the order
        assert sorted(selected) == sorted(int(c) for c in order[6:9])
        assert battle._max_team_size == 3
        picks.append(tuple(sorted(selected)))
    assert len(set(picks)) > 5
    first, second = (make(RandomBot, seed=0).teampreview(preview_battle()) for _ in range(2))
    assert first == second


def test_teampreview_without_a_pick_size_brings_everyone():
    battle = preview_battle(3, chosen=None)
    make(RandomBot, seed=0).teampreview(battle)
    assert all(m.selected_in_teampreview for m in battle.team.values())


# --- SpeedSwitchBot ---------------------------------------------------------------------


def speed_battle(me, opp, moves, switches=(), *, trick_room=False, own_tailwind=False,
                 can_mega=False):
    battle = fake_battle(me, opp, moves, switches=switches, can_mega=can_mega)
    battle.fields = {Field.TRICK_ROOM: 1} if trick_room else {}
    battle.side_conditions = {SideCondition.TAILWIND: 1} if own_tailwind else {}
    battle.opponent_side_conditions = {}
    return battle


def ss_choice(battle, **kwargs):
    order = make(SpeedSwitchBot, seed=0, **kwargs).choose_move(battle)
    return order.order.id if isinstance(order.order, Move) else order.order.species


def test_speed_switch_registered():
    assert BOT_TYPES["speed_switch"] is SpeedSwitchBot


def test_estimated_speed_stages_paralysis_tailwind():
    chomp = mon("garchomp")  # base 102
    assert estimated_speed(chomp, active=True, tailwind=False) == 102
    chomp._boosts["spe"] = 1
    assert estimated_speed(chomp, active=True, tailwind=False) == 153
    assert estimated_speed(chomp, active=False, tailwind=False) == 102  # switch-in
    chomp._status = Status.PAR
    assert estimated_speed(chomp, active=True, tailwind=True) == 153


def test_opponent_attacks_add_stab_stand_ins_until_moveset_revealed():
    chomp = mon("garchomp")
    assert {a.type for a in opponent_attacks(chomp)} == {PokemonType.DRAGON,
                                                        PokemonType.GROUND}
    chomp.moves.update(earthquake=move("earthquake"), swordsdance=move("swordsdance"))
    attacks = opponent_attacks(chomp)
    assert [a.id for a in attacks if isinstance(a, Move)] == ["earthquake"]
    assert sum(isinstance(a, StandInAttack) for a in attacks) == 2
    chomp.moves.update(firefang=move("firefang"), stealthrock=move("stealthrock"))
    assert {a.id for a in opponent_attacks(chomp)} == {"earthquake", "firefang"}


def test_speed_switch_attacks_when_faster():
    # Garchomp (102) outspeeds Gyarados (81): max-damage move (Earthquake is immune).
    battle = speed_battle(mon("garchomp"), mon("gyarados"),
                          [move("earthquake"), move("dragonclaw")], switches=[mon("snorlax")])
    assert ss_choice(battle) == "dragonclaw"


def test_speed_switch_switches_to_the_faster_mon_that_takes_least():
    # Snorlax (30) is slower than Garchomp (102). Jolteon and Crobat (130) are faster;
    # Crobat is immune to Garchomp's Ground STAB. Blissey (55) is slower, so not a target.
    battle = speed_battle(mon("snorlax"), mon("garchomp"), [move("bodyslam")],
                          switches=[mon("jolteon"), mon("blissey"), mon("crobat")])
    assert ss_choice(battle) == "crobat"


def test_speed_switch_minimizes_expected_damage_when_nothing_is_faster():
    # Nothing outspeeds Jolteon (130). Protect blocks the hit outright when fresh.
    me = mon("snorlax")
    moves = [move("bodyslam"), move("protect")]
    switches = [mon("blissey"), mon("ferrothorn")]
    assert ss_choice(speed_battle(me, mon("jolteon"), moves, switches)) == "protect"
    # After a successful Protect it works 1/3 of the time: Ferrothorn (resists Electric)
    # takes less than Snorlax's 2/3 of a hit.
    me._protect_counter = 1
    assert ss_choice(speed_battle(me, mon("jolteon"), moves, switches)) == "ferrothorn"
    # With no better switch-in it stays in and attacks.
    me._protect_counter = 0
    assert ss_choice(speed_battle(me, mon("jolteon"), [move("bodyslam")],
                                  [mon("gyarados")])) == "bodyslam"


def test_speed_switch_trick_room_paralysis_and_tailwind():
    moves = [move("bodyslam")]
    assert ss_choice(speed_battle(mon("snorlax"), mon("garchomp"), moves,
                                  trick_room=True)) == "bodyslam"
    pikachu, chomp = mon("pikachu"), mon("garchomp")  # 90 vs 102
    assert ss_choice(speed_battle(pikachu, chomp, [move("surf")],
                                  switches=[mon("crobat")])) == "crobat"
    assert ss_choice(speed_battle(pikachu, chomp, [move("surf")],
                                  switches=[mon("crobat")], own_tailwind=True)) == "surf"
    chomp._status = Status.PAR
    assert ss_choice(speed_battle(pikachu, chomp, [move("surf")],
                                  switches=[mon("crobat")])) == "surf"


def test_speed_switch_forced_switch_and_speed_ties():
    # Forced switch (no moves): Crobat ties Jolteon at 130, so nothing is faster and the
    # least expected damage wins: Ferrothorn resists Electric.
    battle = speed_battle(None, mon("jolteon"), [],
                          switches=[mon("crobat"), mon("ferrothorn")])
    assert ss_choice(battle) == "ferrothorn"

