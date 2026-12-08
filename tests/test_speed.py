"""Effective Speed and turn-order tests.

The oracle tests at the bottom set random states on an active Pokémon in Showdown's own
sim and compare its Speed and move priority with ours; they need the built Showdown
clone (not the server) and are skipped without it.
"""

import json
import random

import pytest

from champions.calc.speed import (
    SWITCH_PRIORITY,
    Field,
    SpeedState,
    boosted_stat,
    effective_speed,
    fractional_priority,
    move_priority,
    outspeeds,
    p_first,
)
from champions.sim import showdown
from helpers import SHOWDOWN_DIR, needs_clone

# ---------------------------------------------------------------- effective Speed


def test_stat_stages_truncate():
    assert [boosted_stat(101, b) for b in (0, 1, 2, 6)] == [101, 151, 202, 404]
    assert [boosted_stat(101, b) for b in (-1, -2, -3, -6)] == [67, 50, 40, 25]
    assert boosted_stat(101, 9) == boosted_stat(101, 6)
    assert boosted_stat(101, -9) == boosted_stat(101, -6)


@pytest.mark.parametrize(
    ("state", "field", "expected"),
    [
        (SpeedState(100), Field(), 100),
        (SpeedState(101, item="Choice Scarf"), Field(), 151),  # 151.5 rounds down
        (SpeedState(101, item="choicescarf", boost=1), Field(), 226),  # 151 * 1.5 = 226.5
        (SpeedState(101, item="Iron Ball"), Field(), 50),  # 50.5 rounds down
        (SpeedState(101, item="Choice Scarf", ability="Klutz"), Field(), 101),
        (SpeedState(100, tailwind=True), Field(), 200),
        (SpeedState(100, ability="Swift Swim"), Field(weather="raindance"), 200),
        (SpeedState(100, ability="Swift Swim"), Field(weather="sunnyday"), 100),
        (SpeedState(100, ability="Chlorophyll"), Field(weather="sunnyday"), 200),
        (SpeedState(100, ability="Sand Rush"), Field(weather="sandstorm"), 200),
        (SpeedState(100, ability="Slush Rush"), Field(weather="snowscape"), 200),
        (SpeedState(100, ability="Surge Surfer"), Field(terrain="electricterrain"), 200),
        (SpeedState(100, ability="Unburden", unburden=True), Field(), 200),
        (
            SpeedState(100, ability="Unburden", unburden=True, item="Leftovers"),
            Field(),
            100,
        ),
        (SpeedState(101, status="par"), Field(), 50),
        (SpeedState(100, status="par", ability="Quick Feet"), Field(), 150),
        (SpeedState(100, status="brn", ability="Quick Feet"), Field(), 150),
        # Paralysis halves after the other modifiers: 101 * 1.5 * 2 = 303, then 151.
        (SpeedState(101, item="Choice Scarf", tailwind=True, status="par"), Field(), 151),
    ],
)
def test_effective_speed(state, field, expected):
    assert effective_speed(state, field) == expected


def test_trick_room_reverses_order_but_not_speed():
    fast, slow = SpeedState(150), SpeedState(50)
    assert effective_speed(fast, Field(trick_room=True)) == 150
    assert outspeeds(fast, slow) == 1.0
    assert outspeeds(fast, slow, Field(trick_room=True)) == 0.0
    assert outspeeds(fast, fast, Field(trick_room=True)) == 0.5


# ---------------------------------------------------------------- priority and order


def test_move_priority_modifiers():
    assert move_priority(1, move="Aqua Jet") == 1
    assert move_priority(0, category="Status", ability="Prankster") == 1
    assert move_priority(0, category="Physical", ability="Prankster") == 0
    assert move_priority(0, move_type="Flying", ability="Gale Wings") == 1
    assert move_priority(0, move_type="Flying", ability="Gale Wings", at_full_hp=False) == 0
    glide = {"move": "Grassy Glide", "terrain": "grassyterrain"}
    assert move_priority(0, **glide) == 1
    assert move_priority(0, **glide, grounded=False) == 0
    assert move_priority(0, move="Grassy Glide") == 0


def test_fractional_priority_distributions():
    assert fractional_priority() == {0.0: 1.0}
    assert fractional_priority(item="Quick Claw") == {0.1: 0.2, 0.0: 0.8}
    assert fractional_priority(item="Quick Claw", ability="Klutz") == {0.0: 1.0}
    assert fractional_priority(ability="Quick Draw", category="Physical") == {
        0.1: pytest.approx(0.3),
        0.0: pytest.approx(0.7),
    }
    assert fractional_priority(ability="Quick Draw", category="Status") == {0.0: 1.0}
    assert fractional_priority(ability="Stall") == {-0.1: 1.0}


def test_p_first_orders_by_priority_then_fraction_then_speed():
    assert p_first(100, 200) == 0.0
    assert p_first(100, 100) == 0.5
    assert p_first(100, 200, priority=1) == 1.0  # priority beats Speed
    assert p_first(100, 200, trick_room=True) == 1.0
    assert p_first(100, 200, priority=1, trick_room=True) == 1.0
    # Quick Claw: first 20% of the time, otherwise outsped.
    assert p_first(100, 200, fractional={0.1: 0.2, 0.0: 0.8}) == pytest.approx(0.2)
    # A fractional bonus never lifts a move into the next bracket.
    assert p_first(300, 100, fractional={0.1: 1.0}, other_priority=1) == 0.0
    # Stall moves last in its bracket even when faster.
    assert p_first(300, 100, fractional={-0.1: 1.0}) == 0.0
    # Both Quick Claw at a Speed tie: 0.2*0.8 + 0.5*(0.2*0.2 + 0.8*0.8).
    claw = {0.1: 0.2, 0.0: 0.8}
    assert p_first(100, 100, fractional=claw, other_fractional=claw) == pytest.approx(0.5)


def test_switches_go_before_moves():
    assert p_first(50, 300, priority=SWITCH_PRIORITY, other_priority=5) == 1.0
    assert p_first(50, 300, priority=SWITCH_PRIORITY, other_priority=SWITCH_PRIORITY) == 0.0


# ---------------------------------------------------------------- Showdown oracle


# Starts one Custom Game, then for each case on stdin sets the state directly on p1's
# active Pokémon and the field, and prints Showdown's Speed, action speed, and priority.
ORACLE_SCRIPT = """
const {Battle} = require('./dist/sim');
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const set = {species: 'Rillaboom', level: 50, ability: 'Pressure', nature: 'Hardy',
  evs: {}, moves: ['tackle']};
const battle = new Battle({formatid: 'gen9championscustomgame'});
battle.setPlayer('p1', {team: [set]});
battle.setPlayer('p2', {team: [set]});
battle.makeChoices('team 1', 'team 1');
const p = battle.p1.active[0];
const out = [];
for (const c of cases) {
  p.storedStats.spe = c.spe;
  p.boosts.spe = c.boost;
  p.item = c.item;
  p.ability = c.ability;
  p.abilityState = {id: c.ability, target: p};
  p.status = c.status;
  // Showdown only adds the volatile to an Unburden user that loses its item.
  p.volatiles = c.unburden && c.ability === 'unburden' ? {unburden: {id: 'unburden', target: p}} : {};
  p.hp = c.at_full_hp ? p.maxhp : 1;
  battle.p1.sideConditions = c.tailwind ? {tailwind: {id: 'tailwind', target: battle.p1}} : {};
  battle.field.weather = c.weather;
  battle.field.weatherState = {id: c.weather};
  battle.field.terrain = c.terrain;
  battle.field.terrainState = {id: c.terrain};
  battle.field.pseudoWeather = c.trick_room ? {trickroom: {id: 'trickroom'}} : {};
  const action = {choice: 'move', pokemon: p, move: battle.dex.getActiveMove(c.move),
    targetLoc: 1, fractionalPriority: 0};
  battle.getActionSpeed(action);
  out.push({speed: p.getStat('spe'), action_speed: p.getActionSpeed(),
    priority: action.priority});
}
console.log(JSON.stringify(out));
"""

ITEMS = ["", "choicescarf", "ironball", "leftovers"]
ABILITIES = [
    "pressure", "swiftswim", "chlorophyll", "sandrush", "slushrush", "surgesurfer",
    "unburden", "quickfeet", "klutz", "prankster", "galewings",
]  # fmt: skip
STATUSES = ["", "", "par", "brn", "psn"]
WEATHERS = ["", "raindance", "sunnyday", "sandstorm", "snowscape"]
TERRAINS = ["", "electricterrain", "grassyterrain"]
#: move ID -> (base priority, type, category) in Champions
MOVES = {
    "tackle": (0, "Normal", "Physical"),
    "bravebird": (0, "Flying", "Physical"),
    "roost": (0, "Flying", "Status"),
    "tailwind": (0, "Flying", "Status"),
    "grassyglide": (0, "Grass", "Physical"),
    "aquajet": (1, "Water", "Physical"),
    "trickroom": (-7, "Psychic", "Status"),
}


def _random_case(rng: random.Random) -> dict:
    return {
        "spe": rng.randint(20, 400),
        "boost": rng.randint(-6, 6),
        "item": rng.choice(ITEMS),
        "ability": rng.choice(ABILITIES),
        "status": rng.choice(STATUSES),
        "unburden": rng.random() < 0.3,
        "tailwind": rng.random() < 0.3,
        "weather": rng.choice(WEATHERS),
        "terrain": rng.choice(TERRAINS),
        "trick_room": rng.random() < 0.3,
        "move": rng.choice(list(MOVES)),
        "at_full_hp": rng.random() < 0.7,
    }


@needs_clone
def test_speed_and_priority_match_showdown():
    rng = random.Random(20261017)
    cases = [_random_case(rng) for _ in range(3000)]
    out = json.loads(showdown.run_script(SHOWDOWN_DIR, ORACLE_SCRIPT, json.dumps(cases)))
    mismatches = []
    for case, got in zip(cases, out, strict=True):
        state = SpeedState(
            spe=case["spe"],
            boost=case["boost"],
            item=case["item"] or None,
            ability=case["ability"],
            status=case["status"] or None,
            tailwind=case["tailwind"],
            unburden=case["unburden"],
        )
        field = Field(case["weather"] or None, case["terrain"] or None, case["trick_room"])
        base, move_type, category = MOVES[case["move"]]
        speed = effective_speed(state, field)
        priority = move_priority(
            base,
            move=case["move"],
            move_type=move_type,
            category=category,
            ability=case["ability"],
            at_full_hp=case["at_full_hp"],
            grounded=True,  # Rillaboom: Grass-type, no Levitate or Air Balloon
            terrain=field.terrain,
        )
        ours = {
            "speed": speed,
            "action_speed": -speed if field.trick_room else speed,
            "priority": priority,
        }
        if ours != got:
            mismatches.append((case, ours, got))
    assert not mismatches, mismatches[:3]
