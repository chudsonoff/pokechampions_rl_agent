"""Offline tests for the Smogon chaos pull: no network access."""

import io
import json
from pathlib import Path

import pytest

from champions.data import cache
from champions.data.smogon import (
    SP_STATS,
    fetch_plan,
    load_plan,
    parse_chaos,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

CHAOS = {
    "info": {"metagame": "gen9championsbssregmc", "cutoff": 1760, "number of battles": 500},
    "data": {
        "Primarina": {
            "usage": 0.25,
            "Raw count": 300,
            "Abilities": {"torrent": 10.0},
            "Items": {"sitrusberry": 10.0},
            "Moves": {"moonblast": 10.0},
            "Spreads": {"Modest:32/0/2/32/0/0": 10.0},
            "Teammates": {"Garchomp": 6.0},
        },
        "Garchomp": {
            "usage": 0.5,
            "Raw count": 900,
            "Abilities": {"roughskin": 30.0, "sandveil": 10.0},
            "Items": {"choicescarf": 25.0, "nothing": 5.0, "focussash": 10.0},
            "Moves": {"earthquake": 40.0, "stealthrock": 20.0, "": 4.0, "protect": 0.0},
            "Spreads": {"Jolly:2/32/0/0/0/32": 30.0, "Impish:32/0/32/0/0/2": 10.0},
            "Teammates": {"Primarina": 12.0},
            "Checks and Counters": {},
        },
    },
}


def test_usage_is_ranked_and_in_percent():
    usage, _ = parse_chaos(CHAOS, "2026-09")
    assert [(r["usage_rank"], r["pokemon"], r["usage_pct"]) for r in usage] == [
        (1, "Garchomp", 50.0),
        (2, "Primarina", 25.0),
    ]
    garchomp = usage[0]
    assert (garchomp["raw_count"], garchomp["weighted_count"]) == (900, 40.0)
    assert (garchomp["format"], garchomp["cutoff"], garchomp["n_battles"]) == (
        "gen9championsbssregmc",
        1760,
        500,
    )


def test_set_usage_is_ranked_within_category_with_pct_of_the_pokemon():
    _, sets = parse_chaos(CHAOS, "2026-09")
    garchomp = [r for r in sets if r["pokemon"] == "Garchomp"]

    def options(category):
        return [
            (r["rank"], r["name"], r["pct"]) for r in garchomp if r["category"] == category
        ]

    assert options("ability") == [(1, "roughskin", 75.0), (2, "sandveil", 25.0)]
    assert options("held_item") == [
        (1, "choicescarf", 62.5),
        (2, "focussash", 25.0),
        (3, "nothing", 12.5),
    ]
    # Moves are a share of sets, so they sum past 100%. An empty slot is "nothing";
    # zero-weight options are dropped.
    assert options("move") == [
        (1, "earthquake", 100.0),
        (2, "stealthrock", 50.0),
        (3, "nothing", 10.0),
    ]
    assert options("teammate") == [(1, "Primarina", 30.0)]
    assert all(r["usage_rank"] == 1 for r in garchomp)


def test_spreads_split_into_nature_and_skill_points():
    _, sets = parse_chaos(CHAOS, "2026-09")
    top, second = (
        r for r in sets if r["pokemon"] == "Garchomp" and r["category"] == "spread"
    )
    assert (top["nature"], top["pct"]) == ("Jolly", 75.0)
    assert [top[s] for s in SP_STATS] == [2, 32, 0, 0, 0, 32]
    assert second["name"] == "Impish:32/0/32/0/0/2" and second["sp_def"] == 32
    move = next(r for r in sets if r["category"] == "move")
    assert move["nature"] is None and move["sp_hp"] is None


def test_fetch_plan_sends_only_the_plans_urls_and_headers(tmp_path, monkeypatch):
    plan = load_plan(REPO_ROOT / "configs/data/smogon_2026-09.yaml")
    seen = []

    def urlopen(request, timeout=None):
        seen.append((request.full_url, dict(request.header_items())))
        return io.BytesIO(json.dumps(CHAOS).encode())

    monkeypatch.setattr(cache.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)

    fetched = list(fetch_plan(plan, tmp_path))
    assert [entry["url"] for entry, _ in fetched] == [f["url"] for f in plan["files"]]
    assert [url for url, _ in seen] == [f["url"] for f in plan["files"]]
    for _, headers in seen:
        assert {k.lower(): v for k, v in headers.items()} == {
            k.lower(): v for k, v in plan["headers"].items()
        }
        assert "@" not in json.dumps(headers)  # no email address in any header

    assert (tmp_path / "smogon/2026-09/chaos/gen9championsbssregmc-1760.json").exists()


def test_load_plan_requires_all_keys(tmp_path):
    path = tmp_path / "plan.yaml"
    path.write_text("source: smogon\nmonth: '2026-09'\n", "utf-8")
    with pytest.raises(ValueError, match="headers"):
        load_plan(path)
