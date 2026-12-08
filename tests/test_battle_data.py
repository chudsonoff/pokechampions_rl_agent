"""Offline tests for the championsbattledata.com pull: no network access."""

import io
import json

import pyarrow.parquet as pq
import pytest

from champions.data import cache
from champions.data.battle_data import (
    SET_USAGE_SCHEMA,
    USAGE_RANK_SCHEMA,
    CachedClient,
    pull,
    set_usage_rows,
    usage_ranking,
    write_table,
)


def raw_row(category, rank, name="", pct=None, position=1, **extra):
    row = {
        "pokemon": "Garchomp",
        "column_position": position,
        "category": category,
        "rank": rank,
        "name": name,
        "percentage": "" if pct is None else f"{pct}%",
        "percentage_value": pct,
        "stat_up": "",
        "stat_down": "",
        "hp_points": "",
        "attack_points": "",
        "defense_points": "",
        "sp_atk_points": "",
        "sp_def_points": "",
        "speed_points": "",
    }
    return {**row, **extra}


def index_entry(name, showdown_id, types, singles_rank=None, doubles_rank=None):
    current = {}
    for fmt, rank in (("Singles", singles_rank), ("Doubles", doubles_rank)):
        if rank is not None:
            current[fmt] = {"top": {"move": raw_row("move", 1, "Tackle", 50.0, rank)}}
    return {
        "showdownName": name,
        "showdownId": showdown_id,
        "summary": {"types": types, "battleSummary": {"Current": current}},
    }


INDEX = {
    "dataVersion": "v1",
    "pokemon": [
        index_entry("Primarina", "primarina", ["Water", "Fairy"], singles_rank=2),
        index_entry("Maushold", "maushold", ["Normal"], doubles_rank=5),
        index_entry("Garchomp", "garchomp", ["Dragon", "Ground"], 1, 2),
    ],
}

GARCHOMP = {
    "pokemon": "Garchomp",
    "showdownId": "garchomp",
    "format": "Singles",
    "season": "Current",
    "rows": [
        raw_row("move", 1, "Earthquake", 67.4),
        raw_row("teammate", 1, "Primarina"),
        raw_row(
            "stat_alignment", 1, "Adamant", 25.8, stat_up="Attack", stat_down="Sp. Atk"
        ),
        raw_row(
            "stat_points",
            1,
            "",
            29.0,
            hp_points=2,
            attack_points=32,
            defense_points=0,
            sp_atk_points=0,
            sp_def_points=0,
            speed_points=32,
        ),
    ],
}


def test_usage_ranking_is_ordered_and_per_format():
    singles = usage_ranking(INDEX, "Singles", "2026-10-11")
    assert [(r["usage_rank"], r["pokemon"]) for r in singles] == [
        (1, "Garchomp"),
        (2, "Primarina"),
    ]  # Maushold has no Singles data
    assert singles[0]["type_2"] == "Ground" and singles[0]["data_version"] == "v1"
    doubles = usage_ranking(INDEX, "Doubles", "2026-10-11")
    assert [r["showdown_id"] for r in doubles] == ["garchomp", "maushold"]
    assert doubles[1]["type_2"] is None


def test_set_usage_rows_are_tidy():
    move, teammate, nature, spread = set_usage_rows(GARCHOMP, "2026-10-11")
    assert (move["category"], move["name"], move["pct"]) == ("move", "Earthquake", 67.4)
    assert move["sp_hp"] is None and move["nature_up"] is None
    assert teammate["name"] == "Primarina" and teammate["pct"] is None  # ranked only
    assert (nature["nature_up"], nature["nature_down"]) == ("Attack", "Sp. Atk")
    assert spread["name"] is None
    sp = [spread[k] for k in ("sp_hp", "sp_atk", "sp_def", "sp_spa", "sp_spd", "sp_spe")]
    assert sp == [2, 32, 0, 0, 0, 32] and sum(sp) == 66
    assert {r["usage_rank"] for r in (move, teammate, nature, spread)} == {1}


def test_rows_round_trip_through_parquet(tmp_path):
    ranking = usage_ranking(INDEX, "Singles", "2026-10-11")
    sets = set_usage_rows(GARCHOMP, "2026-10-11")
    for name, rows, schema in (
        ("rank", ranking, USAGE_RANK_SCHEMA),
        ("sets", sets, SET_USAGE_SCHEMA),
    ):
        write_table(rows, schema, tmp_path / "staging" / f"{name}.parquet")
        assert pq.read_table(tmp_path / "staging" / f"{name}.parquet").to_pylist() == rows


@pytest.fixture
def fake_api(monkeypatch):
    """Serves INDEX and GARCHOMP in place of the network and counts requests."""
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        assert request.get_header("User-agent")
        payload = INDEX if request.full_url.endswith("api/index") else GARCHOMP
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(cache.urllib.request, "urlopen", urlopen)
    return calls


def test_pull_caches_and_logs_every_download(tmp_path, fake_api):
    client = CachedClient(tmp_path, pull_date="2026-10-11", min_interval_s=0)
    ranking, sets = pull(client, "Singles", top=1)
    assert len(ranking) == 2 and len(sets) == 4
    assert fake_api == [
        "https://championsbattledata.com/api/index",
        "https://championsbattledata.com/api/battle/Singles/garchomp",
    ]
    manifest = [
        json.loads(x) for x in (tmp_path / "manifest.jsonl").read_text().splitlines()
    ]
    assert [m["url"] for m in manifest] == fake_api
    assert all((tmp_path / m["path"]).stat().st_size == m["bytes"] for m in manifest)

    again = CachedClient(tmp_path, pull_date="2026-10-11", min_interval_s=0)
    assert pull(again, "Singles", top=1) == (ranking, sets)
    assert again.requests_made == 0 and len(fake_api) == 2  # served from the cache

    refreshed = CachedClient(
        tmp_path, pull_date="2026-10-11", min_interval_s=0, refresh=True
    )
    pull(refreshed, "Singles", top=1)
    assert refreshed.requests_made == 2


def test_requests_are_spaced_out(tmp_path, fake_api, monkeypatch):
    # a fake time.monotonic, read before and after each request: the first finishes at
    # t=1000 and the second is ready at t=1001.5, so it waits the remaining 3.5s
    clock = iter([999.0, 1000.0, 1001.5, 1005.0])
    sleeps = []
    monkeypatch.setattr(cache.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(cache.time, "sleep", sleeps.append)
    client = CachedClient(tmp_path, pull_date="2026-10-11", min_interval_s=5)
    pull(client, "Singles", top=1)
    assert sleeps == [pytest.approx(3.5)]


def test_pull_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        pull(CachedClient(tmp_path), "Triples")
