"""Sprint points are added from data/sprint_results.csv; existing keys never change."""
from __future__ import annotations

import os

import pytest

from retrieval import run_query, sprint, _note_for, SPRINT_NOTE, POINTS_NOTE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_csv = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "data", "sprint_results.csv")),
    reason="data/sprint_results.csv missing")


@needs_csv
def test_driver_points_equal_official_championship_totals():
    # official final standings: Verstappen 2021 = 388.5 race + 7 sprint = 395.5
    assert sprint.driver_points(830, 2021, 2021) == 7
    assert sprint.driver_points(830, 2022, 2022) == 21
    assert sprint.driver_points(830, 2023, 2023) == 45
    assert sprint.driver_points(1, 2020, 2020) == 0          # no sprints before 2021


@needs_csv
def test_add_sprint_points_keeps_existing_keys_and_adds_new_ones():
    rows = [{"driver": "Max Verstappen", "season": 2021, "season_points": 388.5, "wins": 10}]
    assert sprint.add_sprint_points("driver_performance", {"driver": 830, "year": 2021}, rows)
    r = rows[0]
    assert r["season_points"] == 388.5 and r["wins"] == 10          # untouched
    assert r["sprint_points"] == 7 and r["season_points_incl_sprint"] == 395.5


@needs_csv
def test_headtohead_uses_only_shared_races():
    rows = [{"a_points": 433.0, "b_points": 291.0}]
    sprint.add_sprint_points("head_to_head", {"driver": 830, "driver_b": 815, "year": 2022}, rows)
    assert rows[0]["a_points_incl_sprint"] == 454 and rows[0]["b_points_incl_sprint"] == 305


@needs_csv
def test_standings_rows_get_points_per_driver():
    rows = [{"driver": "Max Verstappen", "driver_id": 830, "points": 388.5},
            {"driver": "Lewis Hamilton", "driver_id": 1, "points": 385.5}]
    sprint.add_sprint_points("season_history", {"year": 2021}, rows)
    assert [r["points_incl_sprint"] for r in rows] == [395.5, 387.5]


def test_nothing_is_added_for_unrelated_rows_or_missing_csv(monkeypatch, tmp_path):
    rows = [{"driver": "x", "season_points": 1.0}]
    monkeypatch.setenv("F1_DATA_DIR", str(tmp_path))                  # no CSVs there
    sprint._cache.clear()
    assert sprint.add_sprint_points("driver_performance", {"driver": 1, "year": 2021}, rows) is False
    assert rows == [{"driver": "x", "season_points": 1.0}]
    monkeypatch.delenv("F1_DATA_DIR")
    sprint._cache.clear()
    assert sprint.add_sprint_points("driver_profile", {"driver": 1}, [{"career_points": 1.0}]) is False


def test_note_says_which_fields_include_sprints():
    assert _note_for([{"season_points": 1.0, "season_points_incl_sprint": 2}]) == SPRINT_NOTE
    assert _note_for([{"season_points": 1.0}]) == POINTS_NOTE
    assert _note_for([{"wins": 1}]) == ""


@pytest.mark.neo4j
@needs_csv
def test_live_results_match_official_totals(runner):
    st = run_query("season_history", {"year": 2021}, runner)["rows"]
    assert (st[0]["driver"], st[0]["points_incl_sprint"]) == ("Max Verstappen", 395.5)
    assert st[1]["points_incl_sprint"] == 387.5
    con = run_query("constructor_performance", {"constructor": 6, "year": 2022}, runner)["rows"][0]
    assert con["season_points"] == 519 and con["season_points_incl_sprint"] == 554
    per = run_query("driver_performance", {"driver": 830, "year_from": 2021, "year_to": 2023},
                    runner)["rows"][0]
    assert per["total_points_incl_sprint"] == 1424.5
