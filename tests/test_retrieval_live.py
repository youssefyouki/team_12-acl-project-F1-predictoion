"""Live Neo4j regression tests (skipped automatically when Neo4j is unreachable)."""
from __future__ import annotations

import pytest

from retrieval import (run_query, driver_at_circuit_before,
                       constructor_reliability_before)
from retrieval.templates import GRAPHICAL_COLUMNS

pytestmark = pytest.mark.neo4j

HAM, VER, ROS = 1, 830, 3


def test_race_date_is_native_date(runner):
    row = runner.run("MATCH (r:Race) RETURN valueType(r.date) AS t LIMIT 1", {})[0]
    assert row["t"].startswith("DATE")


def test_driver_history_excludes_target_race(runner):
    rows, ran = driver_at_circuit_before(HAM, 9, "2023-07-09", runner)
    assert ran and rows[0]["starts"] == 17      # Hamilton at Silverstone 2007-2022 (2020 had two)


def test_leakage_filter_2020_british_gp(runner):
    """Before the 2020 British GP (2020-08-02) it must be excluded; the next day it is included."""
    before, ran1 = driver_at_circuit_before(HAM, 9, "2020-08-02", runner)
    after, ran2 = driver_at_circuit_before(HAM, 9, "2020-08-03", runner)
    assert ran1 and ran2
    assert before[0]["starts"] == 13            # 2007..2019
    assert after[0]["starts"] == 14             # + the 2020 British GP itself


def test_no_earlier_starts_is_ran_ok_and_empty(runner):
    rows, ran = driver_at_circuit_before(HAM, 9, "1900-01-01", runner)
    assert ran is True and rows == []


def test_no_runner_is_not_run():
    assert driver_at_circuit_before(HAM, 9, "2023-07-09", None) == ([], False)


def test_constructor_reliability_scope_note(runner):
    rows, ran = constructor_reliability_before(131, 2020, "2023-07-09", runner)
    assert ran and "scope_note" in rows[0]
    note = rows[0]["scope_note"]
    for part in ('"Finished"', '"+N Laps"', "retirements of any cause count against it",
                 "DNS/DNQ/withdrawn are excluded"):
        assert part in note, part


def test_qualifying_grid_year_filter_applied(runner):
    a = run_query("qualifying_grid", {"driver": VER, "circuit": 9, "year": 2023}, runner)
    b = run_query("qualifying_grid", {"driver": VER, "circuit": 9, "year": 2022}, runner)
    assert a["rows"][0]["year"] == 2023 and b["rows"][0]["year"] == 2022


# ── Item 9: every graphical template returns its documented ID columns ────────

@pytest.mark.parametrize("entities,kind", [
    ({"race": 1083}, "podium"),
    ({"gp_name": "British Grand Prix", "year": 2022}, "podium"),
    ({"circuit": 9, "year": 2022}, "podium"),
    ({"circuit": 9}, "circuit_races"),
])
def test_graphical_templates_return_id_columns(runner, entities, kind):
    x = run_query("race_circuit_facts", entities, runner)
    assert x["is_graphical"] is True and x["rows"]
    for row in x["rows"]:
        for col in GRAPHICAL_COLUMNS[kind]:
            assert col in row, "%s missing from %s" % (col, entities)
    first = x["rows"][0]
    assert first["result_id"] is not None


def test_result_id_joins_to_the_drawn_nodes(runner):
    x = run_query("race_circuit_facts", {"race": 1083}, runner)["rows"][0]
    j = runner.run(
        "MATCH (res:Result {resultId:$id})-[:BY_DRIVER]->(d),(res)-[:FOR_CONSTRUCTOR]->(c),"
        "(res)-[:FOR_RACE]->(r) RETURN d.driverId AS d, c.constructorId AS c, r.raceId AS r",
        {"id": x["result_id"]})[0]
    assert (j["d"], j["c"], j["r"]) == (x["driver_id"], x["constructor_id"], x["race_id"])


def test_description_names_has_names_not_ids(runner):
    x = run_query("head_to_head", {"driver": HAM, "driver_b": VER}, runner)
    assert "Lewis Hamilton" in x["description_names"] and "Max Verstappen" in x["description_names"]
    assert "description" in x       # kept for compatibility


# ── Item 2: head-to-head ─────────────────────────────────────────────────────

def test_h2h_default_is_same_race_any_team(runner):
    x = run_query("head_to_head", {"driver": HAM, "driver_b": VER}, runner)
    r = x["rows"][0]
    assert r["shared_races"] == 208 and r["a_ahead"] + r["b_ahead"] <= r["shared_races"]
    assert "Mercedes" in r["constructors_a"] and "Red Bull" in r["constructors_b"]


def test_h2h_year_range_and_circuit_variants(runner):
    y = run_query("head_to_head", {"driver": HAM, "driver_b": VER, "year": 2021}, runner)["rows"][0]
    rng = run_query("head_to_head", {"driver": HAM, "driver_b": VER,
                                     "year_from": 2019, "year_to": 2021}, runner)["rows"][0]
    monza = run_query("head_to_head", {"driver": HAM, "driver_b": VER, "circuit": 14}, runner)["rows"][0]
    assert y["shared_races"] == 22 and rng["shared_races"] == 59 and monza["shared_races"] == 10


def test_h2h_teammates_variant_still_works(runner):
    x = run_query("head_to_head", {"driver": HAM, "driver_b": ROS, "variant": "teammates"}, runner)
    assert x["rows"][0]["team"] == "Mercedes" and x["rows"][0]["shared_races"] == 78
    none = run_query("head_to_head", {"driver": HAM, "driver_b": VER, "variant": "teammates"}, runner)
    assert none["empty"] and not none["error"]


def test_constructor_pit_stops_filter_applied(runner):
    r = run_query("pitstops_strategy", {"constructor": 9, "year": 2023}, runner)["rows"][0]
    assert r["constructor"] == "Red Bull" and r["races_with_pit_data"] == 22 and r["total_pit_stops"] == 100
