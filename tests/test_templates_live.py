"""
Every template function, run with a sample entity set against the live database.

For each case we assert: the template builds without raising, the Cypher is valid
(`EXPLAIN` accepts it), it executes, the is_graphical flag is as documented, and
the first row contains the expected columns. Skipped when Neo4j is unreachable.
"""
from __future__ import annotations

import pytest

from retrieval import templates as T

pytestmark = pytest.mark.neo4j

PODIUM_COLS = {"result_id", "driver_id", "constructor_id", "race_id", "circuit_id",
               "position", "driver", "constructor", "race_name", "year", "circuit"}

# (id, template function, entities, expected columns, is_graphical)
CASES = [
    ("drv season", T.driver_performance, {"driver": 1, "year": 2020},
     {"driver", "season", "season_points", "wins", "podiums", "races"}, False),
    ("drv career", T.driver_performance, {"driver": 1},
     {"career_races", "career_points", "career_wins", "career_podiums"}, False),
    ("drv period", T.driver_performance, {"driver": 830, "year_from": 2021, "year_to": 2023},
     {"from_year", "to_year", "wins", "podiums", "races", "total_points"}, False),
    ("drv circuit", T.driver_performance, {"driver": 1, "circuit": 6},
     {"starts", "avg_finish", "wins", "podiums", "circuit"}, False),
    ("drv race", T.driver_performance, {"driver": 1, "race": 1063},
     {"finish_position", "grid_position", "points", "race_name"}, False),
    ("con season", T.constructor_performance, {"constructor": 131, "year": 2019},
     {"constructor", "season_points", "wins", "podiums", "entries"}, False),
    ("con reliability", T.constructor_performance,
     {"constructor": 3, "year_from": 2014, "year_to": 2021},
     {"entries", "classified", "reliability_pct", "retirements", "scope_note"}, False),
    ("con circuit", T.constructor_performance, {"constructor": 9, "circuit": 9},
     {"starts", "avg_finish", "wins", "podiums"}, False),
    ("h2h default", T.head_to_head, {"driver": 1, "driver_b": 830},
     {"shared_races", "a_ahead", "b_ahead", "a_wins", "b_wins", "a_podiums", "b_podiums",
      "a_points", "b_points", "constructors_a", "constructors_b"}, False),
    ("h2h year", T.head_to_head, {"driver": 1, "driver_b": 830, "year": 2021},
     {"shared_races", "a_ahead", "b_ahead"}, False),
    ("h2h circuit", T.head_to_head, {"driver": 1, "driver_b": 830, "circuit": 14},
     {"shared_races", "a_ahead", "b_ahead"}, False),
    ("h2h teammates", T.head_to_head, {"driver": 1, "driver_b": 3, "variant": "teammates"},
     {"team", "shared_races", "a_ahead", "b_ahead", "a_wins", "b_wins"}, False),
    ("h2h teammates year", T.head_to_head,
     {"driver": 1, "driver_b": 3, "variant": "teammates", "year": 2016},
     {"team", "shared_races", "a_points", "b_points"}, False),
    ("h2h teammates circuit", T.head_to_head,
     {"driver": 1, "driver_b": 3, "variant": "teammates", "circuit": 14},
     {"circuit", "shared_races"}, False),
    ("podium race id", T.race_circuit_facts, {"race": 1083}, PODIUM_COLS, True),
    ("podium gp+year", T.race_circuit_facts,
     {"gp_name": "British Grand Prix", "year": 2022}, PODIUM_COLS, True),
    ("podium circuit+year", T.race_circuit_facts, {"circuit": 9, "year": 2022}, PODIUM_COLS, True),
    ("circuit races", T.race_circuit_facts, {"circuit": 9},
     {"race_id", "circuit_id", "driver_id", "result_id", "winner", "year"}, True),
    ("circuit location", T.race_circuit_facts, {"circuit": 22, "variant": "location"},
     {"circuit_name", "location", "country", "latitude", "longitude"}, False),
    ("circuit most wins", T.race_circuit_facts, {"circuit": 9, "variant": "most_wins"},
     {"driver", "driver_id", "wins"}, False),
    ("circuit race count", T.race_circuit_facts, {"circuit": 14, "variant": "race_count"},
     {"circuit", "race_count", "first_year", "last_year"}, False),
    ("quali gap circuit", T.qualifying_grid, {"driver": 4, "circuit": 13, "variant": "quali_gap"},
     {"driver", "races", "avg_grid_gap", "races_moved_back", "races_moved_up"}, False),
    ("quali gap career", T.qualifying_grid, {"driver": 4, "variant": "quali_gap"},
     {"races", "avg_grid_gap"}, False),
    ("quali gap season", T.qualifying_grid, {"driver": 830, "year": 2023, "variant": "quali_gap"},
     {"races", "avg_grid_gap"}, False),
    ("quali career poles", T.qualifying_grid, {"driver": 1},
     {"pole_positions", "first_pole_year", "last_pole_year"}, False),
    ("quali poles season", T.qualifying_grid, {"driver": 1, "year": 2020, "variant": "poles"},
     {"pole_positions", "races_with_pole"}, False),
    ("quali q3", T.qualifying_grid, {"driver": 830, "year": 2023},
     {"q3_appearances", "poles_from_q3"}, False),
    ("quali places circuit", T.qualifying_grid, {"driver": 4, "circuit": 13},
     {"races", "avg_places_gained", "races_gained", "races_lost"}, False),
    ("quali places circuit+year", T.qualifying_grid, {"driver": 830, "circuit": 9, "year": 2023},
     {"races", "avg_places_gained", "year"}, False),
    ("quali grid race", T.qualifying_grid, {"circuit": 14, "year": 2023},
     {"grid_position", "finish_position", "places_gained", "qualifying_position"}, False),
    ("quali grid gp", T.qualifying_grid, {"gp_name": "Italian Grand Prix", "year": 2023},
     {"grid_position", "finish_position", "places_gained"}, False),
    ("quali pole sitter", T.qualifying_grid,
     {"circuit": 9, "year": 2020, "variant": "pole_sitter"},
     {"driver", "driver_id", "constructor", "race_name", "year"}, False),
    ("pit driver race", T.pitstops_strategy, {"race": 1096, "driver": 830},
     {"stop_number", "lap", "duration", "milliseconds"}, False),
    ("pit fastest race", T.pitstops_strategy, {"race": 1115},
     {"driver", "duration", "milliseconds"}, False),
    ("pit fastest circuit", T.pitstops_strategy, {"circuit": 9, "year": 2023},
     {"driver", "milliseconds"}, False),
    ("pit fastest gp", T.pitstops_strategy, {"gp_name": "Qatar Grand Prix", "year": 2023},
     {"driver", "milliseconds"}, False),
    ("pit driver season", T.pitstops_strategy, {"driver": 1, "year": 2021},
     {"total_pit_stops", "races_with_pit_data", "avg_duration_sec"}, False),
    ("pit constructor season", T.pitstops_strategy, {"constructor": 9, "year": 2023},
     {"total_pit_stops", "races_with_pit_data", "avg_stops_per_race"}, False),
    ("pit busiest", T.pitstops_strategy, {"year": 2019},
     {"race_name", "total_stops", "winner"}, False),
    ("season standings", T.season_history, {"year": 2021},
     {"driver", "points", "wins", "races"}, False),
    ("season team changes", T.season_history, {"year_from": 2021, "year_to": 2022},
     {"driver", "from_team", "to_team", "from_year", "to_year"}, False),
    ("season driver count", T.season_history, {"year": 2022, "variant": "driver_count"},
     {"driver_count", "race_count"}, False),
    ("season constructor wins", T.season_history, {"year": 2022, "variant": "constructor_wins"},
     {"constructor", "wins"}, False),
    ("driver profile", T.driver_profile, {"driver": 846},
     {"driver", "nationality", "date_of_birth", "career_races", "debut_year", "teams"}, False),
    ("driver teams", T.driver_profile, {"driver": 4, "variant": "teams"},
     {"team", "first_season", "last_season", "races"}, False),
]


@pytest.mark.parametrize("name,fn,entities,columns,graphical", CASES, ids=[c[0] for c in CASES])
def test_template_runs_and_has_columns(runner, name, fn, entities, columns, graphical):
    cypher, params, is_graphical, description = fn(entities)       # must not raise
    assert is_graphical is graphical
    assert description
    runner.run("EXPLAIN " + cypher, params)                        # valid Cypher
    rows = runner.run(cypher, params)
    assert rows, "%s returned no rows" % name
    missing = columns - set(rows[0])
    assert not missing, "%s: missing columns %s (got %s)" % (name, sorted(missing), sorted(rows[0]))


def test_before_date_templates(runner):
    cy, pa = T.driver_circuit_facts_before(1, 9, "2023-07-09")
    runner.run("EXPLAIN " + cy, pa)
    assert {"starts", "avg_finish", "wins", "podiums"} <= set(runner.run(cy, pa)[0])
    cy, pa = T.constructor_reliability_before(131, 2020, "2023-07-09")
    runner.run("EXPLAIN " + cy, pa)
    assert {"entries", "classified", "reliability_pct", "scope_note"} <= set(runner.run(cy, pa)[0])


def test_every_public_template_function_is_covered():
    """New template functions must be added to CASES (or this list of helpers)."""
    covered = {c[1].__name__ for c in CASES}
    helpers = {"circuit_location", "circuit_most_wins", "driver_teams", "season_driver_count",
               "season_constructor_wins", "driver_circuit_facts_before",
               "constructor_reliability_before"}      # reached through the routers above
    public = {n for n, f in vars(T).items()
              if callable(f) and getattr(f, "__module__", "") == T.__name__ and not n.startswith("_")}
    assert public <= covered | helpers, sorted(public - covered - helpers)


def test_unusable_entities_raise_value_error():
    with pytest.raises(ValueError):
        T.head_to_head({"driver": 1})
    with pytest.raises(ValueError):
        T.pitstops_strategy({"constructor": 9})
