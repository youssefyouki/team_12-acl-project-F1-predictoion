"""
templates.py — parameterised Cypher templates for every intent.

Each public function:
  - takes the entities dict (IDs already resolved by Member 1's extractor)
  - returns (cypher_str, params_dict, is_graphical, description_str)
  - raises ValueError if the entity combination cannot produce a sensible query

Variants (entities["variant"], optional): race_circuit_facts "location"/"most_wins";
driver_profile "teams"; season_history "driver_count"/"constructor_wins";
qualifying_grid "poles"/"q3"; head_to_head "teammates" (default = same race, any team).

is_graphical=True  → result rows contain node records; Streamlit shows a graph.
is_graphical=False → result rows are aggregations (counts, averages, sums).

Relationship directions match the Milestone 2 schema exactly:
  (Result)    -[:FOR_RACE]->     (Race)
  (Result)    -[:BY_DRIVER]->    (Driver)
  (Result)    -[:FOR_CONSTRUCTOR]-> (Constructor)
  (Result)    -[:HAS_STATUS]->   (Status)
  (Race)      -[:AT_CIRCUIT]->   (Circuit)
  (Race)      -[:IN_SEASON]->    (Season)
  (Qualifying)-[:FOR_RACE]->     (Race)
  (Qualifying)-[:BY_DRIVER]->    (Driver)
  (Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)
  (PitStop)   -[:FOR_RACE]->     (Race)
  (PitStop)   -[:BY_DRIVER]->    (Driver)

Graphical templates (is_graphical=True) and what to draw
--------------------------------------------------------
Every row carries the node IDs below, so Member 4 can build the subgraph from
the returned rows alone:

  column          node label     joined to the Result node by
  result_id       Result         (the row itself)
  driver_id       Driver         (Result)-[:BY_DRIVER]->(Driver)
  constructor_id  Constructor    (Result)-[:FOR_CONSTRUCTOR]->(Constructor)
  race_id         Race           (Result)-[:FOR_RACE]->(Race)
  circuit_id      Circuit        (Race)-[:AT_CIRCUIT]->(Circuit)

  template (route)                              ID columns returned
  podium: race id / GP name + year /            result_id, driver_id, constructor_id,
          circuit + year                        race_id, circuit_id
  circuit race list (circuit only)              race_id, circuit_id, and for the winner
                                                driver_id + result_id (null if no winner)

All other templates return aggregates (counts, averages, sums) with no per-row
node IDs; they are is_graphical=False and are shown as tables.

User text is NEVER concatenated into a Cypher string; only $params are used.
Every query ends with LIMIT or an aggregation to keep the LLM context small.
"""

from __future__ import annotations

# ID columns every graphical template returns (see module docstring).
GRAPHICAL_COLUMNS = {
    "podium": ["result_id", "driver_id", "constructor_id", "race_id", "circuit_id"],
    "circuit_races": ["race_id", "circuit_id", "driver_id", "result_id"],
}

# ── Cypher strings ────────────────────────────────────────────────────────────
# Named _Q_<INTENT>_<VARIANT> so they are easy to grep.

# ── 1. driver_performance ─────────────────────────────────────────────────────

_Q_DRV_SEASON = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.year = $year
RETURN d.forename + ' ' + d.surname AS driver,
       r.year AS season,
       count(res)                                                         AS races,
       sum(res.points)                                                    AS season_points,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)               AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)           AS podiums,
       sum(CASE WHEN res.positionOrder <= 10 THEN 1 ELSE 0 END)          AS points_finishes
"""

_Q_DRV_PERIOD = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo   IS NULL OR r.year <= $yearTo)
RETURN d.forename + ' ' + d.surname AS driver,
       min(r.year) AS first_year,
       max(r.year) AS last_year,
       count(res)  AS races,
       sum(res.points) AS total_points,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
"""

_Q_DRV_RACE = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
RETURN d.forename + ' ' + d.surname AS driver,
       r.name                 AS race_name,
       r.year                 AS year,
       res.positionOrder      AS finish_position,
       res.grid               AS grid_position,
       res.points             AS points
LIMIT 1
"""

_Q_DRV_CIRCUIT = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo   IS NULL OR r.year <= $yearTo)
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name   AS circuit,
       c.circuit_country AS country,
       count(res)                                                        AS starts,
       round(avg(toFloat(res.positionOrder)), 2)                        AS avg_finish,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)              AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)          AS podiums,
       min(r.year) AS first_race_year,
       max(r.year) AS last_race_year
"""

_Q_DRV_CIRCUIT_YEAR = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.year = $year
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name   AS circuit,
       r.year           AS season,
       res.positionOrder AS finish_position,
       CASE WHEN res.position = 1 THEN 1 ELSE 0 END AS won,
       res.grid          AS grid_position,
       res.points        AS points
LIMIT 5
"""

_Q_DRV_CAREER = """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
RETURN d.forename + ' ' + d.surname AS driver,
       count(res)                                                        AS career_races,
       sum(res.points)                                                   AS career_points,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)              AS career_wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)          AS career_podiums,
       sum(CASE WHEN res.positionOrder <= 10 THEN 1 ELSE 0 END)         AS points_finishes
"""

# ── 2. constructor_performance ────────────────────────────────────────────────

_Q_CON_SEASON = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructorId})
WHERE r.year = $year
RETURN c.constructor_name AS constructor,
       r.year AS season,
       count(res)                                                        AS entries,
       sum(res.points)                                                   AS season_points,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)              AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)          AS podiums
"""

_Q_CON_RELIABILITY = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructorId}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo   IS NULL OR r.year <= $yearTo)
  AND NOT st.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH c,
     count(res) AS entries,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+'
              THEN 1 ELSE 0 END) AS classified
RETURN c.constructor_name AS constructor,
       c.constructorId    AS constructor_id,
       $yearFrom AS from_year,
       $yearTo   AS to_year,
       entries,
       classified,
       classified AS finished,
       round(100.0 * toFloat(classified) / entries, 1) AS reliability_pct,
       entries - classified AS retirements,
       'Counts races where the car "Finished" or was classified "+N Laps"; retirements of any cause count against it; DNS/DNQ/withdrawn are excluded.' AS scope_note
"""

_Q_CON_CIRCUIT = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor {constructorId: $constructorId})
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo   IS NULL OR r.year <= $yearTo)
RETURN con.constructor_name AS constructor,
       c.circuit_name       AS circuit,
       count(res)                                                        AS starts,
       round(avg(toFloat(res.positionOrder)), 2)                        AS avg_finish,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)              AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)          AS podiums,
       min(r.year) AS first_year,
       max(r.year) AS last_year
"""

_Q_CON_CAREER = """
MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructorId})
OPTIONAL MATCH (res)-[:FOR_RACE]->(r:Race)
RETURN c.constructor_name AS constructor,
       count(res)                                                        AS career_entries,
       sum(res.points)                                                   AS career_points,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END)              AS career_wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END)          AS career_podiums,
       min(r.year) AS first_season,
       max(r.year) AS last_season
"""

# ── 3. head_to_head ───────────────────────────────────────────────────────────

_Q_H2H_TEAM = """
MATCH (ra:Result)-[:BY_DRIVER]->(da:Driver {driverId: $driverAId}),
      (rb:Result)-[:BY_DRIVER]->(db:Driver {driverId: $driverBId}),
      (ra)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb),
      (ra)-[:FOR_CONSTRUCTOR]->(con)<-[:FOR_CONSTRUCTOR]-(rb)
RETURN da.forename + ' ' + da.surname  AS driver_a,
       db.forename + ' ' + db.surname  AS driver_b,
       con.constructor_name            AS team,
       count(DISTINCT r)               AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
       sum(CASE WHEN ra.position = 1 THEN 1 ELSE 0 END)                     AS a_wins,
       sum(CASE WHEN rb.position = 1 THEN 1 ELSE 0 END)                     AS b_wins
ORDER BY shared_races DESC
LIMIT 5
"""

_Q_H2H_TEAM_YEAR = """
MATCH (ra:Result)-[:BY_DRIVER]->(da:Driver {driverId: $driverAId}),
      (rb:Result)-[:BY_DRIVER]->(db:Driver {driverId: $driverBId}),
      (ra)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb),
      (ra)-[:FOR_CONSTRUCTOR]->(con)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE r.year >= $yearFrom AND r.year <= $yearTo
RETURN da.forename + ' ' + da.surname  AS driver_a,
       db.forename + ' ' + db.surname  AS driver_b,
       con.constructor_name            AS team,
       count(DISTINCT r)               AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
       sum(ra.points)                                                        AS a_points,
       sum(rb.points)                                                        AS b_points
ORDER BY shared_races DESC
LIMIT 5
"""

_Q_H2H_CIRCUIT = """
MATCH (ra:Result)-[:BY_DRIVER]->(da:Driver {driverId: $driverAId}),
      (rb:Result)-[:BY_DRIVER]->(db:Driver {driverId: $driverBId}),
      (ra)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (rb)-[:FOR_RACE]->(r)
RETURN da.forename + ' ' + da.surname AS driver_a,
       db.forename + ' ' + db.surname AS driver_b,
       c.circuit_name                 AS circuit,
       count(DISTINCT r)              AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead
ORDER BY shared_races DESC
LIMIT 10
"""

_Q_H2H_SAME_RACE = """
MATCH (ra:Result)-[:BY_DRIVER]->(da:Driver {driverId: $driverAId}),
      (rb:Result)-[:BY_DRIVER]->(db:Driver {driverId: $driverBId}),
      (ra)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb),
      (r)-[:AT_CIRCUIT]->(c:Circuit),
      (ra)-[:FOR_CONSTRUCTOR]->(cona:Constructor),
      (rb)-[:FOR_CONSTRUCTOR]->(conb:Constructor)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo   IS NULL OR r.year <= $yearTo)
  AND ($circuitId IS NULL OR c.circuitId = $circuitId)
  AND ($constructorId IS NULL OR (cona.constructorId = $constructorId 
  AND conb.constructorId = $constructorId))
RETURN da.forename + ' ' + da.surname  AS driver_a,
       db.forename + ' ' + db.surname  AS driver_b,
       count(DISTINCT r)               AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
       sum(CASE WHEN ra.position = 1 THEN 1 ELSE 0 END)                     AS a_wins,
       sum(CASE WHEN rb.position = 1 THEN 1 ELSE 0 END)                     AS b_wins,
       sum(CASE WHEN ra.positionOrder <= 3 THEN 1 ELSE 0 END)               AS a_podiums,
       sum(CASE WHEN rb.positionOrder <= 3 THEN 1 ELSE 0 END)               AS b_podiums,
       sum(ra.points)                                                        AS a_points,
       sum(rb.points)                                                        AS b_points,
       collect(DISTINCT cona.constructor_name)                               AS constructors_a,
       collect(DISTINCT conb.constructor_name)                               AS constructors_b,
       min(r.year) AS first_year,
       max(r.year) AS last_year
"""

# ── 4. race_circuit_facts ─────────────────────────────────────────────────────

_Q_RACE_PODIUM_BY_ID = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor),
      (r)-[:AT_CIRCUIT]->(c:Circuit)
WHERE res.positionOrder <= 3
RETURN res.resultId            AS result_id,
       res.positionOrder       AS position,
       d.forename + ' ' + d.surname AS driver,
       d.driverId              AS driver_id,
       con.constructor_name   AS constructor,
       con.constructorId      AS constructor_id,
       r.name                 AS race_name,
       r.year                 AS year,
       toString(r.date)       AS date,
       c.circuit_name         AS circuit,
       c.circuit_country      AS country,
       c.circuitId            AS circuit_id,
       r.raceId               AS race_id
ORDER BY position
LIMIT 3
"""

_Q_RACE_PODIUM_BY_NAME = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor),
      (r)-[:AT_CIRCUIT]->(c:Circuit)
WHERE r.year = $year
  AND toLower(r.name) CONTAINS toLower($gpName)
  AND res.positionOrder <= 3
RETURN res.resultId              AS result_id,
       res.positionOrder         AS position,
       d.forename + ' ' + d.surname AS driver,
       d.driverId                AS driver_id,
       con.constructor_name     AS constructor,
       con.constructorId        AS constructor_id,
       r.name                   AS race_name,
       r.year                   AS year,
       toString(r.date)         AS date,
       c.circuit_name           AS circuit,
       c.circuit_country        AS country,
       c.circuitId              AS circuit_id,
       r.raceId                 AS race_id
ORDER BY position
LIMIT 3
"""

_Q_RACE_PODIUM_BY_CIRCUIT_YEAR = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE r.year = $year AND res.positionOrder <= 3
RETURN res.resultId              AS result_id,
       res.positionOrder         AS position,
       d.forename + ' ' + d.surname AS driver,
       d.driverId                AS driver_id,
       con.constructor_name     AS constructor,
       con.constructorId        AS constructor_id,
       r.name                   AS race_name,
       r.year                   AS year,
       toString(r.date)         AS date,
       c.circuit_name           AS circuit,
       c.circuit_country        AS country,
       c.circuitId              AS circuit_id,
       r.raceId                 AS race_id
ORDER BY position
LIMIT 3
"""

# _Q_CIRCUIT_RACES — node IDs added so Member 4 can build a subgraph
# Columns:  race_id (Race), circuit_id (Circuit), driver_id + result_id (winner only; may be null)
_Q_CIRCUIT_RACES = """
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
OPTIONAL MATCH (win:Result)-[:FOR_RACE]->(r)
WHERE win.position = 1
OPTIONAL MATCH (win)-[:BY_DRIVER]->(d:Driver)
RETURN r.year            AS year,
       r.name            AS race_name,
       r.raceId          AS race_id,
       toString(r.date)  AS date,
       d.forename + ' ' + d.surname AS winner,
       d.driverId        AS driver_id,
       win.resultId      AS result_id,
       c.circuit_name    AS circuit,
       c.circuit_country AS country,
       c.circuitId       AS circuit_id
ORDER BY r.year DESC
LIMIT 20
"""

_Q_CIRCUIT_LOCATION = """
MATCH (c:Circuit {circuitId: $circuitId})
RETURN c.circuit_name    AS circuit_name,
       c.circuit_loc     AS location,
       c.circuit_country AS country,
       c.lat             AS latitude,
       c.lng             AS longitude,
       c.circuitId       AS circuit_id
LIMIT 1
"""

_Q_CIRCUIT_RACE_COUNT = """
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
RETURN c.circuit_name   AS circuit,
       count(DISTINCT r) AS race_count,
       min(r.year)       AS first_year,
       max(r.year)       AS last_year
"""

_Q_QUALI_GAP = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (q:Qualifying)-[:FOR_RACE]->(r),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
      (q)-[:BY_DRIVER]->(d)
WHERE res.grid > 0 AND q.position IS NOT NULL
  AND ($circuitId IS NULL OR c.circuitId = $circuitId)
  AND ($year IS NULL OR r.year = $year)
RETURN d.forename + ' ' + d.surname AS driver,
       CASE WHEN $circuitId IS NULL THEN 'all circuits' ELSE c.circuit_name END AS circuit,
       count(res) AS races,
       round(avg(toFloat(res.grid - q.position)), 2) AS avg_grid_gap,
       sum(CASE WHEN res.grid > q.position THEN 1 ELSE 0 END) AS races_moved_back,
       sum(CASE WHEN res.grid < q.position THEN 1 ELSE 0 END) AS races_moved_up
"""

_Q_CIRCUIT_MOST_WINS = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId AS driver_id,
       count(res) AS wins
ORDER BY wins DESC
LIMIT 10
"""

# ── 5. qualifying_grid ────────────────────────────────────────────────────────

_Q_QUALI_POLES_CAREER = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race),
      (q)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE q.position = 1
RETURN d.forename + ' ' + d.surname AS driver,
       count(q)      AS pole_positions,
       min(r.year)   AS first_pole_year,
       max(r.year)   AS last_pole_year
"""

_Q_QUALI_POLES_SEASON = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race),
      (q)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.year = $year AND q.position = 1
RETURN d.forename + ' ' + d.surname AS driver,
       r.year AS season,
       count(q) AS pole_positions,
       collect(r.name) AS races_with_pole
"""

_Q_QUALI_POLE_SITTER = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (q)-[:BY_DRIVER]->(d:Driver),
      (q)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE r.year = $year AND q.position = 1
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId                   AS driver_id,
       con.constructor_name         AS constructor,
       con.constructorId            AS constructor_id,
       r.name                       AS race_name,
       r.year                       AS year,
       r.raceId                     AS race_id
ORDER BY r.date ASC
LIMIT 5
"""

_Q_QUALI_Q3_SEASON = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race),
      (q)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.year = $year AND q.q3 IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       r.year AS season,
       count(q) AS q3_appearances,
       count(CASE WHEN q.position = 1 THEN 1 END) AS poles_from_q3
"""

_Q_QUALI_PLACES_CIRCUIT = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (q:Qualifying)-[:FOR_RACE]->(r),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
      (q)-[:BY_DRIVER]->(d)
WHERE res.grid > 0 AND q.position IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name     AS circuit,
       count(res)         AS races,
       round(avg(toFloat(res.grid - res.positionOrder)), 2) AS avg_places_gained,
       sum(CASE WHEN res.grid > res.positionOrder THEN 1 ELSE 0 END) AS races_gained,
       sum(CASE WHEN res.grid < res.positionOrder THEN 1 ELSE 0 END) AS races_lost
LIMIT 1
"""

# Year-filtered version: used when driver + circuit + year are all given
_Q_QUALI_PLACES_CIRCUIT_YEAR = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (q:Qualifying)-[:FOR_RACE]->(r),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
      (q)-[:BY_DRIVER]->(d)
WHERE res.grid > 0 AND q.position IS NOT NULL AND r.year = $year
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name     AS circuit,
       r.year             AS year,
       count(res)         AS races,
       round(avg(toFloat(res.grid - res.positionOrder)), 2) AS avg_places_gained,
       sum(CASE WHEN res.grid > res.positionOrder THEN 1 ELSE 0 END) AS races_gained,
       sum(CASE WHEN res.grid < res.positionOrder THEN 1 ELSE 0 END) AS races_lost
LIMIT 1
"""

_Q_QUALI_GRID_RACE = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (q)-[:BY_DRIVER]->(d:Driver),
      (res:Result)-[:FOR_RACE]->(r),
      (res)-[:BY_DRIVER]->(d)
WHERE r.year = $year AND res.grid > 0
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId          AS driver_id,
       q.position          AS qualifying_position,
       res.grid            AS grid_position,
       res.positionOrder   AS finish_position,
       res.grid - res.positionOrder AS places_gained,
       r.name  AS race_name,
       r.year  AS year,
       r.raceId AS race_id
ORDER BY places_gained DESC
LIMIT 20
"""

# ── 6. pitstops_strategy ──────────────────────────────────────────────────────

_Q_PIT_FASTEST_RACE_ID = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (ps)-[:BY_DRIVER]->(d:Driver)
WHERE ps.milliseconds IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       ps.stop        AS stop_number,
       ps.lap         AS lap,
       ps.duration    AS duration,
       ps.milliseconds AS milliseconds,
       r.name         AS race_name,
       r.year         AS year
ORDER BY ps.milliseconds ASC
LIMIT 5
"""

_Q_PIT_FASTEST_RACE_NAME = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (ps)-[:BY_DRIVER]->(d:Driver)
WHERE r.year = $year AND ps.milliseconds IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       ps.stop     AS stop_number,
       ps.lap      AS lap,
       ps.duration AS duration,
       ps.milliseconds AS milliseconds,
       r.name      AS race_name,
       r.year      AS year
ORDER BY ps.milliseconds ASC
LIMIT 5
"""

_Q_PIT_DRIVER_SEASON = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race),
      (ps)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.year = $year
RETURN d.forename + ' ' + d.surname AS driver,
       r.year AS season,
       count(ps) AS total_pit_stops,
       count(DISTINCT r) AS races_with_pit_data,
       round(avg(toFloat(ps.milliseconds)) / 1000.0, 3) AS avg_duration_sec
"""

_Q_PIT_DRIVER_RACE = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (ps)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE ps.milliseconds IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       r.name     AS race_name,
       r.year     AS year,
       ps.stop    AS stop_number,
       ps.lap     AS lap,
       ps.duration AS duration,
       ps.milliseconds AS milliseconds
ORDER BY ps.stop ASC
LIMIT 20
"""

_Q_PIT_CONSTRUCTOR_SEASON = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor {constructorId: $constructorId}),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE r.year = $year
OPTIONAL MATCH (ps:PitStop)-[:FOR_RACE]->(r), (ps)-[:BY_DRIVER]->(d)
WITH con, r, count(ps) AS stops
WHERE stops > 0
RETURN con.constructor_name AS constructor,
       $year AS season,
       count(r) AS races_with_pit_data,
       sum(stops) AS total_pit_stops,
       round(toFloat(sum(stops)) / count(r), 2) AS avg_stops_per_race
"""

_Q_PIT_BUSIEST_SEASON = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race)
WHERE r.year = $year
WITH r, count(ps) AS total_stops
ORDER BY total_stops DESC
LIMIT 5
MATCH (win:Result)-[:FOR_RACE]->(r)
WHERE win.position = 1
MATCH (win)-[:BY_DRIVER]->(d:Driver)
RETURN r.name AS race_name,
       r.year AS year,
       total_stops,
       d.forename + ' ' + d.surname AS winner
ORDER BY total_stops DESC
"""

# ── 7. season_history ─────────────────────────────────────────────────────────

_Q_SEASON_DRIVER_STANDINGS = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE r.year = $year
WITH d,
     sum(res.points)                                      AS total_points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END)   AS wins,
     count(DISTINCT r)                                    AS races
ORDER BY total_points DESC
LIMIT 10
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId AS driver_id,
       total_points AS points,
       wins,
       races
"""

_Q_SEASON_DRIVERS_COUNT = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE r.year = $year
RETURN r.year AS season,
       count(DISTINCT d) AS driver_count,
       count(DISTINCT r) AS race_count
"""

_Q_SEASON_CONSTRUCTOR_WINS = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.year = $year AND res.position = 1
WITH c, count(res) AS wins
ORDER BY wins DESC
RETURN c.constructor_name AS constructor,
       c.constructorId    AS constructor_id,
       wins
LIMIT 10
"""

_Q_SEASON_TEAM_CHANGES = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE r.year IN [$yearFrom, $yearTo]
WITH d,
     r.year AS yr,
     con.constructorId AS cid,
     count(res) AS entries
ORDER BY d.driverId, yr, entries DESC
WITH d, yr, collect(cid)[0] AS topCid
WITH d,
     max(CASE WHEN yr = $yearFrom THEN topCid END) AS con_from,
     max(CASE WHEN yr = $yearTo   THEN topCid END) AS con_to
WHERE con_from IS NOT NULL AND con_to IS NOT NULL AND con_from <> con_to
MATCH (c1:Constructor {constructorId: con_from}),
      (c2:Constructor {constructorId: con_to})
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId AS driver_id,
       c1.constructor_name AS from_team,
       c2.constructor_name AS to_team,
       $yearFrom AS from_year,
       $yearTo   AS to_year
ORDER BY driver
LIMIT 50
"""

# ── 8. driver_profile ─────────────────────────────────────────────────────────

_Q_DRIVER_PROFILE = """
MATCH (d:Driver {driverId: $driverId})
OPTIONAL MATCH (res:Result)-[:BY_DRIVER]->(d)
OPTIONAL MATCH (res)-[:FOR_RACE]->(r:Race)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WITH d,
     count(DISTINCT res)                                      AS career_races,
     sum(coalesce(res.points, 0))                             AS career_points,
     sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END)       AS wins,
     min(r.year) AS debut_year,
     max(r.year) AS last_year,
     collect(DISTINCT con.constructor_name) AS teams
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId        AS driver_id,
       d.nationality     AS nationality,
       toString(d.dob)   AS date_of_birth,
       d.number          AS car_number,
       d.code            AS driver_code,
       career_races,
       career_points,
       podiums,
       wins,
       debut_year,
       last_year,
       teams
LIMIT 1
"""

_Q_DRIVER_TEAMS = """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
      (res)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WITH con, min(r.year) AS first_season, max(r.year) AS last_season, count(DISTINCT r) AS races
RETURN con.constructor_name AS team,
       con.constructorId    AS constructor_id,
       first_season,
       last_season,
       races
ORDER BY first_season ASC
LIMIT 30
"""


# Pit-stop query when we have a GP name + year but no circuit or race ID
_Q_PIT_FASTEST_GP_NAME = """
MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race),
      (ps)-[:BY_DRIVER]->(d:Driver)
WHERE r.year = $year
  AND toLower(r.name) CONTAINS toLower($gpName)
  AND ps.milliseconds IS NOT NULL
RETURN d.forename + ' ' + d.surname AS driver,
       ps.stop     AS stop_number,
       ps.lap      AS lap,
       ps.duration AS duration,
       ps.milliseconds AS milliseconds,
       r.name      AS race_name,
       r.year      AS year
ORDER BY ps.milliseconds ASC
LIMIT 5
"""

# Qualifying: full grid for a GP identified by gp_name + year
_Q_QUALI_GRID_GP_NAME = """
MATCH (q:Qualifying)-[:FOR_RACE]->(r:Race),
      (q)-[:BY_DRIVER]->(d:Driver),
      (res:Result)-[:FOR_RACE]->(r),
      (res)-[:BY_DRIVER]->(d)
WHERE r.year = $year
  AND toLower(r.name) CONTAINS toLower($gpName)
  AND res.grid > 0
RETURN d.forename + ' ' + d.surname AS driver,
       d.driverId          AS driver_id,
       q.position          AS qualifying_position,
       res.grid            AS grid_position,
       res.positionOrder   AS finish_position,
       res.grid - res.positionOrder AS places_gained,
       r.name  AS race_name,
       r.year  AS year
ORDER BY places_gained DESC
LIMIT 20
"""

# ── 9. podium_prediction ─────────────────────────────────────────────────────
# No Cypher — routes to the prediction module.  Included here for completeness.
PODIUM_PREDICTION_ROUTES_TO_PREDICTION_MODULE = True

# ── 10. out_of_scope ──────────────────────────────────────────────────────────
# No Cypher — the runner returns a fixed refusal message.
OUT_OF_SCOPE_MESSAGE = (
    "I can only answer questions about Formula 1 data in the knowledge graph "
    "(drivers, constructors, circuits, races, results, qualifying, and pit stops). "
    "I cannot answer this question."
)

# ── Graph-fact queries used by the prediction explainer ──────────────────────
# These are called with a date cutoff to avoid leakage.

_Q_DRIVER_AT_CIRCUIT_BEFORE = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
WHERE r.date < date($beforeDate)
RETURN c.circuit_name AS circuit,
       count(res)     AS starts,
       round(avg(toFloat(res.positionOrder)), 2) AS avg_finish,
       sum(CASE WHEN res.position = 1   THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
"""

_Q_CONSTRUCTOR_RELIABILITY_BEFORE = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructorId}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE r.year >= $yearFrom AND r.date < date($beforeDate)
  AND NOT st.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH count(res) AS entries,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+'
              THEN 1 ELSE 0 END) AS classified,
     c
RETURN c.constructor_name AS constructor,
       entries,
       classified,
       round(100.0 * toFloat(classified) / entries, 1) AS reliability_pct,
       'Counts races where the car "Finished" or was classified "+N Laps"; retirements of any cause count against it; DNS/DNQ/withdrawn are excluded. Races before the target date only.' AS scope_note
"""


# ── Template dispatch functions ───────────────────────────────────────────────

def driver_performance(entities: dict) -> tuple:
    """Select the right driver-performance query from the available entities."""
    driver_id = entities.get("driver")
    if driver_id is None:
        raise ValueError("driver_performance requires a driver entity.")

    circuit_id = entities.get("circuit")
    year       = entities.get("year")
    year_from  = entities.get("year_from")
    year_to    = entities.get("year_to")
    race_id    = entities.get("race")

    if race_id and not circuit_id:
        return (
            _Q_DRV_RACE,
            {"driverId": driver_id, "raceId": race_id},
            False,
            f"Driver {driver_id} result in race {race_id}",
        )
    if circuit_id and year:
        return (
            _Q_DRV_CIRCUIT_YEAR,
            {"driverId": driver_id, "circuitId": circuit_id, "year": year},
            False,
            f"Driver {driver_id} at circuit {circuit_id} in {year}",
        )
    if circuit_id:
        return (
            _Q_DRV_CIRCUIT,
            {"driverId": driver_id, "circuitId": circuit_id,
             "yearFrom": year_from or None, "yearTo": year_to or None},
            False,
            f"Driver {driver_id} record at circuit {circuit_id}"
            + (f", {year_from or 'start'}-{year_to or 'latest'}" if (year_from or year_to) else ""),
        )
    if year:
        return (
            _Q_DRV_SEASON,
            {"driverId": driver_id, "year": year},
            False,
            f"Driver {driver_id} season {year}",
        )
    if year_from or year_to:
        return (
            _Q_DRV_PERIOD,
            {"driverId": driver_id, "yearFrom": year_from or None, "yearTo": year_to or None},
            False,
            f"Driver {driver_id} period {year_from or 'start'}-{year_to or 'latest'}",
        )
    return (
        _Q_DRV_CAREER,
        {"driverId": driver_id},
        False,
        f"Driver {driver_id} career stats",
    )


def constructor_performance(entities: dict) -> tuple:
    """Select the right constructor-performance query."""
    con_id = entities.get("constructor")
    if con_id is None:
        raise ValueError("constructor_performance requires a constructor entity.")

    circuit_id = entities.get("circuit")
    year       = entities.get("year")
    year_from  = entities.get("year_from")
    year_to    = entities.get("year_to")

    if circuit_id:
        return (
            _Q_CON_CIRCUIT,
            {"constructorId": con_id, "circuitId": circuit_id,
             "yearFrom": year_from or year or None, "yearTo": year_to or year or None},

            False,
            f"Constructor {con_id} at circuit {circuit_id}",
        )
    if year_from or year_to:
        return (
            _Q_CON_RELIABILITY,
            {"constructorId": con_id, "yearFrom": year_from or None, "yearTo": year_to or None},
            False,
            f"Constructor {con_id} reliability {year_from or 'start'}-{year_to or 'latest'}",
        )
    if year:
        return (
            _Q_CON_SEASON,
            {"constructorId": con_id, "year": year},
            False,
            f"Constructor {con_id} season {year}",
        )
    return (
        _Q_CON_CAREER,
        {"constructorId": con_id},
        False,
        f"Constructor {con_id} career stats",
    )


def head_to_head(entities: dict) -> tuple:
    """Compare two drivers.

    Variant key (entities["variant"]):
      "teammates" - only races where both drove for the SAME constructor,
                    grouped by team (the original behaviour)
      (default)   - every race both started, whatever their teams; optional
                    year / year range / circuit filters. The constructors each
                    driver used in those races are returned for explanation.
    """
    a = entities.get("driver")
    b = entities.get("driver_b")
    if a is None or b is None:
        raise ValueError("head_to_head requires both driver and driver_b entities.")

    circuit_id = entities.get("circuit")
    year       = entities.get("year")
    year_from  = entities.get("year_from")
    year_to    = entities.get("year_to")
    variant    = entities.get("variant", "")

    if year and not (year_from or year_to):
        year_from = year_to = year

    if variant == "teammates":
        if circuit_id:
            return (
                _Q_H2H_CIRCUIT,
                {"driverAId": a, "driverBId": b, "circuitId": circuit_id},
                False,  # aggregated totals - no per-row node IDs for subgraph
                f"Head-to-head (teammates) driver {a} vs {b} at circuit {circuit_id}",
            )
        if year_from and year_to:
            return (
                _Q_H2H_TEAM_YEAR,
                {"driverAId": a, "driverBId": b, "yearFrom": year_from, "yearTo": year_to},
                False,
                f"Head-to-head (teammates) driver {a} vs {b} {year_from}-{year_to}",
            )
        return (
            _Q_H2H_TEAM,
            {"driverAId": a, "driverBId": b},
            False,
            f"Head-to-head (teammates) driver {a} vs {b} (all shared-team races)",
        )

    scope = "all shared races"
    if circuit_id:
        scope = f"at circuit {circuit_id}"
    if year_from and year_to:
        scope += f", {year_from}" if year_from == year_to else f", {year_from}-{year_to}"
    return (
        _Q_H2H_SAME_RACE,
        {"driverAId": a, "driverBId": b, "yearFrom": year_from or None,
         "yearTo": year_to or None, "circuitId": circuit_id or None,
         "constructorId": entities.get("constructor")},
        False,  # aggregated totals - no per-row node IDs for subgraph
        f"Head-to-head driver {a} vs {b} ({scope})",
    )


def race_circuit_facts(entities: dict) -> tuple:
    """Facts about a race or circuit.

    Variant key (entities["variant"]):
      "location"   — with circuit → GPS coordinates and country
      "most_wins"  — with circuit → all-time win leaders at that circuit
      "race_count" — with circuit → how many races were held there (plus first/last year)
      (default)    — podium results or race list
    """
    race_id    = entities.get("race")
    gp_name    = entities.get("gp_name")
    year       = entities.get("year")
    circuit_id = entities.get("circuit")
    variant    = entities.get("variant", "")

    if circuit_id and variant == "location":
        return circuit_location(entities)
    if circuit_id and variant == "most_wins":
        return circuit_most_wins(entities)
    if circuit_id and variant == "race_count":
        return (_Q_CIRCUIT_RACE_COUNT, {"circuitId": circuit_id}, False,
                f"Number of races held at circuit {circuit_id}")

    if race_id:
        return (
            _Q_RACE_PODIUM_BY_ID,
            {"raceId": race_id},
            True,
            f"Podium for race {race_id}",
        )
    if gp_name and year:
        return (
            _Q_RACE_PODIUM_BY_NAME,
            {"gpName": gp_name, "year": year},
            True,
            f"Podium for {gp_name} {year}",
        )
    if circuit_id and year:
        return (
            _Q_RACE_PODIUM_BY_CIRCUIT_YEAR,
            {"circuitId": circuit_id, "year": year},
            True,
            f"Race at circuit {circuit_id} in {year}",
        )
    if circuit_id:
        return (
            _Q_CIRCUIT_RACES,
            {"circuitId": circuit_id},
            True,
            f"Races at circuit {circuit_id}",
        )
    raise ValueError(
        "race_circuit_facts requires at least a race ID, a Grand Prix name + year, or a circuit."
    )


def circuit_location(entities: dict) -> tuple:
    """Circuit location facts (sub-query of race_circuit_facts)."""
    circuit_id = entities.get("circuit")
    if circuit_id is None:
        raise ValueError("circuit_location requires a circuit entity.")
    return (
        _Q_CIRCUIT_LOCATION,
        {"circuitId": circuit_id},
        False,
        f"Location of circuit {circuit_id}",
    )


def circuit_most_wins(entities: dict) -> tuple:
    """Most wins at a circuit (sub-query of race_circuit_facts)."""
    circuit_id = entities.get("circuit")
    if circuit_id is None:
        raise ValueError("circuit_most_wins requires a circuit entity.")
    return (
        _Q_CIRCUIT_MOST_WINS,
        {"circuitId": circuit_id},
        False,
        f"All-time wins at circuit {circuit_id}",
    )


def qualifying_grid(entities: dict) -> tuple:
    """Qualifying and grid position analysis.

    Variant key (entities["variant"]):
      "quali_gap"  - with driver (+ optional circuit / year) -> average grid_slot - quali_pos
                     (positive = moved back by a penalty); same definition as the model feature
      "pole_sitter" - with circuit + year -> who took pole in that race
      "poles"  — with driver + year → pole positions that season (overrides Q3 default)
      "q3"     — with driver + year → Q3 appearances (default for driver+year)
    """
    driver_id  = entities.get("driver")
    circuit_id = entities.get("circuit")
    year       = entities.get("year")
    gp_name    = entities.get("gp_name")
    variant    = entities.get("variant", "")

    if variant == "quali_gap" and driver_id:
        return (
            _Q_QUALI_GAP,
            {"driverId": driver_id, "circuitId": circuit_id or None, "year": year or None},
            False,
            "Average gap between qualifying position and starting grid slot"
            f" (driver {driver_id})",
        )
    if variant == "pole_sitter" and circuit_id and year:
        return (
            _Q_QUALI_POLE_SITTER,
            {"circuitId": circuit_id, "year": year},
            False,
            f"Pole sitter at circuit {circuit_id} in {year}",
        )
    if driver_id and circuit_id and year:
        return (
            _Q_QUALI_PLACES_CIRCUIT_YEAR,
            {"driverId": driver_id, "circuitId": circuit_id, "year": year},
            False,
            f"Driver {driver_id} places gained at circuit {circuit_id} in {year}",
        )
    if driver_id and circuit_id:
        return (
            _Q_QUALI_PLACES_CIRCUIT,
            {"driverId": driver_id, "circuitId": circuit_id},
            False,
            f"Driver {driver_id} places gained at circuit {circuit_id}",
        )
    if driver_id and year:
        if variant == "poles":
            return (
                _Q_QUALI_POLES_SEASON,
                {"driverId": driver_id, "year": year},
                False,
                f"Driver {driver_id} poles in {year}",
            )
        return (
            _Q_QUALI_Q3_SEASON,
            {"driverId": driver_id, "year": year},
            False,
            f"Driver {driver_id} Q3 appearances in {year}",
        )
    if circuit_id and year:
        return (
            _Q_QUALI_GRID_RACE,
            {"circuitId": circuit_id, "year": year},
            False,
            f"Grid and places gained at circuit {circuit_id} in {year}",
        )
    if gp_name and year:
        return (
            _Q_QUALI_GRID_GP_NAME,
            {"gpName": gp_name, "year": year},
            False,
            f"Grid and places gained at {gp_name} {year}",
        )
    if driver_id:
        return (
            _Q_QUALI_POLES_CAREER,
            {"driverId": driver_id},
            False,
            f"Driver {driver_id} career pole positions",
        )
    if year:
        raise ValueError(
            "qualifying_grid with only a year needs a circuit or driver too."
        )
    raise ValueError(
        "qualifying_grid requires at least a driver, or a circuit + year, "
        "or a GP name + year."
    )


def pitstops_strategy(entities: dict) -> tuple:
    """Pit stop analysis.

    Accepts gp_name + year as a fallback when no race or circuit ID is known.
    """
    race_id    = entities.get("race")
    driver_id  = entities.get("driver")
    circuit_id = entities.get("circuit")
    year       = entities.get("year")
    gp_name    = entities.get("gp_name")
    constructor_id = entities.get("constructor")

    if race_id and driver_id:
        return (
            _Q_PIT_DRIVER_RACE,
            {"raceId": race_id, "driverId": driver_id},
            False,
            f"Driver {driver_id} pit stops in race {race_id}",
        )
    if race_id:
        return (
            _Q_PIT_FASTEST_RACE_ID,
            {"raceId": race_id},
            False,
            f"Fastest pit stop in race {race_id}",
        )
    if circuit_id and year:
        return (
            _Q_PIT_FASTEST_RACE_NAME,
            {"circuitId": circuit_id, "year": year},
            False,
            f"Fastest pit stop at circuit {circuit_id} in {year}",
        )
    if gp_name and year:
        return (
            _Q_PIT_FASTEST_GP_NAME,
            {"gpName": gp_name, "year": year},
            False,
            f"Fastest pit stop at {gp_name} {year}",
        )
    if driver_id and year:
        return (
            _Q_PIT_DRIVER_SEASON,
            {"driverId": driver_id, "year": year},
            False,
            f"Driver {driver_id} pit stops in {year}",
        )
    if constructor_id and year:
        return (
            _Q_PIT_CONSTRUCTOR_SEASON,
            {"constructorId": constructor_id, "year": year},
            False,
            f"Constructor {constructor_id} pit stops per race in {year}",
        )
    if year:
        return (
            _Q_PIT_BUSIEST_SEASON,
            {"year": year},
            False,
            f"Busiest pit-stop races in {year}",
        )
    raise ValueError(
        "pitstops_strategy requires a race, or a circuit + year, or a GP name + year, "
        "or a driver + year, or at minimum a year."
    )


def season_history(entities: dict) -> tuple:
    """Season and historical statistics.

    Variant key (entities["variant"]):
      "team_changes"      — year_from + year_to → drivers who switched teams
      "driver_count"      — year → number of drivers and races that season
      "constructor_wins"  — year → constructor win counts that season
      (default for year_from+year_to) → team_changes
      (default for year only)         → driver standings
    """
    year      = entities.get("year")
    year_from = entities.get("year_from")
    year_to   = entities.get("year_to")
    variant   = entities.get("variant", "")

    if year_from and year_to:
        return (
            _Q_SEASON_TEAM_CHANGES,
            {"yearFrom": year_from, "yearTo": year_to},
            False,
            f"Team changes between {year_from} and {year_to}",
        )
    if not year:
        raise ValueError("season_history requires a year or a year range (year_from + year_to).")

    if variant == "driver_count":
        return (
            _Q_SEASON_DRIVERS_COUNT,
            {"year": year},
            False,
            f"Driver and race count for {year}",
        )
    if variant == "constructor_wins":
        return (
            _Q_SEASON_CONSTRUCTOR_WINS,
            {"year": year},
            False,
            f"Constructor wins in {year}",
        )
    return (
        _Q_SEASON_DRIVER_STANDINGS,
        {"year": year},
        False,
        f"Championship standings for {year}",
    )


def driver_profile(entities: dict) -> tuple:
    """Driver biographical and career facts.

    Variant key (entities["variant"]):
      "teams"  — return per-team season breakdown instead of aggregate profile
      (default) → aggregate profile with all teams listed
    """
    driver_id = entities.get("driver")
    if driver_id is None:
        raise ValueError("driver_profile requires a driver entity.")
    variant = entities.get("variant", "")
    if variant == "teams":
        return driver_teams(entities)
    return (
        _Q_DRIVER_PROFILE,
        {"driverId": driver_id},
        False,
        f"Profile for driver {driver_id}",
    )


def driver_teams(entities: dict) -> tuple:
    """Per-team career breakdown for a driver."""
    driver_id = entities.get("driver")
    if driver_id is None:
        raise ValueError("driver_teams requires a driver entity.")
    return (
        _Q_DRIVER_TEAMS,
        {"driverId": driver_id},
        False,
        f"Team history for driver {driver_id}",
    )


def season_driver_count(entities: dict) -> tuple:
    """Number of drivers and races in a season."""
    year = entities.get("year")
    if year is None:
        raise ValueError("season_driver_count requires a year entity.")
    return (
        _Q_SEASON_DRIVERS_COUNT,
        {"year": year},
        False,
        f"Driver and race count for {year}",
    )


def season_constructor_wins(entities: dict) -> tuple:
    """Constructor win counts for a season."""
    year = entities.get("year")
    if year is None:
        raise ValueError("season_constructor_wins requires a year entity.")
    return (
        _Q_SEASON_CONSTRUCTOR_WINS,
        {"year": year},
        False,
        f"Constructor wins in {year}",
    )


# ── Graph facts for the prediction explainer ─────────────────────────────────

def driver_circuit_facts_before(driver_id: int, circuit_id: int, before_date: str) -> tuple:
    """Driver's historical record at a circuit, strictly before before_date (ISO string)."""
    return (
        _Q_DRIVER_AT_CIRCUIT_BEFORE,
        {"driverId": driver_id, "circuitId": circuit_id, "beforeDate": before_date},
    )


def constructor_reliability_before(constructor_id: int, year_from: int, before_date: str) -> tuple:
    """Constructor reliability from year_from up to before_date."""
    return (
        _Q_CONSTRUCTOR_RELIABILITY_BEFORE,
        {"constructorId": constructor_id, "yearFrom": year_from, "beforeDate": before_date},
    )
