"""
retrieval/__init__.py — public API for the graph retrieval layer.

The only function the rest of the team needs:

    from retrieval import run_query
    from retrieval.runner import GraphRunner

    with GraphRunner() as runner:
        result = run_query("driver_performance", entities, runner)

result keys:
    rows         list[dict]  — retrieved rows (empty list if no data)
    empty        bool        — True when rows is empty OR an error occurred
    error        bool        — True only when a Cypher/connection error happened
                               (empty may also be True due to genuine no-data)
    message      str         — human-readable note (always present)
    cypher       str         — the Cypher string that was run (empty on template error)
    params       dict        — the parameters passed to Neo4j
    is_graphical bool        — True → show node/edge viz; False → show table
    description  str         — short label for the retrieval trace panel (may contain raw IDs)
    description_names str    — same label with names resolved from the returned rows
    note         str         — caveat to show next to the numbers ('' when none)

entity key names (from the NLU layer):
    "driver"      — resolved driverId int
    "driver_b"    — second driver for head-to-head
    "constructor" — resolved constructorId int
    "circuit"     — resolved circuitId int
    "race"        — resolved raceId int
    "gp_name"     — Grand Prix name string (not a resolved ID)
    "year"        — single season int
    "year_from"   — start of range int
    "year_to"     — end of range int
    "variant"     — optional sub-template selector:
                    race_circuit_facts: "location", "most_wins", "race_count"
                    driver_profile:     "teams"
                    season_history:     "driver_count", "constructor_wins"
                    qualifying_grid:    "poles", "pole_sitter", "q3", "quali_gap"
                    head_to_head:       "teammates" (default = same race, any team)
                    The NLU sets "variant" from general wording (nlu/understand.py).

Points fields: results that contain points also carry sprint-race points added from
data/sprint_results.csv (retrieval/sprint.py): "sprint_points" and "<field>_incl_sprint".
Use the *_incl_sprint fields; they equal the official championship totals.

LLM gate: retrieval/gating.py -> should_call_llm(nlu_result, query_result) -> (bool, reason).

NOTE: importing this module does NOT import neo4j directly; the import happens
inside run_query and the convenience wrappers, so the prediction package can be
imported without having neo4j installed.
"""

from __future__ import annotations

import logging

from . import templates as T
from .sprint import add_sprint_points

log = logging.getLogger(__name__)


def __getattr__(name: str):
    """Lazy export of GraphRunner so importing retrieval does not pull in neo4j."""
    if name == "GraphRunner":
        from .runner import GraphRunner  # noqa: PLC0415
        return GraphRunner
    raise AttributeError(f"module 'retrieval' has no attribute {name!r}")

# Map intent name → template function
_DISPATCH: dict = {
    "driver_performance":     T.driver_performance,
    "constructor_performance": T.constructor_performance,
    "head_to_head":           T.head_to_head,
    "race_circuit_facts":     T.race_circuit_facts,
    "qualifying_grid":        T.qualifying_grid,
    "pitstops_strategy":      T.pitstops_strategy,
    "season_history":         T.season_history,
    "driver_profile":         T.driver_profile,
}

_EMPTY_RESULT = "The knowledge graph has no data for this question."
_OOS_RESULT   = T.OUT_OF_SCOPE_MESSAGE


def run_query(intent: str, entities: dict, runner) -> dict:
    """Route intent → Cypher template → Neo4j → structured result dict.

    Never raises; all errors are captured in the returned dict so the caller
    (Member 4's Streamlit app) can display them without crashing.

    The 'error' key is True only for Cypher/connection failures.
    The 'empty' key is True for both errors AND genuine no-data results.
    The LLM must NOT be called when empty=True (regardless of error).
    """
    # Lazy import so the prediction package can be imported without neo4j.
    # Without neo4j the placeholders are never raised, so unrelated errors fall
    # through to the generic handler instead of being called "not reachable".
    from .runner import AuthError, ServiceUnavailable

    # ── out-of-scope: no Cypher, return a refusal immediately ────────────────
    if intent == "out_of_scope":
        return _make_result([], True, False, _OOS_RESULT, "", {}, False, "out_of_scope refusal")

    # ── podium_prediction: routes to the prediction module, not a Cypher call ─
    if intent == "podium_prediction":
        return _make_result(
            [], False, False,
            "Switching to prediction view.",
            "", {}, False,
            "routed to prediction module",
        )

    # ── look up the template function ─────────────────────────────────────────
    fn = _DISPATCH.get(intent)
    if fn is None:
        return _make_result(
            [], True, True,
            f"No template is registered for intent '{intent}'.",
            "", {}, False,
            "unknown intent",
        )

    # ── build the Cypher and params ───────────────────────────────────────────
    try:
        cypher, params, is_graphical, description = fn(entities)
    except ValueError as exc:
        log.debug("Template ValueError for intent '%s': %s", intent, exc)
        return _make_result(
            [], True, True,
            f"Cannot build a query: {exc}",
            "", {}, False,
            str(intent),
        )

    # ── run against Neo4j ─────────────────────────────────────────────────────
    try:
        rows = runner.run(cypher, params)
    except AuthError as exc:
        log.warning("Neo4j AuthError: %s", exc)
        return _make_result(
            [], True, True,
            "Neo4j rejected the login. The USERNAME or PASSWORD in config.txt "
            "is wrong.",
            cypher, params, is_graphical, description,
        )
    except ServiceUnavailable as exc:
        log.warning("Neo4j ServiceUnavailable: %s", exc)
        return _make_result(
            [], True, True,
            "Neo4j is not reachable. Check that the database is running and "
            "that config.txt has the correct URI, USERNAME, and PASSWORD.",
            cypher, params, is_graphical, description,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Neo4j query error for intent '%s': %s", intent, exc)
        return _make_result(
            [], True, True,
            "A query error occurred. The database returned an unexpected response.",
            cypher, params, is_graphical, description,
        )

    # ── empty-result handling ─────────────────────────────────────────────────
    if not rows:
        return _make_result(
            [], True, False, _EMPTY_RESULT,
            cypher, params, is_graphical, description,
        )

    # The graph has race results only; add sprint-race points from the CSV (new keys).
    try:
        if add_sprint_points(intent, entities, rows) and rows and "points_incl_sprint" in rows[0]:
            rows.sort(key=lambda r: r["points_incl_sprint"], reverse=True)   # official order
    except Exception as exc:  # noqa: BLE001 - the answer is still valid without sprint points
        log.warning("sprint points not added: %s", exc)

    return _make_result(rows, False, False, "", cypher, params, is_graphical, description)


# ── convenience wrappers for the prediction explainer ────────────────────────
#
# Return type: (rows: list, ran_ok: bool)
#   ran_ok=True  → query executed; rows may be empty (genuine no-data)
#   ran_ok=False → runner was None, query raised, or neo4j unavailable
#
# The explainer uses ran_ok to distinguish:
#   "No earlier starts found in the graph."  (ran_ok=True, rows=[])
#   "Graph facts were not retrieved."        (ran_ok=False)

def driver_at_circuit_before(
    driver_id: int,
    circuit_id: int,
    before_date: str,
    runner,
) -> tuple:
    """
    Driver's record at a circuit before a given date.

    Returns (rows, ran_ok):
        rows    list[dict]  — query rows; [] when no earlier starts
        ran_ok  bool        — True when the query completed (even if empty)
    """
    if runner is None:
        return [], False
    try:
        cypher, params = T.driver_circuit_facts_before(driver_id, circuit_id, before_date)
        rows = runner.run(cypher, params)
        return rows, True
    except Exception as exc:  # noqa: BLE001
        log.warning("driver_at_circuit_before failed: %s", exc)
        return [], False


def constructor_reliability_before(
    constructor_id: int,
    year_from: int,
    before_date: str,
    runner,
) -> tuple:
    """
    Constructor reliability before a given date.

    Returns (rows, ran_ok):
        rows    list[dict]  — query rows; [] when no data
        ran_ok  bool        — True when the query completed (even if empty)
    """
    if runner is None:
        return [], False
    try:
        cypher, params = T.constructor_reliability_before(constructor_id, year_from, before_date)
        rows = runner.run(cypher, params)
        return rows, True
    except Exception as exc:  # noqa: BLE001
        log.warning("constructor_reliability_before failed: %s", exc)
        return [], False


# ── internal helper ───────────────────────────────────────────────────────────

_TITLES = {
    "driver_performance": "Driver performance", "constructor_performance": "Constructor performance",
    "head_to_head": "Head-to-head", "race_circuit_facts": "Race / circuit facts",
    "qualifying_grid": "Qualifying and grid", "pitstops_strategy": "Pit stops",
    "season_history": "Season history", "driver_profile": "Driver profile",
}


POINTS_NOTE = ("Points are race-result points only. Sprint-race points are not in the "
               "graph, so totals can be lower than official championship totals.")
SPRINT_NOTE = ("Fields ending in _incl_sprint add sprint-race points from sprint_results.csv "
               "(they equal the official championship totals); the other points fields are "
               "race-result points only.")
_POINTS_KEYS = ("season_points", "career_points", "total_points", "points", "a_points",
                "b_points")


def _note_for(rows: list) -> str:
    """A caveat the UI should show next to the numbers, or ''."""
    if not rows:
        return ""
    if any(k.endswith("_incl_sprint") for k in rows[0]):
        return SPRINT_NOTE
    if any(k in rows[0] for k in _POINTS_KEYS):
        return POINTS_NOTE
    return ""


def _names_description(description: str, rows: list) -> str:
    """The description with names instead of IDs, built from the first returned row."""
    if not rows:
        return description
    r = rows[0]
    if "position" in r and len(rows) > 1 and all(x.get("driver") for x in rows):
        who = "Podium: " + ", ".join(x["driver"] for x in rows[:3])
    else:
        who = (f"{r['driver_a']} vs {r['driver_b']}" if r.get("driver_a") and r.get("driver_b")
               else r.get("driver") or r.get("winner") or "")
    where = r.get("circuit") or r.get("circuit_name") or ""
    race = r.get("race_name") or ""
    when = r.get("season") or r.get("year")
    if r.get("from_year") and r.get("to_year"):
        when = f"{r['from_year']}-{r['to_year']}"
    parts = [str(x) for x in (who, r.get("constructor") or r.get("team") or "", race,
                              where if where != race else "", when) if x]
    return ", ".join(dict.fromkeys(parts)) or description


def _make_result(
    rows: list,
    empty: bool,
    error: bool,
    message: str,
    cypher: str,
    params: dict,
    is_graphical: bool,
    description: str,
) -> dict:
    return {
        "description_names": _names_description(description, rows),
        "note": _note_for(rows),
        "rows":         rows,
        "empty":        empty,
        "error":        error,
        "message":      message,
        "cypher":       cypher,
        "params":       params,
        "is_graphical": is_graphical,
        "description":  description,
    }
