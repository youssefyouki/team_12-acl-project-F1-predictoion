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
    description  str         — short label for the retrieval trace panel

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
                    race_circuit_facts: "location", "most_wins"
                    driver_profile:     "teams"
                    season_history:     "driver_count", "constructor_wins"
                    qualifying_grid:    "poles", "q3"

NOTE: importing this module does NOT import neo4j directly; the import happens
inside run_query and the convenience wrappers, so the prediction package can be
imported without having neo4j installed.
"""

from __future__ import annotations

import logging

from . import templates as T
from .runner import GraphRunner

log = logging.getLogger(__name__)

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
    # Lazy import ServiceUnavailable so the prediction package can be imported
    # without neo4j being installed.
    try:
        from neo4j.exceptions import ServiceUnavailable
    except ImportError:
        ServiceUnavailable = Exception  # type: ignore[assignment,misc]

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

    return _make_result(rows, False, False, "", cypher, params, is_graphical, description)


# ── convenience wrappers for the prediction explainer ────────────────────────

def driver_at_circuit_before(
    driver_id: int,
    circuit_id: int,
    before_date: str,
    runner,
) -> list:
    """Driver's record at a circuit before a given date (for the explanation prompt)."""
    cypher, params = T.driver_circuit_facts_before(driver_id, circuit_id, before_date)
    try:
        return runner.run(cypher, params)
    except Exception as exc:  # noqa: BLE001
        log.warning("driver_at_circuit_before failed: %s", exc)
        return []


def constructor_reliability_before(
    constructor_id: int,
    year_from: int,
    before_date: str,
    runner,
) -> list:
    """Constructor reliability before a given date (for the explanation prompt)."""
    cypher, params = T.constructor_reliability_before(constructor_id, year_from, before_date)
    try:
        return runner.run(cypher, params)
    except Exception as exc:  # noqa: BLE001
        log.warning("constructor_reliability_before failed: %s", exc)
        return []


# ── internal helper ───────────────────────────────────────────────────────────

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
        "rows":         rows,
        "empty":        empty,
        "error":        error,
        "message":      message,
        "cypher":       cypher,
        "params":       params,
        "is_graphical": is_graphical,
        "description":  description,
    }
